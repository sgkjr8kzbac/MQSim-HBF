"""Compare a draining read fence with completion-driven host page credits."""
import argparse
import csv
from dataclasses import asdict
import heapq
import json
import math
import os
import subprocess
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("HBF_RESULTS_DIR", SCRIPT / "results"))
sys.path.insert(0, str(SCRIPT.parent / "performance"))
from performance import (
    BIN, GPU, HBF_LAYERS, MODEL, OPTS, SPLIT, SUBBATCH, AddressTrace, Shape,
    StripedContiguous, attach_read_weights, communication, generate, iter_trace, load, validate,
)
from lower_bounds import make_rows
from hbf.backends.hbfsim.convert import hbfsim_geometry, physical_coords_array, resident_block_count
from hbf.backends.hbfsim.parse import extract_hbf_delta
from hbf.backends.hbfsim.run import HbfSimError, HbfSimSession, _digest, write_config
from hbf.ext.system.evaluate import check_hbm_capacity, evaluate

CONTEXT = 131072
PROBE_LAYERS = {0, 17, 35, 36, 63, 92, 125}
PAGE = 4096
WINDOW = SUBBATCH
MIN_QUANTA_PER_NS = 10**6  # session protocol prints fractional ns at six decimal places


class PageWindow:
    """Issue more physical read operations when the previous ones finish in device time."""

    def __init__(self, session, refill):
        self.session = session
        self.refill = refill
        self.batch_origin = 0.0
        self.finish = 0.0
        self.sequence = 0

    def _issue(self, addresses, earliest):
        names = [f"r{self.sequence}/{i}" for i in range(len(addresses))]
        delay = max(0.0, earliest - self.batch_origin)
        delay = math.ceil(delay * MIN_QUANTA_PER_NS) / MIN_QUANTA_PER_NS
        tail = f" bytes={PAGE} issue_ns={delay:.6f} duration_ns=0 deps=- stack=-\n"
        body = "".join(f"TX id={name} target=HBF_PHYSICAL op=R addr={address}{tail}"
                       for name, address in zip(names, addresses.tolist()))
        digest = _digest(body)
        tx = f"q{self.sequence}"
        # Detach the submitted reads from the session frontier so outstanding work
        # remains active when the next group arrives. Observe native finish times.
        request = (f"BEGIN {tx} {digest} {digest} frontier=- completions=0 observe={','.join(names)}\n"
                   + body + f"END {tx}\n")
        receipt = self.session._send(request)
        if receipt.get("result") != "pass":
            raise HbfSimError(receipt)
        assert receipt["batch_origin_ns"] == self.batch_origin
        assert receipt["frontier_transactions"] == 0
        assert receipt["blocking_finish_ns"] == receipt["first_issue_ns"]
        self.batch_origin = receipt["first_issue_ns"]
        assert self.batch_origin >= earliest - 1e-8
        self.sequence += 1
        observe = receipt["observed_timings"]
        assert len(observe) == len(names)
        completion = []
        for name, entry in zip(names, observe):
            assert entry["id"] == name
            assert self.batch_origin <= entry["start_ns"] <= entry["finish_ns"]
            completion.append(entry["finish_ns"])
        assert abs(max(completion) - receipt["finish_ns"]) < 1e-7
        delta = extract_hbf_delta(receipt)
        assert delta["page_reads"] == len(names) and not delta["read_buffer_hits"]
        assert not delta["page_programs"] and not delta["block_erases"]
        return completion

    def phase(self, addresses):
        """Start after the preceding phase; allow overlap between refills within this phase."""
        start = self.finish
        first_issue = start
        count = len(addresses)
        sent = min(WINDOW, count)
        pending = self._issue(addresses[:sent], start)
        first_issue = self.batch_origin
        heapq.heapify(pending)
        peak, min_live_after_refill = len(pending), WINDOW
        submissions = 1
        overlapped = 0
        while sent < count:
            need = min(self.refill, count - sent)
            for _ in range(need):
                ready = heapq.heappop(pending)
            while pending and pending[0] <= ready:
                heapq.heappop(pending)
            assert len(pending) <= WINDOW - need
            issue = min(WINDOW - len(pending), count - sent)
            completions = self._issue(addresses[sent : sent + issue], ready)
            # Retire old operations finishing at the rounded actual issue time.
            while pending and pending[0] <= self.batch_origin:
                heapq.heappop(pending)
            overlapped += bool(pending)
            for event in completions:
                heapq.heappush(pending, event)
            peak = max(peak, len(pending))
            if sent + issue < count:
                min_live_after_refill = min(min_live_after_refill, len(pending))
            sent += issue
            submissions += 1
            assert len(pending) <= WINDOW
        self.finish = max(pending)
        return dict(elapsed_ns=self.finish - start, first_issue_ns=first_issue,
                    finish_ns=self.finish, peak_inflight_pages=peak,
                    min_inflight_after_nonfinal_refill=min_live_after_refill,
                    submit_groups=submissions, overlapped_refills=overlapped)


class DrainFence:
    """Original host batches. Wait until all pages complete before reissuing."""

    def __init__(self, session):
        self.session = session
        self.sequence = 0

    def phase(self, addresses):
        elapsed = 0.0
        for start in range(0, len(addresses), WINDOW):
            batch = addresses[start : start + WINDOW]
            result = self.session.run_physical_batch(f"q{self.sequence}", f"r{self.sequence}",
                np.full(len(batch), "R"), batch, np.full(len(batch), PAGE))
            self.sequence += 1
            delta = extract_hbf_delta(result)
            assert delta["page_reads"] == len(batch) and not delta["read_buffer_hits"]
            elapsed += delta["elapsed_ns"]
        return dict(elapsed_ns=elapsed, first_issue_ns="", finish_ns="",
                    peak_inflight_pages=min(WINDOW, len(addresses)),
                    min_inflight_after_nonfinal_refill="", submit_groups=math.ceil(len(addresses) / WINDOW),
                    overlapped_refills=0)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def run(rate, batch, refill, sample):
    clock = time.monotonic()
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate, batch_pages=WINDOW)
    shape = Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT)
    layout = StripedContiguous(cfg, shape)
    selected = PROBE_LAYERS if sample else set(range(MODEL.layers))
    accesses = [a for a in generate(cfg, layout, "dense") if a.layer in selected]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    tag = f"{'sample' if sample else 'full'}-{rate}-b{batch}-{'fence' if not refill else 'refill'+str(refill)}"
    directory = OUTPUT / tag
    if (directory / "result.json").exists():
        raise ValueError(f"Existing result: {directory}")
    config_path = directory / "hbfsim.cfg"
    geom = hbfsim_geometry(cfg, speed_grade=2)
    write_config(cfg, config_path, geom=geom, die_blocking=True, initial_free_blocks_erased=True)
    ref = "origin/tmp/hbf-experiments-2026-12-01"
    path = f"evidence/hbf-experiments-2026-12-01/kv-study-405b/performance/128k-{rate}-b8-bf16/hbfsim.cfg"
    assert config_path.read_bytes() == subprocess.check_output(["git", "show", f"{ref}:{path}"])
    static = resident_block_count(cfg, meta["resident"])
    results = []
    measurements = {}
    with HbfSimSession(config_path, directory, binary=BIN, static_blocks_per_plane=static) as s:
        feeder = PageWindow(s, refill) if refill else DrainFence(s)
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            assert chunk.step == 0 and np.all(chunk.op == "R") and np.all(chunk.burst_bytes == PAGE)
            physical = physical_coords_array(cfg, chunk.lpa, geom=geom)[-1]
            assert len(physical) == len(np.unique(physical))
            assert np.all(chunk.cls[: 2 * SUBBATCH * batch] == "kv")
            assert np.all(chunk.cls[2 * SUBBATCH * batch :] == "weight")
            timings = []
            for kind, pages in (("kv", physical[:2 * SUBBATCH * batch]),
                                ("weight", physical[2 * SUBBATCH * batch :])):
                if not len(pages):
                    continue
                record = feeder.phase(pages)
                if refill:
                    assert record["peak_inflight_pages"] == min(WINDOW, len(pages))
                    assert record["overlapped_refills"] > 0
                results.append(dict(layer=chunk.layer, kind=kind, pages=len(pages), **record))
                timings.append(record["elapsed_ns"])
            measurements[chunk.layer] = math.fsum(timings)
        assert set(measurements) == selected
    write_csv(directory / "phase-timing.csv", results)
    modeled = dict(measurements)
    if sample:
        for layer in set(range(MODEL.layers)) - selected:
            matches = [t for i, t in measurements.items() if (i < HBF_LAYERS) == (layer < HBF_LAYERS)]
            modeled[layer] = math.fsum(matches) / len(matches)
    rows = make_rows(rate, CONTEXT // 1024, batch, "bf16", "refill" if refill else "fence")
    if refill:
        for row in rows:
            phases = 1 + (row["layer"] < HBF_LAYERS)
            row["bound_ns"] = phases * cfg.read_ns + row["burst_bytes"] / (cfg.stacks * rate)
            assert row["bound_ns"] <= modeled[row["layer"]]
    response = evaluate(rows, MODEL, GPU, OPTS, {
        "batch": batch, "analysis_batch": batch, "stacks": cfg.stacks, "all_stacks": True,
        "weights_in_trace": True, "hbf_timing": "hbfsim", "kv_format": "bf16", "selection": "static",
        "context": CONTEXT, "kv_bytes_per_request": 2 * SUBBATCH * PAGE * MODEL.layers,
    }, event_layer_times={(0, layer): ns for layer, ns in modeled.items()})
    step = response.steps[0]
    total_pages = sum(r["burst_bytes"] for r in rows) // PAGE
    read_time_ns = step["hbf_read_est_ns"]
    assert abs(read_time_ns - math.fsum(modeled.values())) < 1e-6
    assert math.isclose(step["tpot_hbf_est_ns"], read_time_ns + step["gpu_ns"])
    assert response.context["aic_commit"] and response.context["hbf_fits_hbm"]
    hbm_cap = check_hbm_capacity(MODEL, GPU, batch=batch, options=OPTS, hbf_stacks=cfg.stacks,
                                 staging_bytes=max(r["burst_bytes"] for r in rows),
                                 weights_on_hbm_frac=SPLIT.hbm_frac, strict=True)
    tp_ms = communication(batch)
    hbf_ms = read_time_ns / 1e6
    tpot_ms = step["tpot_hbf_est_ns"] / 1e6 + tp_ms
    details = dict(case=tag, sample=sample, device=asdict(cfg), aic_commit=response.context["aic_commit"],
                   rate=rate, batch=batch, window_pages=WINDOW, refill_after_pages=refill,
                   layers=len(selected), simulated_pages=sum(r["pages"] for r in results),
                   full_model_pages=total_pages, hbf_read_ms=hbf_ms,
                   gb_s_per_stack=total_pages * PAGE / (cfg.stacks * read_time_ns),
                   gpu_hbm_ms=step["gpu_ns"] / 1e6, tp_ms=tp_ms,
                   tpot_ms=tpot_ms, tokens_s=batch * 1000 / tpot_ms,
                   peak_inflight_pages=max(r["peak_inflight_pages"] for r in results),
                   overlapped_refills=sum(r["overlapped_refills"] for r in results),
                   max_hbm_gb=hbm_cap.hbm_required_bytes / 1e9, wall_seconds=time.monotonic() - clock)
    (directory / "result.json").write_text(json.dumps(details, indent=2) + "\n")
    print(tag, f"HBF {hbf_ms:.4f} ms  TPOT {tpot_ms:.4f} ms  {details['gb_s_per_stack']:.2f} GB/s/stack",
          f"wall {details['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int, choices=(384, 512, 768, 1024))
    parser.add_argument("batch", type=int)
    parser.add_argument("refill", type=int, choices=(0, 256, 512, 1024, 2048, 4096))
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    run(args.rate, args.batch, args.refill, args.sample)
