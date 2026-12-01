"""Mixed read/program/erase controls on one actual 405B KV read layer."""
import argparse
from collections import Counter
from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

SCRIPT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HBF_RESULTS_DIR", SCRIPT / "results"))
sys.path.insert(0, str(SCRIPT.parent))
from replay import (
    BIN, CONTEXT, HBF_LAYERS, MODEL, OPTS, PAGE, WINDOW, AddressTrace, HbfSimError,
    HbfSimSession, Shape, StripedContiguous, _digest, attach_read_weights,
    extract_hbf_delta, generate, hbfsim_geometry, iter_trace, load,
    physical_coords_array, resident_block_count, validate, write_config, write_csv,
)
from hbf.backends.hbfsim.convert import encode_physical_address

READ_READY_NS = 1000.0
REFILL = 1024
LAYER = HBF_LAYERS
BATCH = 8


@dataclass(frozen=True)
class Case:
    name: str
    write_groups: tuple = ()
    pages_per_group: int = 0
    defer: bool = False
    erase: bool = False
    die_blocking: bool = True


TIMES = tuple(1000.0 + 16 * PAGE * i / 2.632 for i in range(8))  # 2.632 B/ns across 4 stacks
CASES = (
    Case("read-only"),
    Case("decode-flush-before", (0.0,), 16),
    Case("decode-flush-during", (26000.0,), 16),
    Case("decode-flush-deferred", (0.0,), 16, defer=True),
    Case("prefill-burst", (0.0,), 512),
    Case("prefill-burst-deferred", (0.0,), 512, defer=True),
    Case("prefill-paced", TIMES, 16),
    Case("prefill-paced-plane-blocking", TIMES, 16, die_blocking=False),
    Case("erase-program-before", (0.0,), 16, erase=True),
    Case("erase-program-deferred", (0.0,), 16, defer=True, erase=True),
)


class Mixer:
    def __init__(self, session):
        self.session = session
        self.origin = 0.0
        self.sequence = 0
        self.events = Counter()

    def issue(self, op, pages, ready, *, allow_read_buffer_hits=False):
        gap = math.ceil(max(0.0, ready - self.origin) * 10**6) / 10**6
        ids = [f"r{self.sequence}/{j}" for j in range(len(pages))]
        tail = f" bytes={PAGE} issue_ns={gap:.6f} duration_ns=0 deps=- stack=-\n"
        body = "".join(f"TX id={name} target=HBF_PHYSICAL op={op} addr={addr}{tail}"
                       for name, addr in zip(ids, pages))
        digest = _digest(body)
        b = f"q{self.sequence}"
        msg = f"BEGIN {b} {digest} {digest} frontier=- completions=0 observe={','.join(ids)}\n{body}END {b}\n"
        response = self.session._send(msg)
        if response.get("result") != "pass":
            raise HbfSimError(response)
        assert response["batch_origin_ns"] == self.origin
        self.origin = response["first_issue_ns"]
        assert response["blocking_finish_ns"] == self.origin and response["frontier_transactions"] == 0
        assert self.origin >= ready - 1e-8
        self.sequence += 1
        obs = response["observed_timings"]
        assert [r["id"] for r in obs] == ids
        finish = [float(r["finish_ns"]) for r in obs]
        assert min(finish) > self.origin and abs(max(finish) - response["finish_ns"]) < 1e-7
        delta = extract_hbf_delta(response)
        hits = delta["read_buffer_hits"]
        assert allow_read_buffer_hits or hits == 0, delta
        assert delta["page_reads"] + hits == (len(pages) if op == "R" else 0), delta
        assert delta["page_programs"] == (len(pages) if op == "W" else 0)
        for key in ("page_reads", "page_programs", "block_erases", "read_buffer_hits"):
            self.events[key] += delta[key]
        return finish

    def run(self, reads, writes, case):
        pending = []
        nread = nwrite = peak = 0
        done_read = 0.0
        done_write = 0.0
        read_latencies = []
        active_writes_at_refill = 0
        write_events = []
        read_groups = 0

        def first_with_credits(ready, needed):
            # Only called with enough work, so there is always a completion if credits are exhausted.
            wait = needed - (WINDOW - len(pending))
            if wait > 0:
                ready = max(ready, heapq.nsmallest(wait, pending)[-1][0])
            return max(self.origin, ready)

        while nread < len(reads) or nwrite < len(writes):
            rd = wr = math.inf
            if nread < len(reads):
                required = min(REFILL, len(reads) - nread)
                rd = first_with_credits(READ_READY_NS, required)
            if nwrite < len(writes) and (not case.defer or nread == len(reads)):
                arrival, pages = writes[nwrite]
                wr = first_with_credits(max(arrival, done_read) if case.defer else arrival, len(pages))
            ready = min(rd, wr)
            assert math.isfinite(ready)
            while pending and pending[0][0] <= ready:
                heapq.heappop(pending)
            if wr <= rd:
                arrival, pages = writes[nwrite]
                cpl = self.issue("W", pages, ready)
                done_write = max(done_write, max(cpl))
                write_events.append(dict(desired_arrival_us=(arrival - READ_READY_NS) / 1e3,
                    issued_us=(self.origin - READ_READY_NS) / 1e3, finish_us=(max(cpl) - READ_READY_NS) / 1e3,
                    pages=len(pages)))
                nwrite += 1
                op = "W"
            else:
                take = min(WINDOW - len(pending), len(reads) - nread)
                assert take >= required
                active_writes_at_refill += any(op == "W" for _, op in pending)
                cpl = self.issue("R", reads[nread:nread + take], ready)
                done_read = max(done_read, max(cpl))
                read_latencies.extend(t - self.origin for t in cpl)
                nread += take
                read_groups += 1
                op = "R"
            while pending and pending[0][0] <= self.origin:
                heapq.heappop(pending)
            for t in cpl:
                heapq.heappush(pending, (t, op))
            peak = max(peak, len(pending))
            assert len(pending) <= WINDOW
        return dict(read_layer_us=(done_read - READ_READY_NS) / 1e3,
                    read_page_p99_us=float(np.percentile(read_latencies, 99)) / 1e3,
                    read_page_max_us=max(read_latencies) / 1e3,
                    writes_finished_us=(done_write - READ_READY_NS) / 1e3 if writes else "",
                    all_work_finished_us=(max(done_read, done_write) - READ_READY_NS) / 1e3,
                    read_groups=read_groups, read_groups_with_writes_inflight=active_writes_at_refill,
                    peak_outstanding=peak, **self.events), write_events


def run(rate):
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate, batch_pages=WINDOW)
    geom = hbfsim_geometry(cfg, speed_grade=2)
    shape = Shape(MODEL.layers, BATCH * MODEL.kv_heads, MODEL.head_dim, CONTEXT)
    layout = StripedContiguous(cfg, shape)
    accesses = [a for a in generate(cfg, layout, "dense") if a.layer == LAYER]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    chunk = next(c for c in stream if c.layer == LAYER)
    validate(cfg, AddressTrace(meta, [chunk]))
    assert len(chunk) == 131072 and np.all(chunk.cls == "kv") and np.all(chunk.burst_bytes == PAGE)
    reads = physical_coords_array(cfg, chunk.lpa, geom=geom)[-1].tolist()
    assert len(set(reads)) == len(reads)
    static = resident_block_count(cfg, meta["resident"])
    summary = []
    for case in CASES:
        directory = OUT / f"{rate}-{case.name}"
        path = directory / "hbfsim.cfg"
        write_config(cfg, path, geom=geom, die_blocking=case.die_blocking,
                     initial_free_blocks_erased=not case.erase)
        per_die = Counter()
        writes = []
        for group, arrival in enumerate(case.write_groups):
            pages = []
            for i in range(case.pages_per_group):
                tile = (i + group * case.pages_per_group) % 64
                stack, ch = tile % 4, tile // 4
                plane = per_die[stack, ch]
                per_die[stack, ch] += 1
                pages.append(encode_physical_address(geom, stack, ch, 0, plane, static + 1, 0))
            assert len(pages) == len(set(pages)) and set(pages).isdisjoint(reads)
            writes.append((arrival, pages))
        with HbfSimSession(path, directory, binary=BIN, static_blocks_per_plane=static,
                           published_blocks_per_plane=geom.blocks_per_plane-static) as s:
            metrics, write_events = Mixer(s).run(reads, writes, case)
        programs = case.pages_per_group * len(case.write_groups)
        assert metrics["page_reads"] == len(reads)
        assert metrics.get("page_programs", 0) == programs
        assert metrics.get("block_erases", 0) == (programs if case.erase else 0)
        assert metrics["peak_outstanding"] == WINDOW
        row = dict(rate=rate, case=case.name, programs=programs, write_bytes=programs * PAGE,
                   dies=len(per_die), **metrics)
        assert len(summary) or case.name == "read-only"
        base = summary[0]["read_layer_us"] if summary else row["read_layer_us"]
        row["read_slowdown_pct"] = 100 * (row["read_layer_us"] / base - 1)
        row["effective_read_gb_s_per_stack"] = len(reads) * PAGE / (4 * row["read_layer_us"] * 1000)
        summary.append(row)
        (directory / "result.json").write_text(json.dumps(row, indent=2) + "\n")
        if write_events:
            write_csv(directory / "write-events.csv", write_events)
        print(rate, case.name, f"read {row['read_layer_us']:.3f}us p99 {row['read_page_p99_us']:.3f}us",
              f"write_finish {row['writes_finished_us']}", flush=True)
    write_csv(OUT / f"summary-{rate}.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int, choices=(512, 1024))
    run(parser.parse_args().rate)
