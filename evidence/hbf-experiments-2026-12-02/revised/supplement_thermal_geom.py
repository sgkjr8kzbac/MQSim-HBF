"""Supplement Item 5 (Section 13):
Part A: Native HBFSim thermal throttling (hbf-thermal-enable=true) on 405B TP8 128K (4 HBM + 4 HBF, refill):
  - thermal off (baseline)
  - cold start (45 C ambient, neighbor=0) on full 126-layer B8 (23.5M reads) & B12
  - steady-state throttle-ceiling across 45 / 55 / 65 / 70 C package boundaries (neighbor=0/10/20/25)
    on B8 BF16, B12 BF16, B16 INT4, and B40 BF16 (25% recent window)
Part B: 512-plane geometry (ocp-16x32, 16 ch x 1 die x 32 planes x 1024 blocks = 512 GiB/stack) vs ocp-16x64 (1,024 planes/stack)
  on 405B TP8 128K across BF16/FP8/INT4/recent-25% and tR=2.048 us recovery.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from device import MODES, Profile, boundary_rows, hbm_limit, perf
from report import write_csv

from hbf.backends.hbfsim.convert import _TraceConversion, hbfsim_geometry
from hbf.backends.hbfsim.run import HbfSimSession, _RefillWindow, write_config
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights
from hbf.util import dump

sys.path.insert(0, str(HERE.parent))
from system_band import evaluate_band

GIB = 2**30
MODEL = perf.MODEL
GPU = perf.GPU
OPTS = perf.OPTS
BIN = perf.BIN
HBF_LAYERS = perf.HBF_LAYERS
SAMPLE_LAYERS = perf.SAMPLE_LAYERS


THERMAL_BASE = {
    "hbf-thermal-enable": True,
    "hbf-thermal-ambient-c": 45,
    "hbf-thermal-resistance-c-per-w": 2.0,
    "hbf-thermal-capacitance-j-per-c": 0.3,
    "hbf-thermal-throttle-c": 85,
    "hbf-thermal-release-c": 80,
    "hbf-thermal-severe-c": 95,
    "hbf-thermal-shutdown-c": 105,
    "hbf-thermal-static-power-w": 2.0,
    "hbf-thermal-read-energy-pj-per-bit": 8.0,
    "hbf-thermal-program-energy-pj-per-bit": 150.0,
    "hbf-thermal-erase-energy-uj-per-block": 131.0,
    "hbf-thermal-throttle-power-w": 0,
}


def run_thermal_case(job):
    (label, fmt, batch, keep, pilot, thermal_mode, neighbor_c, work_dir) = job
    key = f"{'pilot-' if pilot else 'full-'}{fmt}-b{batch}-k{int(keep*100)}-{thermal_mode}-n{neighbor_c}"
    out = work_dir / key
    res_path = out / "thermal_result.json"
    if res_path.is_file():
        return json.loads(res_path.read_text())
    out.mkdir(parents=True, exist_ok=True)

    context = 128 * 1024
    rate = 1024
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate, batch_pages=8192)
    kv_format = parse_format(perf.FORMATS[fmt], MODEL.head_dim, MODEL.q_heads)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context),
                               tensors=kv_format.tensors)
    selected = set(SAMPLE_LAYERS) if pilot else set(range(MODEL.layers))
    mode = "dense" if keep == 1.0 else "sink_recent"
    accesses = [a for a in generate(cfg, layout, mode, fraction=keep, count=16) if a.layer in selected]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights="split", weight_hbf_layers=HBF_LAYERS)
    stored = request_bytes(cfg, layout, MODEL.kv_heads)
    rows = {}

    def chunks():
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            kv_mask = chunk.cls == "kv"
            groups = np.flatnonzero(np.diff(chunk.subbatch)) + 1
            first = np.r_[0, groups]
            starts = len(set(kv_mask[first]))
            floor_ns = starts * cfg.read_ns + len(chunk) * cfg.page_bytes / (cfg.stacks * rate)
            rows[chunk.layer] = {
                "step": chunk.step, "layer": chunk.layer, "bound_ns": floor_ns, "est_ns": None,
                "burst_bytes": int(chunk.burst_bytes.sum()), "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            yield chunk

    geom = hbfsim_geometry(cfg, speed_grade=2)
    overrides = None
    if thermal_mode == "cold":
        overrides = dict(THERMAL_BASE, **{"hbf-thermal-neighbor-heat-c": neighbor_c})
    elif thermal_mode == "ceiling":
        overrides = dict(THERMAL_BASE, **{
            "hbf-thermal-neighbor-heat-c": neighbor_c,
            "hbf-thermal-start-state": "throttle-ceiling",
        })

    cfg_path = out / "hbfsim.cfg"
    write_config(cfg, cfg_path, geom=geom, speed_grade=2, die_blocking=True,
                 initial_free_blocks_erased=True, overrides=overrides)

    # Run native refill session and capture QUIT thermal telemetry
    conv = _TraceConversion(cfg, AddressTrace(meta, chunks()), geom, None, "burst", read_only=True)
    static_blocks = max(conv.resident_blocks_per_plane, 1)
    event_time = Counter()
    total_read_pages = 0
    with HbfSimSession(cfg_path, out, binary=BIN, static_blocks_per_plane=static_blocks,
                       published_blocks_per_plane=static_blocks) as session:
        window = _RefillWindow(session, inflight=8192, refill=1024)
        phase = []
        phase_key = None

        def flush():
            nonlocal phase, phase_key
            if not phase:
                return
            for b, (ns, _) in zip(phase, window.read_phase(phase)):
                event_time[b.layer] += ns
            phase = []
            phase_key = None

        for batch_obj in conv.batches:
            total_read_pages += len(batch_obj)
            pk = (batch_obj.step, batch_obj.layer, tuple(np.unique(batch_obj.cls).tolist()))
            if phase and pk != phase_key:
                flush()
            phase.append(batch_obj)
            phase_key = pk
        flush()
        quit_receipt = session.close()

    hbf_totals = (quit_receipt or {}).get("final_device_totals", {}).get("hbf", {})
    hbf_state = hbf_totals.get("state", {})
    hbf_stats = hbf_totals.get("stats", hbf_totals)

    replayed_ns = sum(event_time.values())
    actual_gb_s = total_read_pages * cfg.page_bytes / cfg.stacks / replayed_ns
    if pilot:
        by_cat = [[event_time[i] for i in selected if (i < HBF_LAYERS) == c] for c in (False, True)]
        means = [sum(t) / len(t) for t in by_cat]
        for i in range(MODEL.layers):
            if i not in event_time:
                event_time[i] = means[i < HBF_LAYERS]
                ref = min(k for k in selected if (k < HBF_LAYERS) == (i < HBF_LAYERS))
                rows[i] = rows[ref] | {"layer": i}

    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch,
        "stacks": cfg.stacks, "all_stacks": True, "weights_in_trace": True,
        "hbf_timing": "hbfsim", "kv_format": fmt, "selection": "static", "context": context,
    }
    comm_ms = perf.communication(batch)
    layer_rows = [rows[i] for i in range(MODEL.layers)]
    events = {(0, lyr): ns for lyr, ns in event_time.items()}
    result, tpot_band, _ = evaluate_band(layer_rows, MODEL, GPU, OPTS, meta_system, events, comm_ms)
    hbf_ms = result.steps[0]["hbf_read_est_ns"] / 1e6

    # Extract thermal counters cleanly (compatible with HBFSim final_device_totals layout)
    peak_c = hbf_state.get("thermal_peak_temperature_c", "")
    final_c = hbf_state.get("thermal_max_temperature_c", hbf_state.get("thermal_temperature_c", ""))
    throttled_ops = hbf_stats.get("thermal_throttled_media_ops", 0)
    halted_ops = hbf_stats.get("thermal_severe_halted_media_ops", 0)
    throttled_ms = float(hbf_stats.get("thermal_throttled_span_ns", 0.0)) / 1e6
    severe_eng = hbf_stats.get("thermal_severe_engagements", 0)
    cattrip = hbf_state.get("thermal_cattrip_stacks", 0)

    rec = dict(
        label=label, format=fmt, batch=batch, keep=keep, pilot=pilot,
        thermal_mode=thermal_mode, boundary_c=45 + neighbor_c if thermal_mode != "off" else "",
        neighbor_heat_c=neighbor_c if thermal_mode != "off" else "",
        replayed_pages=total_read_pages, replayed_ms=replayed_ns / 1e6,
        actual_hbf_gb_s_stack=actual_gb_s,
        hbf_read_ms=hbf_ms,
        serial_staged_ms=tpot_band["serial-staged"],
        prefetch1_staged_ms=tpot_band["prefetch1-staged"],
        serial_stream_ms=tpot_band["serial-stream"],
        peak_temp_c=peak_c,
        final_temp_c=final_c,
        throttled_media_ops=throttled_ops,
        halted_media_ops=halted_ops,
        throttled_span_ms=throttled_ms,
        severe_engagements=severe_eng,
        cattrip_stacks=cattrip,
    )
    dump(res_path, rec)
    print(f"[thermal] {label} {thermal_mode} {rec['boundary_c']}C: {actual_gb_s:.1f} GB/s/stk, "
          f"HBF={hbf_ms:.2f} ms, stream={tpot_band['serial-stream']:.2f} ms, peak={peak_c} C, "
          f"paced_ops={throttled_ops}", flush=True)
    return rec


def run_512plane(out_dir: Path, workers: int) -> list[dict]:
    profiles = [
        Profile("16x32 / 1024 / BF16", 1024, 128, "bf16", 1.0, topology="ocp-16x32", seed_batch=8),
        Profile("16x32 / 512 / BF16", 512, 128, "bf16", 1.0, topology="ocp-16x32", seed_batch=8),
        Profile("16x32 / 1024 / FP8", 1024, 128, "fp8", 1.0, topology="ocp-16x32", seed_batch=16),
        Profile("16x32 / 1024 / INT4", 1024, 128, "int4", 1.0, topology="ocp-16x32", seed_batch=30),
        Profile("16x32 / 1024 / BF16 近期25%", 1024, 128, "bf16", 0.25, topology="ocp-16x32", seed_batch=30),
        Profile("16x32 / 1024 / tR=2.048µs", 1024, 128, "bf16", 1.0, read_ns=2048, topology="ocp-16x32", seed_batch=16),
    ]
    jobs = [(p, p if p.keep < 1 else None, False) for p in profiles]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for grp in pool.map(boundary_rows, jobs) for r in grp]
    write_csv(out_dir / "geometry-512plane-boundaries.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("thermal", "geom", "all"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out_dir = HERE / "13"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    if args.part in ("thermal", "all"):
        thermal_jobs = [
            # Full 126-layer B8 cold-start vs off (23.5M reads -> shows real single-step temperature rise!)
            ("405B 128K B8 BF16 (全126层)", "bf16", 8, 1.0, False, "off", 0, args.scratch),
            ("405B 128K B8 BF16 (全126层)", "bf16", 8, 1.0, False, "cold", 0, args.scratch),
            ("405B 128K B8 BF16 (全126层)", "bf16", 8, 1.0, False, "cold", 25, args.scratch),
            # Sustained serving (throttle-ceiling) across 45/55/65/70 C boundaries on pilot B8, B12, B16 INT4, B40 recent-25%
            ("405B 128K B8 BF16", "bf16", 8, 1.0, True, "off", 0, args.scratch),
            ("405B 128K B8 BF16", "bf16", 8, 1.0, True, "ceiling", 0, args.scratch),
            ("405B 128K B8 BF16", "bf16", 8, 1.0, True, "ceiling", 10, args.scratch),
            ("405B 128K B8 BF16", "bf16", 8, 1.0, True, "ceiling", 20, args.scratch),
            ("405B 128K B8 BF16", "bf16", 8, 1.0, True, "ceiling", 25, args.scratch),
            ("405B 128K B12 BF16", "bf16", 12, 1.0, True, "off", 0, args.scratch),
            ("405B 128K B12 BF16", "bf16", 12, 1.0, True, "ceiling", 0, args.scratch),
            ("405B 128K B12 BF16", "bf16", 12, 1.0, True, "ceiling", 10, args.scratch),
            ("405B 128K B12 BF16", "bf16", 12, 1.0, True, "ceiling", 20, args.scratch),
            ("405B 128K B12 BF16", "bf16", 12, 1.0, True, "ceiling", 25, args.scratch),
            ("405B 128K B16 INT4", "int4", 16, 1.0, True, "off", 0, args.scratch),
            ("405B 128K B16 INT4", "int4", 16, 1.0, True, "ceiling", 0, args.scratch),
            ("405B 128K B16 INT4", "int4", 16, 1.0, True, "ceiling", 10, args.scratch),
            ("405B 128K B16 INT4", "int4", 16, 1.0, True, "ceiling", 25, args.scratch),
            ("405B 128K B34 BF16 近期25%", "bf16", 34, 0.25, True, "off", 0, args.scratch),
            ("405B 128K B34 BF16 近期25%", "bf16", 34, 0.25, True, "ceiling", 0, args.scratch),
            ("405B 128K B34 BF16 近期25%", "bf16", 34, 0.25, True, "ceiling", 10, args.scratch),
            ("405B 128K B34 BF16 近期25%", "bf16", 34, 0.25, True, "ceiling", 25, args.scratch),
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            thermal_rows = list(pool.map(run_thermal_case, thermal_jobs))
        write_csv(out_dir / "thermal-throttling.csv", thermal_rows)

    if args.part in ("geom", "all"):
        run_512plane(out_dir, args.workers)

    print(f"[thermal+geom] done in {(time.monotonic()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
