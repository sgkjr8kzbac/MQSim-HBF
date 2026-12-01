"""Supplement Item 3:
1. Full 126-layer confirmation for Section 4 dynamic-selection serial-staged boundaries (B39 @ 25%, B147 @ 5%).
2. Wide-range HBF clock refit covering B=1..1800 and low-to-high KV, eliminating Section 5b out-of-range extrapolation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from device import MODES, Profile, hbm_limit, perf, probe
from deployment import B200_KV_BYTES, DecodeDeployment, FORMATS, GIB, MODES_WITH_HBM, RATES, SLOTS, all_hbm_probe, fit_all_hbm
from report import write_csv
from hbf.frontend.trace.requests import import_mooncake_jsonl, workload_from_requests
from hbf.lifetime.clock import StepClock, StepTime
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions


def _sec4_one(job):
    prof, batch, mode = job
    pil = probe(prof, batch, pilot=True)
    full = probe(prof, batch, pilot=False)
    pil_ms = pil["tpot_band_ms"][mode]
    full_ms = full["tpot_band_ms"][mode]
    base_batch = hbm_limit(128, "bf16")
    base_ms = probe(prof, base_batch, pilot=True)["all_hbm8_ms"]
    base_tps = 1000.0 * base_batch / base_ms
    full_tps = 1000.0 * batch / full_ms
    return dict(
        profile=prof.label,
        mode=mode,
        batch=batch,
        pilot_tpot_ms=pil_ms,
        full_tpot_ms=full_ms,
        pilot_error_pct=100.0 * (pil_ms / full_ms - 1.0),
        full_meets_100_ms=full_ms <= 100.0,
        full_node_tok_s=full_tps,
        baseline_batch=base_batch,
        baseline_ms=base_ms,
        baseline_tok_s=base_tps,
        vs_b200_pct=100.0 * (full_tps / base_tps - 1.0),
        hbf_read_ms=full["result"]["hbf_read_est_ns"] / 1e6,
        hbf_wait_pct=100.0 * full["hbf_wait_ms_by_mode"][mode] / full_ms,
        occupied_gib=full["hbf_resident_pages"] * full["device"]["page_bytes"] / GIB,
        occupied_pct=100.0 * full["hbf_resident_pages"] / full["hbf_usable_pages"],
        full_case=full["case"],
    )


def run_sec4_full_fix(out_dir: Path, workers: int) -> list[dict]:
    """Confirm full 126-layer TPOT for B39 (25%) and B147 (5%) under dynamic uniform_pages."""
    jobs = [
        (Profile("动态选页 25%", 1024, 128, "bf16", keep=0.25, selection="uniform_pages"), 39, "serial-staged"),
        (Profile("动态选页 5%", 1024, 128, "bf16", keep=0.05, selection="uniform_pages"), 147, "serial-staged"),
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = list(pool.map(_sec4_one, jobs))
    write_csv(out_dir / "full-layer-fix.csv", rows)
    return rows


# Wide training grid covering low-KV (0.5 GiB) through saturation (1,400+ GiB, B=1..1800).
WIDE_HBF_GRID = {
    "bf16": [
        (4, 1), (4, 8), (4, 32), (4, 128), (4, 384), (4, 960), (4, 1800),
        (8, 1), (8, 16), (8, 64), (8, 256), (8, 768), (8, 1600),
        (16, 1), (16, 16), (16, 64), (16, 256), (16, 640), (16, 1280),
        (32, 1), (32, 16), (32, 64), (32, 256), (32, 640),
        (64, 1), (64, 16), (64, 64), (64, 192), (64, 320),
        (128, 1), (128, 8), (128, 32), (128, 96), (128, 180),
    ],
    "int4": [
        (4, 1), (4, 16), (4, 64), (4, 256), (4, 768), (4, 1800),
        (8, 1), (8, 16), (8, 64), (8, 256), (8, 768), (8, 1600),
        (16, 1), (16, 32), (16, 128), (16, 512), (16, 1280),
        (32, 1), (32, 32), (32, 128), (32, 512), (32, 1024),
        (64, 1), (64, 32), (64, 128), (64, 384), (64, 640),
        (128, 1), (128, 16), (128, 64), (128, 192), (128, 384),
    ],
}

HELD_OUT_HBF_GRID = {
    "bf16": [(8, 40), (16, 100), (16, 500), (16, 1500), (32, 120), (64, 100)],
    "int4": [(8, 40), (16, 100), (16, 500), (16, 1500), (32, 200), (64, 200)],
}


def _probe_hbf_point(job):
    fmt, ctx, batch = job
    prof = Profile(f"5b-wide-{fmt}-{ctx}k", 1024, ctx, fmt)
    x = probe(prof, batch, pilot=True)
    token_bytes = 64512 if fmt == "bf16" else 17136
    kv_gib = ctx * 1024 * batch * token_bytes / GIB
    return dict(
        format=fmt,
        context_k=ctx,
        batch=batch,
        kv_gib=kv_gib,
        hbf_read_ms=x["result"]["hbf_read_est_ns"] / 1e6,
        **{m: x["tpot_band_ms"][m] for m in MODES},
        case=x["case"],
    )


class PiecewiseQuadClock(StepClock):
    """Smooth degree-2 polynomial clock in (kv_gib, batch) fitted over the wide probe grid."""
    stacks = 4

    def __init__(self, fit: dict):
        self.fit = fit
        self.gap = perf.MODEL.layers
        self.outside = False

    def describe(self):
        return self.fit

    @staticmethod
    def features(kv_gib: float, batch: float) -> np.ndarray:
        return np.array([1.0, kv_gib, batch, kv_gib * kv_gib, kv_gib * batch, batch * batch], dtype=float)

    def step(self, contexts, partitions=None, partition_banks=None, hbm_tokens=None,
             *, req_stacks=None, stack_policy=None, read_placement=None):
        batch = len(contexts)
        if not batch:
            return None
        fit = self.fit
        kv_gib = int(contexts.sum()) * fit["kv_bytes_per_token_rank"] / GIB
        self.outside = not (fit["batch_min"] <= batch <= fit["batch_max"]
                            and fit["kv_gib_min"] <= kv_gib <= fit["kv_gib_max"])
        if fit.get("model") == "poly2":
            coeff = np.asarray(fit["coeff"], dtype=float)
            ms = float(coeff @ self.features(kv_gib, float(batch)))
        else:
            ms = fit["intercept_ms"] + fit["slope_ms_per_gib"] * kv_gib + fit["slope_ms_per_request"] * batch
        assert ms > 1.0, (fit, kv_gib, batch, ms)
        ns = ms * 1e6
        return StepTime(ns, ns, ns, 0, (ns / self.gap,) * self.gap, 0, 0, batch)


def fit_wide_hbf(fmt: str, mode: str, train_rows: list[dict], val_rows: list[dict]) -> dict:
    token_bytes = 64512 if fmt == "bf16" else 17136
    sub = [r for r in train_rows if r["format"] == fmt]
    vsub = [r for r in val_rows if r["format"] == fmt]
    kv = np.asarray([r["kv_gib"] for r in sub], dtype=float)
    bs = np.asarray([r["batch"] for r in sub], dtype=float)
    y = np.asarray([r[mode] for r in sub], dtype=float)

    # Compare linear vs poly2 on held-out validation points
    X_lin = np.column_stack([np.ones(len(sub)), kv, bs])
    c_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    lin_train_rel = float((np.abs(X_lin @ c_lin - y) / y).max() * 100.0)

    X_p2 = np.column_stack([np.ones(len(sub)), kv, bs, kv * kv, kv * bs, bs * bs])
    c_p2, _, _, _ = np.linalg.lstsq(X_p2, y, rcond=None)
    p2_train_rel = float((np.abs(X_p2 @ c_p2 - y) / y).max() * 100.0)

    vkv = np.asarray([r["kv_gib"] for r in vsub], dtype=float)
    vbs = np.asarray([r["batch"] for r in vsub], dtype=float)
    vy = np.asarray([r[mode] for r in vsub], dtype=float)
    vX_lin = np.column_stack([np.ones(len(vsub)), vkv, vbs])
    vX_p2 = np.column_stack([np.ones(len(vsub)), vkv, vbs, vkv * vkv, vkv * vbs, vbs * vbs])
    lin_val_rel = float((np.abs(vX_lin @ c_lin - vy) / vy).max() * 100.0)
    p2_val_rel = float((np.abs(vX_p2 @ c_p2 - vy) / vy).max() * 100.0)
    lin_val_ms = float(np.abs(vX_lin @ c_lin - vy).max())
    p2_val_ms = float(np.abs(vX_p2 @ c_p2 - vy).max())

    use_p2 = p2_val_rel < lin_val_rel and lin_val_rel > 2.0
    return dict(
        format=fmt,
        mode=mode,
        model="poly2" if use_p2 else "linear",
        probes=len(sub),
        kv_bytes_per_token_rank=token_bytes,
        intercept_ms=float(c_lin[0]),
        slope_ms_per_gib=float(c_lin[1]),
        slope_ms_per_request=float(c_lin[2]),
        coeff=[float(v) for v in c_p2],
        linear_train_max_rel_pct=lin_train_rel,
        linear_val_max_rel_pct=lin_val_rel,
        linear_val_max_err_ms=lin_val_ms,
        poly2_train_max_rel_pct=p2_train_rel,
        poly2_val_max_rel_pct=p2_val_rel,
        poly2_val_max_err_ms=p2_val_ms,
        max_val_rel_pct=p2_val_rel if use_p2 else lin_val_rel,
        max_val_err_ms=p2_val_ms if use_p2 else lin_val_ms,
        batch_min=int(bs.min()),
        batch_max=int(bs.max()),
        kv_gib_min=float(kv.min()),
        kv_gib_max=float(kv.max()),
    )


def _replay_wide(job):
    trace, out, rate, fit = job
    fmt, mode = fit["format"], fit["mode"]
    case = out / f"{fmt}-{mode}-{rate:g}x"
    result_path = case / "summary.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    case.mkdir(parents=True, exist_ok=True)
    records = import_mooncake_jsonl(trace, prefix_mode="none")
    records = [replace_arrival(r, rate) for r in records]
    window = records[-1].arrival_s
    workload = workload_from_requests(records, name=trace.stem, retain_s=0, max_batch=SLOTS, loop=False)
    hbm = mode == "8-HBM"
    device = Device(topology="ocp-16x64", pages_per_block=256,
                    capacity_gib=B200_KV_BYTES / (4 * GIB) if hbm else 476)
    opts = SimOptions(
        hours=(window + 7200) / 3600, warmup_h=0, quantum_s=0.001, report_s=1,
        m5="off", stack_policy="striped", stacks=4, policy="packed", prefix_scope="global",
        slots=SLOTS, prefill="disaggregated", **({} if hbm else {"weights": "split", "weight_hbf_layers": 36}),
    )
    geo, _ = geometry_for(perf.MODEL, perf.FORMATS[fmt], device.page_bytes)
    sim = DecodeDeployment(geo, PiecewiseQuadClock(fit), workload, device, opts, perf.MODEL,
                           window_s=window, requests=len(records))
    result = sim.run()
    assert sim.duration_s <= window + 1e-8 and sim.duration_s > 0
    assert sim.completed_at_s is not None and result["completed"] == len(records)
    queued_end, running_end, completed_in_window = sim.end_counts or (0, 0, result["completed"])
    p50, p99 = (float(q) for q in np.quantile(sim.samples_ms, (0.50, 0.99)))
    row = dict(
        format=fmt, mode=mode, rate=rate, offered_s=window, offered_requests=len(records),
        completed=result["completed"], completed_in_window=completed_in_window,
        end_queued=queued_end, end_running=running_end, drain_s=sim.completed_at_s - window,
        peak_queued=max(sim.queue_peak, queued_end), mean_queued=sim.queued_s / window,
        mean_running=sim.running_s / window, decode_busy_pct=100.0 * sim.duration_s / window,
        p50_ms=p50, p99_ms=p99, over100_pct=100.0 * sim.over100_s / window,
        outside_fit_pct=100.0 * sim.outside_s / window,
        outside_fit_active_pct=100.0 * sim.outside_s / sim.duration_s,
        peak_running=sim.running_peak, peak_stored_gib=sim.peak_live_pages * device.page_bytes / GIB,
        fit_model=fit.get("model", "linear"),
        wall_s=sim.wall_s,
    )
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    print(f"[5b-wide] {fmt} {mode} {rate}x: p50={p50:.2f} p99={p99:.2f} over100={row['over100_pct']:.2f}% "
          f"q_end={queued_end} outside={row['outside_fit_pct']:.2f}%", flush=True)
    return row


def replace_arrival(record, rate):
    from dataclasses import replace
    return replace(record, arrival_s=record.arrival_s / rate)


def run_sec5b_wide(out_dir: Path, scratch_dir: Path, trace: Path, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = scratch_dir / "sec5b-replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    train_jobs = [(fmt, ctx, b) for fmt, pairs in WIDE_HBF_GRID.items() for ctx, b in pairs]
    val_jobs = [(fmt, ctx, b) for fmt, pairs in HELD_OUT_HBF_GRID.items() for ctx, b in pairs]
    # Also expand 8-HBM training slightly for 4K/8K low-KV & high-B within 78.5 GB HBM KV cap
    hbm_jobs = []
    for fmt in FORMATS:
        for ctx in (4, 8, 16, 32, 64, 128):
            lim = hbm_limit(ctx, fmt)
            for b in sorted({1, max(1, lim // 4), max(1, lim // 2), lim}):
                if b >= 1:
                    hbm_jobs.append((ctx, b, fmt))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        train_rows = list(pool.map(_probe_hbf_point, train_jobs))
        val_rows = list(pool.map(_probe_hbf_point, val_jobs))
        hbm_train = list(pool.map(all_hbm_probe, hbm_jobs))

    hbf_fits = [fit_wide_hbf(fmt, mode, train_rows, val_rows) for fmt in FORMATS for mode in MODES]
    hbm_fits = []
    for fmt in FORMATS:
        tb = 64512 if fmt == "bf16" else 17136
        f = fit_all_hbm(fmt, hbm_train, tb)
        f["model"] = "linear"
        hbm_fits.append(f)

    fits = hbf_fits + hbm_fits
    write_csv(out_dir / "wide-training-hbf.csv", train_rows)
    write_csv(out_dir / "wide-validation-hbf.csv", val_rows)
    write_csv(out_dir / "wide-training-hbm.csv", hbm_train)
    (out_dir / "wide-fits.json").write_text(json.dumps(fits, indent=2) + "\n")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_replay_wide, [(trace, replay_dir, rate, fit) for fit in fits for rate in RATES]))

    write_csv(out_dir / "wide-deployment.csv", results)
    print(f"[5b-wide] completed 32 replays in {(time.monotonic() - t0)/60:.2f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("sec4", "sec5b", "all"))
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if args.stage in ("sec4", "all"):
        t0 = time.monotonic()
        rows = run_sec4_full_fix(HERE / "4", args.workers)
        print(f"[sec4] done in {(time.monotonic()-t0)/60:.2f} min:", rows, flush=True)
    if args.stage in ("sec5b", "all"):
        run_sec5b_wide(HERE / "5b" / "wide", args.scratch, args.trace, args.workers)


if __name__ == "__main__":
    main()
