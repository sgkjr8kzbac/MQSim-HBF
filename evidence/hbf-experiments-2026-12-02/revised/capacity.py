"""Fit dense 128K TPOT from pilot points and validate the capacity frontier."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import math
import json
from pathlib import Path

import numpy as np

from device import MODES, Profile, batch_limit, perf, probe
from report import rows, write_csv
from hbf.ext.system.evaluate import check_hbm_capacity
from hbf.frontend.weights import WeightLayout
from hbf.device.config import load

GIB = 2**30
TARGETS = (50, 70, 100, 200, 300, 500, 1000, 1500)
TRAIN = (8, 24, 56, 96, 152, 200)
VALIDATE = (16, 78, 188)
CONTEXT = 128 * 1024
KV_PER_REQUEST = perf.MODEL.layers * perf.MODEL.kv_heads * 2 * perf.MODEL.head_dim * 2 * CONTEXT
MODE_OPTIONS = {
    "serial-staged": perf.OPTS,
    "prefetch1-staged": replace(perf.OPTS, overlap="prefetch:1"),
    "serial-stream": replace(perf.OPTS, kv_consume="stream"),
}


def caps(rate, batch):
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate)
    layout = perf.StripedContiguous(cfg, perf.Shape(perf.MODEL.layers, batch * perf.MODEL.kv_heads,
                                                  perf.MODEL.head_dim, CONTEXT))
    segment_pages = cfg.units * cfg.pages_per_block
    local_end = math.ceil(layout.span / cfg.stacks)
    weight_start = math.ceil(local_end / segment_pages) * segment_pages
    weights = WeightLayout(cfg, perf.MODEL, weights="split", weight_hbf_layers=perf.HBF_LAYERS,
                           base_local=weight_start)
    resident = (layout.span + sum(hi - lo for lo, hi in weights.resident)) * cfg.page_bytes
    fit = {}
    per_layer = batch * KV_PER_REQUEST / perf.MODEL.layers
    weight = max(perf.SPLIT.layer_hbf_bytes)
    for mode, options in MODE_OPTIONS.items():
        stage = 0 if mode == "serial-stream" else (2 if mode.startswith("prefetch") else 1) * (per_layer + weight)
        fit[mode] = check_hbm_capacity(
            perf.MODEL, perf.GPU, batch=batch, context=CONTEXT, kv_format="bf16",
            options=options, hbf_stacks=4, staging_bytes=stage,
            weights_on_hbm_frac=perf.SPLIT.hbm_frac, include_activations=True, strict=False).fits
    return resident / GIB, 100 * resident / (cfg.total_capacity_pages * cfg.page_bytes), fit


def observe(job):
    rate, batch = job
    return probe(Profile(str(rate), rate), batch)


def fit(rate, observations, limit):
    train = sorted((x for x in observations if x["batch"] in TRAIN), key=lambda x: x["batch"])
    tests = [x for x in observations if x["batch"] in VALIDATE]
    coeff_rows, check_rows, frontier = [], [], []
    footprint = {b: caps(rate, b) for b in range(1, limit + 1)}
    for x in observations:
        b = x["batch"]
        used, _, fits = footprint[b]
        assert abs(used - x["hbf_resident_pages"] * x["device"]["page_bytes"] / GIB) < 1e-6
        assert all(fits[m] == x["hbm_fit_by_mode"][m]["hbf_fits_hbm"] for m in MODES)
    for mode in MODES:
        b = np.asarray([x["batch"] for x in train], dtype=float)
        X = np.column_stack([np.ones(len(b)), b * KV_PER_REQUEST / GIB, b])
        y = np.asarray([x["tpot_band_ms"][mode] for x in train])
        coeff, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        errors = abs(X @ coeff - y)
        intercept, per_gib, per_b = map(float, coeff)
        slope = per_gib * KV_PER_REQUEST / GIB + per_b
        assert rank == 2 and slope > 0

        def linear(batch):
            return intercept + slope * batch

        coeff_rows.append(dict(rate=rate, mode=mode, intercept_ms=intercept, slope_ms_per_gib=per_gib,
                               slope_ms_per_request=per_b, combined_slope_ms_per_request=slope,
                               max_residual_ms=float(errors.max()), rank=rank))
        for point in tests:
            batch = point["batch"]
            actual = point["tpot_band_ms"][mode]
            estimate = linear(batch)
            error = 100 * abs(estimate / actual - 1)
            check_rows.append(dict(rate=rate, mode=mode, batch=batch, estimate_ms=estimate,
                                   measured_ms=actual, error_pct=error))
        gate = all(row["error_pct"] <= 1 for row in check_rows if row["mode"] == mode)
        for target in TARGETS:
            options = [batch for batch, (_, _, fits) in footprint.items() if fits[mode] and linear(batch) <= target]
            batch = max(options, default=0)
            used, occupied, fit_modes = footprint[batch] if batch else (0, 0, {})
            ms = linear(batch) if batch else None
            frontier.append(dict(rate=rate, mode=mode, target_ms=target, batch=batch, tpot_ms=ms,
                                 node_tok_s=1000 * batch / ms if ms else None, occupied_gib=used,
                                 occupied_pct=occupied, prefetch_hbm_fits=fit_modes.get("prefetch1-staged"),
                                 validation_passed=gate))
    return coeff_rows, check_rows, frontier


def plot(out, frontier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.25, 4.6), layout="constrained")
    palette = {"serial-staged": "#246fa7", "prefetch1-staged": "#b75136", "serial-stream": "#158770"}
    rates = sorted({r["rate"] for r in frontier})
    for rate, style in zip(rates, ("--", "-", "-.", ":"), strict=False):
        for mode in MODES:
            points = [r for r in frontier if r["rate"] == rate and r["mode"] == mode and r["batch"]]
            label = f"{rate} GB/s · {mode}"
            if any(r.get("fit_used") == "device_then_system" for r in points):
                label += " (device + system fit)"
            if not all(r["validation_passed"] for r in points):
                label += " (fit >1% error)"
            ax.plot([r["target_ms"] for r in points], [r["occupied_pct"] for r in points],
                    color=palette[mode], marker="o", linestyle=style, label=label)
    ax.set(xscale="log", xlabel="TPOT budget (ms)", ylabel="HBF logical capacity occupied (%)", ylim=(0, 105))
    ax.set_xticks(TARGETS, [str(x) for x in TARGETS])
    ax.grid(alpha=.22)
    ax.legend(fontsize=7)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"capacity-vs-tpot.{suffix}", dpi=180)


def run(out, rates, workers):
    limits = {rate: batch_limit(Profile(str(rate), rate)) for rate in rates}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(rate, b) for b in (*TRAIN, *VALIDATE) for rate in rates]
        observations = list(pool.map(observe, jobs))
    fit_rows, checks, frontier = [], [], []
    for rate in rates:
        fitted, validated, rows = fit(rate, [x for x in observations if x["device"]["aggregate_gb_s"] == rate], limits[rate])
        fit_rows.extend(fitted)
        checks.extend(validated)
        frontier.extend(rows)
    frontier.append(dict(rate="all HBM", mode="B200", target_ms="", batch=9, tpot_ms=37.03990864599522,
                         node_tok_s=242.98116083429073))
    write_csv(out / "fits.csv", fit_rows)
    write_csv(out / "validation.csv", checks)
    write_csv(out / "frontier.csv", frontier)
    plot(out, frontier[:-1])
    validated_frontier(out)


def validated_frontier(out):
    """Retain the six-point TPOT fit and, where needed, validate a device-time decomposition."""
    from lower_bounds import make_rows

    if (out / "linear-frontier.csv").exists():
        return False
    checks = rows(out / "validation.csv")
    failed = {(int(r["rate"]), r["mode"]) for r in checks if float(r["error_pct"]) > 1}
    if not failed:
        return False
    linear = rows(out / "frontier.csv")
    measurements = {}
    for path in out.glob("pilot-*/experiment.json"):
        x = json.loads(path.read_text())
        key = int(x["device"]["aggregate_gb_s"]), x["batch"]
        measurements[key] = (x, path.parent)
    fallback = []
    estimates = {}
    for rate in sorted({r for r, _ in failed}):
        device_time = {False: [], True: []}
        for batch in TRAIN:
            _, path = measurements[rate,batch]
            layer_rows = rows(path/"layers.csv")
            for with_weights in (False, True):
                group = [float(r["hbfsim_ns"]) for r in layer_rows
                         if (int(r["layer"]) < perf.HBF_LAYERS) == with_weights]
                assert len(group) == 2
                device_time[with_weights].append(sum(group)/len(group))
        coefs = {group: np.polyfit(TRAIN, times, 1) for group, times in device_time.items()}

        def predictor(rate, coefs):
            @lru_cache(maxsize=None)
            def predict(batch):
                layer_rows = make_rows(rate, 128, batch, "bf16")
                events = {(0, layer): float(np.polyval(coefs[layer < perf.HBF_LAYERS], batch))
                          for layer in range(perf.MODEL.layers)}
                meta = {"batch": batch, "analysis_batch": batch, "stacks": 4,
                        "all_stacks": True, "weights_in_trace": True, "selection": "static",
                        "kv_format": "bf16", "context": CONTEXT, "kv_bytes_per_request": KV_PER_REQUEST}
                _, band, _ = perf.evaluate_band(layer_rows, perf.MODEL, perf.GPU, perf.OPTS, meta,
                                                events, perf.communication(batch))
                return band
            return predict

        estimates[rate] = predict = predictor(rate, coefs)
        for mode in MODES:
            if (rate,mode) not in failed:
                continue
            for batch in VALIDATE:
                x, _ = measurements[rate,batch]
                measured = x["tpot_band_ms"][mode]
                predicted = predict(batch)[mode]
                fallback.append(dict(rate=rate, mode=mode, batch=batch, estimate_ms=predicted,
                                     measured_ms=measured, error_pct=100*abs(predicted/measured-1)))
    write_csv(out / "device-system-validation.csv", fallback)
    validated = {(rate,mode) for rate,mode in failed
                 if all(x["error_pct"] <= 1 for x in fallback if (x["rate"],x["mode"])==(rate,mode))}
    final = []
    for r in linear[:-1]:
        rate, mode, target = int(r["rate"]), r["mode"], int(r["target_ms"])
        valid = (rate,mode) not in failed
        r = r | {"rate":rate, "target_ms":target, "batch":int(r["batch"]),
                 "occupied_pct":float(r["occupied_pct"]), "validation_passed":valid, "fit_used":"linear_tpot"}
        if (rate,mode) in validated:
            predict = estimates[rate]
            cap = batch_limit(Profile(str(rate), rate))
            lo, hi = 0, cap+1
            while hi-lo > 1:
                b = (hi+lo)//2
                resident, pct, fits = caps(rate, b)
                if fits[mode] and predict(b)[mode] <= target:
                    lo = b
                else:
                    hi = b
            batch = lo
            used, pct, fit = caps(rate,batch) if batch else (0,0,{})
            ms = predict(batch)[mode] if batch else None
            r.update(batch=batch, tpot_ms=ms, node_tok_s=1000*batch/ms if ms else None, occupied_gib=used,
                     occupied_pct=pct, prefetch_hbm_fits=fit.get("prefetch1-staged"),
                     validation_passed=True, fit_used="device_then_system")
        final.append(r)
    (out / "frontier.csv").rename(out / "linear-frontier.csv")
    for suffix in ("png", "pdf"):
        (out / f"capacity-vs-tpot.{suffix}").rename(out / f"linear-capacity-vs-tpot.{suffix}")
    write_csv(out / "frontier.csv", [*final, linear[-1]])
    plot(out, final)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--rates", nargs="+", type=int, default=(384,1024))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    run(args.output, args.rates, args.workers)
