"""Fit 1024 GB/s decode TPOT and project it over the archived Mooncake replay."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from measure import MODES, perf

OLD = "origin/tmp/hbf-experiments-2026-12-01:evidence/hbf-experiments-2026-12-01/kv-study-endurance"


def archive(path):
    return subprocess.check_output(["git", "show", f"{OLD}/{path}"], text=True)


def prefill():
    from hbf.ext.system.gpu import prefill_tok_s

    trace = json.loads(archive("main/meta.json"))["trace_summary"]
    old = next(row for row in csv.DictReader(archive("main/summary.csv").splitlines())
               if row["format"] == "bf16" and float(row["arrival_scale"]) == 1)
    trace_rate = float(old["input_tokens_total"]) / float(old["arrival_window_s"])
    capacity = perf.TP * prefill_tok_s(perf.FULL, replace(perf.GPU, compute_eff=.5), 12035)
    return {"prompt_mean": trace["prompt_mean"], "mooncake_tok_s": trace_rate,
            "node_prefill_tok_s": capacity, "rate": capacity / trace_rate}


def kv_token_bytes(fmt):
    f = perf.parse_format(perf.FORMATS[fmt], perf.MODEL.head_dim, perf.MODEL.q_heads)
    return perf.MODEL.layers * perf.MODEL.kv_heads * sum(t.token_bytes for t in f.tensors)


def fit(paths, output):
    cases = {}
    for root in paths:
        for receipt in sorted(root.glob("pilot-*/experiment.json")):
            case = json.loads(receipt.read_text())
            if case["device"]["aggregate_gb_s"] == 1024 and case["mode"] == "dense":
                cases[case["case"]] = case
    rows = []
    for fmt in perf.FORMATS:
        training = [x for x in cases.values() if x["format"] == fmt]
        if len(training) < 3:
            continue
        token_bytes = kv_token_bytes(fmt)
        X = np.asarray([[1, x["logical_context"] * x["batch"] * token_bytes / 2**30, x["batch"]]
                        for x in training])
        series = list(csv.DictReader(archive(f"main/{fmt}-1x/timeseries.csv").splitlines()))
        times = np.asarray([float(x["t_s"]) for x in series])
        active = np.asarray([int(x["running"]) for x in series])
        context = np.asarray([int(x["sum_context"]) for x in series])
        Y = np.column_stack([np.ones(len(series)), context * token_bytes / 2**30, active])
        duration = np.diff(times, append=times[-1])
        predictions = {}
        for mode in MODES:
            tpots = np.asarray([x["tpot_band_ms"][mode] for x in training])
            coefs, _, rank, _ = np.linalg.lstsq(X, tpots, rcond=None)
            if rank != 3:
                continue
            predicted = Y @ coefs
            predictions[mode] = predicted
            on = active > 0
            out_of_range = on & ((active < X[:, 2].min()) | (active > X[:, 2].max())
                                 | (Y[:, 1] < X[:, 1].min()) | (Y[:, 1] > X[:, 1].max()))
            rows.append({
                "format": fmt, "mode": mode, "probes": len(training), "kv_bytes_per_token_rank": token_bytes,
                "intercept_ms": coefs[0], "slope_ms_per_gib": coefs[1], "slope_ms_per_request": coefs[2],
                "max_fit_error_ms": max(abs(X @ coefs - tpots)), "mean_ms": predicted[on].mean(),
                "p50_ms": np.quantile(predicted[on], .5), "p99_ms": np.quantile(predicted[on], .99),
                "max_ms": predicted[on].max(), "over_100_share": duration[on & (predicted > 100)].sum() / duration.sum(),
                "out_of_range_active_share": duration[out_of_range].sum() / duration[on].sum(),
                "peak_batch": int(active.max()), "peak_context_tokens_node": int(context.max()),
                "probe_batch_range": f"{int(X[:, 2].min())}–{int(X[:, 2].max())}",
                "probe_kv_gib_range": f"{X[:, 1].min():.2f}–{X[:, 1].max():.2f}",
            })
        if predictions:
            with (output / f"decode-timeseries-{fmt}.csv").open("x", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(["t_s", "running", "sum_context_node_tokens", "kv_per_rank_gib",
                                 *[f"{m}_ms" for m in predictions]])
                for i in range(len(times)):
                    writer.writerow([times[i], active[i], context[i], Y[i, 1],
                                     *[y[i] if active[i] else "" for y in predictions.values()]])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd-jobs", action="store_true")
    parser.add_argument("output", type=Path)
    parser.add_argument("probes", type=Path, nargs="*")
    args = parser.parse_args()
    if args.pd_jobs:
        for row in json.loads(args.output.read_text())["fit"]:
            if row["mode"] in ("prefetch1-staged", "serial-stream"):
                for metric in ("mean", "p99"):
                    key = f"pd-{row['mode']}-{metric}-{row['format']}"
                    print(key, row["format"], row[f"{metric}_ms"])
        raise SystemExit
    data = prefill()
    data["fit"] = fit(args.probes, args.output.parent) if args.probes else []
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    print(data["rate"], flush=True)
