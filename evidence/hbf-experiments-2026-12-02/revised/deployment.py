"""Compare node decode under identical Mooncake arrivals and per-step fitted clocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from device import HERE, MODES, Profile, hbm_limit, perf, probe
from report import table, write_csv
from hbf.frontend.trace.requests import import_mooncake_jsonl, workload_from_requests
from hbf.lifetime.clock import StepClock, StepTime
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions
from hbf.lifetime.sim.engine import Simulator

RATES = (.5, 1, 2, 4)
FORMATS = ("bf16", "int4")
GIB = 2**30
B200_KV_BYTES = 180e9 - perf.MODEL.weights_bytes
SLOTS = 2048
MODES_WITH_HBM = (*MODES, "8-HBM")


class FittedClock(StepClock):
    stacks = 4

    def __init__(self, fit):
        self.fit = fit
        self.gap = perf.MODEL.layers
        self.outside = False

    def describe(self):
        return self.fit

    def step(self, contexts, partitions=None, partition_banks=None, hbm_tokens=None,
             *, req_stacks=None, stack_policy=None, read_placement=None):
        batch = len(contexts)
        if not batch:
            return None
        fit = self.fit
        kv_gib = int(contexts.sum()) * fit["kv_bytes_per_token_rank"] / GIB
        self.outside = not (fit["batch_min"] <= batch <= fit["batch_max"] and
                            fit["kv_gib_min"] <= kv_gib <= fit["kv_gib_max"])
        ms = fit["intercept_ms"] + fit["slope_ms_per_gib"] * kv_gib + fit["slope_ms_per_request"] * batch
        assert ms > 1, (fit, kv_gib, batch, ms)
        ns = ms * 1e6
        return StepTime(ns, ns, ns, 0, (ns / self.gap,) * self.gap, 0, 0, batch)


class DecodeDeployment(Simulator):
    """Record every decode step and integrate queue depth over the arrival window."""

    def __init__(self, *args, window_s, requests, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_s = window_s
        self.requests = requests
        self.completed_at_s = None
        self.end_counts = None
        self.samples_ms = []
        self.duration_s = 0.
        self.outside_s = 0.
        self.over100_s = 0.
        self.queued_s = 0.
        self.running_s = 0.
        self.queue_peak = 0
        self.running_peak = 0

    def _quantum(self, n, T, stop=float("inf")):
        assert n == 1
        start = self.t
        queued, running = len(self.queue), self.n_running
        result = super()._quantum(n, T, stop)
        dt = max(0., min(self.t, self.window_s) - start)
        if dt:
            self.samples_ms.append(T * 1000)
            self.duration_s += dt
            self.queued_s += queued * dt
            self.running_s += running * dt
            self.queue_peak = max(self.queue_peak, queued)
            self.running_peak = max(self.running_peak, running)
            self.outside_s += dt if self.clock.outside else 0.
            self.over100_s += dt if T > .1 else 0.
            if self.t >= self.window_s:
                self.end_counts = (len(self.queue), self.n_running, self.n["completed"])
        if self.completed_at_s is None and self.n["completed"] == self.requests:
            self.completed_at_s = self.t
        return result


def fit_shape(fit):
    lo, hi = fit["probe_batch_range"].split("–")
    kv_lo, kv_hi = fit["probe_kv_gib_range"].split("–")
    return fit | {"batch_min": int(lo), "batch_max": int(hi), "kv_gib_min": float(kv_lo), "kv_gib_max": float(kv_hi)}


def all_hbm_probe(job):
    context, batch, fmt = job
    x = probe(Profile("8-HBM training", 1024, context, fmt), batch)
    return dict(context_k=context, batch=batch, format=fmt, tpot_ms=x["all_hbm8_ms"],
                case=x["case"],
                aic_fallbacks=x["all_hbm8_aic_fallbacks"])


def fit_all_hbm(fmt, observations, token_bytes):
    train = [x for x in observations if x["format"] == fmt]
    bs = np.asarray([r["batch"] for r in train], dtype=float)
    kv = np.asarray([r["context_k"] * 1024 * r["batch"] * token_bytes / GIB for r in train])
    assert all(size * GIB <= B200_KV_BYTES for size in kv)
    X = np.column_stack([np.ones(len(train)), kv, bs])
    y = np.asarray([r["tpot_ms"] for r in train])
    coeff, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == 3
    return dict(format=fmt, mode="8-HBM", probes=len(train), kv_bytes_per_token_rank=token_bytes,
                intercept_ms=float(coeff[0]), slope_ms_per_gib=float(coeff[1]),
                slope_ms_per_request=float(coeff[2]), max_fit_error_ms=float(abs(X @ coeff - y).max()),
                batch_min=int(bs.min()), batch_max=int(bs.max()), kv_gib_min=float(kv.min()),
                kv_gib_max=float(kv.max()))


def replay(job):
    trace, out, rate, fit = job
    fmt, mode = fit["format"], fit["mode"]
    case = out / f"{fmt}-{mode}-{rate:g}x"
    result_path = case / "summary.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if case.exists():
        raise FileExistsError(case)
    case.mkdir()
    records = import_mooncake_jsonl(trace, prefix_mode="none")
    records = [replace(record, arrival_s=record.arrival_s / rate) for record in records]
    window = records[-1].arrival_s
    workload = workload_from_requests(records, name=trace.stem, retain_s=0, max_batch=SLOTS, loop=False)
    hbm = mode == "8-HBM"
    device = Device(topology="ocp-16x64", pages_per_block=256,
                    capacity_gib=B200_KV_BYTES / (4 * GIB) if hbm else 476)
    opts = SimOptions(
        hours=(window + 7200) / 3600, warmup_h=0, quantum_s=.001, report_s=1,
        m5="off", stack_policy="striped", stacks=4, policy="packed", prefix_scope="global",
        slots=SLOTS, prefill="disaggregated", **({} if hbm else {"weights": "split", "weight_hbf_layers": 36}),
    )
    geo, _ = geometry_for(perf.MODEL, perf.FORMATS[fmt], device.page_bytes)
    sim = DecodeDeployment(geo, FittedClock(fit), workload, device, opts, perf.MODEL,
                           window_s=window, requests=len(records))
    result = sim.run()
    assert sim.duration_s <= window + 1e-8 and sim.duration_s > 0
    assert sim.completed_at_s is not None and result["completed"] == len(records)
    queued_end, running_end, completed_in_window = sim.end_counts or (0, 0, result["completed"])
    p50, p99 = (float(q) for q in np.quantile(sim.samples_ms, (.50, .99)))
    # Compare latency and queueing on the same offered-arrival interval, excluding the drain.
    row = dict(format=fmt, mode=mode, rate=rate, offered_s=window, offered_requests=len(records),
               completed=result["completed"], completed_in_window=completed_in_window,
               end_queued=queued_end, end_running=running_end, drain_s=sim.completed_at_s-window,
               peak_queued=max(sim.queue_peak, queued_end), mean_queued=sim.queued_s/window, mean_running=sim.running_s/window,
               decode_busy_pct=100*sim.duration_s/window, p50_ms=p50, p99_ms=p99,
               over100_pct=100*sim.over100_s/window, outside_fit_pct=100*sim.outside_s/window,
               outside_fit_active_pct=100*sim.outside_s/sim.duration_s,
               configured_gib_per_stack=device.capacity_gib, effective_total_gib=sim.S*sim.P*device.page_bytes/GIB,
               peak_running=sim.running_peak, slots=SLOTS,
               admission_stalls=sim.n["stalls"], peak_stored_gib=sim.peak_live_pages*device.page_bytes/GIB,
               wall_s=sim.wall_s)
    write_csv(case / "timeseries.csv", [{k: t[k] for k in ("t_s","running","queued","sum_context","tpot_ms")}
                                        for t in sim.timeseries if t["t_s"] <= sim.completed_at_s])
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    print(fmt, mode, rate, row["p99_ms"], row["peak_queued"], flush=True)
    return row


def run(out, trace, workers):
    hbf = json.loads((HERE.parent / "priority/P3/analysis.json").read_text())["fit"]
    hbf = [fit_shape(row) for row in hbf if row["format"] in FORMATS]
    train_jobs = [(ctx, b, fmt) for fmt in FORMATS for ctx in (16,32,64,128)
                  for b in sorted({1, hbm_limit(ctx, fmt)//2, hbm_limit(ctx, fmt)})]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = list(pool.map(all_hbm_probe, train_jobs))
        hbm = [fit_all_hbm(fmt, train, next(row["kv_bytes_per_token_rank"] for row in hbf if row["format"] == fmt))
               for fmt in FORMATS]
        fits = hbf + hbm
        write_csv(out / "training.csv", train)
        (out / "fits.json").write_text(json.dumps(fits, indent=2) + "\n")
        results = list(pool.map(replay, [(trace, out, rate, fit) for fit in fits for rate in RATES]))
    assert len(results) == len(FORMATS)*len(MODES_WITH_HBM)*len(RATES)
    write_csv(out / "deployment.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.output, args.trace, args.workers)
