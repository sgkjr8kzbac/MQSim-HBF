"""Run revised 405B pilot boundaries and collect device/system metrics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

from report import table, write_csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "priority"))
from measure import MODES, hbm_limit, perf
from hbf.device.config import load
from hbf.backends.hbfsim.convert import hbfsim_geometry


@dataclass(frozen=True)
class Profile:
    label: str
    rate: int
    context: int = 128
    fmt: str = "bf16"
    keep: float = 1.0
    read_ns: int | None = None
    grade: int = 2
    topology: str = "ocp-16x64"
    selection: str | None = None
    seed_batch: int = 12

    @property
    def options(self):
        return dict(topology=self.topology, speed_grade=self.grade, read_ns=self.read_ns,
                    selection_mode=self.selection)


def read_json(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def batch_limit(profile):
    cfg = load(profile.topology, stacks=4, stack_interleave="page", aggregate_gb_s=profile.rate)
    kv = perf.parse_format(perf.FORMATS[profile.fmt], perf.MODEL.head_dim, perf.MODEL.q_heads)
    per_req = perf.MODEL.layers * perf.MODEL.kv_heads * sum(
        math.ceil(profile.context * 1024 / (cfg.page_bytes // tensor.token_bytes)) for tensor in kv.tensors
    )
    # Each resident interval uses the same segment rounding as attach_read_weights.
    from hbf.frontend.weights import WeightLayout
    segment_pages = cfg.units * cfg.pages_per_block
    available_segments = cfg.stack_capacity_pages // segment_pages
    weights = WeightLayout(cfg, perf.MODEL, weights="split", weight_hbf_layers=perf.HBF_LAYERS)
    available_local = cfg.stack_capacity_pages - weights.per_stack_pages
    aligned_local = min(available_segments * segment_pages, available_local // segment_pages * segment_pages)
    return aligned_local * cfg.stacks // per_req


@lru_cache(maxsize=None)
def probe(profile, batch, pilot=True, submit="refill", inflight=None, threshold=None, layers=()):
    cfg = load(profile.topology)
    key = perf.case_name(profile.rate, profile.context, batch, profile.fmt, profile.keep, pilot)
    if profile.topology != "ocp-16x64" or profile.grade != 2 or profile.read_ns is not None or profile.selection:
        mode = profile.selection or ("dense" if profile.keep == 1 else "sink_recent")
        key += f"-{profile.topology}-g{profile.grade}-tr{profile.read_ns or cfg.read_ns:g}-{mode}"
    if inflight is not None or threshold is not None:
        key += f"-i{inflight}-r{threshold}"
    if layers:
        key += "-l" + "_".join(map(str, sorted(layers)))
    if submit == "fence":
        key += "-fence"
    path = perf.WORK / key / "experiment.json"
    if not path.is_file():
        out = perf.run(profile.rate, profile.context, batch, profile.fmt, profile.keep,
                       pilot=pilot, priority_metrics=True, submit=submit, inflight_pages=inflight,
                       refill_pages=threshold, sample_layers=layers or None, **profile.options)
        assert out == path.parent
    return read_json(path)


def find_boundaries(profile):
    ceiling = batch_limit(profile)
    modes = [m for m in MODES if not (m == "prefetch1-staged" and profile.selection == "uniform_pages")]
    limits = {}
    anchor = min(profile.seed_batch, ceiling)
    initial = probe(profile, anchor)
    probe(profile, 1)
    for mode in modes:
        def fits(b):
            result = probe(profile, b)
            return result["tpot_band_ms"][mode] <= 100 and result["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]

        base = initial["tpot_band_ms"][mode]
        zero = probe(profile, 1)["tpot_band_ms"][mode]
        slope = (base - zero) / max(anchor - 1, 1)
        guess = min(ceiling, max(1, int((100 - zero) / max(slope, .05) + 1)))
        if fits(guess):
            lo, hi = guess, min(ceiling, guess + 1)
            while hi < ceiling and fits(hi):
                lo, hi = hi, min(ceiling, hi + max(2, (hi - guess) * 2))
        else:
            lo, hi = 0, guess
            delta = 1
            while guess > delta:
                check = guess - delta
                if fits(check):
                    lo = check
                    break
                hi = check
                delta *= 2
        if hi == ceiling and fits(hi):
            lo = ceiling
        else:
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if fits(mid):
                    lo = mid
                else:
                    hi = mid
        result = probe(profile, lo) if lo else None
        nxt = probe(profile, lo + 1) if lo < ceiling else None
        if nxt is not None:
            assert not fits(lo + 1)
        limits[mode] = (result, nxt)
    return limits


def device_rate(receipt):
    cfg = receipt["device"]
    return receipt["hbf_read_pages"] * cfg["page_bytes"] / cfg["stacks"] / (receipt["device_ms_for_replayed_layers"] * 1e6)


@lru_cache(maxsize=None)
def baseline(ctx, fmt):
    file = HERE.parent / ("priority/P1/all-hbm.csv" if fmt == "bf16" else "priority/P2/all-hbm.csv")
    import csv
    for row in csv.DictReader(file.read_text().splitlines()):
        if (int(row["context_k"]), row["format"]) == (ctx, fmt):
            return int(row["batch"]), float(row["tpot_ms"])
    return None


def boundary_rows(job):
    profile, baseline_profile, confirm = job
    results = find_boundaries(profile)
    base = baseline(profile.context, profile.fmt) if baseline_profile is None else None
    if base is None:
        cap = hbm_limit(profile.context, profile.fmt)
        try:
            receipt = probe(baseline_profile or profile, cap)
            base = cap, receipt["all_hbm8_ms"]
        except ValueError:
            raise
    base_batch, base_ms = base
    base_tps = 1000 * base_batch / base_ms
    rows = []
    for mode in MODES:
        if mode not in results:
            rows.append(dict(profile=profile.label, mode=mode, status="动态选页，预取不适用",
                             baseline_batch=base_batch, baseline_ms=base_ms, baseline_tok_s=base_tps))
            continue
        result, nxt = results[mode]
        if result is None:
            rows.append(dict(profile=profile.label, mode=mode, status="无 batch 达标",
                             next_tpot_ms=nxt["tpot_band_ms"][mode], baseline_batch=base_batch,
                             baseline_ms=base_ms, baseline_tok_s=base_tps))
            continue
        batch = result["batch"]
        ms = result["tpot_band_ms"][mode]
        cap = result["hbf_usable_pages"]
        tps = 1000 * batch / ms
        prefetch_fit = result["hbm_fit_by_mode"].get("prefetch1-staged", {}).get("hbf_fits_hbm")
        hbf_ms = result["result"]["hbf_read_est_ns"] / 1e6
        row = dict(profile=profile.label, mode=mode, context_k=profile.context, rate_gb_s_stack=profile.rate,
                   grade=profile.grade, batch=batch, pilot_tpot_ms=ms, next_tpot_ms=nxt["tpot_band_ms"][mode] if nxt else "",
                   next_hbm_fits=nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"] if nxt else "",
                   node_tok_s=tps, baseline_batch=base_batch, baseline_ms=base_ms, baseline_tok_s=base_tps,
                   vs_b200_pct=100 * (tps / base_tps - 1), hbf_read_ms=hbf_ms,
                   hbf_wait_pct=100 * result["hbf_wait_ms_by_mode"][mode] / ms,
                   actual_hbf_gb_s_stack=device_rate(result), prefetch_hbm_fits=prefetch_fit,
                   occupied_gib=result["hbf_resident_pages"] * result["device"]["page_bytes"] / 2**30,
                   occupied_pct=100*result["hbf_resident_pages"]/cap,
                   span_pct=100*result["hbf_high_page"]/cap,
                   tp8_pct=100*result["tp_communication_ms"]/ms,
                   lm_head_pct=100*result["lm_head_ms_by_mode"][mode]/ms,
                   linear_compute_floor_pct=100*result["linear_compute_floor_ms"]/ms,
                   linear_model_pct=100*result["linear_ms_by_mode"][mode]/ms,
                   case=result["case"], next_case=nxt["case"] if nxt else "")
        if confirm:
            full = probe(profile, batch, pilot=False)
            full_ms = full["tpot_band_ms"][mode]
            row.update(full_tpot_ms=full_ms, pilot_error_pct=100*(ms / full_ms - 1),
                       full_meets_100_ms=full_ms <= 100, full_case=full["case"])
        rows.append(row)
    return rows


def comparison(job):
    profile, batch = job
    x = probe(profile, batch)
    return dict(profile=profile.label, case=x["case"], rate_gb_s_stack=profile.rate,
                read_ns=x["device"]["read_ns"], selection=x["mode"], keep=profile.keep, batch=batch,
                hbf_read_ms=x["result"]["hbf_read_est_ns"]/1e6, actual_hbf_gb_s_stack=device_rate(x),
                **{m: x["tpot_band_ms"].get(m, "") for m in MODES})


def render_boundaries(rows):
    return table(("配置", "口径", "最大 B", "TPOT / 下一 B (ms)", "节点吞吐 (token/s)", "原版 B200 B / ms / token/s",
                  "对 B200", "HBF 读 (ms) / 等待比", "prefetch HBM", "HBF 占用"),
                 ([r["profile"], r["mode"], r["batch"],
                   f'{r["pilot_tpot_ms"]:.2f} / ' + (f'{r["next_tpot_ms"]:.2f}' if r["next_tpot_ms"] != "" else "容量上限"),
                   f'{r["node_tok_s"]:.1f}', f'{r["baseline_batch"]} / {r["baseline_ms"]:.2f} / {r["baseline_tok_s"]:.1f}',
                   f'{r["vs_b200_pct"]:+.1f}%', f'{r["hbf_read_ms"]:.2f} / {r["hbf_wait_pct"]:.1f}%',
                   ("放得下" if r["prefetch_hbm_fits"] else "超限") if r["prefetch_hbm_fits"] is not None else "不适用",
                   f'{r["occupied_gib"]:.1f} GiB / {r["occupied_pct"]:.2f}%']
                   if r.get("batch") not in (None, "") else [r["profile"], r["mode"], r["status"], "—", "—",
                       f'{r["baseline_batch"]} / {r["baseline_ms"]:.2f} / {r["baseline_tok_s"]:.1f}',
                       "—", "—", "—", "—"] for r in rows))


def render_comparison(rows):
    return table(("配置", "选页", "HBF 读 (ms)", "实际读 (GB/s/栈)", *[m + " (ms)" for m in MODES]),
                 ((r["profile"], r["selection"], f'{r["hbf_read_ms"]:.3f}', f'{r["actual_hbf_gb_s_stack"]:.2f}',
                   *(f"{r[m]:.3f}" if r[m] != "" else "不适用" for m in MODES)) for r in rows))


def run(stage, out, workers):
    if stage == "2":
        profiles = [Profile("2.048 µs / 2048", 2048, read_ns=2048, seed_batch=23),
                    Profile("8.192 µs / 512", 512, read_ns=8192, seed_batch=10)]
        profiles_extra = [Profile(f"{tr/1e3:g} µs / 512", 512, read_ns=tr, keep=keep, selection=mode)
                          for tr in (4096, 8192) for mode, keep in ((None, 1), (None, .25), ("uniform_pages", .05))]
        extra_jobs = [(p, 16) for p in profiles_extra]
    elif stage == "3":
        profiles = [Profile("Grade 2 / 2.731 µs", 1536, read_ns=2731, seed_batch=22),
                    Profile("Grade 3 / 1.365 µs", 3072, read_ns=1365, grade=3, seed_batch=25)]
        extra_jobs = []
    elif stage == "4":
        profiles = [Profile(f"动态选页 {ratio:.0%}", 1024, keep=ratio, selection="uniform_pages", seed_batch=24)
                    for ratio in (.25, .05)]
        extra_jobs = []
    elif stage == "5a":
        profiles = [Profile(f"{ctx}K / {rate}", rate, ctx, seed_batch=36)
                    for ctx in (16, 32) for rate in (1024, 384)]
        extra_jobs = []
    elif stage in ("9a", "3g1"):
        profiles = ([Profile(f"64K / {rate}", rate, 64, seed_batch=20) for rate in (512, 768)]
                    if stage == "9a" else [Profile("Grade 1 / 4.096 µs", 384, read_ns=4096,
                                                   grade=1, topology="ocp-8ch", seed_batch=12)])
        extra_jobs = []
    else:
        raise ValueError(stage)
    jobs = [(p, p if stage == "4" else (Profile(f"{p.context}K baseline", 1024, p.context)
             if stage == "5a" and p.rate != 1024 else None), stage == "4") for p in profiles]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if stage == "5a":
            # Prepare common HBM receipts once before the per-rate workers read them.
            baselines = [Profile(f"{ctx}K baseline", 1024, ctx) for ctx in (16, 32)]
            baseline_jobs = [(p, hbm_limit(p.context, p.fmt)) for p in baselines]
            list(pool.map(comparison, baseline_jobs))
        future = [pool.submit(boundary_rows, job) for job in jobs]
        # Run extra accesses in the parent after the boundary jobs so an overlapping B16 is reusable.
        rows = [row for job in future for row in job.result()]
        extras = list(pool.map(comparison, extra_jobs)) if extra_jobs else []
    write_csv(out / "boundaries.csv", rows)
    if extras:
        write_csv(out / "same-bandwidth.csv", extras)
    return rows, extras


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("2", "3", "3g1", "4", "5a", "9a"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.stage, args.output, args.workers)
