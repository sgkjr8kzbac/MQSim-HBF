"""Supplement Item 1 (Section 10): Packaging comparison across cascade and replace topologies.

Compares 405B TP8 (BF16 dense, 1,024 GB/s/stack, Grade 2, refill) across:
- cascade 8 HBM + 4 HBF (independent links, weights all in HBM)
- cascade 8 HBM + 4 HBF (4,096 GB/s shared cascade link, weights all in HBM)
- cascade 8 HBM + 8 HBF (independent links, weights all in HBM)
- replace 6 HBM + 2 HBF (weights all in HBM; 135 GB HBM fits 101.5 GB weights)
- replace 4 HBM + 4 HBF (36 layers weights on HBF; existing main baseline)
- replace 2 HBM + 6 HBF (86 layers weights on HBF)
- replace 1 HBM + 7 HBF (110 layers weights on HBF)
at both 128K and 32K contexts, benchmarked against stock 8-HBM B200.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from device import MODES, hbm_limit, perf
from report import write_csv

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.evaluate import SystemOptions
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import WeightLayout, attach_read_weights
from hbf.util import dump
from hbf.registry import ensure_loaded

sys.path.insert(0, str(HERE.parent))
from system_band import evaluate_band, probe_key, stock_baseline

GIB = 2**30
MODEL = perf.MODEL
GPU = perf.GPU
BIN = perf.BIN


@dataclass(frozen=True)
class PkgSpec:
    label: str
    attach: str
    hbm_stacks: int
    hbf_stacks: int
    weight_hbf_layers: int
    shared_link_gb_s: float | None = None
    context_k: int = 128
    rate_gb_s: int = 1024
    seed_batch: int = 20

    @property
    def weights_mode(self) -> str:
        if self.weight_hbf_layers <= 0:
            return "hbm"
        if self.weight_hbf_layers >= MODEL.layers:
            return "hbf"
        return "split"

    def options(self) -> SystemOptions:
        return SystemOptions(
            attach=self.attach,
            hbm_stacks=self.hbm_stacks,
            timing="aic",
            overlap="serial",
            kv_consume="staged",
            strict_hbm_fit=True,
            weights=self.weights_mode,
            weight_hbf_layers=self.weight_hbf_layers if self.weights_mode == "split" else None,
            shared_link_gb_s=self.shared_link_gb_s,
        )


def batch_ceiling(spec: PkgSpec) -> int:
    cfg = load("ocp-16x64", stacks=spec.hbf_stacks, stack_interleave="page", aggregate_gb_s=spec.rate_gb_s)
    kv = parse_format("bf16", MODEL.head_dim, MODEL.q_heads)
    per_req = MODEL.layers * MODEL.kv_heads * sum(
        math.ceil(spec.context_k * 1024 / (cfg.page_bytes // tensor.token_bytes)) for tensor in kv.tensors
    )
    segment_pages = cfg.units * cfg.pages_per_block
    available_segments = cfg.stack_capacity_pages // segment_pages
    if spec.weights_mode != "hbm":
        wl = WeightLayout(cfg, MODEL, weights=spec.weights_mode,
                          weight_hbf_layers=spec.weight_hbf_layers if spec.weights_mode == "split" else None)
        avail_local = cfg.stack_capacity_pages - wl.per_stack_pages
    else:
        avail_local = cfg.stack_capacity_pages
    aligned_local = min(available_segments * segment_pages, avail_local // segment_pages * segment_pages)
    return aligned_local * cfg.stacks // per_req


def probe_pkg(spec: PkgSpec, batch: int, work_dir: Path, *, pilot: bool = True) -> dict:
    ensure_loaded()
    wtag = f"w{spec.weight_hbf_layers}"
    ltag = f"-link{int(spec.shared_link_gb_s)}" if spec.shared_link_gb_s else ""
    key = (f"{'pilot-' if pilot else ''}{spec.attach}-{spec.hbm_stacks}hbm-{spec.hbf_stacks}hbf-"
           f"{wtag}{ltag}-{spec.context_k}k-b{batch}")
    key = probe_key(key, (spec, MODEL, GPU, batch, pilot), BIN)
    out = work_dir / key
    exp_path = out / "experiment.json"
    if exp_path.is_file():
        return json.loads(exp_path.read_text())

    context = spec.context_k * 1024
    # Scale per-GPU in-flight window proportionally with stack count (2 pages/plane, refill 0.25 pages/plane)
    inflight = 2048 * spec.hbf_stacks
    refill = 256 * spec.hbf_stacks
    cfg = load("ocp-16x64", stacks=spec.hbf_stacks, stack_interleave="page",
               aggregate_gb_s=spec.rate_gb_s, batch_pages=min(8192, inflight))
    kv_format = parse_format("bf16", MODEL.head_dim, MODEL.q_heads)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context),
                               tensors=kv_format.tensors)
    w_layers = spec.weight_hbf_layers
    if pilot:
        if 0 < w_layers < MODEL.layers:
            selected = {0, w_layers - 1, w_layers, MODEL.layers - 1}
        else:
            selected = {0, 41, 83, MODEL.layers - 1}
    else:
        selected = set(range(MODEL.layers))

    accesses = [a for a in generate(cfg, layout, "dense", fraction=1.0, count=16) if a.layer in selected]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    if spec.weights_mode != "hbm":
        meta, stream = attach_read_weights(
            cfg, meta, stream, MODEL, weights=spec.weights_mode,
            weight_hbf_layers=w_layers if spec.weights_mode == "split" else None,
        )
    stored = request_bytes(cfg, layout, MODEL.kv_heads)
    rows = {}
    per_stack = Counter()

    def chunks():
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            kv_mask = chunk.cls == "kv"
            counts = np.bincount(chunk.subbatch)
            groups = np.flatnonzero(np.diff(chunk.subbatch)) + 1
            first = np.r_[0, groups]
            kv_sub = kv_mask[first]
            starts = len(set(kv_sub))
            media = len(chunk) * cfg.page_bytes
            floor_ns = starts * cfg.read_ns + media / (cfg.stacks * spec.rate_gb_s)
            rows[chunk.layer] = {
                "step": chunk.step, "layer": chunk.layer, "bound_ns": floor_ns, "est_ns": None,
                "burst_bytes": int(chunk.burst_bytes.sum()), "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            for s, pages in enumerate(np.bincount(chunk.lpa % cfg.stacks, minlength=cfg.stacks)):
                per_stack[s] += int(pages)
            yield chunk

    b_rows, h_layers, h_steps, stats = simulate_trace(
        cfg, AddressTrace(meta, chunks()), out, binary=BIN, streaming=True,
        speed_grade=2, die_blocking=True, initial_free_blocks_erased=True,
        submit="refill", inflight_pages=inflight, refill_pages=refill,
    )
    assert len(h_steps) == 1 and {r["layer"] for r in h_layers} == selected
    assert stats["total_read_pages"] == stats["total_media_page_reads"] == sum(per_stack.values())
    event_time = {r["layer"]: r["hbfsim_ns"] for r in h_layers}
    if pilot:
        if 0 < w_layers < MODEL.layers:
            by_cat = [[event_time[i] for i in selected if (i < w_layers) == c] for c in (False, True)]
            means = [sum(t) / len(t) for t in by_cat]
            for i in range(MODEL.layers):
                if i not in event_time:
                    event_time[i] = means[i < w_layers]
                    ref = min(k for k in selected if (k < w_layers) == (i < w_layers))
                    rows[i] = rows[ref] | {"layer": i}
        else:
            mean_ns = sum(event_time.values()) / len(event_time)
            ref = min(selected)
            for i in range(MODEL.layers):
                if i not in event_time:
                    event_time[i] = mean_ns
                    rows[i] = rows[ref] | {"layer": i}

    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch,
        "stacks": cfg.stacks, "all_stacks": True, "weights_in_trace": spec.weights_mode != "hbm",
        "hbf_timing": "hbfsim", "kv_format": "bf16", "selection": "static", "context": context,
        "attention_dense": True, "read_unit": "page",
    }
    opts = spec.options()
    comm_ms = perf.communication(batch)
    layer_rows = [rows[i] for i in range(MODEL.layers)]
    events = {(0, lyr): ns for lyr, ns in event_time.items()}
    details = {}
    result, tpot_band, hbm_band = evaluate_band(layer_rows, MODEL, GPU, opts, meta_system, events, comm_ms, details=details)

    baseline = stock_baseline(result, layer_rows, MODEL, GPU, opts, meta_system, events)
    all_hbm8_ms = baseline["tpot_hbm_ns"] / 1e6 + comm_ms
    resident_pages = sum(hi - lo for lo, hi in meta["resident"])
    actual_gb_s = stats["total_read_pages"] * cfg.page_bytes / cfg.stacks / (h_steps[0]["hbfsim_ns"])

    rec = {
        "rate_gb_s": spec.rate_gb_s, "aic_fallbacks": details["aic_fallbacks"],
        "baseline_fits": baseline["hbm_fits"],
        "case": key, "label": spec.label, "attach": spec.attach,
        "hbm_stacks": spec.hbm_stacks, "hbf_stacks": spec.hbf_stacks,
        "weight_hbf_layers": spec.weight_hbf_layers, "shared_link_gb_s": spec.shared_link_gb_s,
        "context_k": spec.context_k, "batch": batch, "pilot": pilot,
        "tpot_band_ms": tpot_band, "hbm_fit_by_mode": hbm_band,
        "hbf_wait_ms_by_mode": details["hbf_wait_ms_by_mode"],
        "hbf_read_ms": result.steps[0]["hbf_read_est_ns"] / 1e6,
        "actual_hbf_gb_s_stack": actual_gb_s,
        "hbf_resident_pages": resident_pages,
        "hbf_usable_pages": cfg.total_capacity_pages,
        "occupied_gib": resident_pages * cfg.page_bytes / GIB,
        "occupied_pct": 100.0 * resident_pages / cfg.total_capacity_pages,
        "all_hbm8_ms": all_hbm8_ms,
        "tp_communication_ms": comm_ms,
    }
    dump(exp_path, rec)
    return rec


def solve_pkg(job):
    spec, work_dir, base_batch, base_ms = job
    ceiling = batch_ceiling(spec)
    cache = {}

    def get(b):
        if b not in cache:
            cache[b] = probe_pkg(spec, b, work_dir, pilot=True)
        return cache[b]

    get(1)
    anchor = min(spec.seed_batch, ceiling)
    get(anchor)
    base_tps = 1000.0 * base_batch / base_ms
    rows = []

    for mode in MODES:
        def fits(b):
            r = get(b)
            return r["tpot_band_ms"][mode] <= 100.0 and r["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]

        zero = get(1)["tpot_band_ms"][mode]
        anc = get(anchor)["tpot_band_ms"][mode]
        slope = (anc - zero) / max(anchor - 1, 1)
        guess = min(ceiling, max(1, int((100.0 - zero) / max(slope, 0.05) + 1)))
        if fits(guess):
            lo, hi = guess, min(ceiling, guess + 1)
            while hi < ceiling and fits(hi):
                lo, hi = hi, min(ceiling, hi + max(2, (hi - guess) * 2))
        else:
            lo, hi = 0, guess
            delta = 1
            while guess > delta:
                c = guess - delta
                if fits(c):
                    lo = c
                    break
                hi = c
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

        res = get(lo) if lo else None
        nxt = get(lo + 1) if lo < ceiling else None
        if res is None:
            rows.append(dict(
                label=spec.label, context_k=spec.context_k, attach=spec.attach,
                hbm_stacks=spec.hbm_stacks, hbf_stacks=spec.hbf_stacks,
                weight_hbf_layers=spec.weight_hbf_layers, shared_link_gb_s=spec.shared_link_gb_s or "",
                mode=mode, batch=0, tpot_ms="", next_tpot_ms=nxt["tpot_band_ms"][mode] if nxt else "",
                next_hbm_fits=nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"] if nxt else "",
                node_tok_s=0.0, baseline_batch=base_batch, baseline_ms=base_ms, baseline_tok_s=base_tps,
                vs_b200_pct=-100.0, hbf_read_ms="", hbf_wait_pct="", actual_hbf_gb_s_stack="",
                hbm_fits=False, hbm_required_gb=nxt["hbm_fit_by_mode"][mode]["hbm_required_gb"] if nxt else "",
                effective_hbm_gb=nxt["hbm_fit_by_mode"][mode]["effective_hbm_gb"] if nxt else "",
                occupied_gib="", occupied_pct="", case="",
            ))
            continue

        ms = res["tpot_band_ms"][mode]
        tps = 1000.0 * lo / ms
        rows.append(dict(
            label=spec.label, context_k=spec.context_k, attach=spec.attach,
            hbm_stacks=spec.hbm_stacks, hbf_stacks=spec.hbf_stacks,
            weight_hbf_layers=spec.weight_hbf_layers, shared_link_gb_s=spec.shared_link_gb_s or "",
            mode=mode, batch=lo, tpot_ms=ms,
            next_tpot_ms=nxt["tpot_band_ms"][mode] if nxt else "",
            next_hbm_fits=nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"] if nxt else "",
            node_tok_s=tps, baseline_batch=base_batch, baseline_ms=base_ms, baseline_tok_s=base_tps,
            vs_b200_pct=100.0 * (tps / base_tps - 1.0),
            hbf_read_ms=res["hbf_read_ms"],
            hbf_wait_pct=100.0 * res["hbf_wait_ms_by_mode"][mode] / ms,
            actual_hbf_gb_s_stack=res["actual_hbf_gb_s_stack"],
            hbm_fits=res["hbm_fit_by_mode"][mode]["hbf_fits_hbm"],
            hbm_required_gb=res["hbm_fit_by_mode"][mode]["hbm_required_gb"],
            effective_hbm_gb=res["hbm_fit_by_mode"][mode]["effective_hbm_gb"],
            occupied_gib=res["occupied_gib"],
            occupied_pct=res["occupied_pct"],
            case=res["case"],
        ))
    print(f"[pkg] {spec.label} ({spec.context_k}K): " +
          ", ".join(f"{r['mode']}=B{r['batch']}({r['vs_b200_pct']:+.1f}%)" for r in rows), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out_dir = HERE / "10"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    # Exact stock 8-HBM B200 baselines from P1/5a (verified via probe_pkg too)
    base_specs = {
        128: (hbm_limit(128, "bf16"), probe_pkg(PkgSpec("base-128", "cascade", 8, 4, 0, context_k=128), hbm_limit(128, "bf16"), args.scratch)["all_hbm8_ms"]),
        32: (hbm_limit(32, "bf16"), probe_pkg(PkgSpec("base-32", "cascade", 8, 4, 0, context_k=32), hbm_limit(32, "bf16"), args.scratch)["all_hbm8_ms"]),
    }

    specs = []
    for ctx, seed_mult in ((128, 1), (32, 4)):
        specs.extend([
            PkgSpec("cascade 8+4 (独立链路)", "cascade", 8, 4, 0, None, ctx, 1024, 24 * seed_mult),
            PkgSpec("cascade 8+4 (2TB/s 共享)", "cascade", 8, 4, 0, 2048.0, ctx, 1024, 20 * seed_mult),
            PkgSpec("cascade 8+8 (独立链路)", "cascade", 8, 8, 0, None, ctx, 1024, 40 * seed_mult),
            PkgSpec("cascade 8+8 (4TB/s 共享)", "cascade", 8, 8, 0, 4096.0, ctx, 1024, 30 * seed_mult),
            PkgSpec("replace 6+2 (权重全 HBM)", "replace", 6, 2, 0, None, ctx, 1024, 12 * seed_mult),
            PkgSpec("replace 4+4 (36层权重HBF)", "replace", 4, 4, 36, None, ctx, 1024, 20 * seed_mult),
            PkgSpec("replace 2+6 (86层权重HBF)", "replace", 2, 6, 86, None, ctx, 1024, 16 * seed_mult),
            PkgSpec("replace 1+7 (110层权重HBF)", "replace", 1, 7, 110, None, ctx, 1024, 8 * seed_mult),
        ])

    jobs = [(s, args.scratch, base_specs[s.context_k][0], base_specs[s.context_k][1]) for s in specs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_rows = [r for grp in pool.map(solve_pkg, jobs) for r in grp]

    # Full 126-layer confirmation on cascade 8+4 128K serial-stream boundary
    c84_stream = next(r for r in all_rows if r["label"] == "cascade 8+4 (独立链路)" and r["context_k"] == 128 and r["mode"] == "serial-stream")
    c84_spec = next(s for s in specs if s.label == "cascade 8+4 (独立链路)" and s.context_k == 128)
    full_c84 = probe_pkg(c84_spec, int(c84_stream["batch"]), args.scratch, pilot=False)
    confirm = [{
        "label": c84_spec.label, "context_k": 128, "mode": "serial-stream", "batch": int(c84_stream["batch"]),
        "pilot_tpot_ms": c84_stream["tpot_ms"],
        "full_tpot_ms": full_c84["tpot_band_ms"]["serial-stream"],
        "rel_error_pct": 100.0 * (c84_stream["tpot_ms"] / full_c84["tpot_band_ms"]["serial-stream"] - 1.0),
    }]
    write_csv(out_dir / "packaging-boundaries.csv", all_rows)
    write_csv(out_dir / "packaging-confirm.csv", confirm)
    print(f"[pkg] finished {len(all_rows)} rows in {(time.monotonic()-t0)/60:.2f} min; confirm={confirm}", flush=True)


if __name__ == "__main__":
    main()
