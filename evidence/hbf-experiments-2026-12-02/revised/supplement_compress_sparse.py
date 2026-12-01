"""Supplement Item 2 (Section 11):
Part A: Compression x Sparsity combined 100 ms boundaries on 405B TP8 (4 HBM + 4 HBF, 128K, 1,024 GB/s/stack, refill):
  - FP8 + sink_recent 25%
  - INT4 + sink_recent 25%
  - FP8 + dynamic uniform_pages 25% and 5%
  - INT4 + dynamic uniform_pages 25% and 5%
  Each paired with its fair 8-HBM baseline reading the same tokens, plus full 126-layer confirmation on dynamic boundaries.

Part B: 405B refill page-granularity conflict check (128K, B16, 1,024 GB/s/stack, 5% token budget):
  Compares 16-token block selection vs page-aligned selection across BF16 (16 tok/p), FP8 (32 tok/p), and fused INT4 (30 tok/p).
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
from hbf.ext.system.evaluate import evaluate
from hbf.frontend.addrtrace import AddressTrace, iter_trace, page_chunk, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate, share
from hbf.frontend.weights import WeightLayout, attach_read_weights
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


@dataclass(frozen=True)
class CSProfile:
    label: str
    fmt: str
    keep: float
    selection: str  # "sink_recent" or "uniform_pages"
    seed_batch: int = 40
    context_k: int = 128
    rate_gb_s: int = 1024


def general_uniform_page_chunks(cfg, layout, selected, fraction):
    """Fast vectorized page-aligned random selection for any uniform-block HBF format (BF16, FP8, fused INT4)."""
    assert not layout.hbm_tensors
    n_t = len(layout.tensors)
    blocks = layout.blocks(0)
    tpp = layout.tokens_per_page[0]
    for ti in range(n_t):
        assert layout.blocks(ti) == blocks and layout.tokens_per_page[ti] == tpp
    count = share(blocks, fraction)
    n_heads = layout.shape.kv_heads
    # Exact token count per selected page (last page may be partial if context % tpp != 0, e.g. INT4 131072 % 30 = 22)
    last_toks = layout.shape.context - (blocks - 1) * tpp
    for layer in sorted(selected):
        rng = np.random.default_rng([1, layer])
        picked_list = [rng.choice(blocks, count, replace=False) for _ in range(n_heads)]
        picked = np.concatenate(picked_list)
        heads = np.repeat(np.arange(n_heads), count)
        lpas = np.sort(np.concatenate([layout.lpa_array(layer, heads, ti, picked) for ti in range(n_t)]))
        assert len(lpas) == n_t * count * n_heads
        # Count exact tokens including partial tail page if sampled
        n_tail = int(np.sum(picked == (blocks - 1)))
        tokens = (len(picked) - n_tail) * tpp + n_tail * last_toks
        chunk = page_chunk(cfg, 0, layer, lpas, "R", "kv")
        chunk.attended_tokens = int(tokens)
        chunk.tensor_tokens = {t.name: int(tokens) for t in layout.tensors}
        chunk.dequant_ops = float(sum(tokens * t.logical * t.dequant_ops for t in layout.tensors))
        chunk.attended_elements = int(sum(tokens * t.attended_dims for t in layout.tensors if t.attended_dims))
        chunk.hbf_elements = int(sum(tokens * t.logical for t in layout.tensors if t.role == "data" and t.tier == "hbf"))
        yield chunk


def block16_random_chunks(cfg, layout, selected, fraction, block_tokens=16):
    """Randomly sample 16-token logical blocks (5% budget) and map to actual 4 KiB physical pages touched."""
    assert not layout.hbm_tensors
    n_t = len(layout.tensors)
    n_heads = layout.shape.kv_heads
    context = layout.shape.context
    n_blocks16 = context // block_tokens
    count16 = share(n_blocks16, fraction)
    tpp = layout.tokens_per_page[0]
    page_blocks = layout.blocks(0)
    for layer in sorted(selected):
        rng = np.random.default_rng([2, layer])
        all_lpas = []
        total_tokens = count16 * block_tokens * n_heads
        for h in range(n_heads):
            b16 = rng.choice(n_blocks16, count16, replace=False)
            # Each 16-token block [b*16, b*16 + 16) touches physical pages [start//tpp .. (end-1)//tpp]
            p_lo = (b16 * block_tokens) // tpp
            p_hi = (b16 * block_tokens + block_tokens - 1) // tpp
            pages = np.unique(np.concatenate([p_lo, p_hi]))
            pages = pages[pages < page_blocks]
            for ti in range(n_t):
                all_lpas.append(layout.lpa_array(layer, np.full(len(pages), h, dtype=np.int64), ti, pages))
        lpas = np.sort(np.concatenate(all_lpas))
        chunk = page_chunk(cfg, 0, layer, lpas, "R", "kv")
        # Set host burst bytes accurately (only wanted tokens transferred on host burst; NAND still reads full 4 KiB page)
        chunk.attended_tokens = int(total_tokens)
        chunk.tensor_tokens = {t.name: int(total_tokens) for t in layout.tensors}
        chunk.dequant_ops = float(sum(total_tokens * t.logical * t.dequant_ops for t in layout.tensors))
        chunk.attended_elements = int(sum(total_tokens * t.attended_dims for t in layout.tensors if t.attended_dims))
        chunk.hbf_elements = int(sum(total_tokens * t.logical for t in layout.tensors if t.role == "data" and t.tier == "hbf"))
        yield chunk


def batch_ceiling(fmt: str, context_k: int = 128) -> int:
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024)
    kv = parse_format(perf.FORMATS[fmt], MODEL.head_dim, MODEL.q_heads)
    per_req = MODEL.layers * MODEL.kv_heads * sum(
        math.ceil(context_k * 1024 / (cfg.page_bytes // t.token_bytes)) for t in kv.tensors
    )
    seg_pages = cfg.units * cfg.pages_per_block
    avail_segs = cfg.stack_capacity_pages // seg_pages
    wl = WeightLayout(cfg, MODEL, weights="split", weight_hbf_layers=HBF_LAYERS)
    avail_local = cfg.stack_capacity_pages - wl.per_stack_pages
    aligned = min(avail_segs * seg_pages, avail_local // seg_pages * seg_pages)
    return aligned * cfg.stacks // per_req


def probe_cs(prof: CSProfile, batch: int, work_dir: Path, *, pilot: bool = True, custom_mode: str | None = None) -> dict:
    sel = custom_mode or prof.selection
    key = f"{'pilot-' if pilot else ''}{prof.context_k}k-{prof.rate_gb_s}-b{batch}-{prof.fmt}-{sel}-{int(round(prof.keep*100))}pct"
    out = work_dir / key
    exp_path = out / "experiment.json"
    if exp_path.is_file():
        return json.loads(exp_path.read_text())

    context = prof.context_k * 1024
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=prof.rate_gb_s, batch_pages=8192)
    kv_format = parse_format(perf.FORMATS[prof.fmt], MODEL.head_dim, MODEL.q_heads)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context),
                               tensors=kv_format.tensors)
    selected = set(SAMPLE_LAYERS) if pilot else set(range(MODEL.layers))
    if sel == "uniform_pages":
        meta, _ = iter_trace(cfg, layout, (), stream_reads=True)
        stream = general_uniform_page_chunks(cfg, layout, selected, prof.keep)
    elif sel == "block16_random":
        meta, _ = iter_trace(cfg, layout, (), stream_reads=True)
        stream = block16_random_chunks(cfg, layout, selected, prof.keep, block_tokens=16)
    else:
        accesses = [a for a in generate(cfg, layout, sel, fraction=prof.keep, count=16) if a.layer in selected]
        meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)

    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights="split", weight_hbf_layers=HBF_LAYERS)
    stored = request_bytes(cfg, layout, MODEL.kv_heads)
    rows = {}
    kv_pages_replayed = 0
    total_pages_replayed = 0

    def chunks():
        nonlocal kv_pages_replayed, total_pages_replayed
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            kv_mask = chunk.cls == "kv"
            kv_pages_replayed += int(kv_mask.sum())
            total_pages_replayed += len(chunk)
            groups = np.flatnonzero(np.diff(chunk.subbatch)) + 1
            first = np.r_[0, groups]
            starts = len(set(kv_mask[first]))
            floor_ns = starts * cfg.read_ns + len(chunk) * cfg.page_bytes / (cfg.stacks * prof.rate_gb_s)
            rows[chunk.layer] = {
                "step": chunk.step, "layer": chunk.layer, "bound_ns": floor_ns, "est_ns": None,
                "burst_bytes": int(chunk.burst_bytes.sum()), "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            yield chunk

    b_rows, h_layers, h_steps, stats = simulate_trace(
        cfg, AddressTrace(meta, chunks()), out, binary=BIN, streaming=True,
        speed_grade=2, die_blocking=True, initial_free_blocks_erased=True,
        submit="refill", inflight_pages=8192, refill_pages=1024,
    )
    assert len(h_steps) == 1 and {r["layer"] for r in h_layers} == selected
    event_time = {r["layer"]: r["hbfsim_ns"] for r in h_layers}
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
        "hbf_timing": "hbfsim", "kv_format": prof.fmt,
        "selection": "dynamic" if sel in ("uniform_pages", "block16_random") else "static",
        "context": context,
    }
    comm_ms = perf.communication(batch)
    layer_rows = [rows[i] for i in range(MODEL.layers)]
    events = {(0, lyr): ns for lyr, ns in event_time.items()}
    details = {}
    result, tpot_band, hbm_band = evaluate_band(layer_rows, MODEL, GPU, OPTS, meta_system, events, comm_ms, details=details)
    stock_b200 = evaluate(
        layer_rows, MODEL, GPU,
        replace(OPTS, attach="cascade", hbm_stacks=8, strict_hbm_fit=False),
        meta_system, event_layer_times=events,
    )
    all_hbm8_ms = stock_b200.steps[0]["tpot_hbm_ns"] / 1e6 + comm_ms
    resident_pages = sum(hi - lo for lo, hi in meta["resident"])
    # Dense KV pages per layer for read amplification reference
    dense_kv_pages_per_layer = batch * MODEL.kv_heads * sum(layout.blocks(ti) for ti in range(len(layout.tensors)))
    kv_pages_per_layer = kv_pages_replayed / len(selected)
    rec = {
        "case": key, "label": prof.label, "format": prof.fmt, "selection": sel, "keep": prof.keep,
        "batch": batch, "pilot": pilot,
        "tpot_band_ms": tpot_band, "hbm_fit_by_mode": hbm_band,
        "hbf_wait_ms_by_mode": details["hbf_wait_ms_by_mode"],
        "hbf_read_ms": result.steps[0]["hbf_read_est_ns"] / 1e6,
        "actual_hbf_gb_s_stack": stats["total_read_pages"] * cfg.page_bytes / cfg.stacks / h_steps[0]["hbfsim_ns"],
        "kv_pages_per_layer": kv_pages_per_layer,
        "dense_kv_pages_per_layer": dense_kv_pages_per_layer,
        "kv_page_fraction_pct": 100.0 * kv_pages_per_layer / dense_kv_pages_per_layer,
        "occupied_gib": resident_pages * cfg.page_bytes / GIB,
        "occupied_pct": 100.0 * resident_pages / cfg.total_capacity_pages,
        "all_hbm8_ms": all_hbm8_ms,
    }
    dump(exp_path, rec)
    return rec


def solve_cs(job):
    prof, work_dir, confirm_full = job
    ceiling = batch_ceiling(prof.fmt, prof.context_k)
    modes = [m for m in MODES if not (m == "prefetch1-staged" and prof.selection == "uniform_pages")]
    cache = {}

    def get(b):
        if b not in cache:
            cache[b] = probe_cs(prof, b, work_dir, pilot=True)
        return cache[b]

    base_b = hbm_limit(prof.context_k, prof.fmt)
    base_ms = get(base_b)["all_hbm8_ms"]
    base_tps = 1000.0 * base_b / base_ms
    get(1)
    anchor = min(prof.seed_batch, ceiling)
    get(anchor)
    rows = []

    for mode in MODES:
        if mode not in modes:
            rows.append(dict(
                label=prof.label, format=prof.fmt, selection=prof.selection, keep=prof.keep, mode=mode,
                status="动态选页，预取不适用", batch="", pilot_tpot_ms="", next_tpot_ms="",
                node_tok_s="", baseline_batch=base_b, baseline_ms=base_ms, baseline_tok_s=base_tps,
                vs_b200_pct="", hbf_read_ms="", hbf_wait_pct="", occupied_gib="", occupied_pct="",
                full_tpot_ms="", full_meets_100_ms="",
            ))
            continue

        def fits(b):
            r = get(b)
            return r["tpot_band_ms"][mode] <= 100.0 and r["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]

        zero = get(1)["tpot_band_ms"][mode]
        anc = get(anchor)["tpot_band_ms"][mode]
        slope = (anc - zero) / max(anchor - 1, 1)
        guess = min(ceiling, max(1, int((100.0 - zero) / max(slope, 0.02) + 1)))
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

        res = get(lo)
        nxt = get(lo + 1) if lo < ceiling else None
        full_ms = ""
        full_ok = ""
        if confirm_full and prof.selection == "uniform_pages":
            full = probe_cs(prof, lo, work_dir, pilot=False)
            full_ms = full["tpot_band_ms"][mode]
            full_ok = full_ms <= 100.0
            if not full_ok and lo > 1:
                full_m1 = probe_cs(prof, lo - 1, work_dir, pilot=False)
                if full_m1["tpot_band_ms"][mode] <= 100.0:
                    lo = lo - 1
                    res = get(lo)
                    nxt = get(lo + 1)
                    full_ms = full_m1["tpot_band_ms"][mode]
                    full_ok = True

        ms = full_ms if full_ms != "" else res["tpot_band_ms"][mode]
        tps = 1000.0 * lo / ms
        rows.append(dict(
            label=prof.label, format=prof.fmt, selection=prof.selection, keep=prof.keep, mode=mode,
            status="ok", batch=lo, pilot_tpot_ms=res["tpot_band_ms"][mode],
            next_tpot_ms=nxt["tpot_band_ms"][mode] if nxt else "",
            node_tok_s=tps, baseline_batch=base_b, baseline_ms=base_ms, baseline_tok_s=base_tps,
            vs_b200_pct=100.0 * (tps / base_tps - 1.0),
            hbf_read_ms=res["hbf_read_ms"],
            hbf_wait_pct=100.0 * res["hbf_wait_ms_by_mode"][mode] / res["tpot_band_ms"][mode],
            occupied_gib=res["occupied_gib"], occupied_pct=res["occupied_pct"],
            full_tpot_ms=full_ms, full_meets_100_ms=full_ok,
        ))
    print(f"[cs] {prof.label}: " +
          ", ".join(f"{r['mode']}=B{r['batch']}({r['vs_b200_pct']:+.1f}%)" for r in rows if r["batch"] != ""),
          flush=True)
    return rows


def _granularity_one(job):
    fmt, sel, work_dir = job
    prof = CSProfile(f"{fmt}-{sel}", fmt, 0.05, sel)
    r = probe_cs(prof, 16, work_dir, pilot=True, custom_mode=sel)
    return dict(
        format=fmt, selection=sel, batch=16, keep_pct=5.0,
        kv_pages_per_layer=r["kv_pages_per_layer"],
        dense_kv_pages_per_layer=r["dense_kv_pages_per_layer"],
        kv_page_fraction_pct=r["kv_page_fraction_pct"],
        page_read_amp=r["kv_page_fraction_pct"] / 5.0,
        hbf_read_ms=r["hbf_read_ms"],
        actual_hbf_gb_s_stack=r["actual_hbf_gb_s_stack"],
        serial_staged_ms=r["tpot_band_ms"]["serial-staged"],
        serial_stream_ms=r["tpot_band_ms"]["serial-stream"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out_dir = HERE / "11"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    profiles = [
        CSProfile("FP8 + 近期 25%", "fp8", 0.25, "sink_recent", seed_batch=60),
        CSProfile("INT4 + 近期 25%", "int4", 0.25, "sink_recent", seed_batch=100),
        CSProfile("FP8 + 动态选页 25%", "fp8", 0.25, "uniform_pages", seed_batch=70),
        CSProfile("INT4 + 动态选页 25%", "int4", 0.25, "uniform_pages", seed_batch=120),
        CSProfile("FP8 + 动态选页 5%", "fp8", 0.05, "uniform_pages", seed_batch=200),
        CSProfile("INT4 + 动态选页 5%", "int4", 0.05, "uniform_pages", seed_batch=260),
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for grp in pool.map(solve_cs, [(pr, args.scratch, True) for pr in profiles]) for r in grp]
        gran_jobs = [(fmt, sel, args.scratch) for fmt in ("bf16", "fp8", "int4") for sel in ("uniform_pages", "block16_random")]
        gran_rows = list(pool.map(_granularity_one, gran_jobs))

    write_csv(out_dir / "compress-sparse-boundaries.csv", rows)
    write_csv(out_dir / "granularity-conflict.csv", gran_rows)
    print(f"[cs] done in {(time.monotonic()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
