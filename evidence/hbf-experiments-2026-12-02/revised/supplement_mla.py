"""Supplement Item 4 (Section 12): MLA architecture comparison (DeepSeek-V2-Lite & DeepSeek-V3-scale MLA vs Llama GQA).

Measures on native 4-stack HBFSim (ocp-16x64, 1,024 GB/s/stack, Grade 2, refill) and 23.65h Mooncake endurance:
1. Single-GPU B200 (4 HBM + 4 HBF, 128K): DeepSeek-V2-Lite (mla / mla_fp8) vs Llama-3.1-8B (bf16 / fp8),
   including exact 100 ms max batch, HBF occupancy, vs stock 8-HBM B200.
2. 61-layer DeepSeek-V3-scale MLA (lora=512, rope=64 -> 70,272 B/tok full KV; mla & mla_fp8) on 4 HBF stacks:
   128K HBFSim refill read latency & bandwidth across B=8, 32, 64, 128, 256, plus 23.65h Mooncake endurance
   compared directly against Llama-3.1-405B TP8 (64,512 B/tok/GPU) and single-GPU Llama-3.1-8B (131,072 B/tok).
"""
from __future__ import annotations

import argparse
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
from device import MODES, perf
from report import write_csv

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.evaluate import SystemOptions
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.requests import import_mooncake_jsonl, workload_from_requests
from hbf.frontend.trace.synthetic import generate
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions
from hbf.lifetime.sim.engine import Simulator
from hbf.models import ModelSpec, load_model
from hbf.registry import load_extensions
from hbf.util import dump

sys.path.insert(0, str(HERE.parent))
from system_band import evaluate_band, probe_key, stock_baseline

load_extensions()

GIB = 2**30
BIN = perf.BIN
GPU = load_gpu("b200")

# DeepSeek-V3 61-layer MLA spec (DeepSeek-V3 Technical Report, arXiv:2412.19437, config.json):
# 61 layers, hidden 7168, 128 Q heads, 1 MLA KV latent head (kv_lora_rank=512, rope_dim=64 -> 1,152 B/tok/layer),
# 256 routed + 1 shared experts (top-8, expert_intermediate=2048), 3 dense layers (intermediate=18432), vocab=129280.
# Modeled as a symmetric 1-rank slice for MLA KV comparison (q_heads=16 under TP8; MLA latent replicated per rank
# or 1/8th traffic per GPU under DP8/EP8).
DSV3_MLA_FULL = ModelSpec(
    name="deepseek-v3-mla-61l",
    layers=61, hidden=7168, q_heads=128, kv_heads=1, head_dim=128,
    intermediate=18432, vocab=129280, weight_bits=16, gated_mlp=True, tied_embeddings=False,
    attention="mla", kv_lora_rank=512, rope_dim=64, q_lora_rank=1536, v_head_dim=128,
    experts=256, top_k=8, shared_experts=1, expert_intermediate=2048, dense_layers=3,
    source="DeepSeek-V3 Technical Report (arXiv:2412.19437) / deepseek-ai/DeepSeek-V3 config.json",
)


def kv_bytes_per_token(model: ModelSpec, fmt: str) -> int:
    kv = parse_format(fmt, model.head_dim, model.q_heads)
    return model.layers * model.kv_heads * sum(t.token_bytes for t in kv.tensors)


def hbm8_batch_limit(model: ModelSpec, fmt: str, context_k: int) -> int:
    avail = max(0.0, 180e9 - model.weights_bytes)
    per_req = kv_bytes_per_token(model, fmt) * context_k * 1024
    return int(avail // per_req) if per_req > 0 else 0


def hbf4_batch_ceiling(model: ModelSpec, fmt: str, context_k: int) -> int:
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024)
    kv = parse_format(fmt, model.head_dim, model.q_heads)
    per_req = model.layers * model.kv_heads * sum(
        math.ceil(context_k * 1024 / (cfg.page_bytes // t.token_bytes)) for t in kv.tensors
    )
    seg_pages = cfg.units * cfg.pages_per_block
    avail_local = (cfg.stack_capacity_pages // seg_pages) * seg_pages
    return avail_local * cfg.stacks // per_req


def probe_model(model: ModelSpec, fmt: str, batch: int, work_dir: Path, *,
                context_k: int = 128, rate_gb_s: int = 1024, pilot: bool = True,
                timing: str = "roofline") -> dict:
    load_extensions()
    key = f"{'pilot-' if pilot else ''}{model.name}-{fmt}-{context_k}k-b{batch}"
    key = probe_key(key, (model, fmt, context_k, rate_gb_s, timing, GPU, batch, pilot), BIN)
    out = work_dir / key
    exp_path = out / "experiment.json"
    if exp_path.is_file():
        return json.loads(exp_path.read_text())

    context = context_k * 1024
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate_gb_s, batch_pages=8192)
    kv_format = parse_format(fmt, model.head_dim, model.q_heads)
    layout = StripedContiguous(cfg, Shape(model.layers, batch * model.kv_heads, model.head_dim, context),
                               tensors=kv_format.tensors)
    selected = {0, model.layers // 3, (2 * model.layers) // 3, model.layers - 1} if pilot else set(range(model.layers))
    accesses = [a for a in generate(cfg, layout, "dense", fraction=1.0, count=16) if a.layer in selected]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    stored = request_bytes(cfg, layout, model.kv_heads)
    rows = {}

    def chunks():
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            floor_ns = cfg.read_ns + len(chunk) * cfg.page_bytes / (cfg.stacks * rate_gb_s)
            rows[chunk.layer] = {
                "step": chunk.step, "layer": chunk.layer, "bound_ns": floor_ns, "est_ns": None,
                "burst_bytes": int(chunk.burst_bytes.sum()), "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            yield chunk

    _, h_layers, h_steps, stats = simulate_trace(
        cfg, AddressTrace(meta, chunks()), out, binary=BIN, streaming=True,
        speed_grade=2, die_blocking=True, initial_free_blocks_erased=True,
        submit="refill", inflight_pages=8192, refill_pages=1024,
    )
    event_time = {r["layer"]: r["hbfsim_ns"] for r in h_layers}
    if pilot:
        mean_ns = sum(event_time.values()) / len(event_time)
        ref = min(selected)
        for i in range(model.layers):
            if i not in event_time:
                event_time[i] = mean_ns
                rows[i] = rows[ref] | {"layer": i}

    meta_system = stored | {
        "model": model.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch,
        "stacks": cfg.stacks, "all_stacks": True, "weights_in_trace": False,
        "hbf_timing": "hbfsim", "kv_format": fmt, "selection": "static", "context": context,
        "attention_dense": True, "read_unit": "page",
    }
    opts = SystemOptions(attach="replace", hbm_stacks=4, timing=timing, overlap="serial",
                         kv_consume="staged", strict_hbm_fit=False, weights="hbm")
    layer_rows = [rows[i] for i in range(model.layers)]
    events = {(0, lyr): ns for lyr, ns in event_time.items()}
    details = {}
    result, tpot_band, hbm_band = evaluate_band(layer_rows, model, GPU, opts, meta_system, events, 0.0, details=details)
    baseline = stock_baseline(result, layer_rows, model, GPU, opts, meta_system, events)
    all_hbm8_ms = baseline["tpot_hbm_ns"] / 1e6
    resident_pages = sum(hi - lo for lo, hi in meta["resident"])
    rec = {
        "rate_gb_s": rate_gb_s, "aic_fallbacks": details["aic_fallbacks"],
        "baseline_fits": baseline["hbm_fits"],
        "case": key, "model": model.name, "format": fmt, "context_k": context_k, "batch": batch,
        "kv_bytes_per_tok": kv_bytes_per_token(model, fmt),
        "tpot_band_ms": tpot_band, "hbm_fit_by_mode": hbm_band,
        "hbf_wait_ms_by_mode": details["hbf_wait_ms_by_mode"],
        "hbf_read_ms": result.steps[0]["hbf_read_est_ns"] / 1e6,
        "actual_hbf_gb_s_stack": stats["total_read_pages"] * cfg.page_bytes / cfg.stacks / h_steps[0]["hbfsim_ns"],
        "occupied_gib": resident_pages * cfg.page_bytes / GIB,
        "occupied_pct": 100.0 * resident_pages / cfg.total_capacity_pages,
        "all_hbm8_ms": all_hbm8_ms,
    }
    dump(exp_path, rec)
    return rec


def solve_single_gpu(job):
    load_extensions()
    label, model_name, fmt, seed_b, work_dir = job
    model = load_model(model_name)
    ceiling = hbf4_batch_ceiling(model, fmt, 128)
    base_b = hbm8_batch_limit(model, fmt, 128)
    cache = {}

    def get(b):
        if b not in cache:
            cache[b] = probe_model(model, fmt, b, work_dir, context_k=128, timing="roofline")
        return cache[b]

    base_ms = get(base_b)["all_hbm8_ms"]
    base_tps = 1000.0 * base_b / base_ms
    get(1)
    anchor = min(seed_b, ceiling)
    get(anchor)
    rows = []

    for mode in MODES:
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
        ms = res["tpot_band_ms"][mode]
        tps = 1000.0 * lo / ms
        rows.append(dict(
            label=label, model=model.name, format=fmt, kv_bytes_per_tok=res["kv_bytes_per_tok"],
            mode=mode, batch=lo, tpot_ms=ms, next_tpot_ms=nxt["tpot_band_ms"][mode] if nxt else "",
            node_tok_s=tps, baseline_batch=base_b, baseline_ms=base_ms, baseline_tok_s=base_tps,
            vs_b200_pct=100.0 * (tps / base_tps - 1.0),
            hbf_read_ms=res["hbf_read_ms"],
            hbf_wait_pct=100.0 * res["hbf_wait_ms_by_mode"][mode] / ms,
            actual_hbf_gb_s_stack=res["actual_hbf_gb_s_stack"],
            occupied_gib=res["occupied_gib"], occupied_pct=res["occupied_pct"],
        ))
    print(f"[mla-1gpu] {label}: " +
          ", ".join(f"{r['mode']}=B{r['batch']}({r['vs_b200_pct']:+.1f}%)" for r in rows), flush=True)
    return rows


def _dsv3_kv_probe(job):
    fmt, batch, work_dir = job
    r = probe_model(DSV3_MLA_FULL, fmt, batch, work_dir, context_k=128, timing="roofline")
    return dict(
        model=DSV3_MLA_FULL.name, format=fmt, context_k=128, batch=batch,
        kv_bytes_per_tok=r["kv_bytes_per_tok"],
        kv_gib_per_step=batch * 128 * 1024 * r["kv_bytes_per_tok"] / GIB,
        hbf_read_ms=r["hbf_read_ms"],
        actual_hbf_gb_s_stack=r["actual_hbf_gb_s_stack"],
        occupied_gib=r["occupied_gib"],
        occupied_pct=r["occupied_pct"],
    )


def _endurance_one(job):
    load_extensions()
    label, model_spec, fmt, rate_scale, trace_path = job
    records = import_mooncake_jsonl(trace_path, prefix_mode="none")
    if rate_scale != 1.0:
        records = [replace(r, arrival_s=r.arrival_s / rate_scale) for r in records]
    # Matched ~23.65 simulated hours across arrival rates (24 loops at 1x, 3 loops at 0.125x)
    n_rep = max(1, int(round(24 * rate_scale)))
    span = records[-1].arrival_s + 0.1
    all_recs = [replace(r, arrival_s=r.arrival_s + i * span) for i in range(n_rep) for r in records]
    window_h = (all_recs[-1].arrival_s + 240.0) / 3600.0
    workload = workload_from_requests(all_recs, name=f"{label}-24x", retain_s=0, max_batch=2048, loop=False)
    device = Device(topology="ocp-16x64", pages_per_block=256, capacity_gib=476)
    opts = SimOptions(
        hours=window_h, warmup_h=0, quantum_s=0.1, report_s=60,
        m5="off", stack_policy="striped", stacks=4, policy="packed", prefix_scope="global",
        slots=2048, prefill="disaggregated",
    )
    geo, _ = geometry_for(model_spec, fmt, device.page_bytes)
    sim = Simulator(geo, ConstantClock(0.1), workload, device, opts, model_spec)
    res = sim.run()
    sim_h = float(res["measured_h"])
    write_gb_s = float(res["program_gb_s"])
    nand_tb = write_gb_s * sim_h * 3600.0 / 1000.0
    max_pe_day = float(res["max_pec_per_day"])
    avg_pe_day = float(res["avg_pec_per_day"])
    life_100k_yr = (1e5 / (max_pe_day * 365.0)) if max_pe_day > 0 else float("inf")
    print(f"[mla-life] {label}: {nand_tb:.2f} TB, {write_gb_s:.3f} GB/s, hot={max_pe_day:.2f} PE/d, 100k={life_100k_yr:.2f} yr",
          flush=True)
    return dict(
        label=label, model=model_spec.name, format=fmt, kv_bytes_per_tok=kv_bytes_per_token(model_spec, fmt),
        sim_hours=sim_h, completed=res["completed"],
        nand_write_tb=nand_tb, write_gb_s=write_gb_s, waf=float(res["wa"]),
        avg_pe_per_day=avg_pe_day, hot_pe_per_day=max_pe_day,
        life_100k_yr=life_100k_yr, life_10k_yr=life_100k_yr / 10.0,
        peak_live_gib=float(res["peak_resident_gib"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out_dir = HERE / "12"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    single_jobs = [
        ("DeepSeek-V2-Lite (MLA BF16)", "deepseek-v2-lite", "mla", 80, args.scratch),
        ("DeepSeek-V2-Lite (MLA FP8)", "deepseek-v2-lite", "mla_fp8", 120, args.scratch),
        ("Llama-3.1-8B (GQA BF16)", "llama-3.1-8b", "bf16", 20, args.scratch),
        ("Llama-3.1-8B (GQA FP8)", "llama-3.1-8b", "fp8", 40, args.scratch),
    ]
    dsv3_jobs = (
        [("mla", b, args.scratch) for b in (8, 32, 64, 128, 160)]
        + [("mla_fp8", b, args.scratch) for b in (8, 32, 64, 128, 256)]
    )
    life_jobs = [
        ("DeepSeek-V2-Lite MLA BF16 (1GPU)", load_model("deepseek-v2-lite"), "mla", 1.0, args.trace),
        ("DeepSeek-V2-Lite MLA FP8 (1GPU)", load_model("deepseek-v2-lite"), "mla_fp8", 1.0, args.trace),
        ("Llama-3.1-8B GQA BF16 (1GPU)", load_model("llama-3.1-8b"), "bf16", 1.0, args.trace),
        ("DeepSeek-V3-61L MLA BF16 (每节点1份/TP复制每卡)", DSV3_MLA_FULL, "mla", 1.0, args.trace),
        ("DeepSeek-V3-61L MLA FP8 (每节点1份/TP复制每卡)", DSV3_MLA_FULL, "mla_fp8", 1.0, args.trace),
        ("DeepSeek-V3-61L MLA BF16 (DP8每卡1/8流量)", DSV3_MLA_FULL, "mla", 0.125, args.trace),
    ]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        single_rows = [r for grp in pool.map(solve_single_gpu, single_jobs) for r in grp]
        dsv3_rows = list(pool.map(_dsv3_kv_probe, dsv3_jobs))
        life_rows = list(pool.map(_endurance_one, life_jobs))

    write_csv(out_dir / "mla-single-gpu-boundaries.csv", single_rows)
    write_csv(out_dir / "mla-dsv3-kv-bandwidth.csv", dsv3_rows)
    write_csv(out_dir / "mla-mooncake-endurance.csv", life_rows)
    print(f"[mla] done in {(time.monotonic()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
