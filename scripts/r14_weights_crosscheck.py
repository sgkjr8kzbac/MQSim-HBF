#!/usr/bin/env python3
"""R14.6 verification: ServeLoop weights-hbf-kv-hbm + HBFSim timing cross-check,
analytic weight read-disturb refresh verification, and FLINT Fig. 14 sanity check.

Pins ServeLoop (hbf/serveloop.commit) and HBFSim (hbf/hbfsim.commit).
Writes:
  - evidence/r14-weights-crosscheck.csv
  - evidence/r14-flint-sanity.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SL_COMMIT = (ROOT / "hbf/serveloop.commit").read_text(encoding="utf-8").strip()[:12]
HBFSIM_COMMIT = (ROOT / "hbf/hbfsim.commit").read_text(encoding="utf-8").strip()[:12]
SL_ROOT = ROOT / ".build/serveloop" / SL_COMMIT
if str(SL_ROOT) not in sys.path:
    sys.path.insert(0, str(SL_ROOT))

from hbf.backends.hbfsim.build import build as build_hbfsim
from hbf.ext.system.clock import Clock
from hbf.ext.system.evaluate import SystemOptions, check_hbm_capacity
from hbf.ext.system.gpu import GpuSpec
from hbf.frontend.trace.requests import load_workload
from hbf.frontend.weights import resolve_weight_split
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import DAY, Device, geometry_for
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import load_model

from hbfsim_client.simulation_session import ResolvedSystemConfig
from serveloop.catalog import load_model_any
from serveloop.compiler import ServeLoopCompiler
from serveloop.contracts import (
    RequestSpec,
    RequestTrace,
    RooflineTimingProvider,
    SchedulerPolicy,
    TraceProvenance,
)
from serveloop.engine import ServeLoopEngine
from serveloop.hbfsim import HbfSimExecutor
from serveloop.placement import ServeLoopPlacement
from serveloop.run import derive_placement, hbm_stripe_bytes

OUT_TIMING_CSV = ROOT / "evidence/r14-weights-crosscheck.csv"
OUT_FLINT_CSV = ROOT / "evidence/r14-flint-sanity.csv"

# Matched HBM4 GPU specification corresponding to ServeLoop's JEDEC HBM4 system configs:
# 32 ch × 2 pseudo-ch × 64 bit × 8 Gbps / 8 = 2,048 GB/s raw/stack, eff = 0.94, 48 GiB = 51.54 GB/stack.
HBM4_GPU = GpuSpec(
    name="hbm4-b200-match",
    tensor_flops=2250e12,
    vector_ops=80e12,
    compute_eff=0.5,
    memory_eff=0.94,
    hbm_stacks=8,
    hbm_stack_gb=51.539607552,
    hbm_stack_bw_gb_s=2048.0,
)

# ServeLoop system profiles: 16 ch × 1 die × 16 planes = 256 planes/stack, tR = 4,000 ns.
SL_HBF_BANKS_PER_STACK = 256
SL_HBF_READ_NS = 4000
SL_HBF_ROUND_NS = 4000.0
SL_HBF_LAYER_NS = 1000.0


def load_sl_model(model_name: str, weight_bits: int, tmpdir: Path):
    """Load ServeLoop ModelSpec matching ``model_name`` and ``weight_bits`` (8 or 16)."""
    if model_name == "llama-3.1-70b" and weight_bits == 8:
        return load_model_any(SL_ROOT / "models/llama31-70b-w8a16-kv-bf16.json")
    if model_name == "llama-3.1-8b" and weight_bits == 8:
        return load_model_any(SL_ROOT / "models/llama31-8b-w8-kv-bf16.json")
    src = (SL_ROOT / "models/llama31-8b-w8-kv-bf16.json"
           if model_name == "llama-3.1-8b"
           else SL_ROOT / "models/llama31-70b-w8a16-kv-bf16.json")
    raw = json.loads(src.read_text(encoding="utf-8"))
    raw["precision"]["profile_id"] = "bf16-kv-bf16"
    raw["precision"]["matrix_weight_dtype"] = "bfloat16"
    raw["precision"]["matrix_weight_bytes"] = 2
    raw["precision"]["quantization_scheme"] = "none"
    raw["precision"]["scale_bytes"] = 0
    out = tmpdir / f"{model_name}-bf16.json"
    out.write_text(json.dumps(raw), encoding="utf-8")
    return load_model_any(out)


def run_serveloop_weights_hbf(sim_bin: Path, cfg_path: Path, sl_model, *, batch: int, ctx: int) -> dict:
    """Run native ServeLoop ``weights-hbf-kv-hbm`` + HBFSim for 1 prefill + 2 decode steps."""
    sys_cfg = ResolvedSystemConfig.load([cfg_path]).resolve(sim_bin, enable_hbf=True)
    pspec = derive_placement(system=sys_cfg, models={sl_model.model_id: sl_model}, preset="weights-hbf-kv-hbm")
    placement = ServeLoopPlacement(
        spec=pspec,
        models={sl_model.model_id: sl_model},
        hbf_geometry=sys_cfg.hbf_geometry,
        hbm_stripe_bytes=hbm_stripe_bytes(sys_cfg),
    )
    reqs = tuple(RequestSpec(f"r{i}", 0.0, sl_model.model_id, ctx, 2, None) for i in range(batch))
    trace = RequestTrace(TraceProvenance("production_trace", "r14_weights_hbf", "0" * 64), reqs)
    comp = ServeLoopCompiler(
        models={sl_model.model_id: sl_model},
        request_trace=trace,
        router=None,
        timing=RooflineTimingProvider(2250.0, 0.5),
        prefetch_depth=0,
    )
    with HbfSimExecutor(simulator_path=sim_bin, system_config_paths=[cfg_path], placement=placement) as ex:
        eng = ServeLoopEngine(
            models={sl_model.model_id: sl_model},
            request_trace=trace,
            compiler=comp,
            executor=ex,
            policy=SchedulerPolicy(
                max_batch_requests=max(16, batch),
                max_batch_tokens=max(16384, batch * ctx),
                prefill_chunk_tokens=max(16384, ctx),
            ),
        )
        res = eng.run()
    decode_batches = [b for b in res["batches"] if b["kind"] == "decode"]
    b_last = decode_batches[-1]
    pc = b_last["physical_completion"]
    delta = pc["device_delta"]
    elapsed_ns = float(pc["elapsed_ns"])
    hbm_bytes = float(delta["hbm"]["read_bytes"] + delta["hbm"]["write_bytes"])
    by_target = pc.get("by_target") or {}
    if "HBF_LOGICAL" in by_target:
        hbf_bytes = float(by_target["HBF_LOGICAL"]["bytes"])
    else:
        hbf_bytes = float(delta["hbf"].get("page_reads", 0) * 4096 + delta["hbf"].get("logical_write_bytes", 0))
    return {
        "step_ms": elapsed_ns / 1e6,
        "hbm_bytes": hbm_bytes,
        "hbf_bytes": hbf_bytes,
        "hbm_eff_gb_s": hbm_bytes / elapsed_ns,
        "hbf_eff_gb_s": hbf_bytes / elapsed_ns,
    }


def _run_one_case(args_tuple) -> dict:
    sim_bin_str, case_id, model_name, wbits, cfg_name, hbm_s, hbf_s, batch, ctx = args_tuple
    sim_bin = Path(sim_bin_str)
    cfg_path = SL_ROOT / "configs/systems" / cfg_name
    with tempfile.TemporaryDirectory(prefix=f"r14_{case_id}_") as td:
        tmpdir = Path(td)
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            sl_model = load_sl_model(model_name, wbits, tmpdir)
            sl_res = run_serveloop_weights_hbf(sim_bin, cfg_path, sl_model, batch=batch, ctx=ctx)
        finally:
            os.chdir(old_cwd)

    model = load_model({"preset": model_name, "weight_bits": wbits})
    geo, _ = geometry_for(model, "bf16")
    opts = SystemOptions(attach="replace", hbm_stacks=hbm_s, weights="hbf")
    clk = Clock(
        model, HBM4_GPU, geo, opts,
        read_ns=SL_HBF_READ_NS, banks=SL_HBF_BANKS_PER_STACK, stacks=hbf_s,
        layer_ns=SL_HBF_LAYER_NS, round_ns=SL_HBF_ROUND_NS,
    )
    step = clk.step([ctx] * batch, hbm_tokens=[ctx] * batch, stack_policy="striped")
    split = resolve_weight_split(model, "hbf")
    cap = check_hbm_capacity(
        model, HBM4_GPU, batch=batch, options=opts, hbf_stacks=hbf_s,
        hbm_kv_bytes=float(geo.stored_pages([ctx])[0]) * 4096 * batch,
    )
    our_ms = step.tpot_ns / 1e6
    our_hbf_bytes = split.decode_hbf_bytes
    our_hbf_gb_s = our_hbf_bytes / step.tpot_ns
    hbf_peak_gb_s = hbf_s * SL_HBF_BANKS_PER_STACK * 4096 / SL_HBF_READ_NS
    sl_hbf_util = sl_res["hbf_eff_gb_s"] / hbf_peak_gb_s
    our_hbf_util = our_hbf_gb_s / hbf_peak_gb_s

    step_err_pct = (our_ms - sl_res["step_ms"]) / sl_res["step_ms"] * 100.0
    bw_err_pct = (our_hbf_gb_s - sl_res["hbf_eff_gb_s"]) / sl_res["hbf_eff_gb_s"] * 100.0

    row = {
        "case": case_id,
        "model": f"{model_name}-w{wbits}",
        "config": cfg_name,
        "hbm_stacks": hbm_s,
        "hbf_stacks": hbf_s,
        "batch": batch,
        "ctx": ctx,
        "hbm_fits_weights_hbf": cap.fits,
        "sl_hbf_gb": round(sl_res["hbf_bytes"] / 1e9, 3),
        "our_hbf_gb": round(our_hbf_bytes / 1e9, 3),
        "sl_step_ms": round(sl_res["step_ms"], 3),
        "our_step_ms": round(our_ms, 3),
        "step_err_pct": round(step_err_pct, 2),
        "sl_hbf_gb_s": round(sl_res["hbf_eff_gb_s"], 1),
        "our_hbf_gb_s": round(our_hbf_gb_s, 1),
        "sl_hbf_util": round(sl_hbf_util, 3),
        "our_hbf_util": round(our_hbf_util, 3),
        "hbf_bw_err_pct": round(bw_err_pct, 2),
        "serveloop_commit": SL_COMMIT,
        "hbfsim_commit": HBFSIM_COMMIT,
    }
    print(
        f"[timing] {case_id:24s} SL={row['sl_step_ms']:7.3f} ms  Ours={row['our_step_ms']:7.3f} ms "
        f"(err {row['step_err_pct']:+6.2f}%)  HBF BW: SL={row['sl_hbf_gb_s']:6.1f} vs Ours={row['our_hbf_gb_s']:6.1f} GB/s "
        f"(err {row['hbf_bw_err_pct']:+6.2f}%)",
        flush=True,
    )
    return row


def run_timing_crosscheck(sim_bin: Path) -> list[dict]:
    cases = [
        # (case_id, model_name, weight_bits, cfg_name, hbm_stacks, hbf_stacks, batch, ctx)
        ("70b_w8_6hbm_2hbf_b1", "llama-3.1-70b", 8, "6hbm-2hbf.cfg", 6, 2, 1, 1024),
        ("70b_w8_4hbm_4hbf_b1", "llama-3.1-70b", 8, "4hbm-4hbf.cfg", 4, 4, 1, 1024),
        ("70b_w8_2hbm_6hbf_b4", "llama-3.1-70b", 8, "2hbm-6hbf.cfg", 2, 6, 4, 2048),
        ("70b_bf16_4hbm_4hbf_b1", "llama-3.1-70b", 16, "4hbm-4hbf.cfg", 4, 4, 1, 1024),
        ("8b_bf16_4hbm_4hbf_b4", "llama-3.1-8b", 16, "4hbm-4hbf.cfg", 4, 4, 4, 2048),
        ("8b_bf16_2hbm_6hbf_b4", "llama-3.1-8b", 16, "2hbm-6hbf.cfg", 2, 6, 4, 2048),
    ]
    tasks = [(str(sim_bin), *c) for c in cases]
    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(pool.map(_run_one_case, tasks))


def run_flint_and_analytic_checks() -> list[dict]:
    """Verify analytic refresh period and compare FLINT Fig. 14 lifetime orders of magnitude."""
    rows = []
    # 1. Exact analytic verification across (ppb, X, steps/s) with zero KV writes.
    m70 = load_model("llama-3.1-70b")
    geo70, _ = geometry_for(m70, "bf16")
    # 1-token input (< tpp=16) + hbm_decode -> 0 KV pages written to HBF.

    configs = [
        ("analytic_ocp_x1e5_50sps", 1024, 64, 16, 256, 1e5, 50.0, 1, 8, 512.0, 0.5),
        ("analytic_ocp_x1e6_50sps", 1024, 64, 16, 256, 1e6, 50.0, 1, 8, 512.0, 4.0),
        ("flint_b1_50toks_50sps", 512, 16, 32, 1024, 1e6, 50.0, 1, 8, 512.0, 1.0),
        ("flint_b16_50toks_3p125sps", 512, 16, 32, 1024, 1e6, 3.125, 16, 8, 512.0, 8.0),
    ]
    for cid, banks, dies, bpd, ppb, x, steps_s, batch, stacks, cap_gib, hours in configs:
        dev = Device(banks=banks, pages_per_block=ppb, capacity_gib=cap_gib, dies=dies, banks_per_die=bpd, host_channels=16)
        # This is a prescribed cadence to isolate refresh, not a throughput prediction.
        w_zero_kv = load_workload("long32k", concurrency=batch, input="fixed:1", output="fixed:500000", seed=1)
        clk = ConstantClock(tpot_ns=1e9 / steps_s, layers=m70.layers)
        sim = simulate(
            geo70, clk, w_zero_kv, dev,
            SimOptions(policy="hbm_decode", hours=hours, warmup_h=0.0, x=x, retention_s=0.0,
                       m5="off", stacks=stacks, weights="hbf", rd_slack=0.0),
            model=m70,
        )
        res = sim.result
        span_s = res["measured_h"] * 3600.0
        # A segment filled to fraction f_s takes f_s * ppb reads/step and moves f_s * P pages on refresh,
        # so total refreshed pages/s = sum(f_s^2) * P / T_full where T_full = X / (ppb * steps_s).
        f_sq = float(((sim.fill[sim.is_weight_seg] / sim.P) ** 2).sum())
        analytic_interval_s = x / (ppb * steps_s)
        # Simulated effective full-segment refresh interval from total refreshed weight pages:
        sim_refresh_pages = res["weight_refresh_gb_s"] * 1e9 * span_s / dev.page_bytes
        sim_interval_s = (f_sq * sim.P * span_s / sim_refresh_pages) if sim_refresh_pages > 0 else math.inf
        interval_err_pct = (sim_interval_s - analytic_interval_s) / analytic_interval_s * 100.0
        sim_block_pec_day = DAY / sim_interval_s if math.isfinite(sim_interval_s) else 0.0
        rows.append({
            "case": cid,
            "model": m70.name,
            "stacks": stacks,
            "banks_per_stack": banks,
            "ppb": ppb,
            "x": f"{x:.0e}",
            "batch": batch,
            "steps_per_s": steps_s,
            "clock": "fixed_cadence",
            "mean_batch": res["mean_batch"],
            "target_tok_per_s": round(steps_s * batch, 2),
            "tok_per_s": round(res["tokens_per_s"], 2),
            "kv_write_gb_s": res["kv_write_gb_s"],
            "analytic_interval_s": round(analytic_interval_s, 3),
            "sim_interval_s": round(sim_interval_s, 3),
            "interval_err_pct": round(interval_err_pct, 2),
            "block_pec_per_day": round(sim_block_pec_day, 2),
            "dev_avg_pec_per_day": round(res["avg_pec_per_day"], 2),
            "block_days_at_1e5": round(1e5 / sim_block_pec_day, 2),
            "block_years_at_1e6": round(1e6 / sim_block_pec_day / 365.0, 3),
            "block_years_at_1e7": round(1e7 / sim_block_pec_day / 365.0, 2),
            "dev_years_at_1e5": round(1e5 / res["avg_pec_per_day"] / 365.0, 3),
            "dev_years_at_1e6": round(1e6 / res["avg_pec_per_day"] / 365.0, 2),
        })
        print(
            f"[flint]  {cid:26s} T_an={analytic_interval_s:7.2f}s T_sim={sim_interval_s:7.2f}s "
            f"(err {interval_err_pct:+5.2f}%)  block@1e5={1e5/sim_block_pec_day:6.1f}d "
            f"block@1e6={1e6/sim_block_pec_day/365:5.2f}yr  dev_WL@1e5={1e5/res['avg_pec_per_day']/365:5.2f}yr"
        )
    return rows


def main():
    sim_bin = build_hbfsim()
    timing_rows = run_timing_crosscheck(sim_bin)
    flint_rows = run_flint_and_analytic_checks()

    OUT_TIMING_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TIMING_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()))
        w.writeheader()
        w.writerows(timing_rows)
    with OUT_FLINT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flint_rows[0].keys()))
        w.writeheader()
        w.writerows(flint_rows)

    max_step_err = max(abs(r["step_err_pct"]) for r in timing_rows)
    max_bw_err = max(abs(r["hbf_bw_err_pct"]) for r in timing_rows)
    max_int_err = max(abs(r["interval_err_pct"]) for r in flint_rows)
    print(f"\nSummary: max_step_err={max_step_err:.2f}%, max_hbf_bw_err={max_bw_err:.2f}%, max_refresh_interval_err={max_int_err:.2f}%")
    if max_step_err > 15.0 or max_bw_err > 15.0:
        raise SystemExit(f"Cross-check error exceeded 15% target: step={max_step_err:.2f}%, bw={max_bw_err:.2f}%")
    if max_int_err > 2.0:
        raise SystemExit(f"Analytic refresh interval error exceeded 2%: {max_int_err:.2f}%")


if __name__ == "__main__":
    main()
