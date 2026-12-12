#!/usr/bin/env python3
"""R13.5 cross-check: compare ext/system packaging clock against HBFSim + ServeLoop HBM4/link/multi-stack models.

Pins ServeLoop (hbf/serveloop.commit) and HBFSim (hbf/hbfsim.commit). Uses ServeLoop's unmodified
system profiles (``eight-stack-baseline.cfg``, ``6hbm-2hbf.cfg``, ``4hbm-4hbf.cfg``) with HBM4
(2,048 GB/s raw × 0.94 = 1,925 GB/s effective per stack, 48 GiB/stack) and HBF (256 planes/stack,
tR = 4,000 ns) across Llama-3.1-8B and Llama-3.1-70B BF16 dense-read configurations:

1. Native ServeLoop ``all-hbm`` scaling check (8 / 6 / 4 HBM4 stacks) vs our per-stack HBM model.
2. Weights-in-HBM + dense-KV-in-HBF under ``cascade`` (8+8, unconstrained and 1,536 GB/s shared link)
   and ``replace`` (6+2, 4+4), comparing per-step TPOT, HBM BW utilization, and HBF BW utilization.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from dataclasses import replace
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
from hbf.lifetime.geometry import geometry_for
from hbf.models import load_model

OUT_CSV = ROOT / "evidence/r13-5-serveloop-crosscheck.csv"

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

# ServeLoop's system profiles use 16 ch × 1 die × 16 planes = 256 planes/stack, tR = 4,000 ns.
SL_HBF_BANKS_PER_STACK = 256
SL_HBF_READ_NS = 4000
SL_HBF_ROUND_NS = 4000.0
SL_HBF_LAYER_NS = 1000.0  # small command/ECC pipeline overhead per layer


def make_bf16_serveloop_model(model_name: str, tmpdir: Path):
    """Build a BF16-weight ServeLoop ModelSpec matching hbf/configs/models.json."""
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
    from serveloop.catalog import load_model_any
    return load_model_any(out)


def run_serveloop_all_hbm(sim_bin: Path, cfg_path: Path, sl_model, *, batch: int, ctx: int) -> dict:
    """Run native ServeLoop + HBFSim ``all-hbm`` for 1 prefill + 2 decode steps; return steady decode step metrics."""
    from hbfsim_client.simulation_session import ResolvedSystemConfig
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

    sys_cfg = ResolvedSystemConfig.load([cfg_path]).resolve(sim_bin, enable_hbf=False)
    pspec = derive_placement(system=sys_cfg, models={sl_model.model_id: sl_model}, preset="all-hbm")
    placement = ServeLoopPlacement(
        spec=pspec,
        models={sl_model.model_id: sl_model},
        hbf_geometry=sys_cfg.hbf_geometry,
        hbm_stripe_bytes=hbm_stripe_bytes(sys_cfg),
    )
    reqs = tuple(RequestSpec(f"r{i}", 0.0, sl_model.model_id, ctx, 2, None) for i in range(batch))
    trace = RequestTrace(TraceProvenance("production_trace", "r13_5_all_hbm", "0" * 64), reqs)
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
            policy=SchedulerPolicy(max_batch_requests=max(16, batch), max_batch_tokens=65536, prefill_chunk_tokens=16384),
        )
        res = eng.run()
    decode_batches = [b for b in res["batches"] if b["kind"] == "decode"]
    b0 = decode_batches[-1]
    pc = b0["physical_completion"]
    hbm = pc["device_delta"]["hbm"]
    elapsed_ns = float(pc["elapsed_ns"])
    hbm_bytes = float(hbm["read_bytes"] + hbm["write_bytes"])
    return {
        "step_ms": elapsed_ns / 1e6,
        "hbm_bytes": hbm_bytes,
        "hbf_bytes": 0.0,
        "hbm_eff_gb_s": hbm_bytes / elapsed_ns,
        "hbf_eff_gb_s": 0.0,
    }


def run_hbfsim_hybrid_decode_step(
    sim_bin: Path,
    cfg_path: Path,
    model,
    geo,
    *,
    batch: int,
    ctx: int,
    hbm_stacks: int,
    hbf_stacks: int,
    shared_link_gb_s: float | None = None,
    tmpdir: Path,
) -> dict:
    """Execute one full-model dense decode step (weights in HBM4, KV in HBF) in HBFSim SimulationSession.

    Uses ServeLoop's unmodified HBM4 + HBF system config (plus optional base-die-link cap for
    cascade shared-link validation), submitting per-layer HBM weight reads, striped HBF KV page
    reads, and optional base-die-link transfers with serial per-layer barriers.
    """
    from hbfsim_client.simulation_session import ResolvedSystemConfig, SimulationSession
    from hbfsim_client.transaction_protocol import Transaction, TransactionBatch

    cfg_paths = [cfg_path]
    if shared_link_gb_s is not None:
        # Per-stack link BW so aggregate across hbf_stacks equals shared_link_gb_s.
        ov = tmpdir / f"link_{hbf_stacks}_{int(shared_link_gb_s)}.cfg"
        ov.write_text(f"base-die-link-read-bw={shared_link_gb_s / hbf_stacks:.6f}\n", encoding="utf-8")
        cfg_paths.append(ov)

    sys_cfg = ResolvedSystemConfig.load(cfg_paths).resolve(sim_bin, enable_hbf=True)
    # Per-layer dense KV pages across all B requests (BF16: 2 tensors × kv_heads × head_dim × 2 B / 4096).
    kv_pages_per_layer = int(round(float(geo.stored_pages([ctx])[0]) * batch / model.layers))
    # Cap initial pre-installed HBF logical pages to 1 layer's KV footprint (reused across layers in timing check).
    kv_pages_needed = max(kv_pages_per_layer, SL_HBF_BANKS_PER_STACK * hbf_stacks)

    # Layer linear weight bytes (BF16) and LM-head bytes.
    layer_pre_bytes = int(model.layer_pre_params(0) * model.weight_bytes)
    layer_post_bytes = int(model.layer_post_params(0) * model.weight_bytes)
    lm_head_bytes = int(model.vocab * model.hidden * model.weight_bytes)

    # Chunk HBM weight reads into 4 MiB requests (aligned to 4 KiB) to keep transaction count compact & realistic.
    hbm_chunk = 4 * 1024 * 1024
    # Chunk HBF KV reads into multi-page contiguous logical reads (128 KiB = 32 pages each), striped across stacks.
    hbf_chunk_pages = 64

    with SimulationSession(
        simulator_path=sim_bin,
        system_config=sys_cfg,
        enable_hbm=True,
        enable_hbf=True,
        hbm_capacity_bytes=sys_cfg.hbm_capacity_bytes,
        initial_hbf_logical_first_lpn=0,
        initial_hbf_logical_pages=kv_pages_needed + 4096,
    ) as sess:
        txs = []
        prev_barrier = None
        hbm_addr = 0
        seq_id = 0

        def add_hbm_reads(nbytes: int, deps: tuple[str, ...]) -> list[str]:
            nonlocal hbm_addr, seq_id
            ids = []
            rem = nbytes
            while rem > 0:
                sz = min(rem, hbm_chunk)
                sz_aligned = max(4096, (sz + 4095) // 4096 * 4096)
                tid = f"m{seq_id}"
                seq_id += 1
                txs.append(Transaction(
                    id=tid, target="HBM", op="R", addr=hbm_addr % (sys_cfg.hbm_capacity_bytes - sz_aligned),
                    bytes=sz_aligned, issue_ns=0.0, dependencies=deps,
                ))
                hbm_addr += sz_aligned
                ids.append(tid)
                rem -= sz
            return ids

        def add_hbf_kv_reads(npages: int, deps: tuple[str, ...]) -> list[str]:
            nonlocal seq_id
            ids = []
            lpn = 0
            rem = npages
            while rem > 0:
                cnt = min(rem, hbf_chunk_pages)
                tid = f"f{seq_id}"
                seq_id += 1
                txs.append(Transaction(
                    id=tid, target="HBF_LOGICAL", op="R", addr=lpn * 4096,
                    bytes=cnt * 4096, issue_ns=0.0, dependencies=deps,
                ))
                ids.append(tid)
                lpn += cnt
                rem -= cnt
            if shared_link_gb_s is not None:
                # Model aggregate cascade link floor across hbf_stacks using HBFSim's BaseDieLink per stack.
                per_st_bytes = int(math.ceil((npages * 4096) / hbf_stacks))
                link_ids = []
                for st in range(hbf_stacks):
                    lid = f"l{seq_id}"
                    seq_id += 1
                    txs.append(Transaction(
                        id=lid, target="D2D_HBF_TO_HBM", op="R", addr=0,
                        bytes=per_st_bytes, issue_ns=0.0, dependencies=deps, stack=st,
                    ))
                    link_ids.append(lid)
                ids.extend(link_ids)
            return ids

        # Simulate 4 representative layers and scale linearly to model.layers (all dense layers are identical).
        sample_layers = min(4, model.layers)
        for lyr in range(sample_layers):
            deps = (prev_barrier,) if prev_barrier else ()
            pre_ids = add_hbm_reads(layer_pre_bytes, deps)
            b_pre = f"bp{lyr}"
            txs.append(Transaction(id=b_pre, target="BARRIER", op=None, addr=0, bytes=0,
                                   issue_ns=0.0, dependencies=tuple(pre_ids)))
            kv_ids = add_hbf_kv_reads(kv_pages_per_layer, (b_pre,))
            b_kv = f"bk{lyr}"
            txs.append(Transaction(id=b_kv, target="BARRIER", op=None, addr=0, bytes=0,
                                   issue_ns=0.0, dependencies=tuple(kv_ids)))
            post_ids = add_hbm_reads(layer_post_bytes, (b_kv,))
            b_post = f"bo{lyr}"
            txs.append(Transaction(id=b_post, target="BARRIER", op=None, addr=0, bytes=0,
                                   issue_ns=0.0, dependencies=tuple(post_ids)))
            prev_barrier = b_post

        res_layers = sess.submit(TransactionBatch(
            batch_id=0, transactions=tuple(txs), frontier=(prev_barrier,), completions=False,
        ))
        layers_ns = float(res_layers["elapsed_ns"]) * (model.layers / sample_layers)
        dd_l = res_layers["device_delta"]
        hbm_l_bytes = float(dd_l["hbm"]["read_bytes"]) * (model.layers / sample_layers)
        hbf_l_bytes = float(dd_l["hbf"]["physical_read_bytes"]) * (model.layers / sample_layers)

        # LM head on HBM (SimulationSession uses batch_relative_ns, so issue_ns starts at 0.0)
        txs_lm = []
        rem = lm_head_bytes
        lm_ids = []
        while rem > 0:
            sz = min(rem, hbm_chunk)
            sz_aligned = max(4096, (sz + 4095) // 4096 * 4096)
            tid = f"lm{seq_id}"
            seq_id += 1
            txs_lm.append(Transaction(
                id=tid, target="HBM", op="R", addr=hbm_addr % (sys_cfg.hbm_capacity_bytes - sz_aligned),
                bytes=sz_aligned, issue_ns=0.0, dependencies=(),
            ))
            hbm_addr += sz_aligned
            lm_ids.append(tid)
            rem -= sz
        txs_lm.append(Transaction(id="blm", target="BARRIER", op=None, addr=0, bytes=0,
                                  issue_ns=0.0, dependencies=tuple(lm_ids)))
        res_lm = sess.submit(TransactionBatch(
            batch_id=1, transactions=tuple(txs_lm), frontier=("blm",), completions=False,
        ))
        lm_ns = float(res_lm["elapsed_ns"])
        hbm_lm_bytes = float(res_lm["device_delta"]["hbm"]["read_bytes"])

    total_ns = layers_ns + lm_ns
    hbm_bytes = hbm_l_bytes + hbm_lm_bytes
    hbf_bytes = hbf_l_bytes
    return {
        "step_ms": total_ns / 1e6,
        "hbm_bytes": hbm_bytes,
        "hbf_bytes": hbf_bytes,
        "hbm_eff_gb_s": hbm_bytes / total_ns,
        "hbf_eff_gb_s": hbf_bytes / total_ns,
    }


def run_our_clock(
    model,
    geo,
    *,
    batch: int,
    ctx: int,
    attach: str,
    hbm_stacks: int,
    hbf_stacks: int,
    shared_link_gb_s: float | None = None,
    all_hbm: bool = False,
) -> dict:
    opts = SystemOptions(
        overlap="serial",
        kv_consume="stream",
        timing="roofline",
        attach=attach,
        hbm_stacks=hbm_stacks if attach == "cascade" else None,
        shared_link_gb_s=shared_link_gb_s if attach == "cascade" else None,
    )
    # The built-in all-HBM reference uses the input GPU, even for replacement
    # packages. Select the physical reference GPU before evaluating that case.
    gpu = HBM4_GPU
    if all_hbm:
        gpu = gpu.with_hbm_stacks(hbm_stacks)
        opts = SystemOptions()
    clock = Clock(
        model, gpu, geo,
        options=opts,
        read_ns=SL_HBF_READ_NS,
        banks=SL_HBF_BANKS_PER_STACK,
        stacks=hbf_stacks,
        layer_ns=SL_HBF_LAYER_NS,
        round_ns=SL_HBF_ROUND_NS,
        kv_format="bf16",
        shared_link_gb_s=shared_link_gb_s if attach == "cascade" else None,
    )
    st = clock.step([ctx] * batch, stack_policy="striped")
    kv_bytes = float(geo.stored_pages([ctx])[0]) * 4096 * batch
    cap = check_hbm_capacity(
        model, gpu, batch=batch, options=opts, hbf_stacks=hbf_stacks,
        hbm_kv_bytes=kv_bytes if all_hbm else 0, strict=False,
    )
    # Decode reads all layer weights + LM head (not input embedding table).
    w_decode_bytes = float((model.total_params - model.vocab * model.hidden) * model.weight_bytes)
    if all_hbm:
        step_ns = st.hbm_tpot_ns
        hbm_bytes = w_decode_bytes + kv_bytes
        hbf_bytes = 0.0
    else:
        step_ns = st.tpot_ns
        hbm_bytes = w_decode_bytes
        hbf_bytes = kv_bytes
    eff_hbm_cap_bw = cap.effective_hbm_gb_s * HBM4_GPU.memory_eff
    eff_hbf_cap_bw = (
        min(shared_link_gb_s, hbf_stacks * SL_HBF_BANKS_PER_STACK * 4096 / SL_HBF_READ_NS)
        if shared_link_gb_s is not None
        else hbf_stacks * SL_HBF_BANKS_PER_STACK * 4096 / SL_HBF_READ_NS
    )
    return {
        "step_ms": step_ns / 1e6,
        "hbm_bytes": hbm_bytes,
        "hbf_bytes": hbf_bytes,
        "hbm_eff_gb_s": hbm_bytes / step_ns,
        "hbf_eff_gb_s": hbf_bytes / step_ns,
        "hbm_bw_util_pct": 100.0 * (hbm_bytes / step_ns) / eff_hbm_cap_bw if eff_hbm_cap_bw else 0.0,
        "hbf_bw_util_pct": 100.0 * (hbf_bytes / step_ns) / eff_hbf_cap_bw if eff_hbf_cap_bw else 0.0,
        "hbm_cap_bw_gb_s": eff_hbm_cap_bw,
        "hbf_cap_bw_gb_s": eff_hbf_cap_bw,
        "hbm_fits_hbm4": cap.fits,
    }


def checks_pass(rows, errors):
    """Apply the threshold before CSV rounding. Each point needs a feasible baseline."""
    identities = {(r["suite"], r["model"], r["hbm_stacks"], r["hbf_stacks"],
                   r["shared_link_gb_s"], r["batch"], r["context"]) for r in rows}
    return (len(identities) == len(rows) == len(errors) == 14
            and all(r["hbm_fits"] for r in rows)
            and all(math.isfinite(e) and abs(e) <= 15 for e in errors))


def main() -> int:
    sim_bin = build_hbfsim(target="hbfsim")
    rows = []
    errors = []

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        sl_models = {
            "llama-3.1-8b": make_bf16_serveloop_model("llama-3.1-8b", tmpdir),
            "llama-3.1-70b": make_bf16_serveloop_model("llama-3.1-70b", tmpdir),
        }

        # 1. Native ServeLoop all-hbm HBM4 stack scaling (8 / 6 / 4 stacks)
        for cfg_name, hbm_s, hbf_s, attach in (
            ("eight-stack-baseline.cfg", 8, 8, "cascade"),
            ("6hbm-2hbf.cfg", 6, 2, "replace"),
            ("4hbm-4hbf.cfg", 4, 4, "replace"),
        ):
            cfg_path = SL_ROOT / "configs/systems" / cfg_name
            for model_name, batch, ctx in (
                ("llama-3.1-8b", 4, 4096),
                ("llama-3.1-70b", 4, 4096),
            ):
                model = load_model(model_name)
                geo, _ = geometry_for(model, "bf16")
                sl = run_serveloop_all_hbm(sim_bin, cfg_path, sl_models[model_name], batch=batch, ctx=ctx)
                ours = run_our_clock(
                    model, geo, batch=batch, ctx=ctx,
                    attach=attach, hbm_stacks=hbm_s, hbf_stacks=hbf_s, all_hbm=True,
                )
                err_pct = 100.0 * (ours["step_ms"] - sl["step_ms"]) / sl["step_ms"]
                sl_hbm_util = 100.0 * sl["hbm_eff_gb_s"] / ours["hbm_cap_bw_gb_s"]
                row = {
                    "suite": "serveloop_all_hbm",
                    "model": model_name,
                    "attach": attach,
                    "hbm_stacks": hbm_s,
                    "hbf_stacks": hbf_s,
                    "shared_link_gb_s": "",
                    "batch": batch,
                    "context": ctx,
                    "ref_step_ms": round(sl["step_ms"], 3),
                    "our_step_ms": round(ours["step_ms"], 3),
                    "step_err_pct": round(err_pct, 2),
                    "ref_hbm_bw_util_pct": round(sl_hbm_util, 2),
                    "our_hbm_bw_util_pct": round(ours["hbm_bw_util_pct"], 2),
                    "ref_hbf_bw_util_pct": 0.0,
                    "our_hbf_bw_util_pct": 0.0,
                    "serveloop_commit": SL_COMMIT,
                    "hbfsim_commit": HBFSIM_COMMIT,
                }
                errors.append(abs(err_pct))
                row["hbm_fits"] = ours["hbm_fits_hbm4"]
                rows.append(row)
                print(
                    f"[all-hbm  ] {model_name:14s} {attach:7s} {hbm_s}HBM+{hbf_s}HBF B={batch} ctx={ctx} | "
                    f"ref={row['ref_step_ms']:6.3f} ms vs our={row['our_step_ms']:6.3f} ms ({row['step_err_pct']:+5.2f}%) | "
                    f"HBM util={row['ref_hbm_bw_util_pct']:5.1f}% vs {row['our_hbm_bw_util_pct']:5.1f}%",
                    flush=True,
                )

        # 2. Hybrid weights-in-HBM + dense-KV-in-HBF under cascade (8+8, 8+8 shared link) and replace (6+2, 4+4)
        hybrid_cases = (
            ("eight-stack-baseline.cfg", "cascade", 8, 8, None),
            ("eight-stack-baseline.cfg", "cascade", 8, 8, 1536.0),
            ("6hbm-2hbf.cfg", "replace", 6, 2, None),
            ("4hbm-4hbf.cfg", "replace", 4, 4, None),
        )
        for cfg_name, attach, hbm_s, hbf_s, link_cap in hybrid_cases:
            cfg_path = SL_ROOT / "configs/systems" / cfg_name
            for model_name, batch, ctx in (
                ("llama-3.1-8b", 8, 8192),
                ("llama-3.1-70b", 8, 8192),
            ):
                model = load_model(model_name)
                geo, _ = geometry_for(model, "bf16")
                ref = run_hbfsim_hybrid_decode_step(
                    sim_bin, cfg_path, model, geo,
                    batch=batch, ctx=ctx, hbm_stacks=hbm_s, hbf_stacks=hbf_s,
                    shared_link_gb_s=link_cap, tmpdir=tmpdir,
                )
                ours = run_our_clock(
                    model, geo, batch=batch, ctx=ctx,
                    attach=attach, hbm_stacks=hbm_s, hbf_stacks=hbf_s,
                    shared_link_gb_s=link_cap, all_hbm=False,
                )
                err_pct = 100.0 * (ours["step_ms"] - ref["step_ms"]) / ref["step_ms"]
                ref_hbm_util = 100.0 * ref["hbm_eff_gb_s"] / ours["hbm_cap_bw_gb_s"]
                ref_hbf_util = 100.0 * ref["hbf_eff_gb_s"] / ours["hbf_cap_bw_gb_s"]
                row = {
                    "suite": "hbfsim_hybrid_kv_hbf",
                    "model": model_name,
                    "attach": attach,
                    "hbm_stacks": hbm_s,
                    "hbf_stacks": hbf_s,
                    "shared_link_gb_s": link_cap if link_cap is not None else "",
                    "batch": batch,
                    "context": ctx,
                    "ref_step_ms": round(ref["step_ms"], 3),
                    "our_step_ms": round(ours["step_ms"], 3),
                    "step_err_pct": round(err_pct, 2),
                    "ref_hbm_bw_util_pct": round(ref_hbm_util, 2),
                    "our_hbm_bw_util_pct": round(ours["hbm_bw_util_pct"], 2),
                    "ref_hbf_bw_util_pct": round(ref_hbf_util, 2),
                    "our_hbf_bw_util_pct": round(ours["hbf_bw_util_pct"], 2),
                    "serveloop_commit": SL_COMMIT,
                    "hbfsim_commit": HBFSIM_COMMIT,
                }
                errors.append(abs(err_pct))
                row["hbm_fits"] = ours["hbm_fits_hbm4"]
                rows.append(row)
                link_s = f"link={int(link_cap)}" if link_cap else "nolink"
                print(
                    f"[kv-in-hbf] {model_name:14s} {attach:7s} {hbm_s}HBM+{hbf_s}HBF {link_s:9s} B={batch} ctx={ctx} | "
                    f"ref={row['ref_step_ms']:6.3f} ms vs our={row['our_step_ms']:6.3f} ms ({row['step_err_pct']:+5.2f}%) | "
                    f"HBM={row['ref_hbm_bw_util_pct']:4.1f}%/{row['our_hbm_bw_util_pct']:4.1f}% "
                    f"HBF={row['ref_hbf_bw_util_pct']:4.1f}%/{row['our_hbf_bw_util_pct']:4.1f}%",
                    flush=True,
                )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)")
    max_err = max(errors, default=math.inf)
    print(f"Max absolute step-time error across all {len(rows)} cases: {max_err:.2f}% (target <= 15%)")
    return 0 if checks_pass(rows, errors) else 1


if __name__ == "__main__":
    raise SystemExit(main())
