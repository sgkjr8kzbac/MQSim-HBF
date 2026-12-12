#!/usr/bin/env python3
"""R11.6 small experiment: Mooncake multi-stack placement comparison (N = 2 / 4 / 8).

Compares ``striped``, ``per_request (least_loaded)``, and ``per_request (hash)`` on B200 + OCP HBF
(Llama-3.1-8B BF16, 512 GiB/stack, M5=gaps), reporting TPOT distribution (mean/P50/P90/P99),
stack load imbalance, fraction of running requests affected by write-read interference, and P/E.

Uses the first 3,600 requests of Mooncake ``conversation_trace.jsonl`` (1,182 s, 3.05 req/s).
Primary comparison runs at 0.5x arrival rate (1.52 req/s, below the saturation knee for all
N in {2, 4, 8}) with quantum_s=0.05 s so individual write/flush waves resolve per stack.
All placement strategies run on the exact same unmodified Mooncake workload: ``import_mooncake_jsonl``
passes conversation ``session_id`` and shared ``prefix_id`` separately, so ``stack_hash_key='session'``
hashes multi-turn conversations by session ID and single-turn requests by request ID while retaining
their 512-token shared system prompt (``prefix_id=0``); ``stack_hash_key='prefix'`` is also reported
at N=4 as a contrast showing wear imbalance from hashing on the universal system prompt.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hbf.ext.system.clock import Clock
from hbf.ext.system.evaluate import SystemOptions
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.trace.requests import load_requests, workload_from_requests
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import load_model

MOONCAKE_JSONL = ROOT / ".build/traces/mooncake/conversation_trace.jsonl"
OUT_CSV = ROOT / "evidence/r11-multistack-eval.csv"

MAX_REQUESTS = 3600
RETAIN_S = 300.0
HOURS = 0.5
WARMUP_H = 0.1


def ensure_mooncake() -> Path:
    if not MOONCAKE_JSONL.is_file():
        subprocess.check_call(["bash", str(ROOT / "scripts/download_mooncake.sh")])
    return MOONCAKE_JSONL


def scale_records(recs, rate_scale: float):
    """Scale arrival timestamps by ``1 / rate_scale`` without modifying prefix or session metadata."""
    t0 = recs[0].arrival_s
    return [replace(r, arrival_s=(r.arrival_s - t0) / rate_scale) for r in recs]


def run_case(
    workload,
    model,
    gpu,
    geo,
    *,
    regime: str,
    stacks: int,
    stack_policy: str,
    stack_assign: str,
    stack_hash_key: str = "session",
    x: float,
    ucie_grade: int | None = 2,
    shared_link_gb_s: float | None = None,
    label: str = "",
) -> dict:
    dev = Device(topology="ocp", capacity_gib=512.0, pages_per_block=256)
    clock = Clock(
        model, gpu, geo,
        options=SystemOptions(overlap="serial", kv_consume="stream"),
        read_ns=4096, banks=dev.banks, stacks=stacks,
        kv_format="bf16", ucie_grade=ucie_grade, host_channels=dev.effective_host_channels,
        shared_link_gb_s=shared_link_gb_s,
    )
    opts = SimOptions(
        policy="packed", x=x, hours=HOURS, warmup_h=WARMUP_H,
        quantum_s=0.05, report_s=60.0, prefill="disaggregated",
        m5="gaps", block_unit="die",
        slots=64 * stacks, stacks=stacks,
        stack_policy=stack_policy, stack_assign=stack_assign,
        stack_hash_key=stack_hash_key,
    )
    sim = simulate(geo, clock, workload, dev, opts, model=model, gpu=gpu)
    r = sim.result
    return {
        "regime": regime,
        "horizon_s": opts.hours * 3600,
        "warmup_s": opts.warmup_h * 3600,
        "measured_s": r["measured_h"] * 3600,
        "case": label or f"{regime}_N{stacks}_{stack_policy}_{stack_assign}",
        "stacks": stacks,
        "stack_policy": stack_policy,
        "stack_assign": stack_assign if stack_policy == "per_request" else "-",
        "stack_hash_key": stack_hash_key if (stack_policy == "per_request" and stack_assign == "hash") else "-",
        "x": f"{x:.0e}",
        "ucie_grade": ucie_grade if ucie_grade is not None else "",
        "shared_link_gb_s": shared_link_gb_s if shared_link_gb_s is not None else "",
        "mean_batch": round(r["mean_batch"], 2),
        "completed": r["completed"],
        "stalls": r["stalls"],
        "mean_tpot_ms": round(r["mean_tpot_ms"], 3),
        "tpot_m5_die_ms": round(r["tpot_m5_die_ms"], 3),
        "tpot_m5_bank_ms": round(r["tpot_m5_bank_ms"], 3),
        "tpot_p50_ms": round(r["tpot_p50_ms"], 3),
        "tpot_p90_ms": round(r["tpot_p90_ms"], 3),
        "tpot_p99_ms": round(r["tpot_p99_ms"], 3),
        "stack_imbalance_mean": round(r["stack_imbalance_mean"], 4),
        "stack_imbalance_p90": round(r["stack_imbalance_p90"], 4),
        "m5_affected_req_frac": round(r["m5_affected_req_frac"], 4),
        "m5_affected_when_writing": round(r["m5_affected_when_writing"], 4),
        "kv_write_gb_s": round(r["kv_write_gb_s"], 3),
        "refresh_to_kv": round(r["refresh_to_kv"], 4),
        "avg_pec_per_day": round(r["avg_pec_per_day"], 3),
        "max_pec_per_day": round(r["max_pec_per_day"], 3),
        "stack_pec_max_over_min": round(r["stack_pec_max_over_min"], 4),
    }


def main() -> int:
    path = ensure_mooncake()
    raw_recs = load_requests(path, fmt="mooncake", prefix_mode="conversation", max_requests=MAX_REQUESTS)

    # Primary unsaturated workload (0.5x rate = 1.52 req/s): identical workload across all placement modes.
    w_unsat = workload_from_requests(
        scale_records(raw_recs, 0.5), name="mooncake_0.5x", retain_s=RETAIN_S, loop=True, max_batch=512,
    )
    # Full 1.0x rate (3.05 req/s) for N=4 / N=8 high-load & daisy-chain shared-link contrast.
    w_full = workload_from_requests(
        scale_records(raw_recs, 1.0), name="mooncake_1.0x", retain_s=RETAIN_S, loop=True, max_batch=512,
    )

    model = load_model("llama-3.1-8b")
    gpu = load_gpu("b200")
    geo, _ = geometry_for(model, "bf16")

    rows = []
    # 1. Primary below-knee sweep: N = 2 / 4 / 8, X = 1e6 and 1e5, 3 placement modes on identical workload.
    for x in (1e6, 1e5):
        for n in (2, 4, 8):
            for pol, assign, hkey, tag in (
                ("striped", "least_loaded", "session", "striped"),
                ("per_request", "least_loaded", "session", "per_req_least"),
                ("per_request", "hash", "session", "per_req_session_hash"),
            ):
                row = run_case(
                    w_unsat, model, gpu, geo, regime="0.5x_unsat",
                    stacks=n, stack_policy=pol, stack_assign=assign, stack_hash_key=hkey,
                    x=x, label=f"0.5x_N{n}_{tag}",
                )
                rows.append(row)
                print(
                    f"[{row['regime']:10s}] X={row['x']} N={n} {tag:20s} | "
                    f"B={row['mean_batch']:5.1f} | TPOT P50/P90/P99={row['tpot_p50_ms']:5.1f}/{row['tpot_p90_ms']:5.1f}/{row['tpot_p99_ms']:5.1f} ms | "
                    f"imb={row['stack_imbalance_mean']:.2f}/{row['stack_imbalance_p90']:.2f} | "
                    f"m5_aff(all/wr)={row['m5_affected_req_frac']:.2f}/{row['m5_affected_when_writing']:.2f} | "
                    f"PEC/d={row['avg_pec_per_day']:5.1f} (max/min={row['stack_pec_max_over_min']:.2f})",
                    flush=True,
                )

    # 2. Diagnostic contrasts:
    # (a) Prefix-ID hash (where 48.7% single-turn prefix_id=0 pile onto 1 stack) at N=4, same workload.
    for label, wl, n, pol, assign, hkey, shared in (
        ("0.5x_N4_prefix_hash", w_unsat, 4, "per_request", "hash", "prefix", None),
        ("1.0x_N4_striped", w_full, 4, "striped", "least_loaded", "session", None),
        ("1.0x_N4_per_req_least", w_full, 4, "per_request", "least_loaded", "session", None),
        ("1.0x_N8_striped", w_full, 8, "striped", "least_loaded", "session", None),
        ("1.0x_N8_per_req_least", w_full, 8, "per_request", "least_loaded", "session", None),
        ("1.0x_N8_striped_shared1536", w_full, 8, "striped", "least_loaded", "session", 1536.0),
        ("0.5x_N8_striped_shared1536", w_unsat, 8, "striped", "least_loaded", "session", 1536.0),
    ):
        reg = "diag_1.0x" if label.startswith("1.0x") else "diag_0.5x"
        row = run_case(
            wl, model, gpu, geo, regime=reg,
            stacks=n, stack_policy=pol, stack_assign=assign, stack_hash_key=hkey, x=1e6,
            shared_link_gb_s=shared, label=label,
        )
        rows.append(row)
        print(
            f"[{row['regime']:10s}] X={row['x']} N={n} {label:26s} | "
            f"B={row['mean_batch']:5.1f} | TPOT P50/P90/P99={row['tpot_p50_ms']:5.1f}/{row['tpot_p90_ms']:5.1f}/{row['tpot_p99_ms']:5.1f} ms | "
            f"imb={row['stack_imbalance_mean']:.2f}/{row['stack_imbalance_p90']:.2f} | "
            f"m5_aff(all/wr)={row['m5_affected_req_frac']:.2f}/{row['m5_affected_when_writing']:.2f} | "
            f"PEC/d={row['avg_pec_per_day']:5.1f} (max/min={row['stack_pec_max_over_min']:.2f})",
            flush=True,
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
