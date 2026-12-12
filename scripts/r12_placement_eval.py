#!/usr/bin/env python3
"""Reproduce the paired R12 placement, reclaim, prefix, and prefill comparisons."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hbf.device.config import load
from hbf.ext.system.clock import Clock
from hbf.ext.system.evaluate import SystemOptions
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout
from hbf.frontend.kv.tensors import Shape
from hbf.verify.timeline import build_timeline
from hbf.frontend.trace.requests import Workload, load_requests, scripted, workload_from_requests
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import GIB, Device, Geometry, geometry_for
from hbf.lifetime.interference import interference_arrival_process
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import load_model
from r11_multistack_eval import MAX_REQUESTS, RETAIN_S, ensure_mooncake, scale_records


LIFETIME_METRICS = (
    "completed", "stalls", "peak_resident_gib", "free_segments_min", "wa", "erase_amp",
    "compaction_events", "compaction_gb_s", "evicted_gb", "prefix_blocks_hit", "prefix_blocks_miss",
    "prefix_write_gb", "cross_stack_read_gb", "avg_pec_per_day", "stack_pec_max_over_min", "tpot_p90_ms",
)


def lifetime_row(item, case, geo, workload, clock, capacity_gib, hours, *, normalize=False, **options):
    device = Device(topology="ocp", capacity_gib=capacity_gib, pages_per_block=256)
    opts = SimOptions(**({"x": 1e9, "hours": hours, "warmup_h": 0.0} | options))
    sim = simulate(geo, clock, workload, device, opts)
    result = sim.result
    row = {
        "item": item, "case": case, "stacks": opts.stacks, "capacity_gib_per_stack": capacity_gib,
        "horizon_s": hours * 3600.0, "warmup_s": opts.warmup_h * 3600,
        "measured_s": result["measured_h"] * 3600,
        "final_resident_gib": float(sim.live.sum()) * device.page_bytes / GIB,
    } | {key: result[key] for key in LIFETIME_METRICS}
    if normalize:
        row.update(output_tokens=round(result["tokens_per_s"] * result["measured_h"] * 3600),
                   compaction_kib_per_output_token=result["compaction_gb_s"] * 1e9 / 1024 / result["tokens_per_s"],
                   pe_per_million_output_tokens=result["pe_per_mtok"])
    return row


def placement_and_reclaim(geo):
    clock_10ms = ConstantClock(10e6, layers=geo.layers)
    clock_20ms = ConstantClock(20e6, layers=geo.layers)

    workload = Workload(input="fixed:4096", output="fixed:64", concurrency=8, arrival="closed")
    for placement in ("striped", "per_request"):
        for policy in ("packed", "dedicated"):
            yield lifetime_row("R12.1", f"{placement}_{policy}", geo, workload, clock_20ms, 64, 0.05,
                               stacks=4, stack_policy=placement, policy=policy, x=1e5)

    workload = scripted([
        {"arrival": i * 0.3, "input": 4096, "output": 1200 if i % 5 == 0 else 16}
        for i in range(100)
    ], max_batch=32)
    for bucket in ("none", "output_len", "start_time"):
        yield lifetime_row("R12.2", bucket, geo, workload, clock_10ms, 8, 46 / 3600, normalize=True,
                           quantum_s=0.1, lifetime_bucket=bucket, lifetime_bucket_bounds=(64, 512),
                           lifetime_bucket_count=4, lifetime_bucket_window_s=1.0)

    workload = Workload(input="fixed:8192", output="fixed:128", concurrency=20, arrival="closed")
    for cap in (False, True):
        yield lifetime_row("R12.3", f"admission_cap_{str(cap).lower()}", geo, workload, clock_20ms, 16, 0.02,
                           low_watermark=4, admission_cap=cap)

    workload = scripted([
        {"arrival": i * 0.25, "input": 2048 + 512 * (i % 3), "output": 450 if i % 5 == 0 else 24,
         "prefix": i % 8, "prefix_tokens": 4096}
        for i in range(160)
    ], prefix_groups=8, prefix_tokens=4096, retain_s=40.0, max_batch=32)
    yield lifetime_row("R12.3", "legacy_watermark", geo, workload, clock_10ms, 8, 50 / 3600,
                       normalize=True, quantum_s=0.1)
    yield lifetime_row("R12.3", "evict75_compact90", geo, workload, clock_10ms, 8, 50 / 3600,
                       normalize=True, quantum_s=0.1, evict_watermark=0.75, compact_watermark=0.90)


def prefix_controls(model, geo, mooncake):
    clock = ConstantClock(10e6, layers=geo.layers)
    chains = [(10, 20, 30, 40), (10, 20, 99, 40), (10, 20, 30, 50)]
    workload = scripted([
        {"arrival": i * 0.5, "input": 512, "output": 16, "prefix": i, "prefix_tokens": 2048, "prefix_hashes": chain}
        for i, chain in enumerate(chains)
    ], prefix_groups=3, prefix_tokens=2048, retain_s=60.0)
    for mode in ("group", "block"):
        yield lifetime_row("R12.4", f"cache_{mode}", geo, workload, clock, 64, 0.01, prefix_mode=mode)

    workload = scripted([{"arrival": 0.0, "input": 1024, "output": 512}], retain_s=600.0)
    for mode in ("none", "prompt", "all"):
        row = lifetime_row("R12.4", f"retain_{mode}", geo, workload, clock, 64, 0.01, retain_kv=mode)
        row["retained_kv_mib"] = row["final_resident_gib"] * 1024
        yield row

    cfg = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
    shape = Shape(2, 4, 128, 2048)
    requests = tuple(BatchRequest(2048, 0) for _ in range(4))
    for scope in ("stack", "global"):
        spec = BatchSpec(requests, allocation="packed", stack_policy="per_request",
                         prefix_tokens=1024, prefix_groups=1, prefix_scope=scope)
        snapshot = PageTableLayout(cfg, shape, spec).snapshot
        yield {"item": "R12.4", "case": f"snapshot_{scope}", "stacks": cfg.stacks,
               "prefix_write_gb": snapshot.prefix_pages * cfg.page_bytes / 1e9,
               "cross_stack_read_gb": snapshot.cross_stack_prefix_pages * cfg.page_bytes / 1e9}

    records = load_requests(mooncake, fmt="mooncake", prefix_mode="conversation", max_requests=MAX_REQUESTS)
    workload = workload_from_requests(scale_records(records, 0.5), name="mooncake_0.5x",
                                      retain_s=RETAIN_S, loop=True, max_batch=512)
    gpu = load_gpu("b200")
    device = Device(topology="ocp", capacity_gib=512.0, pages_per_block=256)
    clock = Clock(model, gpu, geo, options=SystemOptions(overlap="serial", kv_consume="stream"),
                  read_ns=4096, banks=device.banks, stacks=4, kv_format="bf16", ucie_grade=2,
                  host_channels=device.effective_host_channels)
    for scope in ("stack", "global"):
        yield lifetime_row("R12.4", f"mooncake_{scope}", geo, workload, clock, 512, 0.5,
                           x=1e6, warmup_h=0.1, quantum_s=0.05, stacks=4, slots=256,
                           stack_policy="per_request", stack_assign="least_loaded", prefix_scope=scope)


def prefill_controls():
    cfg = load("16x64", channels=1, chips=1, dies=1, planes=16, blocks_per_plane=32,
               pages_per_block=64, aggregate_gb_s=64, plane_rule="independent",
               coalesce_ns=None, read_plane_ns=None)
    geo = Geometry(2, 2, parse_format("bf16", 128).tensors, cfg.page_bytes)
    workload = scripted([
        {"arrival": i * 0.025, "input": 4096, "output": 16} for i in range(4)
    ], max_batch=8)
    steps, step_s = 64, 0.002
    for mode, options in (
        ("colocated", {"prefill_rate": 256_000}),
        ("disaggregated", {"prefill_transfer_gb_s": 2.097152}),
    ):
        _, stats = build_timeline(cfg, geo, workload, steps=steps, step_s=step_s,
                                  align="none", prefill_mode=mode, **options)
        m5 = interference_arrival_process(
            stats["prefill_events"], stats["duration_s"], step_s,
            {"layers": geo.layers, "gap_ns": 500_000, "wave_banks": cfg.units},
            "gaps", 100_000, 1_000_000, dies=1, banks_per_die=cfg.units, bg_programs_per_step=48,
        )
        yield {"item": "R12.5", "case": mode, "horizon_s": stats["duration_s"],
               "warmup_s": 0, "measured_s": stats["duration_s"],
               "completed": stats["completed"], "trace_prefill_pages": stats["programs_by_cause"]["prefill"],
               "prefill_duration_ms": (stats["prefill_events"][0][1] - stats["prefill_events"][0][0]) * 1e3,
               "step_ms": step_s * 1e3} | m5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mooncake", type=Path, help="Mooncake conversation_trace.jsonl, defaults to the R11 cache")
    parser.add_argument("--out", type=Path, default=ROOT / "evidence/r12-placement-eval.csv")
    args = parser.parse_args()
    mooncake = args.mooncake if args.mooncake is not None else ensure_mooncake()
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    rows = []
    for group in (placement_and_reclaim(geo), prefix_controls(model, geo, mooncake), prefill_controls()):
        for row in group:
            print(f"{row['item']} {row['case']}", flush=True)
            rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: f"{value:.10g}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
