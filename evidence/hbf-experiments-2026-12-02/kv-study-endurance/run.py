"""Matched Mooncake workload segment-level endurance experiment, one TP8 GPU rank."""
import argparse
import csv
from dataclasses import asdict, replace
from hashlib import file_digest
import os
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(os.environ.get("HBF_REPO", Path(__file__).resolve().parents[3])).resolve()
TRACE = ROOT / ".build/traces/mooncake/conversation_trace.jsonl"
sys.path.insert(0, str(ROOT))

from hbf.frontend.trace.requests import import_mooncake_jsonl, summarize_requests, workload_from_requests
from hbf.frontend.weights import resolve_weight_split
from hbf.lifetime.clock import StepClock, StepTime
from hbf.lifetime.geometry import Device
from hbf.lifetime.geometry import DAY, GIB, geometry_for
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import ModelSpec
from hbf.registry import ensure_loaded


class FixedCadence(StepClock):
    """Inject the same decode cadence for matched-workload wear measurement."""

    stacks = 4

    def __init__(self, layers, step_s):
        self.layers = layers
        self.step_ns = step_s * 1e9
        self.gaps = (self.step_ns / layers,) * layers

    def describe(self):
        return dict(clock="fixed_cadence", step_ns=self.step_ns)

    def step(self, contexts, partitions=None, partition_banks=None, hbm_tokens=None,
             *, req_stacks=None, stack_policy=None, read_placement=None):
        return StepTime(self.step_ns, self.step_ns, self.step_ns, 0, self.gaps, 0, 0, len(contexts))


FORMATS = {
    "bf16": "bf16",
    "fp8": "fp8",
    # 4-bit K,V plus fp16 groups' scale and zero points consolidated per page
    "int4": "int4:group=128,fused=1",
    "int2": "int2:group=128,fused=1",
}
LIFE_THRESHOLDS = (1e4, 1e5, 1e6)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--formats", default="bf16,fp8,int4")
    parser.add_argument("--rates", type=str, default="1,4")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--trace-start-s", type=float, default=0.0)
    parser.add_argument("--trace-duration-s", type=float)
    parser.add_argument("--rd-threshold", type=float, default=1e6)
    parser.add_argument("--retention-s", type=float, default=86400)
    parser.add_argument("--read-share", type=float, default=1.0)
    parser.add_argument("--prefix-mode", choices=("none", "conversation"), default="none")
    parser.add_argument("--retain-s", type=float, default=300.0)
    parser.add_argument("--step-ms", type=float, default=100.0)
    parser.add_argument("--drain-s", type=float, default=240.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--capacity-gib", type=float, default=Device.capacity_gib,
                        help="Usable GiB per HBF stack (default: %(default)s)")
    parser.add_argument("--weights", type=int, default=36)
    parser.add_argument("--slots", type=int, default=768)
    parser.add_argument("--wear", choices=("none", "dynamic", "remap", "ideal"), default="dynamic")
    args = parser.parse_args()
    if args.repeat < 1 or args.drain_s < 0 or args.step_ms <= 0:
        parser.error("require positive repeat, step-ms and non-negative drain-s")
    if not set(args.formats.split(",")) <= FORMATS.keys():
        parser.error(f"choose formats from {list(FORMATS)}")
    rates = [float(rate) for rate in args.rates.split(",")]
    if any(not np.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error("rates must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=True)
    ensure_loaded()

    model = ModelSpec(
        name="llama-3.1-405b-tp8-rank", layers=126, hidden=16384, q_heads=16,
        kv_heads=1, head_dim=128, intermediate=6656, vocab=16032,
        source="Meta Llama-3.1-405B, one TP8 rank; full BF16 weights and KV sharded",
    )
    weights = {"weights": "split", "weight_hbf_layers": args.weights} if args.weights else {}
    split = resolve_weight_split(model, **weights)
    dev = Device(topology="ocp-16x64", pages_per_block=256, capacity_gib=args.capacity_gib)
    trace = args.trace.resolve()
    records = import_mooncake_jsonl(
        trace, max_requests=args.max_requests, prefix_mode=args.prefix_mode,
        start_s=args.trace_start_s, duration_s=args.trace_duration_s,
    )
    assert all(r.prompt_tokens + r.output_tokens <= 131072 for r in records)
    trace_summary = summarize_requests(records)
    with trace.open("rb") as source:
        sha256 = file_digest(source, "sha256").hexdigest()
    fixed = FixedCadence(model.layers, args.step_ms / 1e3)
    metadata = dict(
        model=asdict(model), trace=str(trace), trace_sha256=sha256,
        trace_summary=trace_summary, device=asdict(dev), clock=fixed.describe(),
        options={key: value for key, value in vars(args).items() if key not in ("output", "trace")},
        weight_hbf_gb=split.total_hbf_bytes / 1e9, weight_hbm_gb=split.total_hbm_bytes / 1e9,
        kv_only_study=True, hbf_stacks_per_gpu=4, hbm_stacks_per_gpu=4, tp_gpus=8,
    )
    (args.output / "meta.json").write_text(json.dumps(metadata, indent=2))
    token_count = sum(record.output_tokens for record in records)
    summary = []
    for rate in rates:
        shifted = [replace(record, arrival_s=record.arrival_s / rate) for record in records]
        arrival_s = shifted[-1].arrival_s
        # Repeat complete request windows without inserting a drain between windows.
        # Only the final window drains, so each scenario serves exactly the same total work.
        period_s = arrival_s + 0.1
        replay = (shifted if args.repeat == 1 else [
            replace(request, arrival_s=request.arrival_s + cycle * period_s)
            for cycle in range(args.repeat)
            for request in shifted
        ])
        observation_s = replay[-1].arrival_s + args.drain_s
        wl = workload_from_requests(
            replay, name=trace.stem,
            retain_s=args.retain_s if args.prefix_mode != "none" else 0,
            max_batch=args.slots, loop=False,
        )
        expected = len(records) * args.repeat
        options = SimOptions(
            hours=observation_s / 3600, warmup_h=0, quantum_s=1,
            report_s=10, m5="off", stack_policy="striped", stacks=4,
            policy="packed", prefix_scope="global", x=args.rd_threshold,
            retention_s=args.retention_s, share=args.read_share,
            pe_limits=LIFE_THRESHOLDS, slots=args.slots, wear=args.wear, **weights,
        )
        for label in args.formats.split(","):
            path = args.output / f"{label}-{rate:g}x"
            path.mkdir(exist_ok=True)
            geo, fmt = geometry_for(model, FORMATS[label], dev.page_bytes)
            print(f"START format={label} rate={rate:g} requests={expected} tokens={token_count * args.repeat} "
                  f"simulated_s={observation_s:.1f}", flush=True)
            sim = simulate(geo, fixed, wl, dev, options, model=model)
            result = sim.result
            assert result["completed"] == expected, (result["completed"], expected)
            span_s = result["measured_h"] * 3600
            n_token = round(result["tokens_per_s"] * span_s)
            assert n_token == token_count * args.repeat, (n_token, token_count * args.repeat)
            arrival_s_total = replay[-1].arrival_s
            host_tb = result["kv_write_gb_s"] * span_s / 1000
            result.update(
                trace_sha256=sha256, host_tb_per_day=host_tb * DAY / span_s,
                host_tb_per_arrival_day=host_tb * DAY / arrival_s_total if arrival_s_total > 0 else None,
                format=label, tensor_desc=fmt.name, format_note="; ".join(fmt.notes), tokens_per_page=geo.tpp,
                arrival_scale=rate, requests_total=expected,
                tokens_total=n_token, input_tokens_total=sum(r.prompt_tokens for r in records) * args.repeat,
                arrival_window_s=replay[-1].arrival_s, observation_s=span_s,
                mean_active_request_rate=expected / arrival_s_total if arrival_s_total > 0 else None,
                token_bytes=geo.hbf_token_bytes, weight_hbf_gb=split.total_hbf_bytes / 1e9,
                weight_hbm_gb=split.total_hbm_bytes / 1e9,
                kv_padded_bytes_per_token=sum(dev.page_bytes / tpp for tpp in geo.tpp) * geo.layers * geo.heads,
                peak_queued=max(x["queued"] for x in sim.timeseries),
                peak_running=max(x["running"] for x in sim.timeseries),
                pe_p95_day=float(np.percentile(sim.pec, 95)) * DAY / span_s,
                pe_p99_day=float(np.percentile(sim.pec, 99)) * DAY / span_s,
                blocks_hottest_pe=int(sim.pec.max()),
                segment_pct_erased=float(np.count_nonzero(sim.pec) / len(sim.pec) * 100),
                host_tb=host_tb,
                nand_tb=result["program_gb_s"] * span_s / 1000,
                host_mb_per_output_token=result["kv_write_gb_s"] * span_s * 1000 / n_token,
                nand_mb_per_output_token=result["program_gb_s"] * span_s * 1000 / n_token,
            )
            for n in LIFE_THRESHOLDS:
                tag = f"{n:.0e}"
                # observed short-window erase rates and a separately labelled ideal uniform-write-volume proxy
                result[f"years_mean_pe@{tag}"] = n / result["avg_pec_per_day"] / 365 if result["avg_pec_per_day"] else None
                result[f"years_hottest_pe@{tag}"] = n / result["max_pec_per_day"] / 365 if result["max_pec_per_day"] else None
                raw_rate = result["program_gb_s"] * 1e9 * DAY / (dev.capacity_gib * GIB * 4)
                result[f"years_uniform_volume@{tag}"] = n / raw_rate / 365
            (path / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=True))
            write_csv(path / "timeseries.csv", sim.timeseries)
            write_csv(path / "segments.csv", sim.segment_rows())
            summary.append(result)
            write_csv(args.output / "summary.csv", summary)
            print(f"DONE {label} {rate:g}x wall_s={result['wall_s']:.1f} "
                  f"nand_TB={result['nand_tb']:.3f} pe_day={result['avg_pec_per_day']:.3f} "
                  f"max_pe_day={result['max_pec_per_day']:.3f} WA={result['wa']:.5f}", flush=True)


if __name__ == "__main__":
    main()
