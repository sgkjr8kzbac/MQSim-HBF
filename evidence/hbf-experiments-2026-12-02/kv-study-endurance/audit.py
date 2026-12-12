"""Independently conserve input tokens, page programs, and block erases."""
import argparse
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np

from run import DAY, FORMATS, ModelSpec, ensure_loaded, geometry_for, import_mooncake_jsonl

BASE = Path(__file__).resolve().parent
CAUSES = ("prefill", "decode", "refresh_rd", "refresh_ret", "compaction", "replay", "wave", "padding")


def equal(left, right):
    assert math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-6), (left, right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--trace", type=Path, help="relocated input for a single-trace audit, verified by SHA-256")
    parser.add_argument("--expect", nargs="+", help="exact set of required run groups")
    args = parser.parse_args()
    if not __debug__:
        parser.error("audit requires Python assertions enabled")
    ensure_loaded()
    groups = {path.parent.name for path in args.base.glob("*/meta.json")
              if not path.parent.name.startswith("pilot")}
    if args.expect and groups != set(args.expect):
        raise ValueError(f"Expected {args.expect}, found {sorted(groups)}")
    expected = set()
    for group in groups:
        opts = json.loads((args.base / group / "meta.json").read_text())["options"]
        for label in opts["formats"].split(","):
            for rate in opts["rates"].split(","):
                expected.add(f"{group}/{label}-{float(rate):g}x")
    checked = []
    for summary in sorted(args.base.glob("*/*/summary.json")):
        run_dir = summary.parent
        group = run_dir.parent.name
        if group.startswith("pilot"):
            continue
        with summary.open() as stream:
            row = json.load(stream)
        with (run_dir.parent / "meta.json").open() as stream:
            meta = json.load(stream)
        with (run_dir / "segments.csv").open() as stream:
            segments = list(csv.DictReader(stream))
        with (run_dir / "timeseries.csv").open() as stream:
            time = list(csv.DictReader(stream))
        opts = meta["options"]
        input_path = args.trace or Path(meta["trace"])
        with input_path.open("rb") as trace:
            if file_digest(trace, "sha256").hexdigest() != meta["trace_sha256"]:
                raise ValueError(f"Trace digest mismatch for {group}")
        if row.get("trace_sha256") != meta["trace_sha256"]:
            raise ValueError(f"Stale run for {group}")
        if run_dir.name != f"{row['format']}-{row['arrival_scale']:g}x":
            raise ValueError(f"Case label mismatch for {run_dir}")
        req = import_mooncake_jsonl(
            input_path, max_requests=opts["max_requests"], prefix_mode=opts["prefix_mode"],
            start_s=opts["trace_start_s"], duration_s=opts["trace_duration_s"],
        )
        input_tokens = np.array([record.prompt_tokens for record in req])
        output_tokens = np.array([record.output_tokens for record in req])
        repeat = opts["repeat"]
        equal(row["input_tokens_total"], input_tokens.sum() * repeat)
        equal(row["requests_total"], len(req) * repeat)
        equal(row["completed"], len(req) * repeat)
        equal(row["x"], opts["rd_threshold"])
        equal(row["weight_hbf_gb"], meta["weight_hbf_gb"])
        equal(row["stacks"], meta["hbf_stacks_per_gpu"])
        equal(row["pages_per_block"], meta["device"]["pages_per_block"])
        equal(meta["device"]["capacity_gib"], opts["capacity_gib"])
        equal(meta["clock"]["step_ns"], opts["step_ms"] * 1e6)
        equal(row["mean_tpot_ms"], opts["step_ms"])
        equal(row["tokens_total"], output_tokens.sum() * repeat)
        span_s = row["observation_s"]
        equal(row["host_tb_per_day"], row["host_tb"] * DAY / span_s)
        arrival = row["arrival_window_s"]
        equal(arrival, req[-1].arrival_s / row["arrival_scale"] * repeat + 0.1 * (repeat - 1))
        equal(arrival + opts["drain_s"], span_s)
        equal(row["measured_h"] * 3600, span_s)
        if arrival > 0:
            equal(row["host_tb_per_arrival_day"], row["host_tb"] * DAY / arrival)
            equal(row["mean_active_request_rate"], len(req) * repeat / arrival)
        elif row["mean_active_request_rate"] is not None or row["host_tb_per_arrival_day"] is not None:
            raise ValueError("No rate can be derived from a zero-length arrival window")
        end = time[-1]
        assert int(end["queued"]) == int(end["running"]) == 0
        equal(float(end["t_s"]), span_s)
        geo, _ = geometry_for(ModelSpec(**meta["model"]), FORMATS[row["format"]])
        equal(row["token_bytes"], geo.hbf_token_bytes)
        equal(row["host_tb"] * 1000, float(end["prefill_gb"]) + float(end["decode_gb"]))
        if opts["prefix_mode"] == "none":
            prefill_pages = geo.stored_pages(input_tokens).sum() * repeat
            decode_pages = geo.written_pages(input_tokens, input_tokens + output_tokens).sum() * repeat
            equal(prefill_pages * 4096 / 1e9, float(end["prefill_gb"]))
            equal(decode_pages * 4096 / 1e9, float(end["decode_gb"]))
        for cause in CAUSES:
            equal(row[cause + "_gb_s"] * span_s, float(end[cause + "_gb"]))
        nand_gb = sum(float(end[cause + "_gb"]) for cause in CAUSES)
        equal(nand_gb, row["program_gb_s"] * span_s)
        equal(nand_gb / 1000, row["nand_tb"])
        equal(nand_gb / (float(end["prefill_gb"]) + float(end["decode_gb"])), row["wa"])
        equal(int(end["block_erases"]), sum(int(segment["pec"]) for segment in segments) * meta["device"]["banks"])
        equal(sum(int(segment["pec"]) for segment in segments), row["segment_erases"])
        equal(np.mean([int(segment["pec"]) for segment in segments]) * DAY / span_s, row["avg_pec_per_day"])
        equal(max(int(segment["pec"]) for segment in segments) * DAY / span_s, row["max_pec_per_day"])
        assert row["stalls"] == 0
        checked.append(str(run_dir.relative_to(args.base)))
    if not checked or set(checked) != expected:
        raise ValueError(f"Empty or incomplete audit: expected {sorted(expected)}, checked {checked}")
    print(f"{len(checked)} cases PASS all request, token, program and erase reconciliations")
    for case in checked:
        print(case)


if __name__ == "__main__":
    main()
