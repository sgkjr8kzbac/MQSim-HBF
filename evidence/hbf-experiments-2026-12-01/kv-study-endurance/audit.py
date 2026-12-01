"""Independently conserve input tokens, page programs, and block erases."""
import csv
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
    ensure_loaded()
    checked = []
    for summary in sorted(BASE.glob("*/*/summary.json")):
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
        req = import_mooncake_jsonl(
            Path(meta["trace"]), max_requests=opts["max_requests"], prefix_mode=opts["prefix_mode"],
            start_s=opts["trace_start_s"], duration_s=opts["trace_duration_s"],
        )
        input_tokens = np.array([record.prompt_tokens for record in req])
        output_tokens = np.array([record.output_tokens for record in req])
        repeat = opts["repeat"]
        equal(row["input_tokens_total"], input_tokens.sum() * repeat)
        equal(row["completed"], len(req) * repeat)
        equal(row["tokens_total"], output_tokens.sum() * repeat)
        span_s = row["observation_s"]
        end = time[-1]
        assert int(end["queued"]) == int(end["running"]) == 0
        equal(float(end["t_s"]), span_s)
        geo, _ = geometry_for(ModelSpec(**meta["model"]), FORMATS[row["format"]])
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
        checked.append(str(run_dir.relative_to(BASE)))
    print(f"{len(checked)} cases PASS all request, token, program and erase reconciliations")
    for case in checked:
        print(case)


if __name__ == "__main__":
    main()
