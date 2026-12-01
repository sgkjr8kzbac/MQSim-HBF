"""Recompute each aggregate from the saved device and rounds data."""
from collections import defaultdict
from pathlib import Path
import csv
import math
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def count(rows, key):
    return sum(int(row[key]) for row in rows)


def check_read(dirname, num_cases, event_layers):
    prefix = Path(dirname)
    summaries = read(prefix / "summary.csv")
    layer_rows = collect(read(prefix / "layer-rounds.csv"), "case")
    events = collect(read(prefix / "event-subbatches.csv"), "case")
    assert len(summaries) == len(layer_rows) == len(events) == num_cases
    expected_layers = {0, 63, 125} if event_layers == 3 else set(range(event_layers))
    for summary in summaries:
        key = (summary["case"],)
        layers, device = layer_rows[key], events[key]
        assert sorted(int(layer["layer"]) for layer in layers) == list(range(126))
        assert sorted(int(layer["layer"]) for layer in layers if int(layer["layer"]) in expected_layers) == sorted(expected_layers)
        assert {int(row["layer"]) for row in device} == expected_layers
        assert count(layers, "pages") == int(summary["pages"])
        assert count(layers, "useful_bytes") == int(summary["eligible_token_bytes"])
        assert count(layers, "rounds") == int(summary["rounds"])
        assert count(layers, "ideal_rounds") == int(summary["ideal_rounds"])
        assert count(device, "pages") == int(summary["event_pages"])
        assert math.isclose(sum(float(row["event_ns"]) for row in device) / 1e6,
                            float(summary["event_sample_ms"]))
        for layer in layers:
            idx = int(layer["layer"])
            matching = [row for row in device if int(row["layer"]) == idx]
            if idx in expected_layers:
                for field in ("pages", "useful_bytes", "rounds", "ideal_rounds"):
                    assert count(matching, field) == int(layer[field])
        for row in device:
            assert float(row["event_ns"]) + 1e-3 >= 4096 * int(row["rounds"])
    if event_layers == 126:
        token, page, cap = summaries
        assert token["eligible_token_bytes"] == page["eligible_token_bytes"] == cap["eligible_token_bytes"]
        assert page["pages"] == cap["pages"]
        assert cap["round_amplification"] == "1.0"
        assert 0 < float(cap["event_sample_ms"]) < float(page["event_sample_ms"]) < float(token["event_sample_ms"])
    print(dirname, f"{num_cases} cases, {count(summaries, 'event_pages')} event pages verified")


def check_write():
    summaries = read("results-write/summary.csv")
    assert len(summaries) == 44
    for item in summaries:
        prefix = ROOT / "results-write" / (item["blocking"] + "-" + ("program" if item["operation"] == "program_only" else "erase"))
        data = np.load(prefix / (item["case"] + ".npz"))
        lat_ns, writes = data["read_latency_ns"], data["write_latency_ns"]
        assert len(lat_ns) == int(item["read_pages"]) == int(item["media_read_pages"]) == 8192
        assert len(writes) == int(item["program_pages"]) == int(item["activated_dies"])
        assert len(data["write_phys_addr"]) == len(writes)
        assert not set(data["read_phys_addr"]).intersection(data["write_phys_addr"])
        assert int(item["erase_blocks"]) == (len(writes) if item["operation"] != "program_only" else 0)
        for q in (50, 95, 99, 100):
            key = "read_max_us" if q == 100 else f"read_p{q}_us"
            assert math.isclose(np.percentile(lat_ns, q) / 1000, float(item[key]))
        assert math.isclose(float(data["same_die_mask"].mean() * 100), float(item["same_die_read_pct"]))
    print("results-write", f"{len(summaries)} cases, {count(summaries, 'media_read_pages')} event pages verified")


def check_append():
    summaries = read("results-append/summary.csv")
    assert len(summaries) == 6
    step_rows = collect(read("results-append/program-steps.csv"), "format", "policy")
    for item in summaries:
        rows = step_rows[(item["format"], item["policy"])]
        assert count(rows, "programmed_pages") == int(item["hbf_program_pages"])
        assert count(rows, "programmed_bytes") == int(item["hbf_program_bytes"])
        assert count(rows, "block_erases") == 0
        for row in rows:
            assert int(row["max_lpa"]) - int(row["min_lpa"]) + 1 == int(row["programmed_pages"])
        for prev, curr in zip(rows, rows[1:]):
            assert int(prev["max_lpa"]) + 1 == int(curr["min_lpa"])
    validator = json.loads((ROOT / "results-append/validator.json").read_text())
    assert sum(row["result"] == "rejected" for row in validator) == 5
    assert sum(row["result"] == "accepted" for row in validator) == 2
    print("results-append", f"{len(summaries)} cases, {count(summaries, 'hbf_program_pages')} program pages verified")


if __name__ == "__main__":
    check_read("results-read", 48, 3)
    check_read("results-read-full", 3, 126)
    check_write()
    check_append()
