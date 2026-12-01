"""Count actual bank rounds on the same address chunks replayed by HBFSim."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from experiment import CONTEXT, LAYERS_ON_HBF, MODEL, OPTS, SUBBATCH, WORK
from hbf.device.address import place
from hbf.device.config import load
from hbf.registry import ensure_loaded
from hbf.frontend.addrtrace import iter_trace
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def examine(case):
    out = WORK / case
    doc = json.loads((out / "experiment.json").read_text())
    batch = doc["system"]["batch"]
    rate = doc["device"]["aggregate_gb_s"]
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate,
               batch_pages=SUBBATCH)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
    accesses = list(generate(cfg, layout, doc["mode"], fraction=doc["requested_recent_fraction"], count=16))
    meta, chunks = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, chunks = attach_read_weights(cfg, meta, chunks, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=LAYERS_ON_HBF)
    assert sum(hi - lo for lo, hi in meta["resident"]) == doc["hbf_resident_pages"]
    hbf_rows = iter(read_csv(out / "batches.csv"))
    page_count = rounds_sum = lower_rounds = 0
    channel_and_array_ns = cold_channel_and_array_ns = event_ns = 0.0
    histogram = Counter()
    for chunk in chunks:
        placed = place(cfg, chunk.lpa)
        units = cfg.units * placed.stack + placed.unit
        channels = cfg.host_channels * placed.stack + placed.host
        starts = np.flatnonzero(np.diff(chunk.subbatch)) + 1
        for unit, channel in zip(np.split(units, starts), np.split(channels, starts), strict=True):
            row = next(hbf_rows)
            assert int(row["layer"]) == chunk.layer
            assert len(unit) == int(row["read_pages"])
            assert len(unit) == int(row["media_page_reads"])
            assert int(row["read_buffer_hits"]) == 0
            longest_bank = int(np.bincount(unit).max())
            longest_channel = int(np.bincount(channel).max())
            array_ns = longest_bank * cfg.read_ns
            channel_ns = longest_channel * cfg.page_bytes / (rate / cfg.host_channels)
            event_time_ns = float(row["hbfsim_ns"])
            assert event_time_ns + 1e-4 >= max(array_ns, cfg.read_ns + channel_ns)
            channel_and_array_ns += max(array_ns, channel_ns)
            cold_channel_and_array_ns += max(array_ns, cfg.read_ns + channel_ns)
            rounds_sum += longest_bank
            lower_rounds += -(-len(unit) // cfg.total_units)
            page_count += len(unit)
            event_ns += event_time_ns
            histogram[longest_bank] += 1
    assert next(hbf_rows, None) is None
    assert page_count == doc["hbf_read_pages"]
    assert abs(event_ns - doc["result"]["hbf_read_est_ns"]) < 1
    gb_per_ns = page_count * cfg.page_bytes / cfg.stacks
    array_ns = rounds_sum * cfg.read_ns
    return {
        "case": case, "nand_cap_gb_s_per_stack": rate, "batch": batch, "pages": page_count,
        "subbatches": sum(histogram.values()), "min_rounds": lower_rounds, "bank_rounds": rounds_sum,
        "subbatches_by_rounds": json.dumps(dict(sorted(histogram.items()))),
        "bank_fill_pct": 100 * page_count / (rounds_sum * cfg.total_units),
        "array_ms": array_ns / 1e6, "array_gb_s_per_stack": gb_per_ns / array_ns,
        "array_and_channel_ms": channel_and_array_ns / 1e6,
        "array_and_channel_gb_s_per_stack": gb_per_ns / channel_and_array_ns,
        "cold_array_and_channel_ms": cold_channel_and_array_ns / 1e6,
        "cold_array_and_channel_gb_s_per_stack": gb_per_ns / cold_channel_and_array_ns,
        "hbfsim_ms": event_ns / 1e6, "hbfsim_gb_s_per_stack": gb_per_ns / event_ns,
    }


if __name__ == "__main__":
    ensure_loaded()
    knees = [(row["nand_gb_s_per_stack"], row["max_batch_within_100ms"])
             for row in read_csv(WORK / "slo-knees.csv")]
    cases = [f"dense-{rate}-b{batch}" for rate, batch in knees]
    cases.extend(row["case"] for row in read_csv(WORK / "kv-mitigation.csv"))
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(examine, cases))
    with (WORK / "rounds-vs-event.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
