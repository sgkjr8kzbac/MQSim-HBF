"""Replay the same fully resident single-stack samples on both device engines."""
from dataclasses import replace
import argparse
import subprocess
import sys
import csv
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import BIN, CONTEXT, MODEL, OPTS, SUBBATCH
from hbf.backends.rounds.analysis import analyze_trace
from hbf.backends.hbfsim.run import simulate_trace
from hbf.backends.mqsim.build import build
from hbf.backends.mqsim.run import simulate
from hbf.backends.mqsim.schedule import batches_from_trace
from hbf.device.address import block_page
from hbf.device.config import load
from hbf.frontend.addrtrace import AddressTrace, iter_trace, trace_for_stack
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.pages import Batch, Request
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
ROOT = args.output
ROOT.mkdir(parents=True)
OLD = "origin/tmp/hbf-experiments-2026-12-01"
OLD_STUDY = "evidence/hbf-experiments-2026-12-01/exploring-fig3-70b.kCTIDW"
NAND_GBPS = 1024
BATCH = 6
cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=NAND_GBPS,
           batch_pages=SUBBATCH)
single = replace(cfg, stacks=1, batch_pages=SUBBATCH // cfg.stacks)
layout = StripedContiguous(cfg, Shape(MODEL.layers, BATCH * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
accesses = [a for a in generate(cfg, layout, "dense") if a.layer == 0]
meta, chunks = iter_trace(cfg, layout, accesses, stream_reads=True)
meta, chunks = attach_read_weights(cfg, meta, chunks, MODEL, weights=OPTS.weights,
                                   weight_hbf_layers=OPTS.weight_hbf_layers)
layer = next(chunks)
first_weight = int(layer.subbatch[layer.cls == "weight"][0])
ids = set(range(4)) | set(range(first_weight, first_weight + 4))
keep = np.isin(layer.subbatch, tuple(ids))
trimmed = replace(layer, **{key: getattr(layer, key)[keep]
                            for key in ("subbatch", "request", "op", "lpa", "useful_bytes",
                                        "burst_bytes", "burst_runs", "cls")})
single_trace = trace_for_stack(cfg, AddressTrace(meta, [trimmed]), 0)
reads = batches_from_trace(single, single_trace.chunks)
assert all(len(batch.requests) == 2048 for batch in reads)
assert {batch.subbatch for batch in reads} == ids

# Preload only the necessary prefixes of touched physical blocks on MQSim.
prefixes = {}
for batch in reads:
    for request in batch.requests:
        bank, block, page = block_page(single, request.lpa)
        prefixes[bank, block] = max(page, prefixes.get((bank, block), -1))
lpas = sorted(single.unit_lpa(bank, block * single.pages_per_block + page)
              for (bank, block), max_page in prefixes.items() for page in range(max_page + 1))
writes = [Batch(-1, -1, i // single.batch_pages, 0,
                tuple(Request(lpa, "W") for lpa in lpas[i:i + single.batch_pages]))
          for i in range(0, len(lpas), single.batch_pages)]
scheduled = [replace(batch, arrival_ns=i * single.interval_ns)
             for i, batch in enumerate(writes + reads)]

old_csv = subprocess.check_output(
    ["git", "show", f"{OLD}:{OLD_STUDY}/dense-1024-b6/batches.csv"], text=True)
original = {int(row["subbatch"]): float(row["hbfsim_ns"])
            for row in csv.DictReader(old_csv.splitlines()) if int(row["layer"]) == 0}
hbf_path, mq_path = ROOT / "hbfsim-fence", ROOT / "mqsim"
simulate_trace(single, single_trace, hbf_path, binary=BIN, streaming=True,
               speed_grade=2, die_blocking=True, initial_free_blocks_erased=True, submit="fence")
simulate(single, scheduled, mq_path, build(), physical=True,
         hbfw1=True, hbfw3=True, timeout=120)

# The spot-check is eight sample sub-batches. For the two whole-layer metrics,
# preserve all addresses and the same four-stack address order as the paper rig.
whole = AddressTrace(meta, [layer])
_, refill_layers, _, _ = simulate_trace(
    cfg, whole, ROOT / "hbfsim-refill-full", binary=BIN, streaming=True,
    speed_grade=2, die_blocking=True, initial_free_blocks_erased=True, submit="refill")
rounds_layers, _ = analyze_trace(cfg, [layer])
rounds_row = next(r for r in rounds_layers if r["layer"] == 0 and r["group"] == 1)
with (ROOT / "full-layer.csv").open("x", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["layer", "pages", "hbfsim_refill_ns", "rounds_est_ns"],
                            lineterminator="\n")
    writer.writeheader()
    writer.writerow({"layer": 0, "pages": len(layer),
                     "hbfsim_refill_ns": refill_layers[0]["hbfsim_ns"],
                     "rounds_est_ns": rounds_row["est_ns"]})
hstats = json.loads((hbf_path / "statistics.json").read_text())
mq_stats = json.loads((mq_path / "statistics.json").read_text())
assert hstats["total_read_pages"] == len(reads) * 2048
assert not hstats["total_read_buffer_hits"]
assert mq_stats["unwritten_reads"] == 0
with (hbf_path / "batches.csv").open() as handle:
    hbf = {int(row["subbatch"]): row for row in csv.DictReader(handle)}
with (mq_path / "batches.csv").open() as handle:
    read_mq = {int(row["subbatch"]): row for row in csv.DictReader(handle) if row["step"] == "0"}
expected = {single.device_lpa(request.lpa): (*single.physical(request.lpa),
                                            *divmod(request.lpa // single.units, single.pages_per_block))
            for batch in reads for request in batch.requests}
first_read_ns = scheduled[len(writes)].arrival_ns
with (mq_path / "physical.csv").open(newline="") as handle:
    observed = {int(row[9]): tuple(map(int, row[3:9])) for row in csv.reader(handle)
                if row[1] == "issue" and int(row[0]) >= first_read_ns}
assert expected == observed
rows = []
for subbatch in sorted(ids):
    mq_row, hbf_row = read_mq[subbatch], hbf[subbatch]
    assert int(mq_row["read_pages"]) == int(hbf_row["read_pages"]) == 2048
    assert abs(float(hbf_row["hbfsim_ns"]) - original[subbatch]) < 0.001
    rows.append({"layer": 0, "stack": 0, "subbatch": subbatch,
                 "class": "weight" if subbatch >= first_weight else "kv",
                 "pages": mq_row["read_pages"], "rounds": mq_row["max_unit_pages"],
                 "mqsim_ns": mq_row["mqsim_ns"], "hbfsim_ns": hbf_row["hbfsim_ns"],
                 "hbfsim_original_four_stack_ns": original[subbatch],
                 "mqsim_over_hbfsim": float(mq_row["mqsim_ns"]) / float(hbf_row["hbfsim_ns"])})
with (ROOT / "comparison.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("prefill pages", len(lpas), "hardware sampled", single.geometry, flush=True)
for row in rows:
    print(row, flush=True)
