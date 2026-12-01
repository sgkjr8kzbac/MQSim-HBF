import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from hbf.backends.hbfsim.run import simulate_trace
from hbf.backends.rounds.analysis import analyze_trace
from hbf.cli import LAYOUTS, Shape, generate
from hbf.device.address import join_stacks, split_stacks
from hbf.device.config import load
from hbf.models import load_model
from hbf.frontend.addrtrace import AddressTrace, device_digest, iter_trace, validate

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("binary", type=Path)
parser.add_argument("--submit", choices=("refill", "fence"), default="refill")
args = parser.parse_args()
output, binary = args.output, args.binary
if args.submit == "fence":
    output = output.with_name(output.name + "-fence")
output.mkdir(parents=True)
stacks = 4
context = 131072
layout_name = "striped_contiguous"
model = load_model("llama-3.1-70b")
shape = Shape(1, model.kv_heads, model.head_dim, context)
cfg_single = load("ocp")
layout = LAYOUTS[layout_name](cfg_single, shape)
accesses = list(generate(cfg_single, layout, "dense", steps=1, seed=11))
meta, chunks = iter_trace(cfg_single, layout, accesses, expected_steps=(0,), layout_name=layout_name)
source, = chunks
assert (source.op == "R").all()
n_pages = len(source)
stack_ids = np.tile(np.arange(stacks), n_pages)
rows = []
for bandwidth in (256, 512, 1024):
    cfg = load("ocp", stacks=stacks, stack_interleave="page", aggregate_gb_s=bandwidth)
    lpas = join_stacks(cfg, stack_ids, np.repeat(source.lpa, stacks))
    actual_stacks, _ = split_stacks(cfg, lpas)
    pages_per_stack = np.bincount(actual_stacks)
    assert np.all(pages_per_stack == n_pages)
    # Issue all four equal stack slices together and use the same global
    # sub-batch boundaries in rounds and HBFSim.
    chunk = replace(
        source,
        subbatch=np.arange(len(lpas)) // cfg.batch_pages,
        request=stack_ids,
        lpa=lpas,
        op=np.repeat(source.op, stacks),
        useful_bytes=np.repeat(source.useful_bytes, stacks),
        burst_bytes=np.repeat(source.burst_bytes, stacks),
        burst_runs=np.repeat(source.burst_runs, stacks),
        cls=np.repeat(source.cls, stacks),
    )
    native_meta = meta | {
        "stacks": stacks,
        "stack_interleave": "page",
        "device_sha256": device_digest(cfg),
        "resident": [(lo * stacks, hi * stacks) for lo, hi in meta["resident"]],
    }
    trace = AddressTrace(native_meta, [chunk])
    validate(cfg, trace)
    _, round_steps = analyze_trace(cfg, trace.chunks)
    _, _, event_steps, stats = simulate_trace(
        cfg, trace, output / f"native-{bandwidth}", binary=binary, die_blocking=True, submit=args.submit
    )
    expected_pages = int(pages_per_stack.sum())
    assert round_steps[0]["pages"] == stats["total_read_pages"] == expected_pages
    rounds_ns = round_steps[0]["est_batches_ns"]
    hbfsim_ns = float(event_steps[0]["hbfsim_ns"])
    rows.append({
        "nand_gb_s_per_stack": bandwidth,
        "context_per_request": context,
        "layers": 1,
        "batch": stacks,
        "stacks": stacks,
        "pages_per_stack": n_pages,
        "total_pages": expected_pages,
        "rounds_batched_ms": rounds_ns / 1e6,
        "hbfsim_ms": hbfsim_ns / 1e6,
        "hbfsim_vs_rounds_percent": (hbfsim_ns / rounds_ns - 1) * 100,
    })
    print(rows[-1], flush=True)

with (output / "native-check.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
