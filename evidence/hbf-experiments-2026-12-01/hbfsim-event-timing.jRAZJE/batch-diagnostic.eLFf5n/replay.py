import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from hbf.backends.hbfsim.run import simulate_trace
from hbf.device.config import load
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.tokens import read_access
from hbf.frontend.weights import attach_read_weights
from hbf.models import load_model

out = Path(sys.argv[1])
base = out.parent / "70b-grade2"
cfg = load("16x4", planes=16, stacks=4, stack_interleave="page", aggregate_gb_s=1024)
model = load_model("llama-3.1-70b")
layout = StripedContiguous(cfg, Shape(model.layers, 4 * model.kv_heads, model.head_dim, 131072))
sample_layers = (0, 36)
accesses = [access for access in read_access(base / "access.csv") if access.layer in sample_layers]
meta, chunks = iter_trace(cfg, layout, accesses, stream_reads=True)
meta, selected = attach_read_weights(
    cfg, meta, (chunk for chunk in chunks if chunk.layer in sample_layers), model,
    weights="split", weight_hbf_layers=36,
)
original = tuple(selected)
validate(cfg, AddressTrace(meta, list(original)))
with (base / "layers.csv").open(newline="") as stream:
    reference = {int(row["layer"]): row for row in csv.DictReader(stream)}
binary = Path(".build/hbfsim/8ab183cc5117/build/hbfsim")

def batching(chunk, limit):
    kv_pages = np.count_nonzero(chunk.cls == "kv")
    weight_pages = len(chunk) - kv_pages
    ids = np.concatenate((
        np.arange(kv_pages) // limit,
        (kv_pages + limit - 1) // limit + np.arange(weight_pages) // limit,
    ))
    return replace(chunk, subbatch=ids)

summary = []
for cap in (8192, 16384, 32768, 65536):
    batch_rows, layers, _, stats = simulate_trace(
        cfg, AddressTrace(meta, (batching(chunk, cap) for chunk in original)), out / str(cap),
        binary=binary, streaming=True, speed_grade=2, die_blocking=True,
        initial_free_blocks_erased=True,
    )
    for row in layers:
        layer = row["layer"]
        pages = row["read_pages"]
        elapsed = float(row["hbfsim_ns"])
        assert pages == int(reference[layer]["read_pages"])
        if cap == cfg.batch_pages:
            assert np.isclose(elapsed, float(reference[layer]["hbfsim_ns"]), atol=0.01, rtol=0)
        summary.append({"max_global_batch_pages": cap, "layer": layer,
                        "pages": pages, "subbatches": row["subbatches"], "read_ms": elapsed / 1e6,
                        "gb_s_per_stack": pages * cfg.page_bytes / elapsed / cfg.stacks})
        print(summary[-1], flush=True)
with (out / "batch-summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
