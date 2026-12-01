"""Exclude all higher integer batches with a cold-sub-batch timing lower bound."""
import csv
import math

from experiment import (
    BIN, CONTEXT, GPU, LAYERS_ON_HBF, MODEL, OPTS, RATES, SPLIT, SUBBATCH, WORK, evaluate, load,
)
from hbf.frontend.weights import weight_pages_and_rounds

cfg = load("ocp-16x64", stacks=4, stack_interleave="page", batch_pages=SUBBATCH)
weight_pages = [weight_pages_and_rounds(size, stacks=cfg.stacks, banks=cfg.units,
                                       page_bytes=cfg.page_bytes)[0]
                for size in SPLIT.layer_hbf_bytes]
kv_bytes_per_request = 2 * MODEL.kv_heads * CONTEXT * MODEL.head_dim * 2 * MODEL.layers
capacity_bytes = cfg.total_capacity_pages * cfg.page_bytes
max_candidate = capacity_bytes // kv_bytes_per_request
rows_out = []

for rate in RATES:
    for batch in range(1, max_candidate + 1):
        kv_pages_layer = kv_bytes_per_request * batch // (cfg.page_bytes * MODEL.layers)
        layer_rows = []
        lower_by_layer = {}
        for layer, weights_pages_layer in enumerate(weight_pages):
            pages = kv_pages_layer + weights_pages_layer
            layers_subbatches = math.ceil(kv_pages_layer / SUBBATCH) + math.ceil(weights_pages_layer / SUBBATCH)
            # Every subbatch drains before the next issue. On this unique-page dense read
            # trace the first page must sense before any data uses the NAND channel.
            bandwidth_ns = pages * cfg.page_bytes / (cfg.stacks * rate)
            startup_ns = layers_subbatches * cfg.read_ns
            lower_by_layer[0, layer] = bandwidth_ns + startup_ns
            layer_rows.append({
                "step": 0, "layer": layer, "bound_ns": lower_by_layer[0, layer],
                "burst_bytes": pages * cfg.page_bytes, "hbm_bytes": 0,
                "attended_tokens": batch * MODEL.kv_heads * CONTEXT,
                "attended_elements": 2 * batch * MODEL.kv_heads * CONTEXT * MODEL.head_dim,
            })
        try:
            result = evaluate(layer_rows, MODEL, GPU, OPTS, {
                "batch": batch, "analysis_batch": batch, "stacks": cfg.stacks,
                "all_stacks": True, "weights_in_trace": True, "kv_format": "bf16",
                "context": CONTEXT, "selection": "static",
                "kv_bytes_per_request": kv_bytes_per_request,
            }, event_layer_times=lower_by_layer)
        except ValueError as err:
            if not str(err).startswith("HBM capacity exceeded"):
                raise
            rows_out.append({"nand_gb_s_per_stack": rate, "batch": batch, "hbm_fit": False})
            continue
        assert result.context["aic_commit"]
        row = result.steps[0]
        rows_out.append({
            "nand_gb_s_per_stack": rate, "batch": batch, "hbm_fit": True,
            "hbf_lower_ms": row["hbf_read_est_ns"] / 1e6,
            "gpu_and_hbm_ms": row["gpu_ns"] / 1e6,
            "tpot_lower_ms": row["tpot_hbf_est_ns"] / 1e6,
        })

with (WORK / "dense-lower-bounds.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
    writer.writeheader()
    writer.writerows(rows_out)
for rate in RATES:
    plausible = [row["batch"] for row in rows_out if row["nand_gb_s_per_stack"] == rate
                 and row["hbm_fit"] and row["tpot_lower_ms"] <= 100]
    print(f"{rate} GB/s allows at most batch {max(plausible, default=0)} by lower bound")
