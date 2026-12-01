"""Exclude integer batches for the 100 ms SLO with cold sub-batch transfer floors."""
from functools import lru_cache
from itertools import product
import csv
import math
import argparse

from hbf.ext.system.evaluate import evaluate

from performance import (
    SUBBATCH, GPU, MODEL, OPTS, RATES, SPLIT, WORK, communication, load, FORMATS, parse_format
)

SLO_MS = 100.0
LAYERS = range(MODEL.layers)
CONFIG = load("ocp-16x64", stacks=4, stack_interleave="page", batch_pages=SUBBATCH)
PAGE = CONFIG.page_bytes
WEIGHT_PAGES = tuple(math.ceil(b / PAGE) for b in SPLIT.layer_hbf_bytes)


@lru_cache(maxsize=None)
def fmt_size(fmt, ctx):
    tokens = 1024 * ctx
    specs = parse_format(FORMATS[fmt], MODEL.head_dim, MODEL.q_heads).tensors
    pages = bursts = 0
    for spec in specs:
        assert spec.tier == "hbf" and spec.window is None
        tpp = PAGE // spec.token_bytes
        pages += math.ceil(tokens / tpp)
        whole, rest = divmod(tokens, tpp)
        bursts += whole * (math.ceil(tpp * spec.token_bytes / 64) * 64)
        bursts += math.ceil(rest * spec.token_bytes / 64) * 64
    dim_count = sum(spec.attended_dims for spec in specs)
    deq_count = sum(spec.logical * spec.dequant_ops for spec in specs)
    assert dim_count == 2 * MODEL.head_dim
    return pages, bursts, dim_count, deq_count


def make_rows(rate, ctx, batch, fmt, submit="refill"):
    context = ctx * 1024
    n_pages, bursts, dim_count, deq_count = fmt_size(fmt, ctx)
    kv_layer_pages = batch * n_pages * MODEL.kv_heads
    kv_layer_bursts = batch * bursts * MODEL.kv_heads
    n_head_tokens = batch * context * MODEL.kv_heads
    rows = []
    for layer in LAYERS:
        w_pages = WEIGHT_PAGES[layer]
        # All read addresses are distinct for dense decode under this layout.
        # Each subbatch starts only after the previous batch's completion,
        # so it pays at least one page sense before NAND data can transfer.
        n = math.ceil(kv_layer_pages / SUBBATCH) + math.ceil(w_pages / SUBBATCH)
        starts = n if submit == "fence" else int(kv_layer_pages > 0) + int(w_pages > 0)
        cold = starts * CONFIG.read_ns + (kv_layer_pages + w_pages) * PAGE / (CONFIG.stacks * rate)
        rows.append({
            "step": 0, "layer": layer, "bound_ns": cold, "burst_bytes": kv_layer_bursts + w_pages * PAGE,
            "attended_tokens": n_head_tokens, "attended_elements": n_head_tokens * dim_count,
            "dequant_ops": n_head_tokens * deq_count, "hbm_bytes": 0,
        })
    return rows


@lru_cache(maxsize=None)
def gpu_time(ctx, batch, fmt):
    rows = make_rows(RATES[-1], ctx, batch, fmt)
    n_pages = fmt_size(fmt, ctx)[0]
    try:
        result = evaluate(rows, MODEL, GPU, OPTS, {
            "batch": batch, "analysis_batch": batch, "stacks": CONFIG.stacks,
            "all_stacks": True, "weights_in_trace": True,
            "kv_format": fmt, "context": ctx * 1024, "selection": "static",
            "kv_bytes_per_request": n_pages * PAGE * MODEL.layers * MODEL.kv_heads,
        }, event_layer_times={(r["step"], r["layer"]): r["bound_ns"] for r in rows})
    except ValueError as error:
        if str(error).startswith("HBM capacity exceeded"):
            return math.inf
        raise
    return result.steps[0]["gpu_ns"] / 1e6


def run(submit):
    records = []
    policies = list(product((64, 128), RATES, ("bf16",))) + list(product((64, 128), (1024,), ("fp8", "int4")))
    for ctx, rate, fmt in policies:
        plausible = []
        batch = 0
        while True:
            batch += 1
            hbf = sum(r["bound_ns"] for r in make_rows(rate, ctx, batch, fmt, submit)) / 1e6
            row = dict(context_k=ctx, nand_gb_s=rate, format=fmt, batch=batch, hbf_lower_ms=hbf)
            if hbf > SLO_MS:
                # hbf is monotone in batch; every greater integer is excluded too.
                records.append(row | dict(exclusion="NAND alone", tpot_lower_ms=hbf))
                break
            gpu = gpu_time(ctx, batch, fmt)
            tpot = hbf + gpu + communication(batch)
            records.append(row | dict(gpu_ms=gpu, tp_communication_ms=communication(batch), tpot_lower_ms=tpot,
                                      exclusion="" if tpot <= SLO_MS else "serial TPOT floor"))
            if tpot <= SLO_MS:
                plausible.append(batch)
        print(ctx, rate, fmt, "viable upper batch", max(plausible, default=0),
              "NAND-only excluded from", batch, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    suffix = "-fence" if submit == "fence" else ""
    with (WORK / f"slo-lower-bounds{suffix}.csv").open("x", newline="") as f:
        columns = ["context_k", "nand_gb_s", "format", "batch", "hbf_lower_ms",
                   "gpu_ms", "tp_communication_ms", "tpot_lower_ms", "exclusion"]
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        out.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", choices=("refill", "fence"), default="refill")
    run(parser.parse_args().submit)
