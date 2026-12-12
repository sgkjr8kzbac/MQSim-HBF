"""Per-GPU EP16 capacity and read-volume checks for the V3 + DSA study.

The 256 routed experts are evenly sharded. All other BF16 parameters, including
the router, are replicated. The index uses the simulator's default FP8 keys
and scales. No EP communication, extra indexer weights or allocator overhead
beyond the specified page layout is assumed. This is not a latency model.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hbf.device.config import load
from hbf.ext.system.evaluate import decode_activation_workspace_bytes
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.lifetime.geometry import geometry_for
from hbf.models import ModelSpec
from hbf.registry import ensure_loaded

MODEL = ModelSpec(
    name="deepseek-v3-mla-61l", layers=61, hidden=7168, q_heads=128, kv_heads=1,
    head_dim=128, intermediate=18432, vocab=129280, weight_bits=16, gated_mlp=True,
    tied_embeddings=False, attention="mla", kv_lora_rank=512, rope_dim=64,
    q_lora_rank=1536, v_head_dim=128, experts=256, top_k=8, shared_experts=1,
    expert_intermediate=2048, dense_layers=3,
    source="DeepSeek-V3 study, archived revised/supplement_mla.py DSV3_MLA_FULL",
)
CONTEXT = 128 * 1024
TOP_K = 2048
EP = 16
MIB = 2**20
GIB = 2**30


def expected_pages(context, selected, tokens_per_page):
    """Expected touched pages for uniform distinct token positions, including a partial tail."""
    def hit(size):
        return 1 - math.prod(max(0, context - selected - i) / (context - i) for i in range(size))
    full, tail = divmod(context, tokens_per_page)
    return full * hit(min(context, tokens_per_page)) + hit(tail)


def capacity_rows():
    ensure_loaded()
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024)
    gpu = load_gpu("b200")
    nominal = cfg.total_units * cfg.blocks_per_plane * cfg.pages_per_block
    remote = (MODEL.experts - MODEL.experts // EP) * (MODEL.layers - MODEL.dense_layers)
    weights = int(MODEL.weights_bytes - remote * 3 * MODEL.hidden * MODEL.expert_intermediate * MODEL.weight_bytes)
    for name in ("mla", "mla_fp8"):
        for tier in ("hbf", "hbm"):
            fmt = name + (":indexer=1" if tier == "hbf" else ":indexer_hbm=1")
            geo, kv = geometry_for(MODEL, fmt, cfg.page_bytes, context=CONTEXT)
            data, index = kv.tensors
            pages = sum(t.blocks(CONTEXT, cfg.page_bytes) for t in kv.tensors if t.tier == "hbf") * MODEL.layers
            usable_limit = cfg.total_capacity_pages // pages
            nominal_limit = nominal // pages
            reads = expected_pages(CONTEXT, TOP_K, cfg.page_bytes // data.token_bytes)
            scans = index.blocks(CONTEXT, cfg.page_bytes) if tier == "hbf" else 0
            for batch in sorted({32, 60, 61, 183, 184, 186, 187, usable_limit, usable_limit + 1}):
                hbm_index = int(batch * geo.hbm_bytes(CONTEXT))
                workspace = decode_activation_workspace_bytes(MODEL, batch)
                hbm_free = gpu.hbm_capacity - weights - hbm_index - workspace
                fits = batch * pages <= cfg.total_capacity_pages
                span = None
                if fits:
                    shape = Shape(MODEL.layers, batch, MODEL.head_dim, CONTEXT)
                    layout = StripedContiguous(cfg, shape, tensors=kv.tensors)
                    span = layout.span * cfg.page_bytes / GIB
                yield dict(
                    format=name, index_tier=tier, batch=batch, ep=EP, context=CONTEXT, top_k=TOP_K,
                    hbm_capacity_gb=gpu.hbm_capacity/1e9, weight_gb=weights/1e9, index_hbm_gb=hbm_index/1e9,
                    workspace_gb=workspace/1e9, hbm_free_gb=hbm_free/1e9, hbm_fits=hbm_free >= 0,
                    hbf_nominal_gib=nominal*cfg.page_bytes/GIB, hbf_usable_gib=cfg.total_capacity_pages*cfg.page_bytes/GIB,
                    hbf_page_gib=batch*pages*cfg.page_bytes/GIB, hbf_layout_span_gib=span,
                    hbf_fits=fits, hbf_nominal_page_limit=nominal_limit, hbf_usable_page_limit=usable_limit,
                    selected_hbf_mib_per_layer=batch*reads*cfg.page_bytes/MIB,
                    index_hbf_mib_per_layer=batch*scans*cfg.page_bytes/MIB,
                    index_hbm_mib_per_layer=hbm_index/MODEL.layers/MIB,
                    capacity_feasible=fits and hbm_free >= 0,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(capacity_rows())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
