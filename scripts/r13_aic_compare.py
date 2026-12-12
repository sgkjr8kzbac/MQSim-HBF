#!/usr/bin/env python3
"""R13.4: Recompute Phase 1 HBM baseline TPOT and HBF TPOT on B200 under roofline vs AIC timing.

Evaluates Llama-3.1-8B and Llama-3.1-70B on B200 (8 HBF stacks, OCP topology, striped_contiguous,
dense mode) across contexts {8192, 32768, 131072}, batches {8, 16, 32, 64}, overlaps
{serial, prefetch:1}, and KV formats {bf16, fp8, kivi2}.

Writes ``evidence/r13-aic-compare.csv`` and prints a concise summary.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hbf.backends.rounds.analysis import analyze_trace
from hbf.cli import request_bytes
from hbf.device.config import load as load_cfg
from hbf.ext.system import SystemOptions, evaluate, load_gpu
from hbf.frontend.addrtrace import iter_trace
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.models import load_model

MODELS = ("llama-3.1-8b", "llama-3.1-70b")
FORMATS = ("bf16", "fp8", "kivi2")
CONTEXTS = (8192, 32768, 131072)
BATCHES = (8, 16, 32, 64)
OVERLAPS = ("serial", "prefetch:1")
STACKS = 8
GPU_NAME = "b200"


def _analyze_one_layer_replicated(cfg, model, fmt, context, analysis_batch):
    """Run exact rounds analysis for dense striped_contiguous.

    Under dense + striped_contiguous, every layer has identical page placement modulo bank stripe
    width; running a 1-layer Shape with the exact per-stack KV heads and replicating across
    ``model.layers`` reproduces the exact per-layer rounds/est_ns/bound_ns/bytes/attended_tokens
    of ``evidence/phase2a/item1-system.csv`` in milliseconds.
    """
    shape_1 = Shape(1, model.kv_heads * analysis_batch, model.head_dim, context)
    layout_1 = LAYOUTS["striped_contiguous"](cfg, shape_1, tensors=fmt.tensors)
    accesses = list(generate(cfg, layout_1, "dense", steps=1, seed=1))
    _, stream = iter_trace(cfg, layout_1, accesses, prefill=False, expected_steps=(0,),
                           layout_name="striped_contiguous")
    layer_rows, _ = analyze_trace(cfg, stream, (1,), None, timing=True)
    assert len(layer_rows) == 1
    base = dict(layer_rows[0])
    base["attn_dims"] = fmt.attn_dims

    rows = [base | {"layer": l} for l in range(model.layers)]
    full_shape = Shape(model.layers, model.kv_heads * analysis_batch, model.head_dim, context)
    full_layout = LAYOUTS["striped_contiguous"](cfg, full_shape, tensors=fmt.tensors)
    req_bytes = request_bytes(cfg, full_layout, model.kv_heads)
    return rows, req_bytes


def run_compare(output_csv: Path, *, aic_tables_dir: Path | None = None) -> list[dict]:
    cfg = load_cfg("ocp")
    gpu = load_gpu(GPU_NAME)

    rows_out: list[dict] = []
    for model_name in MODELS:
        model = load_model(model_name)
        for kv_format in FORMATS:
            fmt = parse_format(kv_format, model.head_dim, model.q_heads // model.kv_heads)
            for context in CONTEXTS:
                for batch in BATCHES:
                    analysis_batch = -(-batch // STACKS)
                    layer_rows, req_bytes = _analyze_one_layer_replicated(cfg, model, fmt, context, analysis_batch)
                    meta = req_bytes | {
                        "model": model.name,
                        "gpu": gpu.name,
                        "batch": batch,
                        "stacks": STACKS,
                        "analysis_batch": analysis_batch,
                        "selection": "static",
                        "attention_dense": True,
                        "read_unit": "page",
                        "kv_format": fmt.name,
                    }
                    for overlap in OVERLAPS:
                        res_roof = evaluate(layer_rows, model, gpu, SystemOptions(overlap=overlap, timing="roofline"), meta)
                        res_aic = evaluate(
                            layer_rows,
                            model,
                            gpu,
                            SystemOptions(overlap=overlap, timing="aic", aic_tables_dir=aic_tables_dir),
                            meta,
                        )
                        sr, sa = res_roof.steps[0], res_aic.steps[0]
                        cr, ca = res_roof.context, res_aic.context

                        hbm_roof_ms = sr["tpot_hbm_ns"] / 1e6
                        hbm_aic_ms = sa["tpot_hbm_ns"] / 1e6
                        hbf_roof_ms = sr["tpot_hbf_est_ns"] / 1e6
                        hbf_aic_ms = sa["tpot_hbf_est_ns"] / 1e6
                        ratio_roof = sr["hbf_over_hbm"]
                        ratio_aic = sa["hbf_over_hbm"]

                        rows_out.append({
                            "model": model.name,
                            "gpu": gpu.name,
                            "kv_format": fmt.name,
                            "context": context,
                            "batch": batch,
                            "stacks": STACKS,
                            "overlap": overlap,
                            "read_unit": meta["read_unit"],
                            "aic_framework": ca["aic_framework"],
                            "aic_version": ca["aic_version"],
                            "aic_commit": (ca["aic_commit"] or "")[:12],
                            "aic_fallback_count": len(ca.get("aic_fallbacks") or ()),
                            "aic_fallbacks": " | ".join(ca.get("aic_fallbacks") or ()),
                            "pre_roof_us": f"{cr['pre_ns'] / 1e3:.3f}",
                            "pre_aic_us": f"{ca['pre_ns'] / 1e3:.3f}",
                            "pre_aic_over_roof": f"{ca['pre_ns'] / cr['pre_ns']:.4f}",
                            "post_roof_us": f"{cr['post_ns'] / 1e3:.3f}",
                            "post_aic_us": f"{ca['post_ns'] / 1e3:.3f}",
                            "post_aic_over_roof": f"{ca['post_ns'] / cr['post_ns']:.4f}",
                            "lm_head_roof_us": f"{cr['lm_head_ns'] / 1e3:.3f}",
                            "lm_head_aic_us": f"{ca['lm_head_ns'] / 1e3:.3f}",
                            "lm_head_aic_over_roof": f"{ca['lm_head_ns'] / cr['lm_head_ns']:.4f}",
                            "tpot_hbm_roof_ms": f"{hbm_roof_ms:.4f}",
                            "tpot_hbm_aic_ms": f"{hbm_aic_ms:.4f}",
                            "tpot_hbm_aic_over_roof": f"{hbm_aic_ms / hbm_roof_ms:.4f}",
                            "tpot_hbm_diff_ms": f"{hbm_aic_ms - hbm_roof_ms:+.4f}",
                            "tpot_hbf_est_roof_ms": f"{hbf_roof_ms:.4f}",
                            "tpot_hbf_est_aic_ms": f"{hbf_aic_ms:.4f}",
                            "tpot_hbf_est_aic_over_roof": f"{hbf_aic_ms / hbf_roof_ms:.4f}",
                            "tpot_hbf_est_diff_ms": f"{hbf_aic_ms - hbf_roof_ms:+.4f}",
                            "hbf_over_hbm_roof": f"{ratio_roof:.4f}",
                            "hbf_over_hbm_aic": f"{ratio_aic:.4f}",
                            "hbf_over_hbm_shift_pct": f"{(ratio_aic / ratio_roof - 1.0) * 100.0:+.2f}",
                            "hbf_wait_share_roof": f"{sr['hbf_wait_share']:.4f}",
                            "hbf_wait_share_aic": f"{sa['hbf_wait_share']:.4f}",
                            "hbm_fits": sr["hbm_fits"],
                            "hbm_fits_hbf": sr["hbm_fits_hbf"],
                        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    return rows_out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "r13-aic-compare.csv")
    parser.add_argument("--aic-tables-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    rows = run_compare(args.output, aic_tables_dir=args.aic_tables_dir)
    print(f"Wrote {len(rows)} rows to {args.output}")
    for model in MODELS:
        for fmt in FORMATS:
            sub = [r for r in rows if r["model"] == model and r["kv_format"] == fmt and r["overlap"] == "serial"]
            hbm_ratios = [float(r["tpot_hbm_aic_over_roof"]) for r in sub]
            hbf_ratios = [float(r["tpot_hbf_est_aic_over_roof"]) for r in sub]
            rel_roof = [float(r["hbf_over_hbm_roof"]) for r in sub]
            rel_aic = [float(r["hbf_over_hbm_aic"]) for r in sub]
            print(
                f"  {model:14s} {fmt:5s} (serial): "
                f"HBM AIC/roof={min(hbm_ratios):.3f}-{max(hbm_ratios):.3f}x, "
                f"HBF AIC/roof={min(hbf_ratios):.3f}-{max(hbf_ratios):.3f}x, "
                f"HBF/HBM roof={min(rel_roof):.3f}-{max(rel_roof):.3f} -> aic={min(rel_aic):.3f}-{max(rel_aic):.3f}"
            )


if __name__ == "__main__":
    main()
