"""Explore the Fig. 3 mechanism with the local B200 and HBFSim model."""
import argparse
import csv
import os
import math
from dataclasses import asdict
from pathlib import Path
import sys

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.evaluate import SystemOptions
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights, resolve_weight_split
from hbf.models import load_model
from hbf.util import dump

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from system_band import add_submit_options, evaluate_band

WORK = Path(os.environ.get("HBF_RESULTS_DIR", Path(__file__).resolve().parent / "results"))
REPO = Path.cwd()
BIN = REPO / ".build/hbfsim/8ab183cc5117/build/hbfsim"
RATES = (384, 512, 768, 1024)
CONTEXT = 32768
SUBBATCH = 8192
LAYERS_ON_HBF = 36
MODEL = load_model("llama-3.1-70b")
GPU = load_gpu("b200")
OPTS = SystemOptions(attach="replace", hbm_stacks=4, timing="aic", overlap="serial",
                     kv_consume="staged", strict_hbm_fit=True,
                     weights="split", weight_hbf_layers=LAYERS_ON_HBF)
SPLIT = resolve_weight_split(MODEL, OPTS.weights, weight_hbf_layers=LAYERS_ON_HBF)


def run(rate, batch, label="dense", keep=1.0, sample=False, sample_exact=False, *, submit="refill",
        inflight_pages=None, refill_pages=None, context=CONTEXT, speed_grade=2,
        topology="ocp-16x64", read_ns=None, planes=None):
    overrides = {k: v for k, v in (("read_ns", read_ns), ("planes", planes)) if v is not None}
    cfg = load(topology, stacks=4, stack_interleave="page", aggregate_gb_s=rate,
               batch_pages=SUBBATCH, **overrides)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context))
    # sink_recent keeps full BF16 KV resident while reading a fixed page-aligned window and sink.
    mode = "dense" if keep == 1 else "sink_recent"
    accesses = list(generate(cfg, layout, mode, fraction=keep, count=16))
    selected_layers = {0, LAYERS_ON_HBF} if sample or sample_exact else set(range(MODEL.layers))
    if sample or sample_exact:
        accesses = [access for access in accesses if access.layer in selected_layers]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=LAYERS_ON_HBF)
    resident_pages = sum(hi - lo for lo, hi in meta["resident"])
    high_page = max(hi for _, hi in meta["resident"])
    stored = request_bytes(cfg, layout, MODEL.kv_heads)
    assert not stored["hbm_tier_bytes_per_request"]

    def chunks():
        for chunk in stream:
            if chunk.layer not in selected_layers:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            burst_bytes = int(chunk.burst_bytes.sum())
            bound = max(math.ceil(len(chunk) / cfg.total_units) * cfg.read_ns,
                        burst_bytes / (cfg.stacks * rate))
            if submit == "refill":
                phases = len(set(chunk.cls))
                bound = phases * cfg.read_ns + len(chunk) * cfg.page_bytes / (cfg.stacks * rate)
            row = {
                "step": chunk.step, "layer": chunk.layer,
                "bound_ns": bound,
                "est_ns": None,
                "burst_bytes": burst_bytes, "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            page_counts[chunk.layer] = len(chunk)
            rows[chunk.layer] = row
            yield chunk

    tag_prefix = "pilot-exact" if sample_exact else ("pilot" if sample else label)
    tag = f"{tag_prefix}-{rate}-b{batch}"
    if context != CONTEXT or topology != "ocp-16x64" or speed_grade != 2 or read_ns is not None:
        tag += f"-{context // 1024}k-{topology}-g{speed_grade}-tr{cfg.read_ns:g}"
    if submit == "fence":
        tag += "-fence"
    out = WORK / tag
    assert not out.exists(), out
    rows, page_counts = {}, {}
    _, h_layers, h_steps, stats = simulate_trace(
        cfg, AddressTrace(meta, chunks()), out, binary=BIN, streaming=True, speed_grade=speed_grade,
        die_blocking=True, initial_free_blocks_erased=True, submit=submit,
        inflight_pages=inflight_pages, refill_pages=refill_pages,
    )
    assert len(h_steps) == 1
    assert {row["layer"] for row in h_layers} == selected_layers
    assert stats["total_read_pages"] == sum(page_counts.values())
    assert stats["total_read_pages"] == stats["total_media_page_reads"]
    assert not stats["total_write_pages"]
    assert not stats["total_read_buffer_hits"]
    for layer_row in h_layers:
        assert page_counts[layer_row["layer"]] == layer_row["read_pages"]
        if submit == "refill":
            assert layer_row["hbfsim_ns"] + 0.02 >= rows[layer_row["layer"]]["bound_ns"]
    timing = {row["layer"]: row["hbfsim_ns"] for row in h_layers}
    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch,
        "stacks": cfg.stacks, "all_stacks": True, "weights_in_trace": True,
        "hbf_timing": "hbfsim", "kv_format": "bf16", "selection": "static", "context": context,
    }
    metadata = {
        "case": tag, "mode": mode, "requested_recent_fraction": keep,
        "context": context, "subbatch_pages": SUBBATCH,
        "device": asdict(cfg), "hbf_usable_pages": cfg.total_capacity_pages,
        "hbf_resident_pages": resident_pages, "hbf_high_page": high_page,
        "weights": meta["weights"], "system": meta_system, "submit": submit, "speed_grade": speed_grade,
    }
    if sample:
        report = []
        kv_per_batch = page_counts[LAYERS_ON_HBF] // batch
        for n in range(1, 17):
            # Pilot only. Full points replay the actual addresses and subbatches for that batch.
            predicted = {}
            for layer in range(MODEL.layers):
                ref = 0 if layer < LAYERS_ON_HBF else LAYERS_ON_HBF
                weight_bytes = SPLIT.layer_hbf_bytes[layer]
                kv_bytes = rows[LAYERS_ON_HBF]["burst_bytes"]
                predicted[layer] = timing[ref] * (kv_bytes * n / batch + weight_bytes) / rows[ref]["burst_bytes"]
            result_rows = [
                dict(rows[LAYERS_ON_HBF], layer=layer, bound_ns=0,
                     burst_bytes=kv_per_batch * n * cfg.page_bytes + SPLIT.layer_hbf_bytes[layer],
                     attended_tokens=n * MODEL.kv_heads * context,
                     attended_elements=2 * n * MODEL.kv_heads * context * MODEL.head_dim)
                for layer in range(MODEL.layers)
            ]
            _, band, fits = evaluate_band(
                result_rows, MODEL, GPU, OPTS, meta_system | {"batch": n, "analysis_batch": n},
                {(0, layer): time for layer, time in predicted.items()}, 0)
            report.append({"batch": n, "pilot_tpot_ms": band["serial-staged"],
                           "tpot_band_ms": band, "hbm_fit_by_mode": fits})
        dump(out / "experiment.json", metadata | {"predictions": report})
        print(tag, [(r["batch"], round(r["pilot_tpot_ms"], 2)) for r in report[:10]], flush=True)
        return

    if sample_exact:
        for layer in range(MODEL.layers):
            if layer not in timing:
                ref = 0 if layer < LAYERS_ON_HBF else LAYERS_ON_HBF
                rows[layer] = dict(rows[ref], layer=layer)
                timing[layer] = timing[ref]
    result, tpot_band, hbm_band = evaluate_band(
        [rows[layer] for layer in range(MODEL.layers)], MODEL, GPU, OPTS, meta_system,
        {(0, layer): time for layer, time in timing.items()}, 0)
    summary = result.steps[0]
    assert result.context["aic_commit"], "AIC tables must be available"
    if not sample_exact:
        assert abs(summary["hbf_read_est_ns"] - h_steps[0]["hbfsim_ns"]) < 1
    with (out / "system_steps.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    dump(out / "experiment.json", metadata | {
        "aic": {key: value for key, value in result.context.items() if key.startswith("aic_")},
        "hbm_required_gb": result.context["hbm_required_gb"], "result": summary,
        "tpot_band_ms": tpot_band, "hbm_fit_by_mode": hbm_band,
        "sample_exact": sample_exact, "replayed_read_ns": h_steps[0]["hbfsim_ns"],
        "hbf_read_pages": stats["total_read_pages"], "kv_read_pages": stats["cls_counts"]["kv"],
        "weight_read_pages": stats["cls_counts"]["weight"],
    })
    print(tag, f"TPOT={summary['tpot_hbf_est_ns']/1e6:.4f}ms", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("keep", type=float, nargs="?", default=1)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--sample", action="store_true")
    sampling.add_argument("--sample-exact", action="store_true")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--speed-grade", type=int, default=2)
    parser.add_argument("--topology", default="ocp-16x64")
    parser.add_argument("--read-ns", type=float)
    parser.add_argument("--planes", type=int)
    add_submit_options(parser)
    args = parser.parse_args()
    label = f"recent{round(args.keep*1000):04}" if args.keep != 1 else "dense"
    run(label=label, **vars(args))
