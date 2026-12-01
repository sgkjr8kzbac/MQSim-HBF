"""Explore the Fig. 3 mechanism with the local B200 and HBFSim model."""
import csv
import math
from dataclasses import asdict
from pathlib import Path
import sys

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.evaluate import SystemOptions, evaluate
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights, resolve_weight_split
from hbf.models import load_model
from hbf.util import dump

WORK = Path(__file__).resolve().parent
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


def run(rate, batch, label="dense", keep=1.0, sample=False):
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate,
               batch_pages=SUBBATCH)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
    # sink_recent keeps full BF16 KV resident while reading a fixed page-aligned window and sink.
    mode = "dense" if keep == 1 else "sink_recent"
    accesses = list(generate(cfg, layout, mode, fraction=keep, count=16))
    selected_layers = {0, LAYERS_ON_HBF} if sample else set(range(MODEL.layers))
    if sample:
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
            row = {
                "step": chunk.step, "layer": chunk.layer,
                "bound_ns": max(math.ceil(len(chunk) / cfg.total_units) * cfg.read_ns,
                                burst_bytes / (cfg.stacks * rate)),
                "est_ns": None,
                "burst_bytes": burst_bytes, "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            page_counts[chunk.layer] = len(chunk)
            rows[chunk.layer] = row
            yield chunk

    tag = f"{'pilot' if sample else label}-{rate}-b{batch}"
    out = WORK / tag
    assert not out.exists(), out
    rows, page_counts = {}, {}
    _, h_layers, h_steps, stats = simulate_trace(
        cfg, AddressTrace(meta, chunks()), out, binary=BIN, streaming=True, speed_grade=2,
        die_blocking=True, initial_free_blocks_erased=True,
    )
    assert len(h_steps) == 1
    assert {row["layer"] for row in h_layers} == selected_layers
    assert stats["total_read_pages"] == sum(page_counts.values())
    assert stats["total_read_pages"] == stats["total_media_page_reads"]
    assert not stats["total_write_pages"]
    assert not stats["total_read_buffer_hits"]
    for layer_row in h_layers:
        assert page_counts[layer_row["layer"]] == layer_row["read_pages"]
    timing = {row["layer"]: row["hbfsim_ns"] for row in h_layers}
    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch,
        "stacks": cfg.stacks, "all_stacks": True, "weights_in_trace": True,
        "hbf_timing": "hbfsim", "kv_format": "bf16", "selection": "static", "context": CONTEXT,
    }
    metadata = {
        "case": tag, "mode": mode, "requested_recent_fraction": keep,
        "context": CONTEXT, "subbatch_pages": SUBBATCH,
        "device": asdict(cfg), "hbf_usable_pages": cfg.total_capacity_pages,
        "hbf_resident_pages": resident_pages, "hbf_high_page": high_page,
        "weights": meta["weights"], "system": meta_system,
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
                     attended_tokens=n * MODEL.kv_heads * CONTEXT,
                     attended_elements=2 * n * MODEL.kv_heads * CONTEXT * MODEL.head_dim)
                for layer in range(MODEL.layers)
            ]
            result = evaluate(result_rows, MODEL, GPU, OPTS, meta_system | {"batch": n, "analysis_batch": n},
                              event_layer_times={(0, layer): time for layer, time in predicted.items()})
            report.append({"batch": n, "pilot_tpot_ms": result.steps[0]["tpot_hbf_est_ns"] / 1e6})
        dump(out / "experiment.json", metadata | {"predictions": report})
        print(tag, [(r["batch"], round(r["pilot_tpot_ms"], 2)) for r in report[:10]], flush=True)
        return

    result = evaluate([rows[layer] for layer in range(MODEL.layers)], MODEL, GPU, OPTS, meta_system,
                      event_layer_times={(0, layer): time for layer, time in timing.items()})
    summary = result.steps[0]
    assert result.context["aic_commit"], "AIC tables must be available"
    assert result.context["hbf_fits_hbm"]
    assert abs(summary["hbf_read_est_ns"] - h_steps[0]["hbfsim_ns"]) < 1
    with (out / "system_steps.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    dump(out / "experiment.json", metadata | {
        "aic": {key: value for key, value in result.context.items() if key.startswith("aic_")},
        "hbm_required_gb": result.context["hbm_required_gb"], "result": summary,
        "hbf_read_pages": stats["total_read_pages"], "kv_read_pages": stats["cls_counts"]["kv"],
        "weight_read_pages": stats["cls_counts"]["weight"],
    })
    print(tag, f"TPOT={summary['tpot_hbf_est_ns']/1e6:.4f}ms", flush=True)


if __name__ == "__main__":
    rate = int(sys.argv[1])
    batch = int(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[3] == "pilot":
        run(rate, batch, sample=True)
    else:
        keep = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        run(rate, batch, label=f"recent{round(keep*1000):04}" if keep != 1 else "dense", keep=keep)
