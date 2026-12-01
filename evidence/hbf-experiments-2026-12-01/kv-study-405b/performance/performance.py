"""Replay one active decode step from Llama 3.1 405B (TP8) on native 4-stack HBFSim."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import math
from pathlib import Path
import time

import numpy as np

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.aic import load_aic_tables
from hbf.ext.system.evaluate import SystemOptions, check_hbm_capacity, evaluate
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.addrtrace import AddressTrace, iter_trace, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import attach_read_weights, resolve_weight_split
from hbf.models import ModelSpec
from hbf.util import dump

WORK = Path(__file__).resolve().parent
REPO = Path.cwd()
BIN = REPO / ".build/hbfsim/8ab183cc5117/build/hbfsim"
RATES = (384, 512, 768, 1024)
TP = 8
SUBBATCH = 8192
HBF_LAYERS = 36
FULL = ModelSpec("llama-3.1-405b", layers=126, hidden=16384, q_heads=128, kv_heads=8,
                 head_dim=128, intermediate=53248, vocab=128256,
                 source="Meta The Llama 3 Herd of Models, Table 3, https://arxiv.org/html/2407.21783")
MODEL = replace(FULL, name=FULL.name + "-tp8-rank", q_heads=FULL.q_heads // TP,
                kv_heads=FULL.kv_heads // TP, intermediate=FULL.intermediate // TP, vocab=FULL.vocab // TP)
assert MODEL.weights_bytes * TP == FULL.weights_bytes
GPU = load_gpu("b200")
OPTS = SystemOptions(attach="replace", hbm_stacks=4, timing="aic", overlap="serial",
                     kv_consume="staged", strict_hbm_fit=True,
                     weights="split", weight_hbf_layers=HBF_LAYERS)
SPLIT = resolve_weight_split(MODEL, OPTS.weights, weight_hbf_layers=HBF_LAYERS)
FORMATS = {"bf16": "bf16", "fp8": "fp8", "int4": "int4:group=128,fused=1"}
SAMPLE_LAYERS = {0, HBF_LAYERS - 1, HBF_LAYERS, MODEL.layers - 1}


def communication(batch):
    """Two sequential TP all-reduces per layer and one for embeddings, then logits gather."""
    tables = load_aic_tables(GPU.name)
    # The pinned AIC NCCL collector stores half-precision element counts, after dividing
    # the nccl-tests payload in bytes by two. All-gather uses the total receive count.
    hidden_elements = batch * MODEL.hidden
    hidden_ms = tables.query_comm_ms("all_reduce", TP, hidden_elements, dtype="half")
    logits_ms = tables.query_comm_ms("all_gather", TP, batch * FULL.vocab, dtype="half")
    assert hidden_ms and logits_ms
    return hidden_ms * (2 * MODEL.layers + 1) + logits_ms


def calibrated_tpot_ms(experiment):
    """Recompute system TPOT without replaying its already measured HBF events."""
    return experiment["result"]["tpot_hbf_est_ns"] / 1e6 + communication(experiment["batch"])


def case_name(rate, ctx, batch, fmt, keep=1, pilot=False, subbatch=SUBBATCH):
    key = f"{ctx}k-{rate}-b{batch}-{fmt}"
    if keep < 1:
        key += f"-recent{int(keep * 1000):03}"
    if subbatch != SUBBATCH:
        key += f"-sb{subbatch}"
    return f"pilot-{key}" if pilot else key


def run(rate, ctx, batch, fmt="bf16", keep=1, pilot=False, subbatch=SUBBATCH):
    start = time.monotonic()
    context = ctx * 1024
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate,
               batch_pages=subbatch)
    kv_format = parse_format(FORMATS[fmt], MODEL.head_dim, MODEL.q_heads)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context),
                               tensors=kv_format.tensors)
    mode = "dense" if keep == 1 else "sink_recent"
    selected = SAMPLE_LAYERS if pilot else set(range(MODEL.layers))
    accesses = [a for a in generate(cfg, layout, mode, fraction=keep, count=16) if a.layer in selected]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    stored = request_bytes(cfg, layout, MODEL.kv_heads)
    assert not stored["hbm_tier_bytes_per_request"]
    rows = {}
    batch_info = {}
    per_stack = Counter()

    def chunks():
        for chunk in stream:
            if chunk.layer not in selected:
                continue
            validate(cfg, AddressTrace(meta, [chunk]))
            kv = chunk.cls == "kv"
            counts = np.bincount(chunk.subbatch)
            assert np.all(counts > 0)
            groups = np.flatnonzero(np.diff(chunk.subbatch)) + 1
            first = np.r_[0, groups]
            kv_subbatches = kv[first]
            assert np.array_equal(np.repeat(kv_subbatches, counts), kv)
            hbf_bytes = int(chunk.burst_bytes.sum())
            media = len(chunk) * cfg.page_bytes
            # A full media page traverses the NAND channel, even for a partially used host burst.
            floor_ns = len(counts) * cfg.read_ns + media / (cfg.stacks * rate)
            rows[chunk.layer] = {
                "step": chunk.step, "layer": chunk.layer, "bound_ns": floor_ns, "est_ns": None,
                "burst_bytes": hbf_bytes, "hbm_bytes": chunk.hbm_bytes,
                "attended_tokens": chunk.attended_tokens, "attended_elements": chunk.attended_elements,
                "dequant_ops": chunk.dequant_ops,
            }
            for i, (n, is_kv) in enumerate(zip(counts, kv_subbatches)):
                batch_info[chunk.layer, i] = (n, "kv" if is_kv else "weight")
            # page interleave sends LPA modulo 4 to that stack.
            for stack, pages in enumerate(np.bincount(chunk.lpa % cfg.stacks, minlength=cfg.stacks)):
                per_stack[stack] += int(pages)
            yield chunk

    tag = case_name(rate, ctx, batch, fmt, keep, pilot, subbatch)
    out = WORK / tag
    assert not out.exists(), out
    b_rows, h_layers, h_steps, stats = simulate_trace(cfg, AddressTrace(meta, chunks()), out,
        binary=BIN, streaming=True, speed_grade=2, die_blocking=True, initial_free_blocks_erased=True)
    assert len(h_steps) == 1 and {row["layer"] for row in h_layers} == selected
    assert stats["total_read_pages"] == stats["total_media_page_reads"] == sum(per_stack.values())
    assert not stats["total_write_pages"] and not stats["total_read_buffer_hits"]
    assert len(batch_info) == len(b_rows)
    measured_by_class = Counter()
    n_batches = Counter()
    for sub in b_rows:
        n, kind = batch_info[sub["layer"], sub["subbatch"]]
        assert n == sub["read_pages"] == sub["media_page_reads"]
        assert sub["hbfsim_ns"] + 0.01 >= cfg.read_ns + n * cfg.page_bytes / (cfg.stacks * rate)
        measured_by_class[kind] += sub["hbfsim_ns"]
        n_batches[kind] += 1

    event_time = {r["layer"]: r["hbfsim_ns"] for r in h_layers}
    for layer, hbf_ns in event_time.items():
        assert hbf_ns + 0.02 >= rows[layer]["bound_ns"]
    if pilot:
        # Approximate only: average two measured layers each of weight+KV and KV-only.
        hbf_times = [sum(event_time[i] for i in selected if (i < HBF_LAYERS) == category) / 2
                     for category in (False, True)]
        for i in range(MODEL.layers):
            if i not in event_time:
                event_time[i] = hbf_times[i < HBF_LAYERS]
                ref = 0 if i < HBF_LAYERS else HBF_LAYERS
                rows[i] = rows[ref] | {"layer": i}
    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch, "stacks": cfg.stacks,
        "all_stacks": True, "weights_in_trace": True, "hbf_timing": "hbfsim", "kv_format": fmt,
        "selection": "static", "context": context,
    }
    result = evaluate([rows[i] for i in range(MODEL.layers)], MODEL, GPU, OPTS, meta_system,
                      event_layer_times={(0, layer): ns for layer, ns in event_time.items()})
    row = result.steps[0]
    # Check HBM against room for the entire largest layer's KV and HBF weights as well as activations.
    staging_bytes = max(r["burst_bytes"] for r in rows.values())
    capacity = check_hbm_capacity(MODEL, GPU, batch=batch, options=OPTS, hbf_stacks=cfg.stacks,
                                  hbm_kv_bytes=0, staging_bytes=staging_bytes,
                                  weights_on_hbm_frac=SPLIT.hbm_frac, include_activations=True, strict=True)
    assert result.context["aic_commit"] and result.context["hbf_fits_hbm"]
    if not pilot:
        assert abs(row["hbf_read_est_ns"] - h_steps[0]["hbfsim_ns"]) < 1
        assert abs(row["hbf_read_est_ns"] - sum(measured_by_class.values())) < 1
    assert math.isclose(row["tpot_hbf_est_ns"], row["hbf_read_est_ns"] + row["gpu_ns"], abs_tol=0.01)
    high_page = max(hi for _, hi in meta["resident"])
    result_ns = row["tpot_hbf_est_ns"] + communication(batch) * 1e6
    dump(out / "experiment.json", {
        "case": tag, "pilot": pilot, "format": fmt, "format_spec": asdict(kv_format),
        "mode": mode, "requested_recent_fraction": keep,
        "logical_context": context, "batch": batch, "tp": TP, "representative_ranks": 1,
        "system": meta_system, "model": asdict(FULL), "model_shard": asdict(MODEL),
        "gpu": asdict(GPU), "options": asdict(OPTS), "device": asdict(cfg),
        "hbf_usable_pages": cfg.total_capacity_pages, "hbf_high_page": high_page,
        "hbf_resident_pages": sum(hi - lo for lo, hi in meta["resident"]),
        "weights": meta["weights"], "hbm_capacity_with_staging": asdict(capacity),
        "aic": {key: value for key, value in result.context.items() if key.startswith("aic_")},
        "result": row, "tp_communication_ms": communication(batch), "tp_nccl_count_unit": "half-elements",
        "tpot_ms": result_ns / 1e6, "tokens_per_s": batch * 1e9 / result_ns,
        "device_ms_for_replayed_layers": h_steps[0]["hbfsim_ns"] / 1e6,
        "kv_device_ms_for_replayed_layers": measured_by_class["kv"] / 1e6,
        "weight_device_ms_for_replayed_layers": measured_by_class["weight"] / 1e6,
        "subbatches": dict(n_batches), "pages_by_stack": dict(per_stack),
        "hbf_read_pages": stats["total_read_pages"], "kv_read_pages": stats["cls_counts"]["kv"],
        "weight_read_pages": stats["cls_counts"]["weight"],
        "dequant_ms_full": sum(r["dequant_ns"] for r in result.layers) / 1e6,
        "wall_s": time.monotonic() - start,
    })
    print(tag, f"TPOT={result_ns/1e6:.4f}ms", f"wall={time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("ctx", type=int, choices=(32, 64, 128))
    parser.add_argument("batch", type=int)
    parser.add_argument("fmt", choices=FORMATS)
    parser.add_argument("--keep", type=float, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--subbatch", type=int, default=SUBBATCH)
    args = parser.parse_args()
    run(args.rate, args.ctx, args.batch, args.fmt, args.keep, args.pilot, args.subbatch)
