"""Replay one active decode step from Llama 3.1 405B (TP8) on native 4-stack HBFSim."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import os
import sys
import time

import numpy as np

from hbf.backends.hbfsim.run import simulate_trace
from hbf.cli import request_bytes
from hbf.device.config import load
from hbf.ext.system.aic import load_aic_tables
from hbf.ext.system.evaluate import SystemOptions, evaluate
from hbf.ext.system.gpu import load_gpu
from hbf.frontend.addrtrace import AddressTrace, iter_trace, page_chunk, validate
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate, share
from hbf.frontend.weights import attach_read_weights, resolve_weight_split
from hbf.models import ModelSpec
from hbf.util import dump

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from system_band import add_submit_options, evaluate_band

WORK = Path(os.environ.get("HBF_RESULTS_DIR", Path(__file__).resolve().parent / "results"))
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


def read_experiment(path, cfg):
    result = json.loads(path.read_text())
    if result.get("hbf_usable_pages") != cfg.total_capacity_pages:
        raise ValueError(f"Cached HBF capacity differs in {path}. Use a fresh HBF_RESULTS_DIR.")
    return result


def uniform_page_chunks(cfg, layout, selected, fraction):
    """Uniformly sample token pages per request and read the matching K and V pages.

    Use the same per-layer seed in a pilot and a full replay. Lower one layer at a time
    so full-model random runs do not materialize millions of Access objects.
    """
    assert len(layout.tensors) == 2 and not layout.hbm_tensors
    blocks = layout.blocks(0)
    tpp = layout.tokens_per_page[0]
    assert blocks == layout.blocks(1) and tpp == layout.tokens_per_page[1]
    assert blocks * tpp == layout.shape.context
    count = share(blocks, fraction)
    for layer in sorted(selected):
        rng = np.random.default_rng([1, layer])
        picked = np.concatenate([rng.choice(blocks, count, replace=False)
                                 for _ in range(layout.shape.kv_heads)])
        heads = np.repeat(np.arange(layout.shape.kv_heads), count)
        lpas = np.sort(np.concatenate([layout.lpa_array(layer, heads, tensor, picked)
                                       for tensor in range(2)]))
        assert len(lpas) == 2 * count * layout.shape.kv_heads
        tokens = count * layout.shape.kv_heads * tpp
        chunk = page_chunk(cfg, 0, layer, lpas, "R", "kv")
        chunk.attended_tokens = tokens
        chunk.tensor_tokens = {t.name: tokens for t in layout.tensors}
        chunk.attended_elements = tokens * sum(t.attended_dims for t in layout.tensors)
        chunk.hbf_elements = tokens * sum(t.logical for t in layout.tensors)
        yield chunk


def run(rate, ctx, batch, fmt="bf16", keep=1, pilot=False, subbatch=SUBBATCH, *,
        submit="refill", inflight_pages=None, refill_pages=None, topology="ocp-16x64",
        speed_grade=2, read_ns=None, selection_mode=None, sample_layers=None, priority_metrics=False):
    start = time.monotonic()
    context = ctx * 1024
    cfg = load(topology, stacks=4, stack_interleave="page", aggregate_gb_s=rate,
               batch_pages=subbatch, **({"read_ns": read_ns} if read_ns is not None else {}))
    kv_format = parse_format(FORMATS[fmt], MODEL.head_dim, MODEL.q_heads)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, context),
                               tensors=kv_format.tensors)
    mode = selection_mode or ("dense" if keep == 1 else "sink_recent")
    if sample_layers and not pilot:
        raise ValueError("--sample-layers requires --pilot")
    selected = set(sample_layers or SAMPLE_LAYERS) if pilot else set(range(MODEL.layers))
    if not selected <= set(range(MODEL.layers)) or (pilot and not (any(l < HBF_LAYERS for l in selected)
                                                                and any(l >= HBF_LAYERS for l in selected))):
        raise ValueError("Pilot sampling requires both weight+KV and KV-only layers")
    if mode == "uniform_pages" and fmt == "bf16":
        meta, _ = iter_trace(cfg, layout, (), stream_reads=True)
        stream = uniform_page_chunks(cfg, layout, selected, keep)
    else:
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
            starts = len(counts) if submit == "fence" else len(set(kv_subbatches))
            floor_ns = starts * cfg.read_ns + media / (cfg.stacks * rate)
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
    if topology != "ocp-16x64" or speed_grade != 2 or read_ns is not None or selection_mode:
        tag += f"-{topology}-g{speed_grade}-tr{cfg.read_ns:g}-{mode}"
    if inflight_pages is not None or refill_pages is not None:
        tag += f"-i{inflight_pages}-r{refill_pages}"
    if sample_layers:
        tag += "-l" + "_".join(str(layer) for layer in sorted(selected))
    if submit == "fence":
        tag += "-fence"
    out = WORK / tag
    assert not out.exists(), out
    b_rows, h_layers, h_steps, stats = simulate_trace(cfg, AddressTrace(meta, chunks()), out,
        binary=BIN, streaming=True, speed_grade=speed_grade, die_blocking=True, initial_free_blocks_erased=True,
        submit=submit, inflight_pages=inflight_pages, refill_pages=refill_pages)
    assert len(h_steps) == 1 and {row["layer"] for row in h_layers} == selected
    assert stats["total_read_pages"] == stats["total_media_page_reads"] == sum(per_stack.values())
    assert not stats["total_write_pages"] and not stats["total_read_buffer_hits"]
    assert len(batch_info) == len(b_rows)
    measured_by_class = Counter()
    n_batches = Counter()
    for sub in b_rows:
        n, kind = batch_info[sub["layer"], sub["subbatch"]]
        assert n == sub["read_pages"] == sub["media_page_reads"]
        if submit == "fence":
            assert sub["hbfsim_ns"] + 0.01 >= cfg.read_ns + n * cfg.page_bytes / (cfg.stacks * rate)
        measured_by_class[kind] += sub["hbfsim_ns"]
        n_batches[kind] += 1

    event_time = {r["layer"]: r["hbfsim_ns"] for r in h_layers}
    for layer, hbf_ns in event_time.items():
        assert hbf_ns + 0.02 >= rows[layer]["bound_ns"]
    if pilot:
        # Approximate only: average measured layers separately by weight placement.
        by_class = [[event_time[i] for i in selected if (i < HBF_LAYERS) == category]
                    for category in (False, True)]
        hbf_times = [sum(times) / len(times) for times in by_class]
        for i in range(MODEL.layers):
            if i not in event_time:
                event_time[i] = hbf_times[i < HBF_LAYERS]
                ref = min(k for k in selected if (k < HBF_LAYERS) == (i < HBF_LAYERS))
                rows[i] = rows[ref] | {"layer": i}
    meta_system = stored | {
        "model": MODEL.name, "gpu": GPU.name, "batch": batch, "analysis_batch": batch, "stacks": cfg.stacks,
        "all_stacks": True, "weights_in_trace": True, "hbf_timing": "hbfsim", "kv_format": fmt,
        "attention_dense": mode == "dense", "read_unit": "page",
        "selection": "dynamic" if mode == "uniform_pages" else "static", "context": context,
    }
    comm_ms = communication(batch)
    layer_rows = [rows[i] for i in range(MODEL.layers)]
    events = {(0, layer): ns for layer, ns in event_time.items()}
    details = {} if priority_metrics else None
    result, tpot_band, hbm_band = evaluate_band(
        layer_rows, MODEL, GPU, OPTS, meta_system, events, comm_ms, details=details)
    if priority_metrics:
        original_b200 = evaluate(
            layer_rows, MODEL, GPU,
            replace(OPTS, attach="cascade", hbm_stacks=8, strict_hbm_fit=False),
            meta_system, event_layer_times=events,
        )
        details["linear_compute_floor_ms"] = 2 * batch * sum(
            MODEL.layer_pre_params(layer) + MODEL.layer_post_active_params(layer)
            for layer in range(MODEL.layers)) / GPU.flops * 1e3
        details["attended_tokens_mean_per_request"] = (
            sum(row["attended_tokens"] for row in layer_rows) / (batch * MODEL.kv_heads * MODEL.layers)
        )
        details["all_hbm8_ms"] = original_b200.steps[0]["tpot_hbm_ns"] / 1e6 + comm_ms
        details["all_hbm8_aic_fallbacks"] = original_b200.context.get("aic_fallbacks", [])

    row = result.steps[0]
    assert result.context["aic_commit"]
    if not pilot:
        assert abs(row["hbf_read_est_ns"] - h_steps[0]["hbfsim_ns"]) < 1
        assert abs(row["hbf_read_est_ns"] - sum(measured_by_class.values())) < 1
    # serial-staged waits for HBM writes as well as the media reads.
    gpu = result.context["gpu"]
    stage_ns = row.get("hbm_staging_write_bytes", 0) * 1e9 / gpu.bandwidth
    serial_ns = row["hbf_read_est_ns"] + stage_ns + row["gpu_ns"]
    floor_ns = row.get("hbm_bandwidth_floor_ns", 0) + MODEL.layers * gpu.layer_overhead_ns
    assert math.isclose(row["tpot_hbf_est_ns"], max(serial_ns, floor_ns), abs_tol=0.01)
    high_page = max(hi for _, hi in meta["resident"])
    result_ns = tpot_band["serial-staged"] * 1e6
    dump(out / "experiment.json", {
        "case": tag, "pilot": pilot, "format": fmt, "format_spec": asdict(kv_format),
        "mode": mode, "requested_recent_fraction": keep,
        "logical_context": context, "batch": batch, "tp": TP, "representative_ranks": 1,
        "system": meta_system, "model": asdict(FULL), "model_shard": asdict(MODEL),
        "gpu": asdict(GPU), "options": asdict(OPTS), "device": asdict(cfg),
        "hbf_usable_pages": cfg.total_capacity_pages, "hbf_high_page": high_page,
        "hbf_resident_pages": sum(hi - lo for lo, hi in meta["resident"]),
        "weights": meta["weights"], "hbm_fit_by_mode": hbm_band,
        "submit": submit, "inflight_pages": stats.get("inflight_pages"),
        "refill_pages": stats.get("refill_pages"), "speed_grade": speed_grade,
        "tpot_band_ms": tpot_band,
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
        **(details or {}),
    })
    print(tag, f"TPOT={result_ns/1e6:.4f}ms", f"wall={time.monotonic()-start:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("ctx", type=int, choices=(16, 32, 64, 128))
    parser.add_argument("batch", type=int)
    parser.add_argument("fmt", choices=FORMATS)
    parser.add_argument("--keep", type=float, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--priority-metrics", action="store_true")
    parser.add_argument("--sample-layers", nargs="+", type=int)
    parser.add_argument("--subbatch", type=int, default=SUBBATCH)
    add_submit_options(parser)
    parser.add_argument("--topology", default="ocp-16x64")
    parser.add_argument("--speed-grade", type=int, default=2)
    parser.add_argument("--read-ns", type=float)
    parser.add_argument("--selection-mode", choices=("dense", "sink_recent", "uniform_pages"))
    run(**vars(parser.parse_args()))
