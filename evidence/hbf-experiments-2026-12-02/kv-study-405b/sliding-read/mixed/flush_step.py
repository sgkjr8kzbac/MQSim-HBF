"""Sample synchronized BF16 tail-page flushes across a decode step."""
import argparse
import csv
import json
import math
import subprocess

import numpy as np

from mixed import (
    OUT, BIN, CONTEXT, HBF_LAYERS, MODEL, OPTS, PAGE, WINDOW,
    AddressTrace, Case, HbfSimSession, Mixer, Shape, StripedContiguous,
    attach_read_weights, encode_physical_address, generate, hbfsim_geometry, iter_trace,
    load, physical_coords_array, resident_block_count, validate, write_config, write_csv,
)

LAYERS = {0, 17, 35, 36, 63, 92, 125}


def run(batch):
    rate = 1024
    folder = OUT / f"flush-step-b{batch}"
    if (folder / "result.json").exists():
        raise ValueError(f"Existing result: {folder}")
    old = "origin/tmp/hbf-experiments-2026-12-01"
    base = f"evidence/hbf-experiments-2026-12-01/kv-study-405b/sliding-read/full-{rate}-b{batch}-refill1024"
    def reference(name):
        return subprocess.check_output(["git", "show", f"{old}:{base}/{name}"])
    full = json.loads(reference("result.json"))
    baseline = {int(r["layer"]): float(r["elapsed_ns"]) / 1000
                for r in csv.DictReader(reference("phase-timing.csv").decode().splitlines()) if r["kind"] == "kv"}
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=rate, batch_pages=WINDOW)
    geom = hbfsim_geometry(cfg, speed_grade=2)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
    accesses = [a for a in generate(cfg, layout, "dense") if a.layer in LAYERS]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    static = resident_block_count(cfg, meta["resident"])
    config = folder / "hbfsim.cfg"
    write_config(cfg, config, geom=geom, die_blocking=True, initial_free_blocks_erased=True)
    assert config.read_bytes() == reference("hbfsim.cfg")
    # Each request appends one full K page and one full V page at this layer
    # when a 16-token BF16 tail buffer has reached its flush boundary.
    pages_per_layer = 2 * batch * MODEL.kv_heads
    assert pages_per_layer <= 64
    records = []
    for chunk in stream:
        layer = chunk.layer
        if layer not in LAYERS:
            continue
        validate(cfg, AddressTrace(meta, [chunk]))
        lpa = chunk.lpa[chunk.cls == "kv"]
        assert len(lpa) == 2 * WINDOW * batch
        reads = physical_coords_array(cfg, lpa, geom=geom)[-1].tolist()
        # Send the current layer's write requests to distinct dies. Rotate
        # the dies used between sampled layers while retaining striping.
        tiles = [(layer * 7 + j) % 64 for j in range(pages_per_layer)]
        programs = [encode_physical_address(geom, tile % 4, tile // 4, 0, 0, static + 1, 0)
                    for tile in tiles]
        assert not set(programs).intersection(reads)
        case = Case("flush-before-read", (0.0,), pages_per_layer)
        with HbfSimSession(config, folder / f"layer-{layer}", binary=BIN, static_blocks_per_plane=static,
                           published_blocks_per_plane=geom.blocks_per_plane-static) as session:
            result, write_events = Mixer(session).run(reads, [(0.0, programs)], case)
        assert result["page_reads"] == len(reads) and result["page_programs"] == len(programs)
        assert result["block_erases"] == 0
        assert result["writes_finished_us"] <= result["read_layer_us"]
        assert result["read_layer_us"] >= baseline[layer]
        records.append(dict(layer=layer, reads=len(reads), programs=len(programs), dies=len(tiles),
            pure_kv_us=baseline[layer], mixed_kv_us=result["read_layer_us"], page_p99_us=result["read_page_p99_us"],
            extra_kv_us=result["read_layer_us"] - baseline[layer], write_finish_us=write_events[0]["finish_us"]))
        print(batch, records[-1], flush=True)
    assert {r["layer"] for r in records} == LAYERS
    extra = math.fsum(r["extra_kv_us"] for r in records) * MODEL.layers / len(records) / 1000
    point = dict(batch=batch, sampled_layers=len(records), full_layers=MODEL.layers,
                 full_step_program_pages=pages_per_layer * MODEL.layers,
                 average_pages_per_step=pages_per_layer * MODEL.layers / 16,
                 pure_tpot_ms=full["tpot_ms"], modeled_step_extra_ms=extra,
                 modeled_flush_step_tpot_ms=full["tpot_ms"] + extra,
                 sample_extra_min_us=min(r["extra_kv_us"] for r in records),
                 sample_extra_max_us=max(r["extra_kv_us"] for r in records))
    write_csv(folder / "samples.csv", records)
    (folder / "result.json").write_text(json.dumps(point, indent=2) + "\n")
    print(point, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=int, choices=(8, 12))
    run(p.parse_args().batch)
