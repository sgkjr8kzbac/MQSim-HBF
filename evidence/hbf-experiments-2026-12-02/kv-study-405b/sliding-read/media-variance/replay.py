"""Measure same-address retries, same-plane cold reads, and array tR variance."""
import argparse
from collections import Counter
import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mixed"))
from mixed import (
    BIN, CONTEXT, HBF_LAYERS, MODEL, OPTS, PAGE, REFILL, WINDOW, AddressTrace,
    HbfSimSession, Mixer, Shape, StripedContiguous, attach_read_weights, generate,
    hbfsim_geometry, iter_trace, load, physical_coords_array, resident_block_count,
    validate, write_config, write_csv,
)
from performance import GPU, communication
from lower_bounds import make_rows
from system_band import evaluate_band

RATES = (0, .0001, .001, .01)
BATCH = 8
SAMPLE = (0, 17, 35, 36, 63, 92, 125)


def replay(mixer, addresses, sampled, start, substitute=None):
    pending = []
    retries = []
    cursor = retry_count = 0
    last_finish = start
    while cursor < len(addresses) or retries:
        ready = max(start, mixer.origin)
        nleft = len(addresses) - cursor
        n_required = min(REFILL, nleft + len(retries))
        waiting = n_required - (WINDOW - len(pending))
        if waiting > 0:
            ready = max(ready, heapq.nsmallest(waiting, pending)[-1])
        if retries and not nleft:
            ready = max(ready, retries[0][0])
        while pending and pending[0] <= ready:
            heapq.heappop(pending)
        capacity = WINDOW - len(pending)
        ready_retries = []
        while retries and retries[0][0] <= ready and len(ready_retries) < capacity:
            _, address = heapq.heappop(retries)
            ready_retries.append(address)
        retry_count += len(ready_retries)
        next_cursor = cursor + min(capacity - len(ready_retries), nleft)
        batch = ready_retries + addresses[cursor:next_cursor]
        completions = mixer.issue("R", batch, ready, allow_read_buffer_hits=substitute is None)
        original_completions = completions[len(ready_retries):]
        for index, finish in enumerate(original_completions, cursor):
            if sampled[index]:
                address = addresses[index]
                heapq.heappush(retries, (finish, substitute(address) if substitute else address))
        for finish in completions:
            heapq.heappush(pending, finish)
        last_finish = max(last_finish, max(completions))
        cursor = next_cursor
    assert retry_count == np.count_nonzero(sampled)
    return last_finish, retry_count


def plane_mc(counts, rng, trials):
    """Independent uniform tR draws for each page, then take the slowest plane."""
    maxima = np.zeros(trials)
    for count, planes in sorted(Counter(counts.tolist()).items()):
        if not count:
            continue
        for lo in range(0, trials, 8):
            end = min(lo + 8, trials)
            draws = rng.uniform(3, 5, size=(end - lo, planes, count)).sum(axis=-1)
            maxima[lo:end] = np.maximum(maxima[lo:end], draws.max(axis=1))
    fixed = float(counts.max()) * 4
    return fixed, float(maxima.mean()), float(np.percentile(maxima, 95))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=1202)
    parser.add_argument("--trials", type=int, default=500)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    chosen = set(range(MODEL.layers) if args.full else SAMPLE)
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024, batch_pages=WINDOW)
    geom = hbfsim_geometry(cfg, speed_grade=2)
    layout = StripedContiguous(cfg, Shape(MODEL.layers, BATCH * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
    accesses = [a for a in generate(cfg, layout, "dense") if a.layer in chosen]
    meta, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    static = resident_block_count(cfg, meta["resident"])
    phases, analytical = [], []
    samples = {}
    rng = np.random.default_rng(args.seed)
    for chunk in stream:
        if chunk.layer not in chosen:
            continue
        validate(cfg, AddressTrace(meta, [chunk]))
        for kind in ("kv", "weight"):
            lpa = chunk.lpa[chunk.cls == kind]
            if not len(lpa):
                continue
            stack, channel, die, plane, _, _, addr = physical_coords_array(cfg, lpa, geom=geom)
            phases.append((chunk.layer, kind, addr))
            indices = ((stack * geom.channels_per_stack + channel) * geom.dies_per_channel + die
                       ) * geom.planes_per_die + plane
            counts = np.bincount(indices, minlength=cfg.total_units)
            key = tuple(sorted(Counter(counts.tolist()).items()))
            if key not in samples:
                samples[key] = plane_mc(counts, rng, args.trials)
            fixed, mean, p95 = samples[key]
            analytical.append({"layer": chunk.layer, "phase": kind, "pages": len(lpa), "fixed_4us": fixed,
                               "uniform_mean_us": mean, "uniform_p95_us": p95, "trials": args.trials})
    write_csv(args.output / "tr-variation.csv", analytical)

    summary = []
    assert static < geom.blocks_per_plane
    block_bytes = geom.pages_per_block * PAGE
    plane_bytes = geom.blocks_per_plane * block_bytes
    original_pages = sum(len(a) for _, _, a in phases)

    for mode, prob in [("same-address", p) for p in RATES] + [("cold-same-plane", p) for p in RATES[1:]]:
        path = args.output / f"{mode}-p{prob:g}"
        config = path / "hbfsim.cfg"
        write_config(cfg, config, geom=geom, die_blocking=True, initial_free_blocks_erased=True)
        cold_reads = mode == "cold-same-plane"
        alias_pages = Counter()

        def substitute(address):
            plane_start = address // plane_bytes * plane_bytes
            offset = alias_pages[plane_start]
            assert offset < geom.pages_per_block
            alias_pages[plane_start] += 1
            return plane_start + static * block_bytes + offset * PAGE

        times = Counter()
        retries = 0
        rows = []
        with HbfSimSession(config, path, binary=BIN, static_blocks_per_plane=static + cold_reads) as session:
            mixer = Mixer(session)
            frontier = 0.0
            for layer, kind, addresses in phases:
                rng = np.random.default_rng([args.seed, layer, int(kind == "weight")])
                sampled = rng.random(len(addresses)) < prob
                hits_before = mixer.events["read_buffer_hits"]
                finish, retried = replay(mixer, addresses.tolist(), sampled, frontier,
                                         substitute if cold_reads else None)
                elapsed = finish - frontier
                assert elapsed + 0.02 >= cfg.read_ns + len(addresses) * PAGE / (cfg.stacks * cfg.aggregate_gb_s)
                assert hits_before <= mixer.events["read_buffer_hits"] <= hits_before + retried
                times[layer] += elapsed
                retries += retried
                rows.append({"layer": layer, "phase": kind, "pages": len(addresses),
                             "retries": retried, "retry_buffer_hits": mixer.events["read_buffer_hits"] - hits_before,
                             "elapsed_ns": elapsed})
                frontier = finish
            hits = mixer.events["read_buffer_hits"]
            assert mixer.events["page_reads"] == original_pages + retries - hits
            if cold_reads:
                paired = next(row for row in summary if row["p"] == prob)
                assert hits == 0 and sum(alias_pages.values()) == retries == paired["retry_pages"]
        write_csv(path / "phase-timing.csv", rows)
        sampled_ms = sum(times.values()) / 1e6
        for layer in range(MODEL.layers):
            if layer not in chosen:
                matched = [times[i] for i in chosen if (i < HBF_LAYERS) == (layer < HBF_LAYERS)]
                times[layer] = math.fsum(matched) / len(matched)
        meta_system = {"batch": BATCH, "analysis_batch": BATCH, "stacks": cfg.stacks,
                       "all_stacks": True, "weights_in_trace": True, "kv_format": "bf16",
                       "selection": "static", "context": CONTEXT,
                       "kv_bytes_per_request": 2 * SUBBATCH_EQ * PAGE * MODEL.layers}
        _, band, fit = evaluate_band(make_rows(1024, 128, BATCH, "bf16"), MODEL, GPU, OPTS,
                                    meta_system, {(0, layer): ns for layer, ns in times.items()},
                                    communication(BATCH))
        baseline = summary[0] if summary else None
        row = {"mode": mode, "p": prob, "layers": len(chosen), "retry_pages": retries,
               "retry_buffer_hits": hits, "retry_media_reads": retries - hits, "sample_hbf_ms": sampled_ms,
               "modeled_hbf_ms": sum(times.values()) / 1e6, "tpot_band_ms": band, "hbm_fit_by_mode": fit,
               "delta_ms_by_mode": {key: ms - (baseline["tpot_band_ms"][key] if baseline else ms)
                                    for key, ms in band.items()}}
        (path / "experiment.json").write_text(json.dumps(row, indent=2) + "\n")
        print(row, flush=True)
        summary.append(row)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


SUBBATCH_EQ = CONTEXT * MODEL.head_dim * 2 // PAGE

if __name__ == "__main__":
    main()
