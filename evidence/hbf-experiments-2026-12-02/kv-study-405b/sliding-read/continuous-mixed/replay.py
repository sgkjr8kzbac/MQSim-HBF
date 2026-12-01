"""Replay eight consecutive decode layers with independently arriving writes."""
import argparse
from collections import Counter
import heapq
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mixed"))
from mixed import (
    BIN, CONTEXT, HBF_LAYERS, MODEL, OPTS, PAGE, REFILL, WINDOW, AddressTrace,
    HbfSimSession, Mixer, Shape, StripedContiguous, attach_read_weights,
    encode_physical_address, generate, hbfsim_geometry, iter_trace, load,
    physical_coords_array, resident_block_count, validate, write_config, write_csv,
)

LAYERS = tuple(range(32, 40))
IMPORT_BYTES_PER_NS = 2.632
IMPORT_PERIOD_NS = PAGE / IMPORT_BYTES_PER_NS
POLICIES = ("read-only", "before", "after", "dedicated", "deferred")


def read_addresses(cfg, geom, batch, reserve):
    layout = StripedContiguous(cfg, Shape(MODEL.layers, batch * MODEL.kv_heads, MODEL.head_dim, CONTEXT))
    selected = [a for a in generate(cfg, layout, "dense") if a.layer in LAYERS]
    meta, stream = iter_trace(cfg, layout, selected, stream_reads=True)
    meta, stream = attach_read_weights(cfg, meta, stream, MODEL, weights=OPTS.weights,
                                       weight_hbf_layers=HBF_LAYERS)
    static = resident_block_count(cfg, meta["resident"])
    if reserve:
        # Keep the original per-stack LPA order across the 15 readable dies.
        units = (geom.channels_per_stack - 1) * geom.planes_per_die
        static = math.ceil(static * cfg.units / units)
    result = []
    for chunk in stream:
        if chunk.layer not in LAYERS:
            continue
        validate(cfg, AddressTrace(meta, [chunk]))
        for kind in ("kv", "weight"):
            lpa = chunk.lpa[chunk.cls == kind]
            if not len(lpa):
                continue
            if reserve:
                stack, local = lpa % cfg.stacks, lpa // cfg.stacks
                offset, unit = np.divmod(local, units)
                channel, plane = unit % (geom.channels_per_stack - 1), unit // (geom.channels_per_stack - 1)
                block, page = np.divmod(offset, geom.pages_per_block)
                base = (stack * geom.channels_per_stack + channel) * geom.planes_per_die + plane
                addresses = ((base * geom.blocks_per_plane + block) * geom.pages_per_block + page) * PAGE
                assert np.all(block < static)
            else:
                addresses = physical_coords_array(cfg, lpa, geom=geom)[-1]
            result.append((chunk.layer, kind, addresses.tolist()))
    assert {layer for layer, _, _ in result} == set(LAYERS)
    return static, result


def simulate(mixer, reads, geom, static, batch, policy, prefill):
    completed = []
    last_read = write_end = 0.0
    write_queue = []
    latencies = []
    read_phase_ns = []
    decode_pages = 2 * batch
    next_import = IMPORT_PERIOD_NS if prefill else math.inf
    per_bank = Counter()
    tile_index = 0
    deferred = policy == "deferred"
    buffering = 0
    start = 0.0

    def append_writes(arrival, count):
        nonlocal tile_index, buffering
        pages = []
        for i in range(count):
            tile = tile_index
            tile_index += 1
            stack = tile % geom.stacks
            n = tile // geom.stacks
            if policy == "dedicated":
                channel = geom.channels_per_stack - 1
                plane = n % geom.planes_per_die
            else:
                channel = n % geom.channels_per_stack
                plane = n // geom.channels_per_stack % geom.planes_per_die
            bank = stack, channel, plane
            index = per_bank[bank]
            per_bank[bank] += 1
            # Allocate one fresh block per program to avoid write-order dependence.
            block = static + 1 + index
            if block >= geom.blocks_per_plane:
                raise ValueError("Out of fresh write blocks")
            pages.append(encode_physical_address(geom, stack, channel, 0, plane, block, 0))
        write_queue.append((arrival, pages))
        if deferred:
            buffering += count * PAGE

    def earliest(arrival, pages):
        needed = pages - (WINDOW - len(completed))
        if needed > 0:
            arrival = max(arrival, heapq.nsmallest(needed, completed)[-1])
        return max(mixer.origin, arrival)

    def send(op, pages, ready):
        while completed and completed[0] <= ready:
            heapq.heappop(completed)
        finishes = mixer.issue(op, pages, ready)
        for finish in finishes:
            heapq.heappush(completed, finish)
        assert len(completed) <= WINDOW
        return max(finishes)

    def send_write(ready):
        nonlocal write_end
        arrival, pages = write_queue.pop(0)
        finish = send("W", pages, ready)
        latencies.append(finish - arrival)
        write_end = max(write_end, finish)

    for index, (layer, kind, pages) in enumerate(reads):
        first_in_layer = index == 0 or reads[index - 1][0] != layer
        last_in_layer = index == len(reads) - 1 or reads[index + 1][0] != layer
        if first_in_layer and policy in ("before", "dedicated"):
            append_writes(start, decode_pages)
        cursor = 0
        phase_end = start
        while True:
            next_read = earliest(start, min(REFILL, len(pages) - cursor)) if cursor < len(pages) else math.inf
            next_write = earliest(*(
                (write_queue[0][0], len(write_queue[0][1])))) if write_queue and not deferred else math.inf
            actionable_import = next_import if cursor < len(pages) or next_import <= phase_end else math.inf
            if min(next_read, next_write, actionable_import) >= phase_end and cursor == len(pages):
                break
            if actionable_import <= min(next_read, next_write):
                append_writes(actionable_import, 1)
                next_import += IMPORT_PERIOD_NS
            elif next_write <= next_read:
                send_write(next_write)
            else:
                while completed and completed[0] <= next_read:
                    heapq.heappop(completed)
                count = min(WINDOW - len(completed), len(pages) - cursor)
                phase_end = max(phase_end, send("R", pages[cursor:cursor + count], next_read))
                cursor += count
        read_phase_ns.append(phase_end - start)
        last_read = start = phase_end
        if last_in_layer and policy in ("after", "deferred"):
            append_writes(start, decode_pages)
    while write_queue:
        arrival, pages = write_queue[0]
        ready = earliest(max(arrival, last_read) if deferred else arrival, len(pages))
        send_write(ready)
    assert mixer.events["page_reads"] == sum(len(pages) for _, _, pages in reads)
    assert mixer.events["page_programs"] == tile_index
    assert not mixer.events["block_erases"]
    return {"read_ms": last_read / 1e6, "all_work_ms": max(last_read, write_end) / 1e6,
            "read_gb_s_per_stack": mixer.events["page_reads"] * PAGE / geom.stacks / last_read,
            "writes": tile_index, "hbm_buffer_kib": buffering / 1024,
            "write_mean_us": statistics.mean(latencies) / 1000 if latencies else None,
            "write_p95_us": float(np.percentile(latencies, 95)) / 1000 if latencies else None,
            "write_max_us": max(latencies, default=0) / 1000,
            "phase_ms": sum(read_phase_ns) / 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("batch", type=int, choices=(8, 12))
    parser.add_argument("--blocking", choices=("die", "plane"), required=True)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024, batch_pages=WINDOW)
    geom = hbfsim_geometry(cfg, speed_grade=2)
    policies = ("read-only", *(p for p in dict.fromkeys(args.policies) if p != "read-only"))
    datasets = {reserve: read_addresses(cfg, geom, args.batch, reserve)
                for reserve in sorted({p == "dedicated" for p in policies})}
    rows = []
    for policy in policies:
        static, reads = datasets[policy == "dedicated"]
        for prefill in (False, True) if policy != "read-only" else (False,):
            out = args.output / f"{policy}-prefill{int(prefill)}"
            config = out / "hbfsim.cfg"
            write_config(cfg, config, geom=geom, die_blocking=args.blocking == "die", initial_free_blocks_erased=True)
            with HbfSimSession(config, out, binary=BIN, static_blocks_per_plane=static,
                               published_blocks_per_plane=geom.blocks_per_plane - static) as session:
                result = simulate(Mixer(session), reads, geom, static, args.batch, policy, prefill)
            row = {"batch": args.batch, "layers": len(LAYERS), "blocking": args.blocking,
                   "policy": policy, "prefill": prefill, **result}
            if rows:
                row["read_extra_ms"] = row["read_ms"] - rows[0]["read_ms"]
                row["read_bw_loss_pct"] = 100 * (1 - row["read_gb_s_per_stack"] / rows[0]["read_gb_s_per_stack"])
            else:
                row.update(read_extra_ms=0, read_bw_loss_pct=0)
            (out / "result.json").write_text(json.dumps(row, indent=2) + "\n")
            print(row, flush=True)
            rows.append(row)
    write_csv(args.output / "summary.csv", rows)


if __name__ == "__main__":
    main()
