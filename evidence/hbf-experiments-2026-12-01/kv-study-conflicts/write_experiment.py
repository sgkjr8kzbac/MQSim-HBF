"""Measure concurrent decode-read delay during out-of-place program/erase."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np

from hbf.backends.hbfsim.convert import encode_physical_address, physical_coords_array, hbfsim_geometry
from hbf.backends.hbfsim.run import HbfSimSession, extract_hbf_delta, write_config
from hbf.frontend.kv.layouts import LayerContiguous
from hbf.frontend.kv.tensors import Shape
from read_experiment import BINARY, CFG, HEAD_DIM, LAYERS, LOCAL_KV_HEADS, SEED, read_columns, write_csv

CONTEXT = 131072
BATCH = 8
WAVE_PAGES = CFG.batch_pages
BLOCK_ALIGN = CFG.total_units * CFG.pages_per_block
WRITE_BLOCK = 128
STATIC_BLOCKS = 64


def percentile(values, percent):
    return float(np.percentile(values, percent)) / 1000 if len(values) else None


def cases(geom, session, directory, *, overlap, erase):
    shape = Shape(LAYERS, BATCH * LOCAL_KV_HEADS, HEAD_DIM, CONTEXT)
    layout = LayerContiguous(CFG, shape)
    canonical_lpa, _, _ = read_columns(layout, 0, "dense", SEED)
    canonical_lpa = canonical_lpa[:WAVE_PAGES]
    assert len(canonical_lpa) == WAVE_PAGES

    dies = [(stack, ch) for ch in range(CFG.host_channels) for stack in range(CFG.stacks)]
    cases = [(0, 0), *[(count, gap) for count in (4, 16, 64)
                       for gap in ((1, 250, 990) if erase else (1, 25, 90))], (64, -25)]
    summary = []
    for case_num, (n_writes, read_after_write_us) in enumerate(cases):
        # Disjoint static blocks per trial prevent simulator read-buffer hits; the selected
        # plane, die, page offset and local-page order are invariant under the translation.
        lp = canonical_lpa + case_num * BLOCK_ALIGN
        stk, ch, die, plane, block, pg, read_addrs = physical_coords_array(CFG, lp, geom=geom)
        assert (die == 0).all()
        assert len(np.unique(read_addrs)) == WAVE_PAGES
        assert block.max() < STATIC_BLOCKS
        assert np.all(np.bincount(plane, minlength=geom.planes_per_die) == WAVE_PAGES / geom.planes_per_die)
        assert np.array_equal(pg, canonical_lpa // CFG.total_units)  # two pages per plane
        mix = dies[:n_writes]
        read_mask = np.isin(stk * CFG.host_channels + ch, [s * CFG.host_channels + c for s, c in mix])
        assert int(read_mask.sum()) == WAVE_PAGES * n_writes / (CFG.host_channels * CFG.stacks)
        writes = sorted(encode_physical_address(geom, s, c, 0, 0, block=WRITE_BLOCK + case_num, page=0)
                        for s, c in mix)
        assert not set(read_addrs).intersection(writes)
        read_ns = 1000.0 * max(0, read_after_write_us)
        write_ns = 1000.0 * max(0, -read_after_write_us)
        ident = f"case_{case_num}"
        request = [(f"{ident}_w{i}", "HBF_PHYSICAL", "W", addr, CFG.page_bytes, write_ns)
                   for i, addr in enumerate(writes)]
        request.extend((f"{ident}_r{i}", "HBF_PHYSICAL", "R", int(addr), CFG.page_bytes, read_ns)
                       for i, addr in enumerate(read_addrs))
        receipt = session.run_batch(ident, request, completions=True)
        delta = extract_hbf_delta(receipt)
        comp = {item["id"]: item for item in receipt["transaction_completions"]}
        assert len(comp) == WAVE_PAGES + n_writes
        assert delta["page_reads"] == WAVE_PAGES
        assert delta["read_buffer_hits"] == 0
        assert delta["page_programs"] == n_writes
        assert delta["block_erases"] == (n_writes if erase else 0)

        def latency(op, count):
            items = [comp[f"{ident}_{op}{i}"] for i in range(count)]
            return np.array([float(item["finish_ns"]) - float(item["arrival_ns"]) for item in items])

        reads = latency("r", WAVE_PAGES)
        progs = latency("w", n_writes)
        baseline = float(reads.max() / 1000) if not n_writes else summary[0]["read_max_us"]
        tag = f"{'die' if overlap else 'plane'}-{'erase' if erase else 'program'}"
        result = {
            "blocking": "die" if overlap else "plane",
            "operation": "erase_then_program" if erase else "program_only",
            "case": ident,
            "context": CONTEXT, "batch": BATCH, "sample_layer": 0,
            "read_pages": WAVE_PAGES, "media_read_pages": delta["page_reads"],
            "activated_dies": n_writes, "same_die_read_pct": 100 * read_mask.mean(),
            "program_pages": delta["page_programs"], "erase_blocks": delta["block_erases"],
            "reads_us_after_program_issue": read_after_write_us,
            "read_p50_us": percentile(reads, 50), "read_p95_us": percentile(reads, 95),
            "read_p99_us": percentile(reads, 99), "read_max_us": percentile(reads, 100),
            "same_die_different_plane_p50_us": percentile(reads[read_mask & (plane != 0)], 50),
            "different_die_p50_us": percentile(reads[~read_mask], 50),
            "over_2x_baseline_read_max_pct": 100 * float(np.mean(reads / 1000 > 2 * baseline)),
            "read_cpl_multiplier": float(reads.max() / 1000 / baseline),
            "program_p50_us": percentile(progs, 50), "program_max_us": percentile(progs, 100),
            "all_ops_completion_us": float(delta["total_elapsed_ns"]) / 1000,
        }
        summary.append(result)
        print(tag, n_writes, read_after_write_us, "µs read gap",
              f"read p95/max {result['read_p95_us']:.2f}/{result['read_max_us']:.2f}µs",
              f"{result['read_cpl_multiplier']:.2f}× base", flush=True)
        # Persist the distribution with die/plane address labels and ensure the raw event clock is auditable.
        np.savez_compressed(
            directory / f"{ident}.npz", read_lpa=lp, read_phys_addr=read_addrs, read_latency_ns=reads,
            stack=stk, ch=ch, die=die, plane=plane, block=block, page=pg, same_die_mask=read_mask,
            write_phys_addr=np.array(writes), write_latency_ns=progs)
    return summary


def run(output):
    output.mkdir()
    geom = hbfsim_geometry(CFG, speed_grade=2)
    assert geom.channels_per_stack == 16 and geom.dies_per_channel == 1 and geom.planes_per_die == 64
    for overlap in (True, False):
        for erase in (False, True):
            tag = f"{'die' if overlap else 'plane'}-{'erase' if erase else 'program'}"
            directory = output / tag
            directory.mkdir()
            config = directory / "hbfsim.cfg"
            write_config(CFG, config, geom=geom, die_blocking=overlap, initial_free_blocks_erased=not erase)
            with HbfSimSession(config, directory, binary=BINARY, static_blocks_per_plane=STATIC_BLOCKS,
                               published_blocks_per_plane=geom.blocks_per_plane - STATIC_BLOCKS) as session:
                (directory / "hbfsim-ready.json").write_text(json.dumps(session.ready_receipt, indent=2) + "\n")
                rows = cases(geom, session, directory, overlap=overlap, erase=erase)
            write_csv(output / "summary.csv", rows, "a")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
