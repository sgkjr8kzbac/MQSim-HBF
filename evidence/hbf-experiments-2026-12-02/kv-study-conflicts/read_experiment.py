"""Trace exact 405B KV pages and replay representative layers with HBFSim."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import csv
import json
import math
import statistics
import time

import numpy as np

from hbf.backends.hbfsim.convert import ConvertedBatch, physical_coords_array
from hbf.backends.hbfsim.run import (
    HbfSimSession, _RefillWindow, extract_hbf_delta, resolve_submit, write_config,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from system_band import add_submit_options
from hbf.device.address import place
from hbf.device.config import ROOT, load
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.pages import layer_pages

WORK = Path(__file__).resolve().parent
BINARY = ROOT / ".build/hbfsim/8ab183cc5117/build/hbfsim"
CFG = load("ocp-16x64", stacks=4, stack_interleave="page", aggregate_gb_s=1024,
           batch_pages=8192)
LAYERS = 126
GLOBAL_KV_HEADS = 8
TP = 8
LOCAL_KV_HEADS = GLOBAL_KV_HEADS // TP
HEAD_DIM = 128
TOKEN_BYTES = 2 * HEAD_DIM
TOKENS_PER_PAGE = CFG.page_bytes // TOKEN_BYTES
SAMPLE_LAYERS = (0, 63, 125)
SEED = 97428
CASES = (
    ("dense", "vllm_interleaved", "lpa"),
    ("dense", "layer_contiguous", "lpa"),
    ("dense", "striped_contiguous", "lpa"),
    ("token_random", "vllm_interleaved", "lpa"),
    ("token_random", "striped_contiguous", "lpa"),
    ("page_random", "vllm_interleaved", "lpa"),
    ("page_random", "striped_contiguous", "lpa"),
    ("page_random", "striped_contiguous", "plane_rr"),
    ("page_random", "striped_staggered", "lpa"),
)


def cfg_planes(where):
    return CFG.units * where.stack + where.unit


def read_columns(layout, layer, selection, seed):
    """The same packed KV vectors and 5% token count in both sparse cases."""
    context = layout.shape.context
    n_heads = layout.shape.kv_heads
    page_count = context // TOKENS_PER_PAGE
    picked_pages = int(0.05 * page_count)
    selected_tokens = context if selection == "dense" else picked_pages * TOKENS_PER_PAGE
    if selection == "dense":
        pages = np.tile(np.arange(page_count, dtype=np.int64), n_heads)
        heads = np.repeat(np.arange(n_heads, dtype=np.int64), page_count)
        sizes = np.full(len(pages), CFG.page_bytes, dtype=np.int64)
    else:
        rng = np.random.default_rng([seed, layer, context])
        block_columns, head_columns, sizes_columns = [], [], []
        plane_cap = math.ceil(2 * n_heads * picked_pages / CFG.total_units)
        plane_load = np.zeros(CFG.total_units, dtype=np.int64)
        for head in range(n_heads):
            if selection == "page_random":
                blocks = rng.choice(page_count, size=picked_pages, replace=False)
                sizes_per_page = np.full(len(blocks), CFG.page_bytes, dtype=np.int64)
            elif selection == "page_cap":
                # Select K/V page pairs while enforcing the ideal global plane budget.
                # Candidate priorities are synthetic and score-free, and selection identity may change.
                all_blocks = np.arange(page_count, dtype=np.int64)
                pairs = []
                for tensor in range(2):
                    addr = layout.lpa_array(layer, np.full(page_count, head), np.full(page_count, tensor), all_blocks)
                    where = place(CFG, addr)
                    pairs.append(cfg_planes(where))
                keys, values = pairs
                blocks = []
                for candidate in rng.permutation(page_count):
                    key, value = keys[candidate], values[candidate]
                    if key == value:
                        if plane_load[key] + 2 > plane_cap:
                            continue
                    elif plane_load[key] >= plane_cap or plane_load[value] >= plane_cap:
                        continue
                    plane_load[key] += 1
                    plane_load[value] += 1
                    blocks.append(candidate)
                    if len(blocks) == picked_pages:
                        break
                assert len(blocks) == picked_pages, ("insufficient compatible pairs", layer, head)
                blocks = np.asarray(blocks, dtype=np.int64)
                sizes_per_page = np.full(len(blocks), CFG.page_bytes, dtype=np.int64)
            elif selection == "token_random":
                tokens = rng.choice(context, size=selected_tokens, replace=False)
                bins = np.bincount(tokens // TOKENS_PER_PAGE, minlength=page_count)
                blocks = np.flatnonzero(bins)
                sizes_per_page = bins[blocks] * TOKEN_BYTES
            else:
                raise ValueError(selection)
            block_columns.append(blocks)
            head_columns.append(np.full(len(blocks), head, dtype=np.int64))
            sizes_columns.append(sizes_per_page)
        pages, heads, sizes = map(np.concatenate, (block_columns, head_columns, sizes_columns))
    # K and V use identical token IDs. Each BF16 row is four complete 64 B host bursts.
    lpa = layout.lpa_array(layer, np.tile(heads, 2),
                           np.repeat(np.arange(2, dtype=np.int64), len(pages)), np.tile(pages, 2))
    order = np.argsort(lpa)
    lpa, sizes = lpa[order], np.tile(sizes, 2)[order]
    assert np.all(np.diff(lpa) > 0)
    assert sizes.sum() == selected_tokens * n_heads * 2 * TOKEN_BYTES
    return lpa, sizes, selected_tokens


def verify_lowering():
    """Compare custom vectorized trace construction to normal token->page lowering."""
    for name, selection in product(("vllm_interleaved", "striped_contiguous"),
                                   ("dense", "page_random", "token_random")):
        context, n_heads, layer = 4096, 2, 7
        layout = LAYOUTS[name](CFG, Shape(LAYERS, n_heads, HEAD_DIM, context))
        rows = []
        rng = np.random.default_rng([SEED, layer, context])
        blocks = context // TOKENS_PER_PAGE
        n = int(blocks * 0.05)
        for head in range(n_heads):
            if selection == "token_random":
                tokens = rng.choice(context, size=n * TOKENS_PER_PAGE, replace=False)
                spans = [(int(token), int(token + 1)) for token in tokens]
            elif selection == "page_random":
                pages = rng.choice(blocks, size=n, replace=False)
                spans = [(int(p * TOKENS_PER_PAGE), int((p + 1) * TOKENS_PER_PAGE)) for p in pages]
            else:
                spans = [(0, context)]
            rows.extend((head, t, lo, hi) for t in range(2) for lo, hi in spans)
        reference = layer_pages(CFG, layout, 0, layer, np.array(rows, dtype=np.int64))
        lpa, sizes, _ = read_columns(layout, layer, selection, SEED)
        assert np.array_equal(reference.lpa, lpa)
        assert np.array_equal(reference.useful, sizes)
        assert np.array_equal(reference.burst, sizes)


def round_robin(planes, lpa):
    """Reorder the same pages, preserving LPA order within each physical plane."""
    by_plane = np.lexsort((lpa, planes))
    loads = np.bincount(planes, minlength=CFG.total_units)
    starts = np.cumsum(loads) - loads
    rank = np.arange(len(planes)) - np.repeat(starts, loads)
    perm = by_plane[np.lexsort((planes[by_plane], rank))]
    assert len(perm) == len(planes)
    return perm


def write_csv(path, rows, mode="w"):
    if not rows:
        return
    with path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if mode == "w" or handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def read_case(session, geom, n_batch_id, *, context, batch, selection, layout_name, schedule, seed, base, sample_layers, window=None):
    case = f"{context // 1024}k-b{batch}-{selection}-{layout_name}-{schedule}-s{seed}"
    shape = Shape(LAYERS, batch * LOCAL_KV_HEADS, HEAD_DIM, context)
    layout = LAYOUTS[layout_name](CFG, shape, base=base)
    full_read_pages = layout.pages
    layer_rows, event_rows = [], []
    hist = Counter()
    for layer in range(LAYERS):
        lpa, sizes, tokens = read_columns(layout, layer, selection, seed)
        placed = place(CFG, lpa)
        plane = cfg_planes(placed)
        load = np.bincount(plane, minlength=CFG.total_units)
        if schedule == "plane_rr":
            perm = round_robin(plane, lpa)
            plane, lpa, sizes = plane[perm], lpa[perm], sizes[perm]
        pcount, useful = len(lpa), int(sizes.sum())
        row = dict(case=case, layer=layer, pages=pcount, useful_bytes=useful,
                   no_fence_rounds=int(load.max()), used_planes=int(np.count_nonzero(load)),
                   ideal_no_fence_rounds=math.ceil(pcount / CFG.total_units))
        per_subbatch = []
        if layer in sample_layers and session is not None:
            physical = physical_coords_array(CFG, lpa, geom=geom)[-1]
        else:
            physical = None
        if physical is not None and window is not None:
            phase = []
            for index, start in enumerate(range(0, pcount, CFG.batch_pages)):
                sl = slice(start, start + CFG.batch_pages)
                n = len(lpa[sl])
                phase.append(ConvertedBatch(
                    0, layer, index, 0, lpa=lpa[sl], op=np.full(n, "R"),
                    addr=physical[sl], bytes=sizes[sl], cls=np.full(n, "kv"),
                    useful_bytes=sizes[sl], burst_bytes=sizes[sl], burst_runs=np.ones(n, dtype=np.int32),
                ))
            refill_stats = window.read_phase(phase)
            refill_ns = sum(ns for ns, _ in refill_stats)
            assert refill_ns + 0.02 >= CFG.read_ns + pcount * CFG.page_bytes / (CFG.stacks * CFG.aggregate_gb_s)
        for index, start in enumerate(range(0, pcount, CFG.batch_pages)):
            end = min(start + CFG.batch_pages, pcount)
            pages = end - start
            rounds = int(np.bincount(plane[start:end]).max())
            ideal = math.ceil(pages / CFG.total_units)
            per_subbatch.append((pages, rounds, ideal))
            hist[rounds] += 1
            if physical is not None:
                if window is None:
                    receipt = session.run_physical_batch(
                        f"batch_{n_batch_id}", f"batch_{n_batch_id}", ["R"] * pages,
                        physical[start:end], sizes[start:end])
                    n_batch_id += 1
                    delta = extract_hbf_delta(receipt)
                    elapsed = float(delta["elapsed_ns"])
                    assert elapsed + 1e-3 >= rounds * CFG.read_ns, (elapsed, rounds)
                else:
                    elapsed, delta = refill_stats[index]
                assert delta["page_reads"] == pages, delta
                assert delta["read_buffer_hits"] == 0, delta
                event_rows.append(dict(case=case, layer=layer, subbatch=index, pages=pages,
                                       useful_bytes=int(sizes[start:end].sum()), rounds=rounds,
                                       ideal_rounds=ideal, event_ns=elapsed))
        _, rounds, ideal = map(sum, zip(*per_subbatch, strict=True))
        assert rounds >= ideal
        layer_rows.append(row | {"rounds": rounds, "ideal_rounds": ideal})
    pages = sum(row["pages"] for row in layer_rows)
    useful = sum(row["useful_bytes"] for row in layer_rows)
    event_ns = sum(row["event_ns"] for row in event_rows)
    event_pages = sum(row["pages"] for row in event_rows)
    event_useful = sum(row["useful_bytes"] for row in event_rows)
    actual_rounds = sum(row["rounds"] for row in layer_rows)
    ideal_rounds = sum(row["ideal_rounds"] for row in layer_rows)
    output = dict(
        case=case, context=context, batch=batch, selection=selection, layout=layout_name,
        schedule=schedule, seed=seed, layers=LAYERS, selected_token_pct=100 * tokens / context,
        full_read_pages=full_read_pages, pages=pages, hbf_stored_gib=(layout.span * CFG.page_bytes / 2**30),
        media_page_pct=100 * pages / full_read_pages, eligible_token_bytes=useful,
        media_read_amplification=pages * CFG.page_bytes / useful,
        rounds=actual_rounds, ideal_rounds=ideal_rounds,
        round_amplification=actual_rounds / ideal_rounds,
        no_fence_round_amplification=sum(row["no_fence_rounds"] for row in layer_rows)
        / sum(row["ideal_no_fence_rounds"] for row in layer_rows),
        avg_used_planes=statistics.mean(row["used_planes"] for row in layer_rows),
        fence_histogram=json.dumps(dict(sorted(hist.items()))),
        bank_utilization_pct=100 * pages / (actual_rounds * CFG.total_units),
        simulated_layers=len(sample_layers) if event_rows else 0,
        event_pages=event_pages,
        event_sample_ms=event_ns / 1e6,
        event_mean_layer_us=event_ns / len(sample_layers) / 1000,
        event_medium_gb_s_stack=(event_pages * CFG.page_bytes / CFG.stacks / event_ns if event_ns else 0),
        event_useful_gb_s_stack=(event_useful / CFG.stacks / event_ns if event_ns else 0),
    )
    return n_batch_id, output, layer_rows, event_rows


def run(directory, *, rounds_only, seed, extra_seeds=False, focus=False,
        submit="refill", inflight_pages=None, refill_pages=None):
    verify_lowering()
    if submit == "fence" and not directory.name.endswith("-fence"):
        directory = directory.with_name(directory.name + "-fence")
    directory.mkdir()
    cfg_path = directory / "hbfsim.cfg"
    geom = write_config(CFG, cfg_path, speed_grade=2, die_blocking=True, initial_free_blocks_erased=True)
    submit, inflight, threshold = resolve_submit(geom, submit, inflight_pages, refill_pages)
    if focus:
        variants = (
            ("token_random", "striped_contiguous", "lpa"),
            ("page_random", "striped_contiguous", "lpa"),
            ("page_cap", "striped_contiguous", "lpa"),
        )
        groups = [list(product((131072,), (8,), variants, (seed,)))]
        sample_layers = tuple(range(LAYERS))
    else:
        contexts = (131072, 65536)
        batches = (8, 16)
        groups = [list(product((context,), (batch,), CASES, (seed,)))
                  for context, batch in product(contexts, batches)]
        if extra_seeds:
            sparse = tuple(c for c in CASES if c[0] != "dense")
            groups.append(list(product((131072,), (8,), sparse, (seed + 1, seed + 2))))
        sample_layers = SAMPLE_LAYERS
    blocks_per_unit = CFG.total_units * CFG.pages_per_block
    alloc = []
    for group in groups:
        base = 0
        placements = []
        for ctx, batch, (_, layout, _), _ in group:
            span = LAYOUTS[layout](CFG, Shape(LAYERS, batch * LOCAL_KV_HEADS, HEAD_DIM, ctx)).span
            placements.append(base)
            base += math.ceil(span / blocks_per_unit) * blocks_per_unit
        assert base <= CFG.total_capacity_pages
        alloc.append((placements, base // blocks_per_unit))
    receipt = {
        "model": "Llama-3.1-405B-Instruct", "weight_dtype": "BF16", "kv_dtype": "BF16",
        "source": "https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct",
        "tensor_parallel": TP, "cut": "per GPU KV only", "kv_heads_global": GLOBAL_KV_HEADS,
        "kv_heads_local": LOCAL_KV_HEADS, "head_dim": HEAD_DIM, "sample_layers": sample_layers,
        "stacks": CFG.stacks, "bank_total": CFG.total_units, "speed_grade": 2, "raw_gib_stack": 512,
        "program_ns": CFG.program_ns, "read_ns": CFG.read_ns, "erase_ns": CFG.erase_ns,
        "simulated_media_bw_limit_gb_s_per_stack": CFG.aggregate_gb_s,
        "batch_pages": CFG.batch_pages, "group_static_blocks_per_plane": [x[1] for x in alloc],
        "mode": "rounds_only" if rounds_only else "full_layer_counts_with_event_samples",
        "binary": str(BINARY), "submit": submit, "inflight_pages": inflight, "refill_pages": threshold,
    }
    (directory / "config.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def cases(session, variants, placements):
        n_batch_id = 0
        window = _RefillWindow(session, inflight, threshold) if session and submit == "refill" else None
        for (ctx, batch, (selection, layout, schedule), variant_seed), base in zip(variants, placements, strict=True):
            started = time.monotonic()
            n_batch_id, summary, layer_rows, event_rows = read_case(
                session, geom, n_batch_id, context=ctx, batch=batch, selection=selection,
                layout_name=layout, schedule=schedule, seed=variant_seed, base=base, sample_layers=sample_layers, window=window)
            write_csv(directory / "summary.csv", [summary], "a")
            write_csv(directory / "layer-rounds.csv", layer_rows, "a")
            write_csv(directory / "event-subbatches.csv", event_rows, "a")
            print(f"{summary['case']} {summary['round_amplification']:.3f}× rounds, "
                  f"{summary['event_mean_layer_us']:.1f} µs/layer sample; {time.monotonic() - started:.1f}s wall",
                  flush=True)

    for group_id, (group, (placements, static_blocks)) in enumerate(zip(groups, alloc, strict=True)):
        if rounds_only:
            cases(None, group, placements)
        else:
            session_dir = directory / f"event-group-{group_id}"
            with HbfSimSession(cfg_path, session_dir, binary=BINARY,
                               static_blocks_per_plane=static_blocks) as session:
                (session_dir / "hbfsim-ready.json").write_text(json.dumps(session.ready_receipt, indent=2) + "\n")
                cases(session, group, placements)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds-only", action="store_true")
    parser.add_argument("--extra-seeds", action="store_true")
    parser.add_argument("--focus", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    add_submit_options(parser)
    args = vars(parser.parse_args())
    run(args.pop("output"), **args)
