"""Validate raw HBF page-program semantics and compare two legal KV append policies."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math

import numpy as np

from hbf.backends.hbfsim.convert import hbfsim_geometry, physical_coords_array
from hbf.backends.hbfsim.run import HbfSimSession, extract_hbf_delta, write_config
from hbf.frontend.addrtrace import TraceValidator, page_chunk
from hbf.frontend.kv.formats import parse_format
from hbf.frontend.kv.layouts import LayerContiguous
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.pages import schedule
from hbf.frontend.trace.tokens import Access
from hbf.registry import ensure_loaded
from read_experiment import BINARY, CFG, HEAD_DIM, LAYERS, LOCAL_KV_HEADS, write_csv

FORMATS = ("bf16", "fp8", "int4:fused=1")
BATCH = 8
TOKENS_PER_REQUEST = 96
BLOCK_ALIGN = CFG.total_units * CFG.pages_per_block


def block_page(step, page, op):
    lpa = np.array([page * CFG.total_units], dtype=np.int64)
    return page_chunk(CFG, step, 0, lpa, op, "kv")


def validate_update_semantics(output):
    resident = ((0, CFG.total_units * 2),)  # page 0 and page 1 resident in plane 0, among others
    log = []

    def expect_rejection(tag, expected, func):
        try:
            func()
        except ValueError as failure:
            assert expected in str(failure), str(failure)
            log.append({"case": tag, "result": "rejected", "diagnostic": str(failure)})
        else:
            raise AssertionError(f"unexpectedly accepted {tag}")

    v = TraceValidator(CFG, resident)
    expect_rejection("rewrite_live_page_0", "would erase 2 live pages",
                     lambda: v.feed(block_page(0, 0, "W")))
    expect_rejection("rewrite_live_page_1", "expected page 2",
                     lambda: v.feed(block_page(0, 1, "W")))
    expect_rejection("skip_unwritten_page_2", "expected page 2",
                     lambda: v.feed(block_page(0, 3, "W")))

    v.feed(block_page(0, 0, "D"))
    expect_rejection("recycle_page_0_while_sibling_live", "would erase 1 live pages",
                     lambda: v.feed(block_page(0, 0, "W")))
    v.feed(block_page(0, 1, "D"))
    v.feed(block_page(0, 0, "W"))
    v.feed(block_page(0, 1, "W"))
    log.append({"case": "recycle_after_all_pages_released_then_program_sequentially", "result": "accepted"})

    v = TraceValidator(CFG, resident)
    v.feed(block_page(0, 2, "W"))
    v.feed(block_page(0, 2, "R"))
    log.append({"case": "continue_append_to_next_unwritten_page", "result": "accepted"})

    layout = LayerContiguous(CFG, Shape(1, 1, HEAD_DIM, 32))
    expect_rejection("write_single_token_as_raw_partial_prefill_page", "Partial-page prefill write",
                     lambda: schedule(CFG, layout, [Access(-1, 0, 0, "K", "W", 0, 1, 16)]))
    (output / "validator.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n")
    for entry in log:
        print(entry, flush=True)


def simulate_case(session, geom, cfg, format_name, policy, directory, base, key):
    fmt = parse_format(format_name, HEAD_DIM)
    width = tuple(spec.token_bytes for spec in fmt.tensors if spec.tier == "hbf")
    assert len(set(width)) == 1
    row_bytes = width[0]
    n_tokens = cfg.page_bytes // row_bytes
    streams = LAYERS * BATCH * LOCAL_KV_HEADS * len(width)
    total_payload = streams * row_bytes * TOKENS_PER_REQUEST
    hbf_media_pages = [(i + 1, streams) for i in range(TOKENS_PER_REQUEST)
                       if policy == "fresh_snapshot_per_token" or ((i + 1) % n_tokens == 0)
                       or i + 1 == TOKENS_PER_REQUEST]
    next_lpa = base
    v = TraceValidator(cfg)
    detail_rows = []
    for step, count in hbf_media_pages:
        assert count <= cfg.batch_pages
        lp = np.arange(next_lpa, next_lpa + count, dtype=np.int64)
        v.feed(page_chunk(cfg, step, 0, lp, "W", "kv"))
        address = physical_coords_array(cfg, lp, geom=geom)[-1]
        ident = f"{key}_append_{step}"
        receipt = session.run_physical_batch(
            ident, ident, ["W"] * count, address, [cfg.page_bytes] * count)
        delta = extract_hbf_delta(receipt)
        assert delta["page_programs"] == count
        assert delta["block_erases"] == 0
        assert delta["page_reads"] == 0
        detail_rows.append({
            "format": format_name, "policy": policy, "append_step": step,
            "programmed_pages": count, "programmed_bytes": delta["physical_write_bytes"],
            "block_erases": delta["block_erases"], "event_ns": delta["elapsed_ns"],
            "min_lpa": int(lp.min()), "max_lpa": int(lp.max()),
        })
        next_lpa += count
    pages = next_lpa - base
    assert int(pages) == streams * (TOKENS_PER_REQUEST if policy == "fresh_snapshot_per_token"
                                    else math.ceil(TOKENS_PER_REQUEST / n_tokens))
    assert next_lpa - base < BLOCK_ALIGN
    write_csv(directory / "program-steps.csv", detail_rows, "a")
    return dict(
        format=format_name, policy=policy, measured_layers=LAYERS, local_kv_heads=LOCAL_KV_HEADS, batch=BATCH,
        appended_tokens_per_request=TOKENS_PER_REQUEST, tensor_streams_per_gpu=streams,
        bytes_per_token_per_stream=row_bytes, tokens_per_page=n_tokens, unused_bytes_in_full_page=cfg.page_bytes - n_tokens * row_bytes,
        logical_new_kv_bytes=total_payload, hbf_program_pages=pages,
        hbf_program_bytes=pages * cfg.page_bytes,
        hbf_program_bytes_per_new_kv_byte=pages * cfg.page_bytes / total_payload,
        full_logical_page_versions_programmed=(n_tokens if policy == "fresh_snapshot_per_token" else 1),
        peak_incomplete_hbm_payload_bytes=((n_tokens - 1) * row_bytes * streams if policy == "hbm_page_staging" else 0),
        block_erases=sum(row["block_erases"] for row in detail_rows),
    )


def run(directory):
    directory.mkdir()
    config = directory / "hbfsim.cfg"
    ensure_loaded()
    validate_update_semantics(directory)
    geom = hbfsim_geometry(CFG, speed_grade=2)
    write_config(CFG, config, geom=geom, die_blocking=True, initial_free_blocks_erased=True)
    with HbfSimSession(config, directory, binary=BINARY,
                       published_blocks_per_plane=geom.blocks_per_plane) as session:
        (directory / "hbfsim-ready.json").write_text(json.dumps(session.ready_receipt, indent=2) + "\n")
        i = 0
        for name in FORMATS:
            for policy in ("fresh_snapshot_per_token", "hbm_page_staging"):
                row = simulate_case(session, geom, CFG, name, policy, directory, i * BLOCK_ALIGN, f"case_{i}")
                write_csv(directory / "summary.csv", [row], "a")
                print(row, flush=True)
                i += 1


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
