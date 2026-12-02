"""Controls for standalone address-trace refresh insertion and block verification."""
from dataclasses import fields, replace

import numpy as np
import pytest

from hbf.device.address import join_stack
from hbf.device.config import load
from hbf.frontend.addrtrace import AddressTrace, LayerChunk, make_meta, page_chunk, trace_for_stack, validate
from hbf.verify.counts import counts_from_trace
from hbf.verify.refresh import insert_refreshes


def _config(**overrides):
    return load("1x1", **({"dies": 1, "planes": 1, "blocks_per_plane": 16, "pages_per_block": 4,
                          "aggregate_gb_s": 64, "plane_rule": "independent"} | overrides))


def _chunk(cfg, step, ops, lpas):
    return page_chunk(cfg, step, -1 if step < 0 else 0, np.array(lpas, dtype=np.int64),
                      np.array(list(ops), dtype="U1"), "kv")


@pytest.mark.parametrize("relocate", [False, True])
@pytest.mark.parametrize("threshold", [None, 1])
def test_refresh_accepts_single_pass_chunks(relocate, threshold):
    cfg = _config()
    chunks = [_chunk(cfg, -1, "WW", [0, 1]), _chunk(cfg, 0, "R", [0]),
              LayerChunk(1, 0, hbm_bytes=4096, attended_tokens=4, tensor_tokens={"k": 4})]
    meta = make_meta(cfg)
    opts = {"rd_threshold": threshold, "relocate": relocate}
    expected, expected_summary = insert_refreshes(cfg, AddressTrace(meta, chunks), **opts)
    actual, summary = insert_refreshes(cfg, AddressTrace(meta, iter(chunks)), **opts)

    assert summary == expected_summary and summary["refresh_events"] == int(threshold is not None)
    assert actual.meta == expected.meta
    for x, y in zip(actual.chunks, expected.chunks, strict=True):
        for field in fields(LayerChunk):
            left, right = getattr(x, field.name), getattr(y, field.name)
            if isinstance(left, np.ndarray):
                np.testing.assert_array_equal(left, right)
            else:
                assert left == right
    assert actual.chunks[-1].hbm_bytes == 4096
    assert actual.chunks[-1].tensor_tokens == {"k": 4}


@pytest.mark.parametrize(("future_lpa", "spare_hint", "destination"), [(4, 1, 8), (4, None, 8), (12, 1, 4)])
def test_refresh_explicit_spare_avoids_future_source_blocks(future_lpa, spare_hint, destination):
    cfg = _config()
    src = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "W", [0]),
        _chunk(cfg, 0, "R", [0]),
        _chunk(cfg, 1, "W", [future_lpa]),
    ])

    out, summary = insert_refreshes(cfg, src, rd_threshold=1, relocate=True, spare_block_start=spare_hint)

    assert summary["refresh_events"] == 1
    assert out.chunks[1].lpa[out.chunks[1].op == "W"].tolist() == [destination]
    assert out.chunks[2].lpa.tolist() == [future_lpa]
    validate(cfg, out)


@pytest.mark.parametrize("interleave", ["page", "row", "request"])
@pytest.mark.parametrize("relocate", [False, True])
def test_refresh_addresses_stay_in_the_affected_stack_and_block(interleave, relocate):
    cfg = _config(stacks=2, stack_interleave=interleave)
    other_block = join_stack(cfg, 0, 4)
    targets = [join_stack(cfg, 0, 8), join_stack(cfg, 1, 4)]
    src = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "WWW", [other_block, *targets]),
        *[_chunk(cfg, step, "R", [lpa]) for step, lpa in enumerate(targets)],
    ])

    out, summary = insert_refreshes(cfg, src, rd_threshold=1, relocate=relocate)

    destinations = [join_stack(cfg, 0, 12), join_stack(cfg, 1, 8)] if relocate else targets
    assert summary["refresh_events"] == 2
    for chunk, source, dest in zip(out.chunks[1:], targets, destinations, strict=True):
        assert chunk.lpa[chunk.op == "R"].tolist() == [source, source]
        assert chunk.lpa[chunk.op == "D"].tolist() == [source]
        assert chunk.lpa[chunk.op == "W"].tolist() == [dest]


@pytest.mark.parametrize("interleave", ["page", "row", "request"])
def test_refresh_spare_requires_a_full_block_in_the_same_stack(interleave):
    cfg = _config(stacks=2, stack_interleave=interleave, blocks_per_plane=5, op_ratio=0.07)
    src = AddressTrace(make_meta(cfg), [_chunk(cfg, -1, "W", [0]), _chunk(cfg, 0, "R", [0])])

    with pytest.raises(ValueError, match="No spare block available"):
        insert_refreshes(cfg, src, rd_threshold=1, relocate=True, spare_block_start=4)


@pytest.mark.parametrize("interleave", ["page", "row", "request"])
def test_counts_requires_slicing_multistack_traces(interleave):
    cfg = _config(stacks=2, stack_interleave=interleave)
    lpas = [join_stack(cfg, st, 0) for st in range(cfg.stacks)]
    source = AddressTrace(make_meta(cfg), [_chunk(cfg, -1, "WW", lpas), _chunk(cfg, 0, "RR", lpas)])
    single = replace(cfg, stacks=1)

    for config in (cfg, single):
        with pytest.raises(ValueError, match="trace_for_stack"):
            counts_from_trace(config, source)
    for st in range(cfg.stacks):
        counts, _ = counts_from_trace(single, trace_for_stack(cfg, source, st))
        assert counts == {(0, 0, 0, 0, 0): (1, 1, 0)}
