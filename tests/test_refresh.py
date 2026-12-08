"""Controls for standalone address-trace refresh insertion and block verification."""
from dataclasses import fields, replace

import numpy as np
import pytest

from hbf.backends.hbfsim import convert_trace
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
    cfg = _config(channels=2, stacks=2, stack_interleave=interleave)

    def block_on_stack(stack, block):
        return join_stack(cfg, stack, cfg.unit_lpa(1, block * cfg.pages_per_block))

    other_block = block_on_stack(0, 1)
    targets = [block_on_stack(0, 2), block_on_stack(1, 1)]
    src = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "WWW", [other_block, *targets]),
        *[_chunk(cfg, step, "R", [lpa]) for step, lpa in enumerate(targets)],
    ])

    out, summary = insert_refreshes(cfg, src, rd_threshold=1, relocate=relocate)

    destinations = [block_on_stack(0, 3), block_on_stack(1, 2)] if relocate else targets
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


def test_repeated_replay_preserves_logical_identity_for_reads_and_releases():
    cfg = _config()
    source = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "WWWW", [0, 1, 2, 3]),
        _chunk(cfg, 0, "DR", [1, 3]),
        _chunk(cfg, 1, "DR", [0, 3]),
        _chunk(cfg, 2, "RD", [2, 2]),
        _chunk(cfg, 3, "R", [3]),
    ])

    out, _ = insert_refreshes(cfg, source, rd_threshold=1)

    # After two refreshes, physical pages 0 and 1 hold logical pages 2 and 3, respectively.
    assert out.chunks[3].lpa[:2].tolist() == [0, 0]
    # The third refresh then compacts the remaining logical page 3 into physical page 0.
    assert out.chunks[3].lpa[out.chunks[3].op == "W"].tolist() == [0]
    assert out.chunks[4].lpa[0] == 0


@pytest.mark.parametrize("relocate", [False, True])
def test_refresh_maps_append_with_no_live_pages_until_source_block_reopens(relocate):
    cfg = _config()
    source = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "WWW", [0, 1, 2]),
        _chunk(cfg, 0, "DR", [0, 2]),
        _chunk(cfg, 1, "DDW", [1, 2, 3]),
        _chunk(cfg, 2, "R", [3]),
        _chunk(cfg, 3, "DWWW", [3, 0, 1, 2]),
        _chunk(cfg, 4, "R", [2]),
    ])

    out, _ = insert_refreshes(cfg, source, rd_threshold=1, relocate=relocate)

    appended = 6 if relocate else 2
    assert out.chunks[2].lpa.tolist() == ([4, 5, appended] if relocate else [0, 1, appended])
    assert out.chunks[3].lpa[0] == appended
    assert out.chunks[4].lpa[1:].tolist() == [0, 1, 2]
    assert out.chunks[5].lpa[0] == 2


def test_replay_keeps_redundant_releases_from_deleting_other_live_data():
    cfg = _config()
    meta = make_meta(cfg, resident=[(0, 4)])
    second = _chunk(cfg, 1, "DDR", [1, 4, 2])
    second = replace(second, subbatch=np.array([1, 2, 3]), request=np.array([10, 20, 30]), hbm_bytes=2048,
                     useful_bytes=np.array([4096, 4096, 128]),
                     burst_bytes=np.array([4096, 4096, 128]), burst_runs=np.array([1, 1, 2]),
                     burst_mask=np.array([0, 0, 0b101], dtype=np.uint64))
    source = AddressTrace(meta, [_chunk(cfg, 0, "DR", [1, 3]), second])

    out, _ = insert_refreshes(cfg, source, rd_threshold=1)

    # Logical 1 was already released. Its original address now holds logical 2.
    row = out.chunks[1]
    assert row.op[:2].tolist() == ["D", "R"]
    assert row.lpa[:2].tolist() == [4, 1]
    assert row.subbatch[:2].tolist() == [2, 3]
    assert row.request[:2].tolist() == [20, 30]
    assert row.hbm_bytes == 2048
    assert row.burst_mask.tolist() == [0, 0b101] + [0] * (len(row) - 2)
    converted = convert_trace(cfg, out)
    fragments = next(batch for batch in converted.batches if batch.step == 1 and batch.subbatch == 3)
    assert fragments.bytes.tolist() == [64, 64]


@pytest.mark.parametrize(("fields", "error"), [
    ({"request": np.array([], dtype=np.int64)}, "request must contain one value per record"),
    ({"burst_mask": np.array([], dtype=np.uint64)}, "one unsigned 64-bit value per record"),
    ({"burst_mask": np.array([5], dtype=np.int64)}, "one unsigned 64-bit value per record"),
    ({"burst_mask": np.array([5], dtype=np.uint64)}, "burst byte and run counts"),
    ({"burst_mask": np.array([5], dtype=np.uint64), "op": np.array(["D"])}, "non-read record"),
])
def test_refresh_rejects_inconsistent_record_arrays(fields, error):
    cfg = _config()
    trace = AddressTrace(make_meta(cfg, resident=[(0, 1)]), [replace(_chunk(cfg, 0, "R", [0]), **fields)])

    with pytest.raises(ValueError, match=error):
        insert_refreshes(cfg, trace, rd_threshold=1)


def test_refresh_tracks_resident_frontier_even_from_nonzero_pages():
    cfg = _config()
    source = AddressTrace(make_meta(cfg, resident=[(1, 3)]), [
        _chunk(cfg, 0, "R", [2]),
        _chunk(cfg, 1, "WR", [3, 3]),
    ])

    out, _ = insert_refreshes(cfg, source, rd_threshold=1)

    assert out.chunks[1].lpa[:2].tolist() == [2, 2]


def test_refresh_translation_cannot_truncate_large_destinations():
    cfg = _config(blocks_per_plane=96)
    chunks = [_chunk(cfg, -1, "WW", [0, 4]), _chunk(cfg, 0, "R", [0]), _chunk(cfg, 1, "R", [0])]
    source = AddressTrace(make_meta(cfg), [replace(c, lpa=c.lpa.astype(np.uint8)) for c in chunks])

    out, _ = insert_refreshes(cfg, source, rd_threshold=1, relocate=True, spare_block_start=65)

    assert out.chunks[2].lpa[0] == 260


def test_refresh_rejects_an_illegal_source_write_even_after_replay():
    cfg = _config()
    source = AddressTrace(make_meta(cfg), [
        _chunk(cfg, -1, "WWW", [0, 1, 2]),
        _chunk(cfg, 0, "DR", [0, 2]),
        _chunk(cfg, 1, "W", [2]),
    ])

    with pytest.raises(ValueError, match="expected page 3"):
        insert_refreshes(cfg, source, rd_threshold=1)


@pytest.mark.parametrize("stacks", [1, 2])
def test_replay_of_resident_pages_in_a_partial_end_block(stacks):
    cfg = _config(stacks=stacks, stack_interleave="request", blocks_per_plane=1, op_ratio=0.07)
    cap = cfg.stack_capacity_pages
    assert cap == 3
    # Stack 0's block ends before physical page 3. That offset in a global LPA would
    # either exceed capacity or point at stack 1's live first page.
    source = AddressTrace(make_meta(cfg, resident=[(0, cfg.total_capacity_pages)]),
                          [_chunk(cfg, 0, "R", [cap - 1])])

    out, summary = insert_refreshes(cfg, source, rd_threshold=1)

    assert summary["refresh_events"] == 1
    assert out.chunks[0].lpa[out.chunks[0].op == "W"].tolist() == [0, 1, 2]
