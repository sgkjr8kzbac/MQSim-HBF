"""Tests for Phase 5 R11: multi-stack address mapping, placement, timing, clocks, and verification."""
from dataclasses import replace

import numpy as np
import pytest

from hbf.backends.hbfsim.convert import (
    decode_physical_address,
    hbfsim_geometry,
    physical_coords,
    physical_coords_array,
)
from hbf.device.address import (
    block_ids,
    block_page,
    join_stack,
    join_stacks,
    place,
    split_stack,
    split_stacks,
    stack_block_page,
)
from hbf.device.config import load
from hbf.frontend.addrtrace import (
    AddressTrace,
    LayerChunk,
    make_meta,
    read_trace,
    trace_for_stack,
    validate,
    write_trace,
)


@pytest.mark.parametrize("interleave", ("page", "row", "request"))
@pytest.mark.parametrize("stacks", (1, 2, 4, 8))
def test_stack_split_join_roundtrip_and_intra_stack_ocp(interleave, stacks):
    """R11.1: scalar and vectorized stack split/join round-trip and preserve intra-stack §4.6."""
    cfg = load("ocp", stacks=stacks, stack_interleave=interleave, blocks_per_plane=16)
    cfg1 = load("ocp", stacks=1, blocks_per_plane=16)

    cap = cfg.total_capacity_pages
    assert cap == cfg1.stack_capacity_pages * stacks
    assert cfg.total_units == cfg1.units * stacks

    # Sample across all stacks including boundaries.
    rng = np.random.default_rng(11 + stacks)
    sample = np.unique(np.concatenate([
        np.arange(min(4096, cap), dtype=np.int64),
        rng.integers(0, cap, size=512, dtype=np.int64),
    ]))
    st_arr, loc_arr = split_stacks(cfg, sample)
    assert int(st_arr.min()) >= 0 and int(st_arr.max()) < stacks
    assert int(loc_arr.min()) >= 0 and int(loc_arr.max()) < cfg.stack_capacity_pages
    np.testing.assert_array_equal(join_stacks(cfg, st_arr, loc_arr), sample)

    # Scalar matches vectorized and intra-stack coordinates equal single-stack §4.6.
    placed = place(cfg, sample)
    placed_local = place(cfg1, loc_arr)
    np.testing.assert_array_equal(placed.stack, st_arr)
    np.testing.assert_array_equal(placed.die, placed_local.die)
    np.testing.assert_array_equal(placed.plane, placed_local.plane)
    np.testing.assert_array_equal(placed.offset, placed_local.offset)
    np.testing.assert_array_equal(placed.channel, placed_local.channel)
    np.testing.assert_array_equal(placed.host, placed_local.host)
    np.testing.assert_array_equal(placed.unit, placed_local.unit)

    for idx in range(0, len(sample), 37):
        g = int(sample[idx])
        s, loc = split_stack(cfg, g)
        assert (s, loc) == (int(st_arr[idx]), int(loc_arr[idx]))
        assert join_stack(cfg, s, loc) == g
        sb, su, sblk, spg = stack_block_page(cfg, g)
        assert sb == s
        assert (su, sblk, spg) == block_page(cfg1, loc)
        assert block_page(cfg, g) == (s * cfg.units + su, sblk, spg)


def test_multistack_addrtrace_validate_and_slice(tmp_path):
    """R11.1: addrtrace.validate() tracks blocks per (stack, unit, block) and trace_for_stack slices cleanly."""
    cfg = load("ocp", stacks=2, stack_interleave="request", blocks_per_plane=8)
    cap1 = cfg.stack_capacity_pages
    # Write page 0..1 on stack 0 unit 0 and page 0 on stack 1 unit 0: independent blocks, must pass.
    s0_p0 = join_stack(cfg, 0, cfg.unit_lpa(0, 0))
    s0_p1 = join_stack(cfg, 0, cfg.unit_lpa(0, 1))
    s1_p0 = join_stack(cfg, 1, cfg.unit_lpa(0, 0))
    assert s0_p0 < cap1 <= s1_p0

    chunk = LayerChunk(
        step=0, layer=0,
        subbatch=np.zeros(5, dtype=np.int64),
        request=np.array([0, 0, 1, 0, 1], dtype=np.int64),
        op=np.array(["W", "W", "W", "R", "R"], dtype="U1"),
        lpa=np.array([s0_p0, s0_p1, s1_p0, s0_p1, s1_p0], dtype=np.int64),
        useful_bytes=np.full(5, 4096, dtype=np.int64),
        burst_bytes=np.full(5, 4096, dtype=np.int64),
        burst_runs=np.ones(5, dtype=np.int64),
        cls=np.array(["prefill", "prefill", "prefill", "kv", "kv"], dtype="U8"),
    )
    meta = make_meta(cfg, resident=())
    assert meta["stacks"] == 2 and meta["stack_interleave"] == "request"
    trace = AddressTrace(meta=meta, chunks=[chunk])
    validate(cfg, trace)

    # Round-trip through disk (addr.npz/layers.npz/addr.json).
    write_trace(tmp_path, meta, [chunk])
    reloaded = read_trace(tmp_path)
    validate(cfg, reloaded)

    # Slice per stack and validate each against single-stack Config.
    cfg1 = replace(cfg, stacks=1)
    for sid, expected_len in ((0, 3), (1, 2)):
        sub = trace_for_stack(cfg, reloaded, sid)
        assert sub.meta["stacks"] == 1
        assert len(sub.chunks[0]) == expected_len
        validate(cfg1, sub)

    # Reading an unwritten page on stack 1 (even though same local page was written on stack 0) must fail.
    s1_p1 = join_stack(cfg, 1, cfg.unit_lpa(0, 1))
    bad_read = LayerChunk(
        step=1, layer=0,
        subbatch=np.zeros(1, dtype=np.int64),
        request=np.zeros(1, dtype=np.int64),
        op=np.array(["R"], dtype="U1"),
        lpa=np.array([s1_p1], dtype=np.int64),
        useful_bytes=np.array([4096], dtype=np.int64),
        burst_bytes=np.array([4096], dtype=np.int64),
        burst_runs=np.array([1], dtype=np.int64),
        cls=np.array(["kv"], dtype="U8"),
    )
    with pytest.raises(ValueError, match="unwritten page"):
        validate(cfg, AddressTrace(meta=meta, chunks=[chunk, bad_read]))

    # Out-of-range LPA (>= total_capacity_pages) must fail.
    oob = LayerChunk(
        step=0, layer=0,
        subbatch=np.zeros(1, dtype=np.int64),
        request=np.zeros(1, dtype=np.int64),
        op=np.array(["R"], dtype="U1"),
        lpa=np.array([cfg.total_capacity_pages], dtype=np.int64),
        useful_bytes=np.array([4096], dtype=np.int64),
        burst_bytes=np.array([4096], dtype=np.int64),
        burst_runs=np.array([1], dtype=np.int64),
        cls=np.array(["kv"], dtype="U8"),
    )
    with pytest.raises(ValueError, match="out of range"):
        validate(cfg, AddressTrace(meta=meta, chunks=[oob]))


def test_hbfsim_multistack_coords_match_device_address():
    """R11.1: HBFSim geometry and physical_coords preserve stack dimension across N stacks."""
    cfg = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
    geom = hbfsim_geometry(cfg)
    assert geom.stacks == 4 and geom.channels_per_stack == 16 and geom.total_planes == 4 * 1024

    lpas = np.array([0, 1, 2, 3, 4096, 4097, 4098, 4099], dtype=np.int64)
    st, ch, die, pl, blk, pg, addrs = physical_coords_array(cfg, lpas, geom=geom)
    np.testing.assert_array_equal(st, np.array([0, 1, 2, 3, 0, 1, 2, 3]))
    for i, lpa in enumerate(lpas.tolist()):
        sc = physical_coords(cfg, lpa, geom=geom)
        assert sc == (int(st[i]), int(ch[i]), int(die[i]), int(pl[i]), int(blk[i]), int(pg[i]))
        assert decode_physical_address(geom, int(addrs[i])) == sc
    # Global block_ids across stacks never collide (same local block 0 on 4 stacks -> 4 distinct IDs;
    # block 1 on 4 stacks -> 4 more distinct IDs).
    b1_base = cfg.pages_per_block * cfg.units * cfg.stacks
    lpas_blk = np.array([0, 1, 2, 3, b1_base, b1_base + 1, b1_base + 2, b1_base + 3], dtype=np.int64)
    placed = place(cfg, lpas_blk)
    assert len(set(block_ids(cfg, placed).tolist())) == 8
