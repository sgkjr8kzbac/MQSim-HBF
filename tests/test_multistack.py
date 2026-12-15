"""Tests for Phase 5 R11: multi-stack address mapping, placement, timing, clocks, and verification."""
from dataclasses import replace

import numpy as np
import pytest

from hbf.backends.hbfsim.convert import (
    decode_physical_address,
    encode_physical_address,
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
from hbf.frontend.kv.layouts import StripedContiguous
from hbf.frontend.kv.tensors import Shape, TensorSpec
from hbf.frontend.pages import iter_layer_pages
from hbf.frontend.trace.synthetic import generate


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


@pytest.mark.parametrize("stacks", range(1, 9))
@pytest.mark.parametrize("workload", ["dense", "sink_recent"])
@pytest.mark.parametrize("context", [16 * 1024, 32 * 1024, 128 * 1024])
def test_striped_contiguous_uses_global_plane_period(stacks, workload, context):
    cfg = load("ocp", stacks=stacks, blocks_per_plane=64)
    shape = Shape(3, 8, 128, context)
    layout = StripedContiguous(cfg, shape, base=13)
    accesses = generate(cfg, layout, workload, steps=1, count=4, fraction=1 / 64)
    for layer in iter_layer_pages(cfg, layout, accesses):
        assert layout.lpa(layer.layer, 0, 0, 0) % cfg.total_units == 0
        placed = place(cfg, layer.lpa)
        loads = np.bincount(placed.stack * cfg.units + placed.unit, minlength=cfg.total_units)
        maximum = -(-len(layer) // cfg.total_units)
        if workload == "sink_recent" and context == 128 * 1024 and stacks in (3, 6, 7):
            # One sink page per region can share a plane with a recent-window page.
            assert loads.max() <= maximum + 1
        else:
            assert loads.max() == maximum
        assert loads.min() == len(layer) // cfg.total_units
        assert np.bincount(placed.stack, minlength=stacks).min() > 0
        assert int(loads.sum()) == (context if workload == "dense" else context // 64 + 16)


@pytest.mark.parametrize(("stacks", "expected"), [
    (3, [90, 90, 92]),
    (5, [54, 54, 54, 55, 55]),
    (6, [44, 45, 45, 45, 46, 47]),
    (7, [38, 38, 38, 38, 39, 40, 41]),
])
def test_long_stripes_rotate_stack_phases_in_sink_recent(stacks, expected):
    cfg = load("ocp", stacks=stacks)
    layout = StripedContiguous(cfg, Shape(3, 8, 128, 16 * 1024))
    accesses = generate(cfg, layout, "sink_recent", steps=1, fraction=1 / 64)
    for layer in iter_layer_pages(cfg, layout, accesses):
        loads = np.bincount(place(cfg, layer.lpa).stack, minlength=stacks)
        assert sorted(loads) == expected


@pytest.mark.parametrize(("workload", "peak"), [("sink_recent", 1), ("dense", 9)])
def test_heterogeneous_stripes_spread_full_length_tensor_across_planes(workload, peak):
    cfg = load("ocp", stacks=2)
    tensors = (TensorSpec("K", 16, 128, window=(0, 16)), TensorSpec("V", 16, 128))
    layout = StripedContiguous(cfg, Shape(3, 8, 128, 32 * 1024), tensors=tensors)
    assert layout.block_counts == (1, 2048)
    accesses = generate(cfg, layout, workload, steps=1, fraction=1 / 64)
    for layer in iter_layer_pages(cfg, layout, accesses):
        placed = place(cfg, layer.lpa)
        loads = np.bincount(placed.stack * cfg.units + placed.unit)
        assert loads.max() == peak


def test_long_stripes_fit_tight_capacity_and_keep_plane_balance():
    cfg = load("ocp", stacks=8, blocks_per_plane=1, pages_per_block=8, op_ratio=0.07)
    layout = StripedContiguous(cfg, Shape(3, 8, 128, 16 * 1024), base=13)
    assert cfg.total_capacity_pages == 60_416
    assert layout.span <= 53_171
    for workload, peak in (("dense", 2), ("sink_recent", 1)):
        accesses = generate(cfg, layout, workload, steps=1, fraction=1 / 64)
        for layer in iter_layer_pages(cfg, layout, accesses):
            placed = place(cfg, layer.lpa)
            assert np.bincount(placed.stack * cfg.units + placed.unit).max() == peak
            for lpa in (int(layer.lpa[0]), int(layer.lpa[-1])):
                assert layout.lpa(*layout.decode(lpa)) == lpa


@pytest.mark.parametrize("stacks", range(2, 9))
@pytest.mark.parametrize("context", [16, 32, 48])
def test_short_striped_regions_use_all_stacks_without_padding(stacks, context):
    cfg = load("ocp", stacks=stacks, blocks_per_plane=1, pages_per_block=8)
    tensors = (TensorSpec("K", 16, 128, window=(0, 16)), TensorSpec("V", 16, 128))
    layout = StripedContiguous(cfg, Shape(32, 8, 128, context), tensors=tensors)
    assert layout.block_counts == (1, context // 16)
    if context == 16:
        assert layout.span == layout.pages
    else:
        assert layout.span - layout.pages <= 32 * 8 * (stacks - 1)
    for layer in iter_layer_pages(cfg, layout, generate(cfg, layout, "dense", steps=1)):
        placed = place(cfg, layer.lpa)
        counts = np.bincount(placed.stack, minlength=stacks)
        assert counts.min() > 0
        assert counts.max() - counts.min() <= (1 if context == 16 else 2)
        for tensor in range(len(tensors)):
            starts = [layout.lpa(layer.layer, head, tensor, 0) for head in range(8)]
            assert {split_stack(cfg, start)[0] for start in starts} == set(range(stacks))
        assert len(np.unique(placed.stack * cfg.units + placed.unit)) == len(layer)
        for lpa in layer.lpa:
            layer_id, head, tensor, block = layout.decode(int(lpa))
            assert layout.lpa(layer_id, head, tensor, block) == lpa


@pytest.mark.parametrize("interleave", ["row", "request"])
def test_striped_contiguous_keeps_local_period_for_other_interleaves(interleave):
    shape = Shape(3, 8, 128, 16 * 1024)
    cfg = load("ocp", stacks=4, stack_interleave=interleave, blocks_per_plane=64)
    local = StripedContiguous(replace(cfg, stacks=1), shape, base=13)
    multi = StripedContiguous(cfg, shape, base=13)
    assert multi.starts == local.starts and multi.gap == local.gap
    for lpa in (multi.lpa(layer, 0, 0, block) for layer in range(shape.layers)
                for block in (0, multi.block_counts[0] - 1)):
        stack, local_lpa = split_stack(cfg, lpa)
        assert join_stack(cfg, stack, local_lpa) == lpa
        assert stack == (lpa // cfg.units % cfg.stacks if interleave == "row" else 0)


@pytest.mark.parametrize("allocation", ["packed", "dedicated"])
def test_request_partition_capacity_rejects_spill_and_preserves_valid_mappings(allocation):
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout

    cfg = load("ocp", stacks=2, stack_interleave="request", blocks_per_plane=1, pages_per_block=8, op_ratio=0.07)
    assert cfg.stack_capacity_pages == 7552
    spec = BatchSpec((BatchRequest(16),), allocation=allocation, stack_policy="per_request")
    with pytest.raises(ValueError, match="Partition 0 exceeds logical capacity"):
        PageTableLayout(cfg, Shape(12, 8, 128, 16), spec)
    fit = PageTableLayout(cfg, Shape(7, 8, 128, 16), spec)
    lpas = fit.snapshot.table[fit.snapshot.table >= 0]
    assert len(lpas) == 7 * 16
    assert np.all(place(cfg, lpas).stack == 0)
    same_stack = replace(spec, requests=(BatchRequest(16, key=0),) * 2, stack_assign="hash")
    with pytest.raises(ValueError, match="exceeds logical capacity"):
        PageTableLayout(cfg, Shape(4, 8, 128, 16), same_stack)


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


@pytest.mark.parametrize("interleave", ["page", "row", "request"])
@pytest.mark.parametrize(("chips", "stacks"), [(1, 4), (2, 1), (2, 4)])
def test_hbfsim_ocp_single_plane_keeps_chips_in_the_die_coordinate(interleave, chips, stacks):
    cfg = load(
        "ocp", channels=16 * chips, chips=chips, dies=1, planes=1, blocks_per_plane=2, pages_per_block=8,
        stacks=stacks, stack_interleave=interleave,
    )
    geom = hbfsim_geometry(cfg)
    lpas = np.arange(cfg.total_capacity_pages, dtype=np.int64)
    *coordinates, addresses = physical_coords_array(cfg, lpas, geom=geom)
    scalar = [physical_coords(cfg, int(lpa), geom=geom) for lpa in lpas]

    np.testing.assert_array_equal(np.column_stack(coordinates), scalar)
    np.testing.assert_array_equal(addresses, [encode_physical_address(geom, *point) for point in scalar])
    assert len(np.unique(addresses)) == len(lpas)
    assert addresses.min() >= 0 and addresses.max() < geom.capacity_bytes


def test_frontend_placement_striped_vs_per_request():
    """R11.2: frontend BatchSpec supports striped and per_request (least_loaded & hash) across N stacks."""
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, check_write_order
    from hbf.frontend.kv.tensors import Shape

    cfg = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
    shape = Shape(2, 4, 128, 2048)

    # 1. Striped: every request spans all 4 stacks (~1/4 pages on each stack).
    reqs = tuple(BatchRequest(2048, 0) for _ in range(4))
    spec_s = BatchSpec(reqs, allocation="packed", stack_policy="striped")
    lay_s = PageTableLayout(cfg, shape, spec_s)
    assert check_write_order(cfg, lay_s.snapshot)["legal"]
    for r in range(4):
        lpas = lay_s.snapshot.table[r]
        lpas = lpas[lpas >= 0]
        st, _ = split_stacks(cfg, lpas)
        counts = np.bincount(st, minlength=4)
        assert counts.min() > 0 and counts.max() / counts.mean() < 1.05

    # 2. per_request (least_loaded): each request lives on exactly 1 stack, spread across all 4 stacks.
    spec_ll = BatchSpec(reqs, allocation="packed", stack_policy="per_request", stack_assign="least_loaded")
    lay_ll = PageTableLayout(cfg, shape, spec_ll)
    assert check_write_order(cfg, lay_ll.snapshot)["legal"]
    assigned_ll = []
    for r in range(4):
        lpas = lay_ll.snapshot.table[r]
        lpas = lpas[lpas >= 0]
        st, _ = split_stacks(cfg, lpas)
        unique = set(st.tolist())
        assert len(unique) == 1
        assigned_ll.append(next(iter(unique)))
    assert set(assigned_ll) == {0, 1, 2, 3}

    # 3. per_request (hash): requests sharing a conversation key land on the exact same stack.
    reqs_h = (
        BatchRequest(2048, 0, key="conv-alpha"),
        BatchRequest(2048, 0, key="conv-beta"),
        BatchRequest(2048, 0, key="conv-alpha"),
        BatchRequest(2048, 0, key="conv-gamma"),
    )
    spec_h = BatchSpec(reqs_h, allocation="packed", stack_policy="per_request", stack_assign="hash")
    lay_h = PageTableLayout(cfg, shape, spec_h)
    assert check_write_order(cfg, lay_h.snapshot)["legal"]
    stacks_h = []
    for r in range(4):
        lpas = lay_h.snapshot.table[r]
        lpas = lpas[lpas >= 0]
        st, _ = split_stacks(cfg, lpas)
        assert len(set(st.tolist())) == 1
        stacks_h.append(int(st[0]))
    assert stacks_h[0] == stacks_h[2]


@pytest.mark.parametrize("partition", ("channel", "die"))
@pytest.mark.parametrize("allocation", ("packed", "dedicated"))
def test_frontend_placement_multistack_partition_channel_and_die(partition, allocation):
    """R11 review fix 2a: channel/die partitions distribute across stacks for striped and per_request."""
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, check_write_order
    from hbf.frontend.kv.tensors import Shape

    cfg = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
    shape = Shape(2, 4, 128, 2048)
    reqs = tuple(BatchRequest(2048, 0) for _ in range(4))

    # 1. striped: each request spans ~1/4 on every stack, on the same intra-stack channel/die partition.
    spec_s = BatchSpec(reqs, allocation=allocation, partition=partition, stack_policy="striped")
    lay_s = PageTableLayout(cfg, shape, spec_s)
    assert check_write_order(cfg, lay_s.snapshot)["legal"]
    intra_parts_seen = []
    for r in range(4):
        lpas = lay_s.snapshot.table[r]
        lpas = lpas[lpas >= 0]
        placed = place(cfg, lpas)
        counts = np.bincount(placed.stack, minlength=4)
        assert counts.min() > 0 and counts.max() / counts.mean() < 1.05
        # All pages of request r across all 4 stacks stay in the same intra-stack partition.
        intra = placed.host if partition == "channel" else placed.die
        unique_intra = set(intra.tolist())
        assert len(unique_intra) == 1
        intra_parts_seen.append(next(iter(unique_intra)))
    assert len(set(intra_parts_seen)) == 4

    # 2. per_request (least_loaded): picks least-loaded stack first, so 4 requests land on 4 distinct stacks.
    spec_pr = BatchSpec(reqs, allocation=allocation, partition=partition,
                        stack_policy="per_request", stack_assign="least_loaded")
    lay_pr = PageTableLayout(cfg, shape, spec_pr)
    assert check_write_order(cfg, lay_pr.snapshot)["legal"]
    assigned_stacks = []
    for r in range(4):
        lpas = lay_pr.snapshot.table[r]
        lpas = lpas[lpas >= 0]
        placed = place(cfg, lpas)
        unique_st = set(placed.stack.tolist())
        assert len(unique_st) == 1
        assigned_stacks.append(next(iter(unique_st)))
        intra = placed.host if partition == "channel" else placed.die
        assert len(set(intra.tolist())) == 1
    assert sorted(assigned_stacks) == [0, 1, 2, 3]


@pytest.mark.parametrize("stack_policy", ("per_request", "striped"))
def test_multistack_rejects_vllm_pool(stack_policy):
    """vllm_pool raises ValueError under explicit multi-stack."""
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout
    from hbf.frontend.kv.tensors import Shape
    from hbf.lifetime.cli import build_parser, configure
    from hbf.lifetime.sim import SimOptions

    policy = "vllm_pool"
    with pytest.raises(ValueError, match=policy):
        SimOptions(policy=policy, stacks=2, stack_policy=stack_policy)

    # Single-stack and legacy stack_policy=None continue to work.
    SimOptions(policy=policy, stacks=1, stack_policy=stack_policy)
    SimOptions(policy=policy, stacks=2, stack_policy=None)

    parser = build_parser()
    with pytest.raises(ValueError, match=policy):
        configure(parser.parse_args([
            "--hours", "2", "--alloc", policy, "--stacks", "2", "--stack-policy", stack_policy,
        ]))

    cfg = load("ocp", stacks=2, blocks_per_plane=16)
    shape = Shape(2, 4, 128, 2048)
    spec = BatchSpec((BatchRequest(2048, 0), BatchRequest(1024, 0)), allocation=policy, stack_policy=stack_policy)
    with pytest.raises(ValueError, match=policy):
        PageTableLayout(cfg, shape, spec)


def test_lifetime_sim_multistack_per_request_vs_striped():
    """R11.2: lifetime Simulator divides erase segments per stack and models 1/N striped frontiers vs per_request."""
    from hbf.frontend.trace.requests import Workload, scripted
    from hbf.lifetime.clock import ConstantClock
    from hbf.lifetime.geometry import Device, geometry_for
    from hbf.lifetime.sim import SimOptions, simulate
    from hbf.models import load_model

    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=64.0)
    clock = ConstantClock(20e6, layers=model.layers)

    # N=1 with stack_policy=None vs per_request vs striped must be identical on core wear metrics.
    w1 = Workload(input="fixed:4096", output="fixed:32", concurrency=4, arrival="closed")
    r_none = simulate(geo, clock, w1, dev, SimOptions(hours=0.02, warmup_h=0.0, stacks=1, stack_policy=None))
    r_pr1 = simulate(geo, clock, w1, dev, SimOptions(hours=0.02, warmup_h=0.0, stacks=1, stack_policy="per_request"))
    r_st1 = simulate(geo, clock, w1, dev, SimOptions(hours=0.02, warmup_h=0.0, stacks=1, stack_policy="striped"))
    for key in ("avg_pec_per_day", "kv_write_gb_s", "completed", "mean_tpot_ms"):
        assert r_pr1.result[key] == pytest.approx(r_none.result[key], rel=1e-9)
        assert r_st1.result[key] == pytest.approx(r_none.result[key], rel=1e-9)

    # N=4 striped: every stack frontier receives 1/4 of every request -> identical PEC & imbalance=1.0.
    w4 = Workload(input="fixed:4096", output="fixed:64", concurrency=8, arrival="closed")
    sim_st = simulate(geo, clock, w4, dev, SimOptions(hours=0.02, warmup_h=0.0, stacks=4, stack_policy="striped"))
    assert sim_st.S == 4 * (dev.capacity_pages // dev.segment_pages)
    assert sim_st.result["stack_imbalance_mean"] == pytest.approx(1.0, rel=1e-9)
    assert sim_st.result["stack_pec_max_over_min"] == pytest.approx(1.0, rel=1e-9)
    assert sim_st.result["m5_affected_when_writing"] == pytest.approx(1.0, rel=1e-9)
    # Every stack received equal program pages (within float tolerance).
    assert np.allclose(sim_st.stack_programs, sim_st.stack_programs[0], rtol=1e-6)

    # N=4 per_request (hash): stack_hash_key='prefix' routes same prefix to same stack;
    # default stack_hash_key='session' routes same session_id to same stack and single-turn (session_id=-1)
    # by request id without mutating shared prefix_id.
    ws_prefix = scripted([
        {"arrival": 0.0, "input": 1024, "output": 32, "prefix": 7, "prefix_tokens": 2048},
        {"arrival": 0.01, "input": 1024, "output": 32, "prefix": 7, "prefix_tokens": 2048},
        {"arrival": 0.02, "input": 1024, "output": 32, "prefix": 99, "prefix_tokens": 2048},
        {"arrival": 0.03, "input": 1024, "output": 32, "prefix": 123, "prefix_tokens": 2048},
    ], prefix_groups=128, prefix_tokens=2048, retain_s=60.0)
    sim_phash = simulate(geo, clock, ws_prefix, dev, SimOptions(
        hours=0.01, warmup_h=0.0, stacks=4, stack_policy="per_request", stack_assign="hash",
        stack_hash_key="prefix", m5="gaps",
    ))
    assert sim_phash.result["completed"] == 4
    assert len(sim_phash.prefix_entry) == 3
    assert sim_phash.result["m5_affected_when_writing"] <= 1.0

    # Session hash: same session_id -> same stack; single-turn requests with prefix=0 and no session_id
    # hash by request id across multiple stacks while keeping prefix=0 intact.
    ws_sess = scripted([
        {"arrival": 0.00, "input": 1024, "output": 32, "prefix": 5, "prefix_tokens": 2048, "session_id": 42},
        {"arrival": 0.01, "input": 1024, "output": 32, "prefix": 5, "prefix_tokens": 2048, "session_id": 42},
        {"arrival": 0.02, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
        {"arrival": 0.03, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
        {"arrival": 0.04, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
        {"arrival": 0.05, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
        {"arrival": 0.06, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
        {"arrival": 0.07, "input": 1024, "output": 32, "prefix": 0, "prefix_tokens": 512},
    ], prefix_groups=10, prefix_tokens=512, retain_s=60.0)
    sim_shash = simulate(geo, clock, ws_sess, dev, SimOptions(
        hours=0.01, warmup_h=0.0, stacks=4, stack_policy="per_request", stack_assign="hash",
        stack_hash_key="session", m5="gaps",
    ))
    assert sim_shash.result["completed"] == 8
    # Multi-turn session 42 created exactly 1 copy of prefix 5; single-turn prefix 0 spread across >1 stack.
    p5_stacks = [stack for stack, key in sim_shash.prefix_entry if key == (5, 2048)]
    p0_stacks = [stack for stack, key in sim_shash.prefix_entry if key == (0, 512)]
    assert len(p5_stacks) == 1
    assert len(p0_stacks) >= 2

    # Request hash: always hashes by request id (even for requests sharing session_id).
    sim_rhash = simulate(geo, clock, ws_sess, dev, SimOptions(
        hours=0.01, warmup_h=0.0, stacks=4, stack_policy="per_request", stack_assign="hash",
        stack_hash_key="request", m5="gaps",
    ))
    assert sim_rhash.result["completed"] == 8


def test_mooncake_importer_separates_session_id_and_prefix_id(tmp_path):
    """R11 review fix 2c: universal root prompt keeps prefix_id=0 while leaving single-turn session_id=None."""
    import json
    from hbf.frontend.trace.requests import import_mooncake_jsonl, workload_from_requests

    jsonl = tmp_path / "mc.jsonl"
    lines = [
        {"timestamp": 0, "input_length": 2048, "output_length": 64, "hash_ids": [0, 101, 102]},
        {"timestamp": 1000, "input_length": 2560, "output_length": 64, "hash_ids": [0, 101, 102, 103]},
        {"timestamp": 2000, "input_length": 1024, "output_length": 64, "hash_ids": [0, 901]},
        {"timestamp": 3000, "input_length": 1024, "output_length": 64, "hash_ids": [0, 902]},
    ]
    jsonl.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    recs = import_mooncake_jsonl(jsonl, prefix_mode="conversation")
    assert len(recs) == 4
    # Multi-turn conversation (requests 0, 1) gets a shared session_id and deeper prefix_tokens=1536.
    assert recs[0].session_id is not None and recs[0].session_id == recs[1].session_id
    assert recs[0].prefix_id == recs[1].prefix_id and recs[0].prefix_tokens == 1536
    # Single-turn requests (2, 3) retain the universal 512-tok shared system prompt, with session_id=None.
    assert recs[2].session_id is None and recs[3].session_id is None
    assert recs[2].prefix_id == recs[3].prefix_id and recs[2].prefix_tokens == 512

    wl = workload_from_requests(recs, retain_s=60.0)
    assert wl.script[0]["session_id"] == wl.script[1]["session_id"]
    assert "session_id" not in wl.script[2] and "session_id" not in wl.script[3]
    assert wl.script[2]["prefix_tokens"] == 512 and wl.script[3]["prefix_tokens"] == 512


def test_rounds_timing_slowest_stack_and_link_caps():
    """R11.3: rounds backend times each stack independently, takes slowest stack, and enforces UCIe + shared link caps."""
    from hbf.backends.rounds.analysis import Protocol, analyze_trace
    from hbf.frontend.addrtrace import iter_trace
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, generate_batch
    from hbf.frontend.kv.tensors import Shape

    cfg4 = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
    cfg1 = load("ocp", stacks=1, blocks_per_plane=16)
    shape = Shape(2, 8, 128, 8192)

    # 1. Balanced striped across 4 stacks: 4x fewer rounds than 1 stack holding the same batch.
    reqs_bal = tuple(BatchRequest(8192, 0) for _ in range(4))
    lay4 = PageTableLayout(cfg4, shape, BatchSpec(reqs_bal, allocation="packed", stack_policy="striped"))
    _, ch4 = iter_trace(cfg4, lay4, generate_batch(cfg4, lay4, "dense"), expected_steps=(0,))
    l4, s4 = analyze_trace(cfg4, ch4, (1,), timing=True)

    lay1 = PageTableLayout(cfg1, shape, BatchSpec(reqs_bal, allocation="packed"))
    _, ch1 = iter_trace(cfg1, lay1, generate_batch(cfg1, lay1, "dense"), expected_steps=(0,))
    l1, s1 = analyze_trace(cfg1, ch1, (1,), timing=True)

    assert l4[0]["planes"] == 4 * 1024
    assert l4[0]["pages"] == l1[0]["pages"]
    assert abs(l4[0]["rounds"] * 4 - l1[0]["rounds"]) <= 4
    assert s4[0]["est_ns"] < s1[0]["est_ns"] * 0.35

    # 2. Unbalanced per_request: 1 heavy request (8192) on stack 0 + 3 light requests (1024) on stacks 1..3.
    reqs_unbal = (BatchRequest(8192, 0), BatchRequest(1024, 0), BatchRequest(1024, 0), BatchRequest(1024, 0))
    lay_u = PageTableLayout(cfg4, shape, BatchSpec(reqs_unbal, allocation="packed", stack_policy="per_request"))
    _, ch_u = iter_trace(cfg4, lay_u, generate_batch(cfg4, lay_u, "dense"), expected_steps=(0,))
    lu, su = analyze_trace(cfg4, ch_u, (1,), timing=True)

    # Compare against a single stack holding ONLY the 1 heavy request: slowest stack must match!
    lay_heavy = PageTableLayout(cfg1, shape, BatchSpec((BatchRequest(8192, 0),), allocation="packed"))
    _, ch_h = iter_trace(cfg1, lay_heavy, generate_batch(cfg1, lay_heavy, "dense"), expected_steps=(0,))
    lh, sh = analyze_trace(cfg1, ch_h, (1,), timing=True)
    assert lu[0]["rounds"] == lh[0]["rounds"]
    assert su[0]["est_ns"] == sh[0]["est_ns"]

    # 3. Shared link cap (e.g. daisy-chain 256 GB/s across 4 stacks) bounds aggregate throughput.
    proto_shared = Protocol(ucie_grade=2, shared_link_gb_s=256.0)
    _, ch4_p = iter_trace(cfg4, lay4, generate_batch(cfg4, lay4, "dense"), expected_steps=(0,), protocol=proto_shared)
    lp, sp = analyze_trace(cfg4, ch4_p, (1,), protocol=proto_shared, timing=True)
    total_layer_bytes = lp[0]["pages"] * cfg4.page_bytes
    assert lp[0]["bottleneck"] == "link"
    assert lp[0]["bound_ns"] >= total_layer_bytes / 256.0
    assert lp[0]["est_ns"] >= lp[0]["bound_ns"]
    assert sp[0]["est_ns"] > s4[0]["est_ns"] * 2.0


def test_clocks_actual_per_stack_load_and_striped_equivalence(tmp_path):
    """R11.4: ReadTimeClock and ext/system Clock compute per-stack actual load (slowest stack) + link caps."""
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.cli import build_parser, configure, run as run_lifetime
    from hbf.lifetime.clock import ReadTimeClock
    from hbf.lifetime.geometry import geometry_for
    from hbf.models import load_model

    model = load_model("llama-3.1-8b")
    gpu = load_gpu("b200")
    geo, _ = geometry_for(model, "bf16")

    # 1. Balanced striped across N=4 stacks equals a single stack with 4*1024 = 4096 banks.
    ctxs = [8192, 16384, 8192, 16384]
    rt_striped = ReadTimeClock(geo, model.layers, banks=1024, stacks=4)
    rt_wide1 = ReadTimeClock(geo, model.layers, banks=4096, stacks=1)
    st_rt_striped = rt_striped.step(ctxs, stack_policy="striped")
    st_rt_wide1 = rt_wide1.step(ctxs)
    assert st_rt_striped.rounds == st_rt_wide1.rounds
    assert st_rt_striped.tpot_ns == pytest.approx(st_rt_wide1.tpot_ns, rel=1e-9)

    clk_striped = Clock(model, gpu, geo, banks=1024, stacks=4)
    clk_wide1 = Clock(model, gpu, geo, banks=4096, stacks=1)
    st_clk_striped = clk_striped.step(ctxs, stack_policy="striped")
    st_clk_wide1 = clk_wide1.step(ctxs)
    assert st_clk_striped.rounds == st_clk_wide1.rounds
    assert st_clk_striped.tpot_ns == pytest.approx(st_clk_wide1.tpot_ns, rel=1e-9)
    assert st_clk_striped.gpu_ns == pytest.approx(st_clk_wide1.gpu_ns, rel=1e-9)

    # 2. Unbalanced per_request: [32768, 2048, 2048, 2048] on stacks [0, 1, 2, 3] -> slowest stack is stack 0.
    unbal_ctxs = [32768, 2048, 2048, 2048]
    req_stacks = [0, 1, 2, 3]
    st_unbal = clk_striped.step(unbal_ctxs, req_stacks=req_stacks, stack_policy="per_request")
    st_s0_only = Clock(model, gpu, geo, banks=1024, stacks=1).step([32768])
    st_bal_same = clk_striped.step(unbal_ctxs, stack_policy="striped")
    assert st_unbal.rounds == st_s0_only.rounds
    assert st_unbal.rounds > st_bal_same.rounds * 2
    assert st_unbal.tpot_ns > st_bal_same.tpot_ns

    # 3. Shared link cap throttles step time when tighter than aggregate stack bandwidth.
    clk_capped = Clock(model, gpu, geo, banks=1024, stacks=4, ucie_grade=2, shared_link_gb_s=200.0)
    st_capped = clk_capped.step(ctxs, stack_policy="striped")
    assert st_capped.tpot_ns > st_clk_striped.tpot_ns * 2.0

    # 4. Lifetime CLI end-to-end with --stacks 2 --stack-policy striped / per_request.
    for pol in ("striped", "per_request"):
        out = tmp_path / f"life-{pol}"
        args = build_parser().parse_args([
            "--no-calibrate", "--hours", "0.005", "--warmup-h", "0",
            "--workload", "chat", "--concurrency", "4", "--stacks", "2",
            "--stack-policy", pol, "--stack-assign", "hash",
            "--rd-threshold", "1e6", "--output", str(out),
        ])
        rows = run_lifetime(out, **configure(args))
        assert len(rows) == 1
        assert rows[0]["stack_policy"] == pol
        assert rows[0]["stacks"] == 2
        assert rows[0]["tpot_p50_ms"] > 0


def test_multistack_striped_matches_wide_single_stack_lifetime():
    """R11.5: N-stack balanced striped lifetime matches a single N*1024-bank stack."""
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.gpu import load_gpu
    from hbf.frontend.trace.requests import Workload
    from hbf.lifetime.geometry import Device, geometry_for
    from hbf.lifetime.sim import SimOptions, simulate
    from hbf.models import load_model

    model = load_model("llama-3.1-8b")
    gpu = load_gpu("b200")
    geo, _ = geometry_for(model, "bf16")
    w = Workload(input="fixed:4096", output="fixed:64", concurrency=8, arrival="closed")

    dev4 = Device(topology="ocp", capacity_gib=64.0)
    clk4 = Clock(model, gpu, geo, banks=1024, stacks=4)
    sim4 = simulate(geo, clk4, w, dev4, SimOptions(
        hours=0.02, warmup_h=0.0, stacks=4, stack_policy="striped", m5="off", stagger=False,
    ))

    dev_wide = Device(banks=4096, dies=256, banks_per_die=16, host_channels=64, capacity_gib=256.0)
    clk_wide = Clock(model, gpu, geo, banks=4096, stacks=1)
    sim_wide = simulate(geo, clk_wide, w, dev_wide, SimOptions(
        hours=0.02, warmup_h=0.0, stacks=1, stack_policy=None, m5="off", stagger=False,
    ))

    assert sim4.result["mean_tpot_ms"] == pytest.approx(sim_wide.result["mean_tpot_ms"], rel=1e-6)
    assert sim4.result["avg_pec_per_day"] == pytest.approx(sim_wide.result["avg_pec_per_day"], rel=0.01)
    assert sim4.result["kv_write_gb_s"] == pytest.approx(sim_wide.result["kv_write_gb_s"], rel=0.01)
    assert sim4.result["completed"] == sim_wide.result["completed"]


def test_multistack_mqsim_n2_verification(tmp_path):
    """R11.5: sequential single-process MQSim check on N=2 stacks (striped & unbalanced per_request)."""
    from hbf.backends.mqsim.build import build as build_mqsim
    from hbf.backends.mqsim.run import simulate as mqsim_simulate
    from hbf.backends.mqsim.schedule import batches_from_trace
    from hbf.backends.rounds.analysis import analyze_trace
    from hbf.frontend.addrtrace import AddressTrace, iter_trace
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, generate_batch
    from hbf.frontend.kv.tensors import Shape

    binary = build_mqsim()
    cfg2 = load("ocp", stacks=2, stack_interleave="page", blocks_per_plane=32)
    cfg1 = replace(cfg2, stacks=1)
    shape = Shape(1, 8, 128, 4096)

    cases = (
        ("striped", (BatchRequest(4096, 0), BatchRequest(4096, 0))),
        ("per_request", (BatchRequest(4096, 0), BatchRequest(1024, 0))),
    )
    for pol, reqs in cases:
        lay = PageTableLayout(cfg2, shape, BatchSpec(reqs, allocation="packed", stack_policy=pol))
        meta, chunks_iter = iter_trace(
            cfg2, lay, generate_batch(cfg2, lay, "dense"),
            emit_placement_writes=True, expected_steps=(0,),
        )
        trace = AddressTrace(meta=meta, chunks=list(chunks_iter))
        validate(cfg2, trace)
        _, steps_r = analyze_trace(cfg2, trace.chunks, (1,), timing=True)
        est_ns = float(steps_r[0]["est_batches_ns"])

        # Run MQSim sequentially on stack 0 and stack 1 (never two MQSim processes concurrently).
        mq_stack_ns = []
        mq_reads = 0
        for sid in range(2):
            sub = trace_for_stack(cfg2, trace, sid)
            validate(cfg1, sub)
            batches = batches_from_trace(cfg1, sub.chunks)
            _, layers_mq, _, _ = mqsim_simulate(cfg1, batches, tmp_path / f"mq-{pol}-s{sid}", binary)
            read_layers = [r for r in layers_mq if r["step"] == 0]
            mq_stack_ns.append(float(read_layers[0]["mqsim_ns"]) if read_layers else 0.0)
            mq_reads += sum(len(b.requests) for b in batches if b.step == 0)
        assert mq_reads == steps_r[0]["pages"]
        slowest_mq = max(mq_stack_ns)
        assert abs(est_ns - slowest_mq) / slowest_mq < 0.08, (
            f"N=2 {pol}: rounds est_batches_ns={est_ns} vs slowest MQSim={slowest_mq} ({mq_stack_ns})"
        )
        if pol == "per_request":
            assert mq_stack_ns[0] > mq_stack_ns[1] * 2.0


def test_multistack_hbfsim_verification(tmp_path):
    """R11.5: verify N=2 and N=4 stacks directly on HBFSim raw-physical backend."""
    from hbf.backends.hbfsim.build import build as build_hbfsim
    from hbf.backends.hbfsim.convert import convert_trace
    from hbf.backends.hbfsim.run import simulate_batches
    from hbf.backends.rounds.analysis import analyze_trace
    from hbf.frontend.addrtrace import AddressTrace, iter_trace
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, generate_batch
    from hbf.frontend.kv.tensors import Shape

    hbfsim_bin = build_hbfsim(target="hbfsim")
    shape = Shape(1, 8, 128, 8192)

    # 1. N=1 vs N=2 vs N=4 balanced striped on 4 x 8192-token requests: HBFSim scales cleanly with stacks.
    reqs4 = tuple(BatchRequest(8192, 0) for _ in range(4))
    lat_by_n = {}
    for n in (1, 2, 4):
        cfg = load("ocp", stacks=n, stack_interleave="page", blocks_per_plane=32)
        lay = PageTableLayout(cfg, shape, BatchSpec(reqs4, allocation="packed", stack_policy="striped"))
        meta, chunks_iter = iter_trace(cfg, lay, generate_batch(cfg, lay, "dense"), prefill=False, expected_steps=(0,))
        trace = AddressTrace(meta=meta, chunks=list(chunks_iter))
        validate(cfg, trace)
        _, steps_r = analyze_trace(cfg, trace.chunks, (1,), timing=True)
        conv = convert_trace(cfg, trace)
        assert conv.geometry.stacks == n
        _, _, step_rows, stats = simulate_batches(cfg, conv, tmp_path / f"hbfsim-striped-n{n}", binary=hbfsim_bin)
        hbf_ns = float(step_rows[0]["hbfsim_ns"])
        est_ns = float(steps_r[0]["est_batches_ns"])
        assert stats["total_read_pages"] == steps_r[0]["pages"]
        assert 0.80 <= hbf_ns / est_ns <= 1.15, f"N={n} striped: hbfsim={hbf_ns} vs rounds={est_ns}"
        lat_by_n[n] = hbf_ns
    assert lat_by_n[4] < lat_by_n[2] * 0.65
    assert lat_by_n[2] < lat_by_n[1] * 0.65

    # 2. N=4 unbalanced per_request: HBFSim latency tracks the heaviest stack (stack 0).
    cfg4 = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=32)
    reqs_u = (BatchRequest(8192, 0), BatchRequest(1024, 0), BatchRequest(1024, 0), BatchRequest(1024, 0))
    lay_u = PageTableLayout(cfg4, shape, BatchSpec(reqs_u, allocation="packed", stack_policy="per_request"))
    meta_u, chunks_u = iter_trace(cfg4, lay_u, generate_batch(cfg4, lay_u, "dense"), prefill=False, expected_steps=(0,))
    trace_u = AddressTrace(meta=meta_u, chunks=list(chunks_u))
    _, steps_u = analyze_trace(cfg4, trace_u.chunks, (1,), timing=True)
    _, _, step_rows_u, stats_u = simulate_batches(
        cfg4, convert_trace(cfg4, trace_u), tmp_path / "hbfsim-unbal-n4", binary=hbfsim_bin
    )
    assert stats_u["total_read_pages"] == steps_u[0]["pages"]
    assert 0.80 <= float(step_rows_u[0]["hbfsim_ns"]) / float(steps_u[0]["est_batches_ns"]) <= 1.15




