"""Tests for Phase 5 R12: placement, reclaim, block-level prefix cache, arrival-process prefill, flush granularity."""
import math
import numpy as np
import pytest

from hbf.device.config import load
from hbf.frontend.kv.formats import parse_format
from hbf.verify.timeline import build_timeline
from hbf.frontend.trace.requests import Workload, scripted
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import Device, Geometry, geometry_for
from hbf.lifetime.interference import interference_arrival_process
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import load_model


@pytest.fixture
def prefill_geometry():
    cfg = load("16x64", channels=1, chips=1, dies=1, planes=4,
               blocks_per_plane=16, pages_per_block=16, aggregate_gb_s=64,
               plane_rule="independent", coalesce_ns=None, read_plane_ns=None)
    return cfg, Geometry(2, 2, parse_format("bf16", 128).tensors, cfg.page_bytes)


# ---- R12.1: dedicated under multi-stack (striped & per_request) and control vs packed --------

@pytest.mark.parametrize("stack_policy,stack_assign", [
    ("striped", "least_loaded"),
    ("per_request", "least_loaded"),
    ("per_request", "hash"),
])
@pytest.mark.parametrize("partition", ("none", "channel"))
def test_r12_1_dedicated_multistack_behavior(stack_policy, stack_assign, partition):
    """R12.1: dedicated owns exclusive per-request segments under both striped and per_request multi-stack."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    # Small capacity so multiple erase cycles occur, while fitting >= 16 dedicated segments per stack.
    dev = Device(topology="ocp", capacity_gib=64.0, partition=partition, pages_per_block=256)
    clock = ConstantClock(20e6, layers=model.layers)
    w = Workload(input="fixed:4096", output="fixed:64", concurrency=8, arrival="closed")

    sim_ded = simulate(geo, clock, w, dev, SimOptions(
        policy="dedicated", x=1e5, hours=0.05, warmup_h=0.0,
        stacks=4, stack_policy=stack_policy, stack_assign=stack_assign,
    ))
    sim_pk = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e5, hours=0.05, warmup_h=0.0,
        stacks=4, stack_policy=stack_policy, stack_assign=stack_assign,
    ))
    assert sim_ded.result["completed"] > 0
    assert sim_ded.result["legal"] is True
    # Dedicated segments belong strictly to a single request, so compaction copies are zero.
    assert sim_ded.result["compaction_events"] == 0
    assert sim_ded.result["compaction_gb_s"] == pytest.approx(0.0, abs=1e-12)
    # Every active stack receives writes (no stack-0 collapse).
    assert np.all(sim_ded.stack_programs > 0)
    if stack_policy == "striped":
        assert sim_ded.result["stack_imbalance_mean"] == pytest.approx(1.0, rel=1e-9)
        assert sim_ded.result["stack_pec_max_over_min"] == pytest.approx(1.0, rel=1e-6)
        assert np.allclose(sim_ded.stack_programs, sim_ded.stack_programs[0], rtol=1e-6)
    else:
        assert math.isfinite(sim_ded.result["stack_pec_max_over_min"])
    # Under partition='none' (1 GiB superblocks), each 4K request (~0.5 GiB) occupies whole segments,
    # so dedicated has strictly higher erase amplification than packed.
    if partition == "none":
        assert sim_ded.result["erase_amp"] > sim_pk.result["erase_amp"]


def test_r12_1_dedicated_multistack_refresh_and_idle_prefix_reclaim():
    """R12.1: dedicated under per_request refreshes on the same stack and reclaims idle prefix segments cleanly."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=16.0, partition="channel", pages_per_block=256)
    clock = ConstantClock(10e6, layers=model.layers)
    ws = scripted([
        {"arrival": i * 0.5, "input": 1024, "output": 128, "prefix": i % 4, "prefix_tokens": 2048,
         "session_id": i % 4}
        for i in range(16)
    ], prefix_groups=4, prefix_tokens=2048, retain_s=60.0)
    sim = simulate(geo, clock, ws, dev, SimOptions(
        policy="dedicated", x=50.0, hours=0.05, warmup_h=0.0,
        stacks=2, stack_policy="per_request", stack_assign="hash", stack_hash_key="session",
    ))
    assert sim.result["completed"] == 16
    assert sim.result["refresh_events_rd"] > 0
    assert sim.result["compaction_events"] == 0
    assert np.all(sim.stack_programs > 0)


# ---- R12.2: lifetime-bucketed write frontiers (HBFlex §5.4) ----------------------------------

def test_r12_2_lifetime_buckets_reduce_compaction_on_bimodal_workload():
    """R12.2: output_len and start_time frontiers isolate short- vs long-lived requests and cut compaction WA."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    # Tight capacity (8 GiB = 8 segments of 1 GiB) with long-lived requests pinned alongside short bursts.
    dev = Device(topology="ocp", capacity_gib=8.0, pages_per_block=256)
    clock = ConstantClock(10e6, layers=model.layers)

    # Bimodal output lengths: 1/5 very long (2000 tok = 20 s), 4/5 short (16 tok = 0.16 s), 4K prompt (~0.5 GiB).
    items = []
    for i in range(150):
        out = 2000 if (i % 5 == 0) else 16
        items.append({"arrival": i * 0.12, "input": 4096, "output": out})
    w = scripted(items, max_batch=32, script_loop_s=18.2)

    sim_none = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.05, warmup_h=0.0, quantum_s=0.1, lifetime_bucket="none",
    ))
    sim_out = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.05, warmup_h=0.0, quantum_s=0.1,
        lifetime_bucket="output_len", lifetime_bucket_bounds=(64, 512),
    ))
    sim_time = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.05, warmup_h=0.0, quantum_s=0.1,
        lifetime_bucket="start_time", lifetime_bucket_count=4, lifetime_bucket_window_s=1.0,
    ))
    assert sim_none.result["completed"] > 50
    assert sim_out.result["completed"] > 50
    assert sim_time.result["completed"] > 50
    # Separating short-output and long-output requests sharply cuts compaction writes vs single frontier.
    assert sim_none.result["compaction_gb_s"] > 0
    assert sim_out.result["compaction_gb_s"] < sim_none.result["compaction_gb_s"]
    assert sim_out.result["wa"] < sim_none.result["wa"]
    assert sim_time.result["wa"] >= 1.0


def test_r12_2_snapshot_lifetime_frontiers_separate_segments():
    """R12.2: snapshot placement frontiers='output_len' and 'start_time' isolate buckets into separate segments."""
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, check_write_order, segment_ids
    from hbf.frontend.kv.tensors import Shape

    cfg = load("ocp", stacks=1, blocks_per_plane=16)
    shape = Shape(2, 4, 128, 2048)
    reqs = (
        BatchRequest(1024, 16),   # short output (bucket 0)
        BatchRequest(1024, 512),  # long output (bucket 2)
        BatchRequest(1024, 16),   # short output (bucket 0)
        BatchRequest(1024, 512),  # long output (bucket 2)
    )
    for mode in ("output_len", "start_time"):
        spec = BatchSpec(reqs, allocation="packed", frontiers=mode,
                         lifetime_bucket_bounds=(64, 256), lifetime_bucket_window=128)
        lay = PageTableLayout(cfg, shape, spec)
        assert check_write_order(cfg, lay.snapshot)["legal"]
        segs_short = set(segment_ids(cfg, "none", lay.snapshot.table[0][lay.snapshot.table[0] >= 0]).tolist())
        segs_long = set(segment_ids(cfg, "none", lay.snapshot.table[1][lay.snapshot.table[1] >= 0]).tolist())
        assert segs_short.isdisjoint(segs_long)


@pytest.mark.parametrize("partition", ("none", "channel", "die"))
def test_row_interleaved_request_placement_with_partial_stack_row(partition):
    from hbf.device.address import split_stacks
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, check_write_order
    from hbf.frontend.kv.tensors import Shape

    cfg = load("ocp", stacks=2, stack_interleave="row", op_ratio=0.07)
    assert cfg.stack_capacity_pages % cfg.units
    spec = BatchSpec((BatchRequest(32, 0),) * 2, allocation="packed", partition=partition,
                     stack_policy="per_request")
    layout = PageTableLayout(cfg, Shape(1, 1, 128, 32), spec)
    for request, pages in enumerate(layout.snapshot.table):
        stack, local = split_stacks(cfg, pages[pages >= 0])
        assert stack.tolist() == [request] * 4
        assert np.all(local < cfg.stack_capacity_pages)
    assert check_write_order(cfg, layout.snapshot)["legal"]


# ---- R12.3: admission cap and split evict / compact watermarks -------------------------------

def test_r12_3_admission_cap_preserves_reserve_under_tight_capacity():
    """R12.3: admission_cap=True caps resident KV to (capacity - low_wm) and prevents forced reclaim eating reserve."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    # 16 segments of 1 GiB each; with low_wm=4, usable cap is 12 GiB (12 segments).
    dev = Device(topology="ocp", capacity_gib=16.0, pages_per_block=256)
    clock = ConstantClock(20e6, layers=model.layers)
    # High arrival rate of 8K-prompt requests (~1 GiB each) so memory saturates.
    w = Workload(input="fixed:8192", output="fixed:128", concurrency=20, arrival="closed")

    sim_old = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.02, warmup_h=0.0, low_watermark=4, admission_cap=False,
    ))
    sim_cap = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.02, warmup_h=0.0, low_watermark=4, admission_cap=True,
    ))
    assert sim_old.result["completed"] > 0 and sim_cap.result["completed"] > 0
    # Old behavior eats into the 4-segment reserve (resident > 12 GiB, free_min < 3).
    assert sim_old.result["peak_resident_gib"] > 12.1
    assert sim_old.result["free_segments_min"] < 3
    # With admission_cap=True, peak resident stays <= 12 GiB and reserve segments remain protected.
    assert sim_cap.result["peak_resident_gib"] <= 12.0 + 1e-3
    assert sim_cap.result["free_segments_min"] >= 3
    assert sim_cap.result["stalls"] > 0


def test_r12_3_split_evict_and_compact_watermarks():
    """R12.3: evict_watermark evicts idle prefixes before compact_watermark triggers live-page compaction."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=20.0, pages_per_block=256)
    clock = ConstantClock(10e6, layers=model.layers)
    # 16 distinct 8K prefixes (~1 GiB each) retained 600 s with separate_prefix=True -> fills idle prefix segments.
    items = [
        {"arrival": i * 0.25, "input": 1024, "output": 32, "prefix": i % 16, "prefix_tokens": 8192}
        for i in range(64)
    ]
    w = scripted(items, prefix_groups=16, prefix_tokens=8192, retain_s=600.0, max_batch=16, script_loop_s=16.5)

    sim_split = simulate(geo, clock, w, dev, SimOptions(
        policy="packed", x=1e9, hours=0.03, warmup_h=0.0, separate_prefix=True,
        evict_watermark=0.80, compact_watermark=0.95,
    ))
    assert sim_split.result["completed"] > 30
    # Idle prefix eviction at 80% keeps capacity clean without needing compaction at 95%.
    assert sim_split.result["evicted_gb"] > 0
    assert sim_split.result["compaction_events"] == 0

    with pytest.raises(ValueError, match="evict_watermark"):
        SimOptions(evict_watermark=0.95, compact_watermark=0.90)
    with pytest.raises(ValueError, match="evict_watermark"):
        SimOptions(evict_watermark=1.0)


# ---- R12.4: block-level hash-chain prefix cache, retain_kv, and prefix_scope -----------------

def test_r12_4_block_prefix_cache_hash_chain_partial_hit_and_lru():
    """R12.4: block-level hash-chain prefix cache supports partial hits, configurable block size, and logical LRU."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=64.0, pages_per_block=256)
    clock = ConstantClock(10e6, layers=model.layers)

    # 3 requests with 512-tok hash chains:
    # req0: [10, 20, 30, 40] -> 4 misses
    # req1: [10, 20, 99, 40] -> partial hit on [10, 20] (2 hits), chain breaks at 99 -> 2 misses (even though 40 matches!)
    # req2: [10, 20, 30, 50] -> partial hit on [10, 20, 30] (3 hits), 1 miss
    ws = scripted([
        {"arrival": 0.0, "input": 2048, "output": 16, "prefix_hashes": (10, 20, 30, 40)},
        {"arrival": 0.5, "input": 2048, "output": 16, "prefix_hashes": (10, 20, 99, 40)},
        {"arrival": 1.0, "input": 2048, "output": 16, "prefix_hashes": (10, 20, 30, 50)},
    ], retain_s=60.0)

    sim512 = simulate(geo, clock, ws, dev, SimOptions(
        policy="packed", x=1e9, hours=0.01, warmup_h=0.0,
        prefix_mode="block", prefix_block_tokens=512,
    ))
    assert sim512.result["completed"] == 3
    assert sim512.result["prefix_blocks_hit"] == 5   # 0 + 2 + 3
    assert sim512.result["prefix_blocks_miss"] == 7  # 4 + 2 + 1
    assert sim512.result["prefix_write_gb"] > 0

    # Configurable finer block size (64 tokens = 8 sub-blocks per 512-token hash): 8x hits and 8x misses.
    sim64 = simulate(geo, clock, ws, dev, SimOptions(
        policy="packed", x=1e9, hours=0.01, warmup_h=0.0,
        prefix_mode="block", prefix_block_tokens=64,
    ))
    assert sim64.result["prefix_blocks_hit"] == 5 * 8
    assert sim64.result["prefix_blocks_miss"] == 7 * 8

    # Validation on block size bounds (16..512).
    SimOptions(prefix_mode="block", prefix_block_tokens=16)
    with pytest.raises(ValueError, match="prefix_block_tokens"):
        SimOptions(prefix_mode="block", prefix_block_tokens=8)
    with pytest.raises(ValueError, match="prefix_block_tokens"):
        SimOptions(prefix_mode="block", prefix_block_tokens=1024)


@pytest.mark.parametrize(("target_tokens", "second_source_tokens", "expected_hits", "expected_misses"), [
    (384, 512, 5, 7),   # Only the first 384 tokens match the second request.
    (128, 256, 12, 18),  # Equal hash IDs at different source widths cannot establish a hit.
])
def test_block_prefix_cache_requires_matching_hashes_for_the_entire_block(
    target_tokens, second_source_tokens, expected_hits, expected_misses,
):
    geo = Geometry(1, 1, parse_format("bf16", 128).tensors)
    device = Device(banks=16, pages_per_block=32, capacity_gib=0.0625)
    workload = scripted([
        {"arrival": 0, "input": 1536, "output": 2, "prefix_hashes": (10, 20, 30)},
        {"arrival": .01, "input": 1536, "output": 2, "prefix_hashes": (10, 99, 30),
         "prefix_hash_block_tokens": second_source_tokens},
        {"arrival": .02, "input": 1536, "output": 2, "prefix_hashes": (10, 20, 30)},
    ], retain_s=10)
    result = simulate(geo, ConstantClock(1e6, layers=1), workload, device, SimOptions(
        prefix_mode="block", prefix_block_tokens=target_tokens, hours=0.00001, warmup_h=0,
    )).result
    assert result["completed"] == 3
    assert result["prefix_blocks_hit"] == expected_hits
    assert result["prefix_blocks_miss"] == expected_misses


def test_r12_4_retain_kv_none_prompt_all():
    """R12.4: retain_kv controls finished-request retention (all vs prompt-only vs none)."""
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=64.0, pages_per_block=256)
    clock = ConstantClock(10e6, layers=model.layers)

    # Single request with 1024 prompt + 512 output, retain_s=600 s.
    ws = scripted([{"arrival": 0.0, "input": 1024, "output": 512, "retain_s": 600.0}], retain_s=600.0)
    sims = {}
    for mode in ("none", "prompt", "all"):
        sims[mode] = simulate(geo, clock, ws, dev, SimOptions(
            policy="packed", x=1e9, hours=0.01, warmup_h=0.0, retain_kv=mode,
        ))
    idle_none = float(sims["none"].live.sum())
    idle_prompt = float(sims["prompt"].live.sum())
    idle_all = float(sims["all"].live.sum())
    assert idle_none == pytest.approx(0.0, abs=1e-6)
    assert idle_prompt == pytest.approx(sims["prompt"].pages(1024), rel=1e-6)
    assert idle_all == pytest.approx(sims["all"].pages(1536), rel=1e-6)
    assert idle_none < idle_prompt < idle_all


@pytest.mark.parametrize("prefix_mode", ("group", "block"))
def test_r12_4_prefix_scope_stack_vs_global_both_paths(prefix_mode):
    """R12.4: prefix_scope='stack' vs 'global' works consistently in both lifetime Simulator and snapshot placement."""
    from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, check_write_order
    from hbf.device.address import place

    # 1. Lifetime path (N=4 per_request least_loaded, 4 requests sharing the same 4096-tok prefix across 4 stacks).
    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    dev = Device(topology="ocp", capacity_gib=64.0, pages_per_block=256)
    clock = ConstantClock(20e6, layers=model.layers)
    ws = scripted([
        {"arrival": i * 0.01, "input": 512, "output": 64, "prefix": 0, "prefix_tokens": 4096,
         "prefix_hashes": (1, 2, 3, 4, 5, 6, 7, 8)}
        for i in range(4)
    ], prefix_groups=1, prefix_tokens=4096, retain_s=60.0)

    sim_st = simulate(geo, clock, ws, dev, SimOptions(
        policy="packed", x=1e9, hours=0.01, warmup_h=0.0,
        stacks=4, stack_policy="per_request", stack_assign="least_loaded",
        prefix_mode=prefix_mode, prefix_scope="stack",
    ))
    sim_gl = simulate(geo, clock, ws, dev, SimOptions(
        policy="packed", x=1e9, hours=0.01, warmup_h=0.0,
        stacks=4, stack_policy="per_request", stack_assign="least_loaded",
        prefix_mode=prefix_mode, prefix_scope="global",
    ))
    assert sim_st.result["completed"] == 4 and sim_gl.result["completed"] == 4
    # stack scope replicates prefix on all 4 stacks (~4x prefix writes), zero cross-stack reads.
    assert sim_st.result["cross_stack_read_gb"] == pytest.approx(0.0, abs=1e-12)
    assert sim_st.result["prefix_write_gb"] == pytest.approx(4.0 * sim_gl.result["prefix_write_gb"], rel=1e-4)
    # global scope writes prefix once and serves 3 remote stacks cross-stack.
    assert sim_gl.result["cross_stack_read_gb"] > 0

    # 2. Snapshot path (only run once, independent of lifetime prefix_mode).
    if prefix_mode == "group":
        from hbf.frontend.kv.tensors import Shape
        cfg = load("ocp", stacks=4, stack_interleave="page", blocks_per_plane=16)
        shape = Shape(2, 4, 128, 2048)
        reqs = tuple(BatchRequest(2048, 0) for _ in range(4))

        spec_st = BatchSpec(reqs, allocation="packed", stack_policy="per_request", stack_assign="least_loaded",
                            prefix_tokens=1024, prefix_groups=1, prefix_scope="stack")
        spec_gl = BatchSpec(reqs, allocation="packed", stack_policy="per_request", stack_assign="least_loaded",
                            prefix_tokens=1024, prefix_groups=1, prefix_scope="global")
        # Unified default is "stack" on both BatchSpec and SimOptions.
        assert BatchSpec(reqs).prefix_scope == SimOptions().prefix_scope == "stack"

        lay_st = PageTableLayout(cfg, shape, spec_st)
        lay_gl = PageTableLayout(cfg, shape, spec_gl)
        assert check_write_order(cfg, lay_st.snapshot)["legal"]
        assert check_write_order(cfg, lay_gl.snapshot)["legal"]
        assert lay_st.snapshot.cross_stack_prefix_pages == 0
        assert lay_st.snapshot.prefix_pages == 4 * lay_gl.snapshot.prefix_pages
        assert lay_gl.snapshot.cross_stack_prefix_pages == 3 * lay_gl.snapshot.prefix_pages
        # In stack scope, every request's pages (including prefix) live on a single stack.
        for r in range(4):
            lpas = lay_st.snapshot.table[r]
            st_set = set(place(cfg, lpas[lpas >= 0]).stack.tolist())
            assert len(st_set) == 1





@pytest.mark.parametrize("prefill_mode", ("colocated", "disaggregated"))
def test_r12_5_timed_prefill_writes_and_m5_use_same_arrivals(prefill_geometry, prefill_mode):
    cfg, geo = prefill_geometry
    pages = int(geo.stored_pages(np.array([64]))[0])
    options = {"prefill_rate": 320} if prefill_mode == "colocated" else {
        "prefill_transfer_gb_s": pages * cfg.page_bytes / 0.2 / 1e9,
    }
    workload = scripted([
        {"arrival": 0.0, "input": 64, "output": 8},
        {"arrival": 0.25, "input": 64, "output": 2},
    ], max_batch=2)
    trace, stats = build_timeline(cfg, geo, workload, steps=12, step_s=0.1, align="none",
                                  prefill_mode=prefill_mode, **options)
    assert np.asarray(stats["prefill_events"]) == pytest.approx(np.array([(0.0, 0.2, pages), (0.25, 0.45, pages)]))
    writes = {}
    first_reads = {}
    for chunk in trace.chunks:
        for lpa in chunk.lpa[(chunk.op == "W") & (chunk.cls == "prefill")]:
            writes.setdefault(chunk.step, set()).add(lpa)
        for lpa in chunk.lpa[(chunk.op == "R") & (chunk.cls == "kv")]:
            first_reads.setdefault(lpa, chunk.step)

    assert {step: len(lpas) for step, lpas in writes.items()} == {
        0: pages // 2, 1: pages // 2, 2: pages // 4, 3: pages // 2, 4: pages // 4,
    }
    assert {first_reads[lpa] for lpa in writes[0] | writes[1]} == {2}
    assert {first_reads[lpa] for lpa in writes[2] | writes[3] | writes[4]} == {5}
    assert stats["completed"] == 2
    assert stats["programs_by_cause"]["prefill"] == 2 * pages

    load_step = {"gap_ns": 100_000, "layers": 3, "wave_banks": 4}
    m5 = interference_arrival_process(stats["prefill_events"], stats["duration_s"], 0.1,
                                      load_step, "gaps", 100_000, 1_000_000, dies=1, banks_per_die=4)
    assert m5["prefill_programs_total"] == pytest.approx(2 * pages)
    assert m5["mean_programs_per_step"] == pytest.approx(2 * pages / 12)
    assert m5["peak_programs_per_step"] == pytest.approx(pages / 2)
    assert m5["active_step_frac"] == pytest.approx(5 / 12)
    assert m5["average_extra_step_ns"] == pytest.approx(0.0)
    assert m5["extra_step_ns"] > 0
    assert m5["p99_step_extra_ns"] > m5["extra_step_ns"]


def test_r12_5_shared_prefix_waits_and_transfers_only_missing_pages(prefill_geometry):
    cfg, geo = prefill_geometry
    workload = scripted([
        {"arrival": 0.0, "input": 64, "output": 2, "prefix": 0, "prefix_tokens": 64},
        {"arrival": 0.05, "input": 64, "output": 2, "prefix": 0, "prefix_tokens": 64},
    ], max_batch=2, retain_s=1)
    pages = int(geo.stored_pages(np.array([64]))[0])
    _, stats = build_timeline(cfg, geo, workload, steps=8, step_s=0.1, align="none",
                              prefill_mode="colocated", prefill_rate=640)
    assert np.asarray(stats["prefill_events"]) == pytest.approx(np.array([(0, .2, 2 * pages), (.2, .3, pages)]))
    assert stats["completed"] == 2
    assert stats["programs_by_cause"]["prefill"] == 3 * pages


@pytest.mark.parametrize("prefix_mode", ("group", "block"))
def test_grouped_prefixes_with_different_lengths_use_separate_cache_entries(prefill_geometry, prefix_mode):
    cfg, geo = prefill_geometry
    workload = scripted([
        {"arrival": 0.0, "input": 64, "output": 2, "prefix": 0, "prefix_tokens": 64},
        {"arrival": 0.05, "input": 64, "output": 2, "prefix": 0, "prefix_tokens": 128},
        {"arrival": 0.1, "input": 64, "output": 2, "prefix": 0, "prefix_tokens": 128},
    ], max_batch=3, retain_s=1)
    pages = int(geo.stored_pages(np.array([64]))[0])
    sim = simulate(geo, ConstantClock(50e6, layers=geo.layers), workload, Device(
        banks=cfg.units, pages_per_block=cfg.pages_per_block, capacity_gib=0.00390625,
    ), SimOptions(prefix_mode=prefix_mode, prefix_block_tokens=64, align="none", m5="off",
                  hours=.001, warmup_h=0))
    assert sim.result["completed"] == 3
    assert sim.result["prefix_write_gb"] == pytest.approx(3 * pages * cfg.page_bytes / 1e9)

    _, stats = build_timeline(cfg, geo, workload, steps=20, step_s=.05, align="none",
                              prefill_mode="colocated", prefill_rate=640)
    assert stats["completed"] == 3
    assert stats["programs_by_cause"]["prefill"] == 6 * pages
    assert np.asarray(stats["prefill_events"]) == pytest.approx(
        np.array([(0, .2, 2 * pages), (.2, .5, 3 * pages), (.5, .6, pages)])
    )


@pytest.mark.parametrize(("kwargs", "error"), [
    ({"prefill_mode": "colocated", "prefill_rate": 0}, "prefill_rate"),
    ({"prefill_mode": "disaggregated", "prefill_transfer_gb_s": math.inf}, "prefill_transfer_gb_s"),
])
def test_r12_5_prefill_timing_validates_rates(prefill_geometry, kwargs, error):
    cfg, geo = prefill_geometry
    workload = scripted([{"arrival": 0.0, "input": 64, "output": 2}])
    with pytest.raises(ValueError, match=error):
        build_timeline(cfg, geo, workload, steps=4, step_s=0.1, **kwargs)


def test_r12_5_transfers_share_link_and_stop_at_trace_horizon(prefill_geometry):
    cfg, geo = prefill_geometry
    pages = int(geo.stored_pages(np.array([64]))[0])
    workload = scripted([{"arrival": 0.0, "input": 64, "output": 2}] * 2, max_batch=2)
    trace, stats = build_timeline(
        cfg, geo, workload, steps=3, step_s=0.1, align="none", prefill_mode="disaggregated",
        prefill_transfer_gb_s=pages * cfg.page_bytes / 0.2 / 1e9,
    )
    assert np.asarray(stats["prefill_events"]) == pytest.approx(np.array([(0, .2, pages), (.2, .4, pages)]))
    assert stats["programs_by_cause"]["prefill"] == 3 * pages // 2
    assert stats["completed"] == 0
    assert sum(np.count_nonzero(chunk.op == "R") for chunk in trace.chunks) == pages
    load_step = {"gap_ns": 100_000, "layers": 2, "wave_banks": 4}
    m5 = interference_arrival_process(stats["prefill_events"], stats["duration_s"], 0.1,
                                      load_step, "gaps", 100_000, 1_000_000, dies=1, banks_per_die=4)
    assert m5["prefill_programs_total"] == pytest.approx(stats["programs_by_cause"]["prefill"])


@pytest.mark.parametrize("prefix_mode", ("group", "block"))
@pytest.mark.parametrize("kv_spec", (None, "hybrid:pattern=LG,window=1024,local_tier=hbm"))
@pytest.mark.parametrize(("stacks", "stack_policy", "prefix_reads", "copies"), [
    (1, None, "coalesced", 1),
    (4, None, "once", 1),
    (4, "striped", "coalesced", 1),
    (4, "per_request", "coalesced", 4),
])
def test_stack_scoped_prefix_coalescing_reaches_both_clocks(stacks, stack_policy, prefix_reads, copies,
                                                         prefix_mode, kv_spec):
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.evaluate import SystemOptions
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.clock import ReadTimeClock
    from hbf.lifetime.sim import Simulator

    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16", kv_spec=kv_spec, context=4608)
    device = Device(topology="ocp", capacity_gib=16)
    workload = scripted([
        {"arrival": 0, "input": 512, "output": 2, "prefix": 0, "prefix_tokens": 4096}
        for _ in range(8)
    ], max_batch=8)
    opts = SimOptions(stacks=stacks, stack_policy=stack_policy, prefix_mode=prefix_mode, prefix_reads=prefix_reads)
    cap = 1.0
    core = ReadTimeClock(geo, model.layers, stacks=stacks, shared_link_gb_s=cap)
    gpu = load_gpu("b200")
    direct = Clock(model, gpu, geo, options=SystemOptions(attach="cascade"), stacks=stacks, shared_link_gb_s=cap)
    cascade = Clock(model, gpu, geo, options=SystemOptions(attach="cascade", shared_link_gb_s=cap), stacks=stacks)
    sim = Simulator(geo, core, workload, device, opts)
    sim._admit_pending()
    assert sim.n_running == 8
    # BF16 fits 16 tokens per page for each K and V head. In the hybrid
    # configuration, alternate layers read only their HBM window.
    pages = (8 * 512 + copies * 4096) * 2 * model.kv_heads / 16
    hbf_layer_fraction = 1.0 if kv_spec is None else 0.5
    physical_stacks = stacks if stack_policy else 1
    expected_ns = pages * (stacks // physical_stacks) * geo.page_bytes / cap
    for clock in (core, direct, cascade):
        sim.clock = clock
        step = sim._clock_step()
        assert step.read_pages == pytest.approx(pages * hbf_layer_fraction)
        assert step.rounds == math.ceil(pages / (physical_stacks * device.banks))
        assert step.h_ns == pytest.approx(expected_ns * hbf_layer_fraction)

    sim.clock = direct
    direct_tpot = sim._clock_step().tpot_ns
    sim.clock = cascade
    assert sim._clock_step().tpot_ns == pytest.approx(direct_tpot)


@pytest.mark.parametrize(("stacks", "prefix_scope", "source_copies", "forwards"), [
    (1, "stack", 1, 0),
    (4, "stack", 4, 0),
    (4, "global", 1, 3),
])
def test_prefix_link_timing_uses_mla_payload_bytes(stacks, prefix_scope, source_copies, forwards):
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.evaluate import SystemOptions
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.sim import Simulator

    model = load_model("deepseek-v2-lite")
    geo, _ = geometry_for(model, "mla", context=3075)
    workload = scripted([
        {"arrival": 0, "input": 3, "output": 2, "prefix": 0, "prefix_tokens": 3072}
        for _ in range(8)
    ], max_batch=8)
    clock = Clock(model, load_gpu("b200"), geo, stacks=stacks, kv_format="mla",
                  options=SystemOptions(attach="cascade", shared_link_gb_s=1))
    sim = Simulator(geo, clock, workload, Device(capacity_gib=16), SimOptions(
        stacks=stacks, stack_policy="per_request", prefix_reads="coalesced", prefix_scope=prefix_scope,
    ))
    sim._admit_pending()
    assert sim.n_running == 8
    step = sim._clock_step()
    # MLA has 1,152 B/token, so three tokens fit a page and the link moves 3,456 B.
    assert step.read_pages == 8 + source_copies * 1024
    assert step.h_ns == pytest.approx((8 + (source_copies + forwards) * 1024) * 3456)


@pytest.mark.parametrize("partition", ("channel", "die"))
def test_shared_prefix_reads_use_source_partition_within_one_stack(partition):
    from hbf.lifetime.clock import ReadTimeClock
    from hbf.lifetime.sim import Simulator

    geo = Geometry(1, 8, parse_format("bf16", 128).tensors)
    device = Device(topology="ocp", capacity_gib=16, partition=partition)
    workload = scripted([
        {"arrival": 0, "input": 512, "output": 2, "prefix": 0, "prefix_tokens": 4096}
        for _ in range(2)
    ], max_batch=2)
    clock = ReadTimeClock(geo, geo.layers, banks=device.banks)
    sim = Simulator(geo, clock, workload, device, SimOptions())
    sim._admit_pending()
    slots = np.flatnonzero(sim.sl_on)
    assert sim.sl_part[slots].tolist() == [0, 1]
    private, prefix = geo.per_request_row_pages(np.array([512, 4096]))
    step = sim._clock_step()
    assert step.read_pages == 2 * (private + prefix)
    assert step.rounds == math.ceil((private + 2 * prefix) / device.segment_banks)


@pytest.mark.parametrize("prefix_mode", ("group", "block"))
@pytest.mark.parametrize("prefix_reads,reads_at_source", (("per_request", 4), ("coalesced", 1)))
def test_global_prefix_reads_use_source_stack_and_shared_link(prefix_mode, prefix_reads, reads_at_source):
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.evaluate import SystemOptions
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.clock import ReadTimeClock
    from hbf.lifetime.sim import Simulator

    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16")
    device = Device(topology="ocp", capacity_gib=16)
    workload = scripted([
        {"arrival": 0, "input": 512, "output": 2, "prefix": 0, "prefix_tokens": 4096}
        for _ in range(4)
    ], prefix_groups=1, prefix_tokens=4096)
    options = SimOptions(stacks=4, stack_policy="per_request", prefix_scope="global",
                         prefix_mode=prefix_mode, prefix_reads=prefix_reads)
    core_clock = ReadTimeClock(geo, model.layers, stacks=4)
    sim = Simulator(geo, core_clock, workload, device, options)
    sim._admit_pending()
    slots = np.flatnonzero(sim.sl_on)
    assert sorted(sim.sl_part[slots]) == [0, 1, 2, 3]
    placement = sim._prefix_read_placement(slots)
    private, prefix = geo.per_request_row_pages(np.array([512, 4096]))
    expected_loads = np.array([private + reads_at_source * prefix, private, private, private])
    assert placement.stack_pages()[0] == pytest.approx(expected_loads)
    assert placement.remote_pages[0] == pytest.approx(3 * prefix)
    remote_slot = slots[sim.sl_part[slots] == 1]
    readers = sim._m5_reader_banks(remote_slot).reshape(4, device.banks)
    assert readers.any(axis=1).tolist() == [True, True, False, False]
    assert readers[0].all()  # The remote prefix spans a full row on its source stack.
    assert np.count_nonzero(readers[1]) == min(device.banks, private * geo.layers)
    rounds = math.ceil(expected_loads[0] / device.banks)
    assert sim._clock_step().rounds == rounds

    cap = 1.0  # GB/s makes the shared-link floor dominate the rounds model.
    gpu = load_gpu("b200")
    direct = Clock(model, gpu, geo, options=SystemOptions(attach="cascade"), stacks=4, shared_link_gb_s=cap)
    cascade = Clock(model, gpu, geo, options=SystemOptions(attach="cascade", shared_link_gb_s=cap), stacks=4)
    for clock in (ReadTimeClock(geo, model.layers, stacks=4, shared_link_gb_s=cap), direct, cascade):
        sim.clock = clock
        step = sim._clock_step()
        assert step.rounds == rounds
        assert step.h_ns == pytest.approx((expected_loads.sum() + 3 * prefix) * geo.page_bytes / cap)
    sim.clock = direct
    direct_tpot = sim._clock_step().tpot_ns
    sim.clock = cascade
    assert sim._clock_step().tpot_ns == pytest.approx(direct_tpot)


@pytest.mark.parametrize(("mode", "rate"), [
    ("colocated", {"prefill_rate": 409_600}),
    ("disaggregated", {"prefill_transfer_gb_s": 0.2097152}),
])
def test_lifetime_arrival_prefill_only_charges_pages_in_decode_windows(mode, rate):
    geo = Geometry(1, 1, parse_format("bf16", 128).tensors)
    device = Device(banks=16, pages_per_block=32, capacity_gib=0.0625)
    clock = ConstantClock(1e6, layers=1, idle_share=0.1)
    workload = scripted([
        {"arrival": 0, "input": 32, "output": 180},
        {"arrival": 0.03, "input": 4096, "output": 8},
        {"arrival": 0.075, "input": 4096, "output": 8},
    ], max_batch=4)
    sim = simulate(geo, clock, workload, device, SimOptions(
        prefill=mode, prefill_write_model="arrival", hours=0.0001, warmup_h=0, quantum_s=0.05, **rate,
    ))
    result = sim.result
    assert result["completed"] == 3
    prefill = geo.stored_pages(np.array([32, 4096]))
    assert result["prefill_decode_pages"] == pytest.approx(2 * prefill[1])
    assert result["prefill_decode_pages"] < prefill[0] + 2 * prefill[1]
    assert result["m5_arrival_extra_ms"] > 2 * result["m5_average_extra_ms"]
    assert result["max_step_extra_ms"] > result["max_step_extra_average_ms"]
    for request, tokens in zip(sim.request_times.values(), (32, 4096, 4096), strict=True):
        assert request["prefill_ready_s"] - request["admission_s"] == pytest.approx(tokens / 409_600)
        assert request["first_token_s"] > request["prefill_ready_s"]
    assert result["mean_scheduled_tpot_ms"] == pytest.approx(result["mean_tpot_ms"] + result["m5_arrival_extra_ms"])
    assert result["tpot_m5_ms"] == pytest.approx(result["mean_scheduled_tpot_ms"])
    assert sim.timeseries[0]["scheduled_tpot_ms"] is None
    assert sim.timeseries[-1]["scheduled_tpot_ms"] == pytest.approx(1)


@pytest.mark.parametrize(("write_model", "arrival"), [("arrival", .03), ("average", .05)])
def test_prefill_on_a_stack_without_readers_does_not_delay_decode(write_model, arrival):
    from dataclasses import replace

    geo = Geometry(1, 1, parse_format("bf16", 128).tensors)
    device = Device(banks=16, pages_per_block=32, capacity_gib=0.0625)
    clock = ConstantClock(1e6, layers=1, idle_share=0.1)
    first = {"arrival": 0, "input": 32, "output": 180}
    workload = scripted([first, {"arrival": arrival, "input": 4096, "output": 8}], max_batch=4)
    options = SimOptions(
        policy="hbm_decode", prefill_write_model=write_model, prefill_transfer_gb_s=.2097152,
        hours=.0001, warmup_h=0, quantum_s=.05, stack_policy="per_request", pre_open=True,
    )
    same_stack = simulate(geo, clock, workload, device, options)
    two_stack_options = replace(options, stacks=2)
    separate_stacks = simulate(geo, clock, workload, device, two_stack_options)
    control = simulate(geo, clock, scripted([first], max_batch=4), device, two_stack_options)
    assert separate_stacks.result["completed"] == 2
    assert separate_stacks.stack_programs == pytest.approx([4, 512])
    assert separate_stacks.request_times[0]["completion_s"] == pytest.approx(control.request_times[0]["completion_s"])
    for metric in ("tpot_m5_ms", "mean_scheduled_tpot_ms"):
        assert separate_stacks.result[metric] == pytest.approx(control.result[metric])
        assert same_stack.result[metric] > separate_stacks.result[metric]
    if write_model == "arrival":
        assert separate_stacks.result["prefill_decode_pages"] == pytest.approx(512)
        assert separate_stacks.result["m5_affected_req_frac"] == pytest.approx(control.result["m5_affected_req_frac"])
        assert separate_stacks.result["m5_arrival_extra_ms"] == 0
        assert separate_stacks.result["max_step_extra_ms"] == 0


def test_lifetime_cli_accepts_timed_prefill_and_rejects_missing_link():
    from hbf.lifetime.cli import build_parser

    parsed = build_parser().parse_args([
        "--prefill-write-model", "arrival", "--prefill-transfer-gb-s", "0.25", "--prefill-rate", "409600",
    ])
    assert (parsed.prefill_write_model, parsed.prefill_transfer_gb_s, parsed.prefill_rate) == (
        "arrival", .25, 409_600)
    with pytest.raises(ValueError, match="prefill_transfer_gb_s"):
        SimOptions(prefill_write_model="arrival")


def test_verification_timeline_uses_bucketed_frontiers_and_requires_one_stack(prefill_geometry):
    from dataclasses import replace

    cfg, geo = prefill_geometry
    workload = scripted([
        {"arrival": 0, "input": 64, "output": 2},
        {"arrival": 0, "input": 64, "output": 16},
    ], max_batch=2)
    for bucket, expected in (("none", 1), ("output_len", 2)):
        trace, _ = build_timeline(cfg, geo, workload, steps=2, step_s=.01,
                                  lifetime_bucket=bucket, lifetime_bucket_bounds=(4,))
        segment_size = cfg.units * cfg.pages_per_block
        segments = {int(page) // segment_size for chunk in trace.chunks
                    for page in chunk.lpa[(chunk.op == "W") & (chunk.cls == "prefill")]}
        assert len(segments) == expected

    with pytest.raises(ValueError, match="one stack only"):
        build_timeline(replace(cfg, stacks=2), geo, workload, steps=2, step_s=.01)


def test_r12_options_reach_cli_from_structured_config():
    from hbf.cli import batch_spec, build_run_parser
    from hbf.lifetime.cli import build_parser, configure
    from hbf.run import config_to_lifetime_argv, config_to_run_argv

    run_config = {"placement": {"alloc": "packed", "prefix_scope": "global", "frontiers": "output_len",
                                "lifetime_bucket_bounds": [32, 128]}}
    batch, _ = batch_spec(build_run_parser().parse_args(config_to_run_argv(run_config)), 1)
    assert (batch.prefix_scope, batch.frontiers, batch.lifetime_bucket_bounds) == ("global", "output_len", (32, 128))

    lifetime = {"lifetime": {"hours": 2, "prefix_scope": "global", "prefill_write_model": "arrival",
                             "prefill_transfer_gb_s": .125, "lifetime_bucket": "output_len",
                             "lifetime_bucket_bounds": [32, 128], "evict_watermark": .75,
                             "compact_watermark": .90, "admission_cap": True}}
    parsed = configure(build_parser().parse_args(config_to_lifetime_argv(lifetime)))
    assert (parsed["prefix_scope"], parsed["prefill_write_model"], parsed["prefill_transfer_gb_s"]) == (
        "global", "arrival", .125)
    assert (parsed["lifetime_bucket"], parsed["lifetime_bucket_bounds"]) == ("output_len", (32, 128))
    assert (parsed["evict_watermark"], parsed["compact_watermark"], parsed["admission_cap"]) == (.75, .90, True)
