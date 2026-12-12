"""Physical decode reads of cached HBF prefixes under sliding attention."""
import numpy as np
import pytest

from hbf.frontend.kv.tensors import TensorSpec
from hbf.frontend.trace.requests import scripted
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import Geometry, Device, GIB
from hbf.lifetime.sim import Simulator, SimOptions, simulate
from hbf.verify.timeline import build_timeline
from hbf.device.config import load
from hbf.ext.kv_terms.kvspec import KVGeometry, KVSpec, KVGroup

SLIDING = TensorSpec("K", 8, 4096, window=(-4, None))
GEO = Geometry(1, 1, (SLIDING,))
CLOCK = ConstantClock(1e6)
DEVICE = Device(banks=1, pages_per_block=128, capacity_gib=128 * 64 * 4096 / GIB)
CFG = load("16x64", channels=1, chips=1, dies=1, planes=1, blocks_per_plane=16, pages_per_block=128)


def workload(*lengths, prefix=32):
    return scripted([dict(arrival=0, prefix=0, prefix_tokens=prefix, input=n, output=8)
                     for n in lengths], max_batch=len(lengths))


def options(steps, **kwargs):
    return SimOptions(hours=(steps + .5) * .001 / 3600, warmup_h=0, m5="off",
                      align="none", prefix_block_tokens=16, **kwargs)


def test_expired_prefix_cannot_trigger_replay():
    sim = simulate(GEO, CLOCK, workload(8, prefix=8), DEVICE,
                   options(1, x=6, rd_slack=0, refresh="replay"))
    assert sim.reads.max() == 4
    assert sim.result["refresh_events_rd"] == 0
    assert sim.result["replay_gb_s"] == 0


@pytest.mark.parametrize("reads,saved", (("per_request", 0), ("coalesced", 3)))
@pytest.mark.parametrize("mode,prefill", (("group", 4), ("block", 4 + 16)))
def test_prefix_readers_only_share_overlapping_live_pages(mode, prefill, reads, saved):
    # The second reader needs a longer shared suffix. Their overlap is 2, 1, 0, 0, 0.
    work = workload(2, 1)
    opts = options(5, prefix_mode=mode, prefix_reads=reads)
    sim = simulate(GEO, CLOCK, work, DEVICE, opts)
    assert sim.reads.max() == prefill + 5 * 2 * 4 - saved
    # The first two and first three deaths leave a cached extent, not private rows.
    assert sim.n["dead_pages"] == 3 + 2
    if mode == "group":
        trace, _ = build_timeline(CFG, GEO, work, steps=5, step_s=.001, align="none", prefix_reads=reads)
        assert sum(sum(chunk.op == "R") for chunk in trace.chunks) == sim.reads.max()


@pytest.mark.parametrize("private,forwarded", ((2, 2 + 1), (4, 0)))
def test_remote_readers_leave_source_stack_when_prefix_expires(private, forwarded):
    work = workload(1, private)
    opts = options(5, stacks=2, stack_policy="per_request", prefix_scope="global")
    sim = Simulator(GEO, CLOCK, work, DEVICE, opts)
    sim._admit_pending()
    slots = sim._decode_slots()
    remote = slots[sim.sl_part[slots] == 1]
    assert sim._m5_reader_banks(remote).tolist() == [[bool(forwarded), True]]
    base, _ = sim._rates()
    assert base.sum() == 8
    # The initial prefill cache hit transfers four pages, then only live decode pages cross.
    result = simulate(GEO, CLOCK, work, DEVICE, opts)
    assert result.n["cross_stack_read_pages"] == 4 + forwarded


@pytest.mark.parametrize("grouped", (False, True))
def test_window_and_full_history_share_only_their_respective_live_pages(grouped):
    full = TensorSpec("V", 8, 4096)
    if grouped:
        spec = KVSpec("custom", {}, (KVGroup("kv", (0, 1), tensors=(full, SLIDING)),))
        geo = KVGeometry(spec, 2, 2)
    else:
        geo = Geometry(2, 2, (full, SLIDING))
    # Two layers, two heads, eight full-history pages, and a declining suffix.
    assert geo.live_prefix_pages([9, 10, 11, 12, 13], 0, 8).tolist() == [44, 40, 36, 32, 32]
    sim = simulate(geo, CLOCK, workload(8, prefix=8), DEVICE, options(1))
    assert sim.reads.max() == 2 * 2 * (16 + 4)
    # One reader still needs three sliding pages. The other needs none.
    # Both use the eight full-history prefix pages. Prefill reads all twelve once.
    work = workload(8, 1, prefix=8)
    merged = simulate(geo, CLOCK, work, DEVICE, options(1, prefix_reads="coalesced"))
    assert merged.reads.max() == 2 * 2 * (12 + (16 + 4) + (9 + 4) - 8)


def test_completed_prefix_page_remains_readable_until_last_token_leaves():
    geo = Geometry(1, 1, (TensorSpec("K", 8, 2048, window=(-4, None)),))
    assert geo.live_prefix_pages([9, 10, 11, 12], 0, 8).tolist() == [2, 1, 1, 0]
    sim = simulate(geo, CLOCK, workload(1, prefix=8), DEVICE, options(5))
    assert sim.reads.max() == 5 * 2


@pytest.mark.parametrize("grouped", (False, True))
def test_partial_window_never_retires_a_page_missing_at_admission(grouped):
    # Four tokens/page. Only one full page is stored for a six-token window.
    tensor = TensorSpec("K", 8, 1024, window=(-6, None))
    if grouped:
        spec = KVSpec("custom", {}, (KVGroup("kv", (0,), tensors=(tensor,)),))
        geo = KVGeometry(spec, 1, 1)
    else:
        geo = Geometry(1, 1, (tensor,))
    ctx = np.arange(9, 14)
    assert geo.dead_pages(ctx, ctx + 1).tolist() == [0, 0, 1, 0, 0]
    assert geo.live_prefix_pages(ctx, 0, 8).tolist() == [1, 1, 1, 0, 0]
    pages, _ = geo.shared_prefix_read_load(ctx, np.zeros_like(ctx), np.full_like(ctx, 8))
    assert pages.tolist() == [[1, 1, 1, 0, 0]]
    private = scripted([dict(arrival=0, input=9, output=8)], max_batch=1)
    for work in (private, workload(1, prefix=8)):
        sim = simulate(geo, CLOCK, work, DEVICE, options(5))
        assert sim.reads.max() == 5
        trace, _ = build_timeline(CFG, geo, work, steps=5, step_s=.001, align="none")
        assert sum(sum(chunk.op == "R") for chunk in trace.chunks) == 5
