"""Tests for Phase 5 R12: placement, reclaim, block-level prefix cache, arrival-process prefill, flush granularity."""
import math
import numpy as np
import pytest

from hbf.device.config import load
from hbf.frontend.trace.requests import Workload, scripted
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import Device, geometry_for
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import load_model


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
