"""HBM decode reads the original prompt from flash and keeps generated rows in HBM."""
from dataclasses import replace

import numpy as np
import pytest

from hbf.ext.kv_terms.kvspec import KVGroup, KVSpec
from hbf.ext.system.clock import Clock
from hbf.ext.system.evaluate import SystemOptions, decode_activation_workspace_bytes, load_gpu
from hbf.frontend.kv.tensors import TensorSpec
from hbf.frontend.trace.requests import Workload, scripted
from hbf.lifetime.analytic import analytic
from hbf.lifetime.clock import ConstantClock
from hbf.lifetime.geometry import Device, Geometry
from hbf.lifetime.sim import SimOptions, simulate
from hbf.models import HbmCapacityError, ModelSpec


def mixed_geometry(grouped, *, key_window=None, value_window=None):
    tensors = (TensorSpec("K", 16, 64, window=key_window),
               TensorSpec("V", 16, 64, tier="hbm", window=value_window, dequant_ops=2))
    if grouped:
        return KVSpec("mixed", {}, (KVGroup("kv", (0,), tensors=tensors),)).geometry(1, 2)
    return Geometry(1, 2, tensors)


@pytest.mark.parametrize("grouped", [False, True])
def test_strict_admission_and_peak_include_generated_hbm_tensor(grouped):
    geo = mixed_geometry(grouped)
    model = ModelSpec("mixed", 1, 256, 4, 2, 64, 512, 1024)
    gpu = replace(load_gpu("b200"), hbm_capacity=model.weights_bytes + 40000)
    device = Device(banks=16, pages_per_block=64, capacity_gib=.25)
    options = SimOptions(hours=.1 / 3600, warmup_h=0, policy="hbm_decode", m5="off", observe_hbm=True)
    workload = scripted([dict(arrival=0, input=16, output=64)], max_batch=1)
    clock = ConstantClock(1e6)
    clock.options = SystemOptions(strict_hbm_fit=True)
    blocked = simulate(geo, clock, workload, device, options, model=model, gpu=gpu).result
    assert blocked["completed"] == 0
    assert blocked["hbm_fits"] is False
    assert blocked["hbm_admission_stalls"] == 1

    clock.options = SystemOptions(strict_hbm_fit=False)
    observed = simulate(geo, clock, workload, device, options, model=model, gpu=gpu).result
    assert observed["completed"] == 1
    assert observed["hbm_peak_kv_gb"] * 1e9 == pytest.approx((80 + 64) * 256)
    assert observed["hbm_peak_fits"] is False
    assert observed["hbm_bytes_per_request"] == (48 + 32) * 256
    closed = Workload(input="fixed:16", output="fixed:64", concurrency=1)
    estimate, = analytic(geo, clock, closed, policy="hbm_decode", m5="off")
    assert estimate["hbm_bytes_per_request"] == observed["hbm_bytes_per_request"]


@pytest.mark.parametrize("grouped", [False, True])
def test_hbm_decode_applies_each_window_at_current_context(grouped):
    geo = mixed_geometry(grouped, key_window=(0, 16), value_window=(-20, None))
    # A 14-token prompt grows to 18 and then 40. Only two more K rows fit.
    actual = geo.hbm_bytes([14], hbm_tokens=np.array([[4], [26]]))
    np.testing.assert_array_equal(actual, [[(18 + 2) * 256], [(20 + 2) * 256]])
    for tail, values, attended in ((4, 18, 18), (26, 20, 36)):
        demand = geo.demand([14], [tail])
        assert demand["hbm_bytes"] == (values + 2) * 256
        assert demand["burst_bytes"] == 14 * 256
        assert demand["attended_elements"] == (16 + values) * 2 * 64
        assert demand["dequant_ops"] == values * 2 * 64 * 2
        assert demand["attended_tokens"] == attended * 2


def test_reuse_copy_only_covers_original_flash_rows():
    group = KVGroup("kv", (0, 1), alias=((1, 0),), reuse="hbm",
                    tensors=(TensorSpec("K", 16, 64), TensorSpec("V", 16, 64, tier="hbm")))
    geo = KVSpec("shared", {}, (group,)).geometry(2, 2)
    # One owner holds all V rows and the K tail. Only prompt K rows need copying.
    assert geo.hbm_bytes(16, hbm_tokens=8) == (24 + 8 + 16) * 256
    owner, consumer = geo.layer_demand([16], [8])
    assert owner["hbm_reuse_write_bytes"] == 16 * 256
    assert owner["hbm_bytes"] == (24 + 8) * 256
    assert consumer["hbm_bytes"] == 2 * 24 * 256


def test_strict_clock_counts_aliased_rows_once_even_when_both_layers_read_them():
    group = KVGroup("kv", (0, 1), alias=((1, 0),), reuse="hbf",
                    tensors=(TensorSpec("K", 16, 64), TensorSpec("V", 16, 64, tier="hbm")))
    geo = KVSpec("shared", {}, (group,)).geometry(2, 2)
    model = ModelSpec("shared", 2, 256, 4, 2, 64, 512, 1024)
    capacity = model.weights_bytes + decode_activation_workspace_bytes(model, 1) + (24 + 8) * 256
    gpu = replace(load_gpu("b200"), hbm_capacity=capacity)
    clock = Clock(model, gpu, geo, options=SystemOptions(strict_hbm_fit=True))
    assert clock.step([24], hbm_tokens=[8]).tpot_ns > 0
    with pytest.raises(HbmCapacityError):
        clock.step([25], hbm_tokens=[9])


def test_strict_clock_counts_unselected_resident_rows():
    geo = mixed_geometry(False)
    model = ModelSpec("mixed", 1, 256, 4, 2, 64, 512, 1024)
    capacity = model.weights_bytes + decode_activation_workspace_bytes(model, 1) + (24 + 8) * 256
    gpu = replace(load_gpu("b200"), hbm_capacity=capacity)
    clock = Clock(model, gpu, geo, options=SystemOptions(strict_hbm_fit=True), ratios={"hbm": .5})
    assert clock.step([24], hbm_tokens=[8]).tpot_ns > 0
    with pytest.raises(HbmCapacityError):
        clock.step([25], hbm_tokens=[9])


def test_overlapping_and_disjoint_attention_windows_with_scalar_context():
    geo = Geometry(1, 1, (TensorSpec("K", 16, 64, window=(0, 8)),
                          TensorSpec("V", 16, 64, window=(2, 5)),
                          TensorSpec("R", 16, 64, tier="hbm", window=(-4, None))))
    assert geo.demand(10, 8)["attended_tokens"] == 12
    assert geo.demand([10, 10], [8, 1])["attended_tokens"] == 12 + 11
