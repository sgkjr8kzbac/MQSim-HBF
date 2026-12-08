"""Tests for R13.5 packaging & attachment configurations (cascade, replace, hbf_only) and HBM capacity checks."""
import csv
import json
import math
from dataclasses import replace

import pytest

from hbf.ext.system import (
    GPUS,
    Clock,
    GpuSpec,
    SystemOptions,
    check_hbm_capacity,
    decode_activation_workspace_bytes,
    evaluate,
    linear_ns,
    load_gpu,
    main,
    resolve_packaging,
)
from hbf.lifetime.geometry import geometry_for
from hbf.models import ModelSpec, load_model, presets
from tests.test_aic import _build_synthetic_tables

LLAMA8 = load_model("llama-3.1-8b")
LLAMA70 = load_model("llama-3.1-70b")
B200 = load_gpu("b200")


def _rows(layers=32, *, est_ns=150_000.0, bound_ns=120_000.0, burst_bytes=8 * 8192 * 256,
          hbm_bytes=0.0, attended_tokens=8 * 8192, dequant_ops=0.0):
    return [
        {
            "step": 0,
            "layer": layer,
            "est_ns": est_ns,
            "bound_ns": bound_ns,
            "burst_bytes": burst_bytes,
            "hbm_bytes": hbm_bytes,
            "attended_tokens": attended_tokens,
            "dequant_ops": dequant_ops,
        }
        for layer in range(layers)
    ]


def test_gpu_per_stack_presets_and_scaling():
    """Every preset in gpus.json derives exact original aggregate HBM capacity & BW from per-stack fields."""
    expected = {
        "h100-sxm": (5, 16.0, 670.0, 80_000_000_000, 3.35e12),
        "h200": (6, 23.5, 800.0, 141_000_000_000, 4.8e12),
        "b200": (8, 22.5, 1000.0, 180_000_000_000, 8.0e12),
    }
    assert set(presets(GPUS)) == set(expected)
    for name, (stacks, stack_gb, stack_bw, total_cap, total_bw) in expected.items():
        g = load_gpu(name)
        assert g.hbm_stacks == stacks
        assert g.hbm_stack_gb == pytest.approx(stack_gb)
        assert g.hbm_stack_bw_gb_s == pytest.approx(stack_bw)
        assert g.hbm_capacity == total_cap
        assert g.hbm_bytes_s == pytest.approx(total_bw, rel=1e-12)
        assert g.hbm_gb == pytest.approx(stacks * stack_gb, rel=1e-12)
        assert g.hbm_gb_s == pytest.approx(stacks * stack_bw, rel=1e-12)
        assert g.bandwidth == pytest.approx(total_bw * g.memory_eff, rel=1e-12)

    # Linear scaling via with_hbm_stacks keeps compute unchanged and round-trips through 0.
    half = B200.with_hbm_stacks(4)
    assert half.hbm_stacks == 4
    assert half.hbm_gb == pytest.approx(90.0)
    assert half.hbm_gb_s == pytest.approx(4000.0)
    assert half.hbm_capacity == 90_000_000_000
    assert half.hbm_bytes_s == pytest.approx(4.0e12)
    assert half.flops == B200.flops and half.vector == B200.vector

    zero = B200.with_hbm_stacks(0)
    assert zero.hbm_stacks == 0
    assert zero.hbm_capacity == 0 and zero.hbm_bytes_s == 0.0 and zero.bandwidth == 0.0
    assert zero.hbm_gb == 0.0 and zero.hbm_gb_s == 0.0
    assert zero.flops == B200.flops and zero.vector == B200.vector
    assert zero.with_hbm_stacks(8) == B200

    # Custom stack count above stock (e.g. 12 stacks) and JSON override.
    wide = B200.with_hbm_stacks(12)
    assert wide.hbm_gb == pytest.approx(270.0) and wide.hbm_gb_s == pytest.approx(12000.0)
    from_json = load_gpu('{"preset": "b200", "hbm_stacks": 4}')
    assert from_json == half

    # Invalid stack counts rejected.
    for bad in (-1, 1.5, True, "4"):
        with pytest.raises(ValueError):
            B200.with_hbm_stacks(bad)
    with pytest.raises(ValueError):
        GpuSpec("bad", 1e15, 1e13, hbm_bytes_s=0.0, hbm_capacity=1_000_000_000, hbm_stacks=1)


def test_default_cascade_bit_identical_roofline_and_aic(tmp_path):
    """Default attach='cascade' matches explicit cascade and preserves bit-for-bit roofline & AIC outputs."""
    rows = _rows()
    meta = {"batch": 8, "stacks": 1, "selection": "static", "kv_format": "bf16"}

    # Roofline bit-for-bit check against closed-form formula.
    res_default = evaluate(rows, LLAMA8, B200, SystemOptions(), meta)
    res_explicit = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade"), meta)
    assert res_default.steps == res_explicit.steps
    assert res_default.layers == res_explicit.layers
    expected_pre = max(2 * 8 * LLAMA8.pre_params / B200.flops,
                       LLAMA8.pre_params * LLAMA8.weight_bytes / B200.bandwidth) * 1e9
    expected_post = max(2 * 8 * LLAMA8.post_params / B200.flops,
                        LLAMA8.post_params * LLAMA8.weight_bytes / B200.bandwidth) * 1e9
    assert res_default.context["pre_ns"] == expected_pre
    assert res_default.context["post_ns"] == expected_post
    assert res_default.summary is res_default.context

    # Verify all 13 required summary keys exist with accurate values.
    required_keys = (
        "attach", "hbm_stacks", "hbf_stacks", "effective_hbm_gb", "effective_hbm_gb_s",
        "base_die_sram_mib", "hbm_weights_gb", "hbm_activations_gb", "hbm_staging_gb",
        "hbm_pinned_kv_gb", "hbm_required_gb", "hbf_fits_hbm", "hbm_fit_message",
    )
    for key in required_keys:
        assert key in res_default.context
    assert res_default.context["attach"] == "cascade"
    assert res_default.context["hbm_stacks"] == 8
    assert res_default.context["hbf_stacks"] == 1
    assert res_default.context["effective_hbm_gb"] == pytest.approx(180.0)
    assert res_default.context["effective_hbm_gb_s"] == pytest.approx(8000.0)
    assert res_default.context["base_die_sram_mib"] == pytest.approx(64.0)
    assert res_default.context["hbf_fits_hbm"] is True
    assert res_default.context["hbm_fit_message"] == ""

    # AIC bit-for-bit check.
    tdir = _build_synthetic_tables(tmp_path)
    aic_default = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir), meta)
    aic_explicit = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="cascade"), meta)
    assert aic_default.steps == aic_explicit.steps
    assert aic_default.layers == aic_explicit.layers
    assert aic_default.context["aic_hbm_bw_scale"] == 1.0


def test_replace_mode_scaling_and_validation(tmp_path):
    """replace mode scales HBM capacity & BW linearly, enforces sum==gpu.hbm_stacks, and scales linear time."""
    # 4 HBM + 4 HBF on B200 (batch=4, stacks=4 -> analysis_batch=1)
    rows = _rows(burst_bytes=8192 * 256, attended_tokens=8192)
    meta_4 = {"batch": 4, "stacks": 4, "selection": "static", "kv_format": "bf16"}
    meta_7 = {"batch": 7, "stacks": 7, "selection": "static", "kv_format": "bf16"}

    cas_4 = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade"), meta_4)
    rep_4 = evaluate(rows, LLAMA8, B200, SystemOptions(attach="replace"), meta_4)
    rep_4_explicit = evaluate(rows, LLAMA8, B200, SystemOptions(attach="replace", hbm_stacks=4), meta_4)
    assert rep_4.steps == rep_4_explicit.steps
    assert rep_4.context["hbm_stacks"] == 4 and rep_4.context["hbf_stacks"] == 4
    assert rep_4.context["effective_hbm_gb"] == pytest.approx(90.0)
    assert rep_4.context["effective_hbm_gb_s"] == pytest.approx(4000.0)
    # Small batch is HBM memory-bound: 4/8 HBM stacks -> exact 2x linear weight read time!
    assert rep_4.context["pre_ns"] == pytest.approx(2.0 * cas_4.context["pre_ns"], rel=1e-12)
    assert rep_4.context["post_ns"] == pytest.approx(2.0 * cas_4.context["post_ns"], rel=1e-12)
    assert rep_4.context["lm_head_ns"] == pytest.approx(2.0 * cas_4.context["lm_head_ns"], rel=1e-12)
    assert rep_4.steps[0]["tpot_hbm_ns"] == cas_4.steps[0]["tpot_hbm_ns"]
    stock_fit = evaluate(rows, LLAMA8, B200, SystemOptions(attach="replace", strict_hbm_fit=True),
                         meta_4 | {"kv_bytes_per_request": 25_000_000_000})
    assert stock_fit.context["baseline_hbm_stacks"] == B200.hbm_stacks
    assert stock_fit.steps[0]["hbm_fits"] is True

    # 1 HBM + 7 HBF on B200
    cas_7 = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade"), meta_7)
    rep_1_7 = evaluate(rows, LLAMA8, B200, SystemOptions(attach="replace"), meta_7)
    assert rep_1_7.context["hbm_stacks"] == 1 and rep_1_7.context["hbf_stacks"] == 7
    assert rep_1_7.context["effective_hbm_gb"] == pytest.approx(22.5)
    assert rep_1_7.context["effective_hbm_gb_s"] == pytest.approx(1000.0)
    # 1/8 HBM stacks -> exact 8x linear weight read time at small batch!
    assert rep_1_7.context["pre_ns"] == pytest.approx(8.0 * cas_7.context["pre_ns"], rel=1e-12)
    assert rep_1_7.context["post_ns"] == pytest.approx(8.0 * cas_7.context["post_ns"], rel=1e-12)
    assert rep_1_7.context["lm_head_ns"] == pytest.approx(8.0 * cas_7.context["lm_head_ns"], rel=1e-12)

    # Compute-bound huge batch: tensor FLOP/s unchanged -> roofline linear time stays 1x!
    assert linear_ns(LLAMA8.pre_params, 100_000, LLAMA8, B200.with_hbm_stacks(1)) == pytest.approx(
        linear_ns(LLAMA8.pre_params, 100_000, LLAMA8, B200), rel=1e-12
    )

    # AIC timing under replace scales memory-bound linear layers by 2x (4+4) and 8x (1+7).
    tdir = _build_synthetic_tables(tmp_path)
    aic_cas_4 = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="cascade"), meta_4)
    aic_rep_4 = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="replace"), meta_4)
    aic_cas_7 = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="cascade"), meta_7)
    aic_rep_7 = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="replace"), meta_7)
    assert aic_rep_4.context["aic_hbm_bw_scale"] == pytest.approx(0.5)
    assert aic_rep_4.context["pre_ns"] == pytest.approx(2.0 * aic_cas_4.context["pre_ns"], rel=1e-6)
    assert aic_rep_4.context["post_ns"] == pytest.approx(2.0 * aic_cas_4.context["post_ns"], rel=1e-6)
    assert aic_rep_7.context["aic_hbm_bw_scale"] == pytest.approx(0.125)
    assert aic_rep_7.context["pre_ns"] == pytest.approx(8.0 * aic_cas_7.context["pre_ns"], rel=1e-6)
    assert aic_rep_7.context["post_ns"] == pytest.approx(8.0 * aic_cas_7.context["post_ns"], rel=1e-6)
    assert any("带宽比" in line for line in aic_rep_4.assumptions)

    # Invalid replace stack sums rejected with ValueError.
    with pytest.raises(ValueError, match="replace mode requires"):
        resolve_packaging(B200, SystemOptions(attach="replace", hbm_stacks=5), hbf_stacks=4)
    with pytest.raises(ValueError, match="leaves 0 HBM stacks"):
        resolve_packaging(B200, SystemOptions(attach="replace"), hbf_stacks=8)
    with pytest.raises(ValueError, match="leaves -1 HBM stacks"):
        resolve_packaging(B200, SystemOptions(attach="replace"), hbf_stacks=9)
    with pytest.raises(ValueError, match="hbm_stacks >= 1"):
        SystemOptions(attach="replace", hbm_stacks=0)


@pytest.mark.parametrize("stacks,overlap", [(7, "serial"), (4, "prefetch:1")])
def test_replace_staging_conserves_hbm_traffic(stacks, overlap):
    batch, context = 5, 128 * 1024
    model = ModelSpec("traffic", 32, 4096, 32, 8, 128, 11008, 32000)
    analysis_batch = -(-batch // stacks)
    kv_per_request = 2 * 8 * 128 * 2 * context
    data = _rows(burst_bytes=kv_per_request * analysis_batch, attended_tokens=context * 8 * analysis_batch,
                 est_ns=4096, bound_ns=4096)
    options = SystemOptions(attach="replace", overlap=overlap, kv_consume="staged")
    result = evaluate(data, model, B200, options, {"stacks": stacks, "batch": batch, "selection": "static"})
    step = result.steps[0]
    staged_kv = batch * kv_per_request * len(data)
    weights = sum(layer["pre_ns"] + layer["post_ns"] for layer in result.layers) + result.context["lm_head_ns"]
    gpu = result.context["gpu"]
    assert step["hbm_staging_write_bytes"] == step["hbm_staging_read_bytes"] == staged_kv
    assert sum(layer["hbm_staging_write_kv_bytes"] for layer in result.layers) == staged_kv
    assert step["hbm_read_bytes"] == pytest.approx(staged_kv + weights * gpu.bandwidth / 1e9)
    nominal_floor = (step["hbm_read_bytes"] + staged_kv) / gpu.hbm_bytes_s * 1e9
    assert step["hbm_bandwidth_floor_ns"] == pytest.approx(nominal_floor / gpu.memory_eff)
    assert step["tpot_hbf_est_ns"] >= step["hbm_bandwidth_floor_ns"]
    assert step["tpot_hbf_bound_ns"] >= step["hbm_bandwidth_floor_ns"]
    if overlap == "serial":
        assert step["tpot_hbf_est_ns"] == pytest.approx(
            step["gpu_ns"] + step["hbf_read_est_ns"] + staged_kv / gpu.bandwidth * 1e9)


def test_hbm_capacity_check_llama8_and_llama70():
    """Llama-3.1-8B fits in B200 replace 1+7; Llama-3.1-70B fails in 4+4 and 1+7 with actionable R14 message."""
    # Llama-3.1-8B (~16.06 GB) fits in B200 replace 1+7 (22.5 GB HBM) at small batch.
    rep8_1_7 = check_hbm_capacity(
        LLAMA8, B200, batch=7, context=8192, options=SystemOptions(attach="replace"), hbf_stacks=7
    )
    assert rep8_1_7.fits is True and rep8_1_7.hbm_fits is True
    assert rep8_1_7.effective_hbm_gb == pytest.approx(22.5)
    assert rep8_1_7.hbm_weights_gb == pytest.approx(LLAMA8.weights_bytes / 1e9)
    assert rep8_1_7.activation_workspace_bytes == decode_activation_workspace_bytes(LLAMA8, 7)
    assert rep8_1_7.message == ""

    # Llama-3.1-70B (~141.1 GB) fits in cascade (180 GB HBM) at small batch.
    cas70 = check_hbm_capacity(
        LLAMA70, B200, batch=4, context=8192, options=SystemOptions(attach="cascade"), hbf_stacks=4
    )
    assert cas70.fits is True and cas70.effective_hbm_gb == pytest.approx(180.0)

    # Llama-3.1-70B does NOT fit in replace 4+4 (90 GB) or 1+7 (22.5 GB).
    for hbf_n, avail_gb in ((4, 90.0), (7, 22.5)):
        rep70 = check_hbm_capacity(
            LLAMA70, B200, batch=hbf_n, context=8192, options=SystemOptions(attach="replace"), hbf_stacks=hbf_n
        )
        assert rep70.fits is False and rep70.hbm_fits is False
        assert rep70.effective_hbm_gb == pytest.approx(avail_gb)
        assert rep70.hbm_required_gb > avail_gb
        assert "weights='hbf'" in rep70.message and "R14" in rep70.message
        assert f"{avail_gb:.2f} GB" in rep70.message

        # strict_hbm_fit=True raises ValueError with the same message.
        with pytest.raises(ValueError, match="weights='hbf'"):
            check_hbm_capacity(
                LLAMA70, B200, batch=hbf_n, context=8192,
                options=SystemOptions(attach="replace", strict_hbm_fit=True), hbf_stacks=hbf_n,
            )

        # Also check through evaluate().
        rows70 = _rows(layers=LLAMA70.layers, burst_bytes=4096 * 256, attended_tokens=4096)
        meta70 = {"batch": hbf_n, "stacks": hbf_n, "selection": "static", "kv_format": "bf16"}
        res70 = evaluate(rows70, LLAMA70, B200, SystemOptions(attach="replace"), meta70)
        assert res70.context["hbf_fits_hbm"] is False
        assert "weights='hbf'" in res70.context["hbm_fit_message"]
        with pytest.raises(ValueError, match="R14"):
            evaluate(rows70, LLAMA70, B200, SystemOptions(attach="replace", strict_hbm_fit=True), meta70)

    # R14 split-weights preview: 50% of Llama-70B (~70.6 GB) fits in 90 GB (replace 4+4).
    split70 = check_hbm_capacity(
        LLAMA70, B200, batch=4, context=8192, options=SystemOptions(attach="replace"),
        hbf_stacks=4, weights_on_hbm_frac=0.5,
    )
    assert split70.fits is True and split70.hbm_weights_gb == pytest.approx(LLAMA70.weights_bytes * 0.5 / 1e9)

    # Pinned KV and decode staging bytes are accounted for and can push capacity over the limit.
    tight = check_hbm_capacity(
        LLAMA8, B200, batch=7, context=8192, options=SystemOptions(attach="replace"),
        hbf_stacks=7, hbm_kv_bytes=5e9, staging_bytes=2e9,
    )
    assert tight.fits is False
    assert tight.hbm_pinned_kv_gb == pytest.approx(5.0)
    assert tight.hbm_staging_gb == pytest.approx(2.0)


def test_hbf_only_mode_and_base_die_sram(tmp_path):
    """hbf_only sets 0 HBM, handles 0 HBM BW cleanly without ZeroDivisionError/NaN, and checks base-die SRAM."""
    rows = _rows(burst_bytes=8192 * 256, attended_tokens=8192)
    meta = {"batch": 8, "stacks": 8, "selection": "static", "kv_format": "bf16"}

    # Pre-R14 (weights on HBM): fails HBM fit cleanly, no ZeroDivisionError or NaN.
    res = evaluate(rows, LLAMA8, B200, SystemOptions(attach="hbf_only", base_die_sram_mib=64.0), meta)
    assert res.context["attach"] == "hbf_only"
    assert res.context["hbm_stacks"] == 0
    assert res.context["effective_hbm_gb"] == 0.0
    assert res.context["effective_hbm_gb_s"] == 0.0
    assert res.context["base_die_sram_mib"] == pytest.approx(64.0 * 8)
    assert res.context["hbf_fits_hbm"] is False
    assert "weights='hbf'" in res.context["hbm_fit_message"]
    assert math.isinf(res.context["pre_ns"]) and math.isinf(res.context["post_ns"])
    step = res.steps[0]
    assert math.isinf(step["tpot_hbf_est_ns"]) and step["tokens_per_s_hbf"] == 0.0
    assert step["hbf_over_hbm"] is None and step["hbf_over_hbm_bound"] is None
    for val in step.values():
        assert not (isinstance(val, float) and math.isnan(val))

    # strict_hbm_fit=True raises ValueError cleanly.
    with pytest.raises(ValueError, match="weights='hbf'"):
        evaluate(rows, LLAMA8, B200, SystemOptions(attach="hbf_only", strict_hbm_fit=True), meta)

    # AIC timing under hbf_only falls back cleanly with recorded reason and no ZeroDivisionError.
    tdir = _build_synthetic_tables(tmp_path)
    res_aic = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir, attach="hbf_only"), meta)
    assert any("0 HBM stacks" in fb for fb in res_aic.context["aic_fallbacks"])
    assert math.isinf(res_aic.steps[0]["tpot_hbf_est_ns"])

    # R14 preview: weights_on_hbm_frac=0.0 passes SRAM check when staging + activations fit in base-die SRAM.
    ok_sram = check_hbm_capacity(
        LLAMA8, B200, batch=8, context=8192,
        options=SystemOptions(attach="hbf_only", base_die_sram_mib=64.0, strict_hbm_fit=True),
        hbf_stacks=8, staging_bytes=16 * 1024 * 1024, weights_on_hbm_frac=0.0,
    )
    assert ok_sram.fits is True and ok_sram.hbm_fits is True and ok_sram.sram_fits is True
    assert ok_sram.base_die_sram_mib == pytest.approx(512.0)

    # Tiny base-die SRAM fails SRAM check even when weights_on_hbm_frac=0.0.
    bad_sram = check_hbm_capacity(
        LLAMA8, B200, batch=8, context=8192,
        options=SystemOptions(attach="hbf_only", base_die_sram_mib=1.0),
        hbf_stacks=1, staging_bytes=4 * 1024 * 1024, weights_on_hbm_frac=0.0,
    )
    assert bad_sram.hbm_fits is True and bad_sram.sram_fits is False and bad_sram.fits is False
    assert "Base-die SRAM" in bad_sram.message
    with pytest.raises(ValueError, match="Base-die SRAM"):
        check_hbm_capacity(
            LLAMA8, B200, batch=8, context=8192,
            options=SystemOptions(attach="hbf_only", base_die_sram_mib=1.0, strict_hbm_fit=True),
            hbf_stacks=1, staging_bytes=4 * 1024 * 1024, weights_on_hbm_frac=0.0,
        )

    # hbf_only rejects nonzero hbm_stacks override.
    with pytest.raises(ValueError, match="hbm_stacks=0"):
        SystemOptions(attach="hbf_only", hbm_stacks=1)


def test_cascade_shared_link_gb_s_throttling():
    """cascade with shared_link_gb_s throttles HBF read time when total_bytes / shared_link_gb_s exceeds raw read time."""
    burst_per_stack = 16_000_000  # 16 MB per stack -> 64 MB across 4 stacks
    rows = _rows(est_ns=100_000.0, bound_ns=80_000.0, burst_bytes=burst_per_stack, attended_tokens=8192)
    meta = {"batch": 4, "stacks": 4, "selection": "static", "kv_format": "bf16"}

    unthrottled = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade"), meta)
    # 64 MB / 200 GB/s = 320,000 ns per layer (> 100,000 ns est_ns and > 80,000 ns bound_ns)
    throttled = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade", shared_link_gb_s=200.0), meta)
    assert throttled.layers[0]["hbf_est_ns"] == pytest.approx(320_000.0, rel=1e-12)
    assert throttled.layers[0]["hbf_bound_ns"] == pytest.approx(320_000.0, rel=1e-12)
    assert throttled.steps[0]["hbf_read_est_ns"] == pytest.approx(32 * 320_000.0, rel=1e-12)
    assert throttled.steps[0]["tpot_hbf_est_ns"] > unthrottled.steps[0]["tpot_hbf_est_ns"]

    # Generous shared link cap (64 MB / 2000 GB/s = 32,000 ns < 80,000 ns) does not change results.
    generous = evaluate(rows, LLAMA8, B200, SystemOptions(attach="cascade", shared_link_gb_s=2000.0), meta)
    assert generous.steps == unthrottled.steps


def test_clock_integration_cascade_replace_and_hbf_only():
    """Clock integrates packaging modes (cascade shared link, replace HBM scaling, hbf_only)."""
    geo, _ = geometry_for(LLAMA8, "bf16")

    # 1. replace (4 HBM + 4 HBF) on B200 vs cascade (8 HBM + 4 HBF): GPU linear compute time rises cleanly.
    clk_cas = Clock(LLAMA8, B200, geo, options=SystemOptions(attach="cascade"), stacks=4)
    clk_rep = Clock(LLAMA8, B200, geo, options=SystemOptions(attach="replace"), stacks=4)
    desc_rep = clk_rep.describe()
    assert desc_rep["attach"] == "replace"
    assert desc_rep["hbm_stacks"] == 4
    assert desc_rep["effective_hbm_gb"] == pytest.approx(90.0)
    assert desc_rep["effective_hbm_gb_s"] == pytest.approx(4000.0)

    st_cas = clk_cas.step([8192])  # b=1 per stack -> compute batch B=4
    st_rep = clk_rep.step([8192])
    assert st_cas is not None and st_rep is not None
    assert st_rep.gpu_ns > st_cas.gpu_ns * 1.9
    assert st_rep.tpot_ns > st_cas.tpot_ns
    assert st_rep.hbm_tpot_ns == st_cas.hbm_tpot_ns

    # 2. cascade with options.shared_link_gb_s propagates into Clock and throttles HBF read time.
    clk_cap = Clock(LLAMA8, B200, geo, options=SystemOptions(attach="cascade", shared_link_gb_s=50.0), stacks=4)
    assert clk_cap.describe()["shared_link_gb_s"] == pytest.approx(50.0)
    st_cap = clk_cap.step([8192])
    assert st_cap.h_ns > st_cas.h_ns
    assert st_cap.tpot_ns > st_cas.tpot_ns

    # 3. Invalid replace stack count rejected at Clock construction.
    with pytest.raises(ValueError, match="replace mode requires"):
        Clock(LLAMA8, B200, geo, options=SystemOptions(attach="replace", hbm_stacks=3), stacks=4)

    # 4. hbf_only runs without ZeroDivisionError or NaN in Clock.
    clk_hbf = Clock(LLAMA8, B200, geo, options=SystemOptions(attach="hbf_only"), stacks=8)
    assert clk_hbf.describe()["hbm_stacks"] == 0
    st_hbf = clk_hbf.step([8192])
    assert math.isinf(st_hbf.tpot_ns)
    assert all(not math.isnan(g) for g in st_hbf.gaps_ns)


@pytest.mark.parametrize("attach", ["cascade", "replace"])
def test_clock_constructor_cap_covers_weights_and_lm_head(attach):
    geo, _ = geometry_for(LLAMA8, "bf16")
    opts = SystemOptions(attach=attach, weights="hbf", shared_link_gb_s=500)
    clock = Clock(LLAMA8, B200, geo, opts, stacks=4, shared_link_gb_s=100)
    expected = Clock(LLAMA8, B200, geo, replace(opts, shared_link_gb_s=100), stacks=4)
    assert clock.describe()["shared_link_gb_s"] == clock.packaging.shared_link_gb_s == 100
    step = clock.step([16])
    assert step == expected.step([16])
    assert step.tpot_ns >= clock.weight_split.decode_hbf_bytes / 100


def test_cli_packaging_flags_and_strict_fit(tmp_path):
    """evaluate.main supports --attach, --hbm-stacks, --shared-link-gb-s, and --strict-hbm-fit."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cols = ["group", "step", "layer", "pages", "rounds", "est_ns", "bound_ns", "burst_bytes", "hbm_bytes",
            "attended_tokens", "dequant_ops"]
    with (run_dir / "analysis_layers.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for layer in range(LLAMA70.layers):
            w.writerow([1, 0, layer, 512, 1, 100_000, 80_000, 4 * 1024 * 1024, 0, 8 * 4096, 0.0])
    (run_dir / "meta.json").write_text(json.dumps({
        "shape": {"layers": LLAMA70.layers, "kv_heads": LLAMA70.kv_heads, "head_dim": LLAMA70.head_dim, "context": 4096},
        "system": {
            "model": "llama-3.1-70b", "gpu": "b200", "batch": 4, "analysis_batch": 1, "stacks": 4,
            "selection": "static", "kv_format": "bf16",
        },
    }))

    out_rep = tmp_path / "out-rep"
    res = main([str(run_dir), "--attach", "replace", "--output", str(out_rep)])
    assert res.context["attach"] == "replace"
    assert res.context["hbm_stacks"] == 4
    assert res.context["hbf_fits_hbm"] is False
    saved = json.loads((out_rep / "meta.json").read_text())
    assert saved["system"]["attach"] == "replace" and saved["system"]["effective_hbm_stacks"] == 4
    assert saved["system"]["hbm_stacks"] is None  # the option as given; replace derives 8 - 4 again on a rerun
    assert saved["system"]["hbf_fits_hbm"] is False
    assert "容量警告" in (out_rep / "system_report.md").read_text()

    # --strict-hbm-fit exits cleanly via parser.error when Llama-70B exceeds replace 4+4 HBM.
    with pytest.raises(SystemExit):
        main([str(run_dir), "--attach", "replace", "--strict-hbm-fit", "--output", str(tmp_path / "out-fail")])
