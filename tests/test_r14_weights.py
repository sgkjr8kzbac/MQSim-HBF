"""Tests for R14: model weights on HBF (split, deterministic striping, timing, lifetime, capacity)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from hbf.backends.rounds.analysis import analyze_trace
from hbf.device.address import block_ids, place
from hbf.device.config import load as load_cfg
from hbf.frontend.addrtrace import AddressTrace, iter_trace, trace_for_stack, validate
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import (
    WeightLayout,
    attach_weights,
    resolve_weight_split,
    validate_weight_options,
    weight_chunks,
    weight_pages_and_rounds,
)
from hbf.models import load_model


def _small_dense_model(layers=4, hidden=256, q_heads=4, kv_heads=2, head_dim=64, intermediate=512,
                       vocab=1024, weight_bits=16):
    from hbf.models import ModelSpec
    return ModelSpec(
        name="tiny-dense",
        layers=layers,
        hidden=hidden,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate=intermediate,
        vocab=vocab,
        weight_bits=weight_bits,
    )


def test_request_interleaved_residency_crosses_a_stack_boundary():
    from hbf.device.config import Config
    from hbf.frontend.trace.tokens import Access

    cfg = Config(1, 1, stacks=2, stack_interleave="request", blocks_per_plane=8, pages_per_block=2, op_ratio=0)
    model = _small_dense_model(layers=1, hidden=32, q_heads=1, kv_heads=1, head_dim=16, intermediate=32, vocab=32)
    layout = LAYOUTS["layer_contiguous"](cfg, Shape(1, 1, 16, 1152))
    meta, chunks = iter_trace(cfg, layout, [Access(0, 0, 0, "K", "R", 0, 1)], expected_steps=(0,))
    kv = AddressTrace(meta, list(chunks))
    assert kv.meta["resident"] == [[0, 18]]
    with pytest.raises(ValueError, match="exceed HBF stack capacity"):
        attach_weights(cfg, kv, model)

    # A larger stack leaves enough room before its boundary and accommodates the resident weights.
    cfg = replace(cfg, blocks_per_plane=16)
    combined, weights = attach_weights(cfg, kv, model)
    validate(cfg, combined)
    kv_blocks = set(block_ids(cfg, place(cfg, np.arange(18))))
    assert kv_blocks.isdisjoint(block_ids(cfg, place(cfg, weights.all_lpas())))


def test_weight_snapshot_proxy_uses_device_read_latency(tmp_path):
    import csv
    import json

    from hbf.cli import main

    model = _small_dense_model(layers=1, hidden=32, q_heads=1, kv_heads=1, head_dim=16, intermediate=32, vocab=32)
    out = tmp_path / "weight-proxy"
    main(["run", "--analysis-only", "--model", json.dumps(vars(model)), "--context", "16",
          "--stacks", "2", "--weights", "hbf", "--read-ns", "1024", "--output", str(out)])
    with (out / "system_layers.csv").open() as stream:
        (layer,) = csv.DictReader(stream)
    assert float(layer["hbf_pre_read_cold_bound_ns"]) == 1024


class TestWeightSplit:
    def test_hbm_default_and_hbf_full(self):
        m = load_model("llama-3.1-8b")
        s_hbm = resolve_weight_split(m, "hbm")
        assert not s_hbm.has_hbf_weights
        assert s_hbm.total_hbf_bytes == 0.0
        assert s_hbm.total_hbm_bytes == float(m.weights_bytes)
        assert s_hbm.hbm_frac == 1.0
        assert s_hbm.hbf_frac == 0.0

        s_hbf = resolve_weight_split(m, "hbf")
        assert s_hbf.has_hbf_weights
        assert s_hbf.total_hbf_bytes == float(m.weights_bytes)
        assert s_hbf.total_hbm_bytes == 0.0
        assert s_hbf.hbm_frac == 0.0
        assert s_hbf.hbf_frac == 1.0
        assert s_hbf.decode_hbf_bytes == pytest.approx(
            sum(s_hbf.layer_hbf_bytes) + s_hbf.lm_head_hbf_bytes
        )

    def test_split_by_frac_and_by_layers(self):
        m = load_model("llama-3.1-70b")
        s_frac = resolve_weight_split(m, "split", weight_hbf_frac=0.75)
        assert s_frac.hbf_frac == pytest.approx(0.75)
        assert s_frac.hbm_frac == pytest.approx(0.25)
        assert all(f == pytest.approx(0.75) for f in s_frac.layer_hbf_frac)
        assert s_frac.total_hbf_bytes + s_frac.total_hbm_bytes == pytest.approx(float(m.weights_bytes))

        s_layers = resolve_weight_split(m, "split", weight_hbf_layers=40)
        assert sum(1 for f in s_layers.layer_hbf_frac if f == 1.0) == 40
        assert sum(1 for f in s_layers.layer_hbf_frac if f == 0.0) == 40
        assert s_layers.lm_head_hbf_bytes == 0.0
        assert s_layers.total_hbf_bytes + s_layers.total_hbm_bytes == pytest.approx(float(m.weights_bytes))

        # Default split (no frac or layers specified) splits 50/50.
        s_default = resolve_weight_split(m, "split")
        assert s_default.hbf_frac == pytest.approx(0.5)

    def test_validation_and_moe_rejection(self):
        with pytest.raises(ValueError, match="weights must be one of"):
            validate_weight_options("invalid")
        with pytest.raises(ValueError, match="require weights='split'"):
            validate_weight_options("hbm", weight_hbf_frac=0.5)
        with pytest.raises(ValueError, match="require weights='split'"):
            validate_weight_options("hbf", weight_hbf_layers=4)
        with pytest.raises(ValueError, match="at most one"):
            validate_weight_options("split", weight_hbf_frac=0.5, weight_hbf_layers=4)
        with pytest.raises(ValueError, match="in \\(0, 1\\)"):
            validate_weight_options("split", weight_hbf_frac=1.0)
        with pytest.raises(ValueError, match="positive integer"):
            validate_weight_options("split", weight_hbf_layers=0)

        m_dense = _small_dense_model(layers=4)
        with pytest.raises(ValueError, match="exceeds model"):
            resolve_weight_split(m_dense, "split", weight_hbf_layers=5)

        moe = load_model("deepseek-v2-lite")
        assert resolve_weight_split(moe, "hbm").hbm_frac == 1.0
        with pytest.raises(ValueError, match="dense models only"):
            resolve_weight_split(moe, "hbf")
        with pytest.raises(ValueError, match="dense models only"):
            resolve_weight_split(moe, "split", weight_hbf_frac=0.5)


class TestWeightFrontendStriping:
    @pytest.mark.parametrize("interleave", ("page", "row", "request"))
    def test_deterministic_striping_across_stacks_and_banks(self, interleave):
        cfg = load_cfg("ocp-8ch", stacks=2, stack_interleave=interleave, blocks_per_plane=64)
        m = _small_dense_model(layers=4, hidden=512, q_heads=8, kv_heads=4, head_dim=64, intermediate=1024)
        wl = WeightLayout(cfg, m, weights="hbf")
        assert wl.total_pages > 0
        # Every layer is perfectly balanced across all stacks and banks (<= 1 page skew).
        for layer in range(m.layers):
            lpas = wl.layer_lpas(layer)
            placed = place(cfg, lpas)
            global_bank = placed.stack * cfg.units + placed.unit
            counts = np.bincount(global_bank, minlength=cfg.total_units)
            assert int(counts.max()) - int(counts.min()) <= 1
        # Full trace validates cleanly as resident, including single-stack slicing.
        chunks = weight_chunks(cfg, wl, steps=(0, 1))
        trace = AddressTrace(
            meta={"stacks": cfg.stacks, "stack_interleave": cfg.stack_interleave,
                  "resident": [[a, b] for a, b in wl.resident], "weights": wl.meta()},
            chunks=chunks,
        )
        validate(cfg, trace)
        for st in range(cfg.stacks):
            single = trace_for_stack(cfg, trace, st)
            validate(replace(cfg, stacks=1), single)

    def test_attach_weights_disjoint_blocks_and_rounds_timing(self):
        cfg = load_cfg("ocp-8ch", stacks=2, stack_interleave="page", blocks_per_plane=64)
        m = _small_dense_model(layers=4, hidden=512, q_heads=8, kv_heads=4, head_dim=64, intermediate=1024)
        shape = Shape(m.layers, m.kv_heads, m.head_dim, 256)
        layout = LAYOUTS["striped_contiguous"](cfg, shape)
        accesses = list(generate(cfg, layout, "dense", steps=1))
        meta, chunk_iter = iter_trace(cfg, layout, accesses, expected_steps=(0,))
        kv_trace = AddressTrace(meta=meta, chunks=list(chunk_iter))
        validate(cfg, kv_trace)

        combined, wl = attach_weights(cfg, kv_trace, m, weights="hbf", prefill_iters=1)
        validate(cfg, combined)

        # Verify KV blocks and weight blocks are strictly disjoint.
        kv_blks = set()
        w_blks = set()
        for ch in combined.chunks:
            if not len(ch):
                continue
            blks = block_ids(cfg, place(cfg, ch.lpa))
            is_w = ch.cls == "weight"
            if (~is_w).any():
                kv_blks.update(blks[~is_w].tolist())
            if is_w.any():
                w_blks.update(blks[is_w].tolist())
        assert kv_blks and w_blks
        assert kv_blks.isdisjoint(w_blks)

        # Rounds backend times KV + weights > KV alone, and step 1 (prefill_iters=1) reads all weights.
        kv_layers, kv_steps = analyze_trace(cfg, kv_trace.chunks, timing=True)
        comb_layers, comb_steps = analyze_trace(cfg, combined.chunks, timing=True)
        assert wl.embed_page_count == math.ceil(m.vocab * m.hidden * m.weight_bytes / cfg.page_bytes)
        assert comb_steps[0]["pages"] == kv_steps[0]["pages"] + wl.total_pages - wl.embed_page_count
        assert comb_steps[0]["bound_ns"] > kv_steps[0]["bound_ns"]
        # Step 1 is the prefill iteration reading every HBF weight page once.
        assert comb_steps[1]["pages"] == wl.total_pages

    def test_weight_capacity_overflow_raises(self):
        cfg = load_cfg("ocp-8ch", stacks=1, blocks_per_plane=2, pages_per_block=4)
        m = load_model("llama-3.1-8b")
        with pytest.raises(ValueError, match="exceed HBF stack capacity"):
            WeightLayout(cfg, m, weights="hbf")

    def test_mqsim_times_resident_weights_and_kv(self, tmp_path, binary):
        from hbf.backends.mqsim.run import simulate as mqsim_simulate
        from hbf.backends.mqsim.schedule import batches_from_trace

        cfg = load_cfg("ocp-8ch", stacks=1, blocks_per_plane=16, pages_per_block=16)
        m = _small_dense_model(layers=2, hidden=128, q_heads=4, kv_heads=2, head_dim=32, intermediate=256, vocab=256)
        shape = Shape(m.layers, m.kv_heads, m.head_dim, 64)
        layout = LAYOUTS["striped_contiguous"](cfg, shape)
        accesses = list(generate(cfg, layout, "dense", steps=1))
        meta, chunk_iter = iter_trace(cfg, layout, accesses, prefill=True, expected_steps=(0,))
        kv_trace = AddressTrace(meta=meta, chunks=list(chunk_iter))

        combined, wl = attach_weights(cfg, kv_trace, m, weights="hbf", prefill_weights=True, include_lm_head=True)
        validate(cfg, combined)
        batches = batches_from_trace(cfg, combined.chunks)
        _, _, mq_steps, stats = mqsim_simulate(cfg, batches, tmp_path / "mq", binary)
        _, rounds_steps = analyze_trace(cfg, combined.chunks, timing=True)

        step0_mq = next(r for r in mq_steps if r["step"] == 0)
        step0_rd = next(r for r in rounds_steps if r["step"] == 0)
        assert step0_mq["read_pages"] == step0_rd["pages"]
        assert step0_mq["read_pages"] > wl.total_pages - wl.embed_page_count
        rel_err = abs(step0_rd["est_batches_ns"] - step0_mq["mqsim_ns"]) / step0_mq["mqsim_ns"]
        assert rel_err < 0.15


class TestWeightSystemTimingAndCapacity:
    def _dummy_rows(self, model, *, est_ns=50_000.0, bound_ns=40_000.0, burst_bytes=1_000_000,
                    hbm_bytes=0, attended_tokens=4096):
        return [{
            "step": 0, "layer": l, "est_ns": est_ns, "bound_ns": bound_ns,
            "burst_bytes": burst_bytes, "hbm_bytes": hbm_bytes,
            "attended_tokens": attended_tokens, "dequant_ops": 0.0,
        } for l in range(model.layers)]

    def test_hbm_default_unchanged_and_hbm_baseline_invariant(self):
        from hbf.ext.system.evaluate import SystemOptions, evaluate
        from hbf.ext.system.gpu import load_gpu

        m = load_model("llama-3.1-70b")
        g = load_gpu("b200")
        rows = self._dummy_rows(m)
        meta = {"batch": 8, "stacks": 4, "analysis_batch": 2, "selection": "static", "kv_format": "bf16"}

        r_hbm = evaluate(rows, m, g, SystemOptions(weights="hbm"), meta)
        r_hbf = evaluate(rows, m, g, SystemOptions(weights="hbf"), meta)
        r_split_f = evaluate(rows, m, g, SystemOptions(weights="split", weight_hbf_frac=0.5), meta)
        r_split_l = evaluate(rows, m, g, SystemOptions(weights="split", weight_hbf_layers=40), meta)

        # Default weights='hbm' emits no extra weight keys in context.
        assert "weights" not in r_hbm.context
        assert r_hbf.context["weights"] == "hbf"
        assert r_hbf.context["weight_hbm_gb"] == pytest.approx(0.0)
        assert r_hbf.context["weight_hbf_gb"] == pytest.approx(m.weights_bytes / 1e9)

        # HBM-resident baseline TPOT is invariant across weight placements.
        for res in (r_hbf, r_split_f, r_split_l):
            assert res.steps[0]["tpot_hbm_ns"] == pytest.approx(r_hbm.steps[0]["tpot_hbm_ns"])

        # Layer split (40 layers on HBF, 40 on HBM) is strictly between all-HBM and all-HBF.
        # Fraction split streams HBM and HBF concurrently per layer, so it is strictly faster than all-HBF.
        t_hbm = r_hbm.steps[0]["tpot_hbf_est_ns"]
        t_split_l = r_split_l.steps[0]["tpot_hbf_est_ns"]
        t_split_f = r_split_f.steps[0]["tpot_hbf_est_ns"]
        t_hbf = r_hbf.steps[0]["tpot_hbf_est_ns"]
        assert t_hbm < t_split_l < t_hbf
        assert t_split_f < t_hbf
        assert r_hbm.steps[0]["hbf_read_est_ns"] < r_split_l.steps[0]["hbf_read_est_ns"] < r_hbf.steps[0]["hbf_read_est_ns"]

    def test_hbf_only_and_replace_capacity_fit_with_weights_on_hbf(self):
        from hbf.ext.system.evaluate import SystemOptions, check_hbm_capacity, evaluate
        from hbf.ext.system.gpu import load_gpu

        m70 = load_model("llama-3.1-70b")
        g = load_gpu("b200")  # 8 × 22.5 GB = 180 GB HBM
        rows = self._dummy_rows(m70, est_ns=20_000.0, bound_ns=16_000.0)

        # 1 HBM (22.5 GB) + 7 HBF under replace: 70B weights (141 GB) fail on HBM, fit on HBF or 90% split.
        cap_fail = check_hbm_capacity(m70, g, batch=4, options=SystemOptions(attach="replace", weights="hbm"), hbf_stacks=7)
        assert not cap_fail.fits
        cap_half = check_hbm_capacity(
            m70, g, batch=4, options=SystemOptions(attach="replace", weights="split", weight_hbf_frac=0.5), hbf_stacks=7
        )
        assert not cap_half.fits
        cap_split_ok = check_hbm_capacity(
            m70, g, batch=4, options=SystemOptions(attach="replace", weights="split", weight_hbf_frac=0.9), hbf_stacks=7
        )
        assert cap_split_ok.fits
        cap_hbf_ok = check_hbm_capacity(
            m70, g, batch=4, options=SystemOptions(attach="replace", weights="hbf", strict_hbm_fit=True), hbf_stacks=7
        )
        assert cap_hbf_ok.fits
        assert cap_hbf_ok.hbm_weights_gb == pytest.approx(0.0)

        # hbf_only (0 HBM stacks, 8 HBF stacks × 64 MiB SRAM = 512 MiB SRAM):
        # weights='hbm' gives inf TPOT and fails capacity; weights='hbf' gives finite TPOT and fits SRAM!
        meta = {"batch": 4, "stacks": 8, "analysis_batch": 1, "all_stacks": False,
                "selection": "static", "kv_format": "bf16"}
        meta["analysis_batch"] = 1
        res_fail = evaluate(rows, m70, g, SystemOptions(attach="hbf_only", weights="hbm"), meta)
        assert math.isinf(res_fail.steps[0]["tpot_hbf_est_ns"])
        assert not res_fail.context["hbf_fits_hbm"]

        res_ok = evaluate(rows, m70, g, SystemOptions(attach="hbf_only", weights="hbf", strict_hbm_fit=True), meta)
        assert math.isfinite(res_ok.steps[0]["tpot_hbf_est_ns"])
        assert res_ok.context["hbf_fits_hbm"]
        assert res_ok.context["sram_fits"]
        assert res_ok.steps[0]["hbm_fits_hbf"]

    def test_overlap_modes_and_clock_weights_on_hbf(self):
        from hbf.ext.system.clock import Clock
        from hbf.ext.system.evaluate import SystemOptions
        from hbf.ext.system.gpu import load_gpu
        from hbf.lifetime.geometry import geometry_for

        m8 = load_model("llama-3.1-8b")
        g = load_gpu("b200")
        geo, _ = geometry_for(m8, "bf16")

        c_hbm = Clock(m8, g, geo, SystemOptions(weights="hbm"), stacks=4)
        c_hbf_stream = Clock(m8, g, geo, SystemOptions(weights="hbf", overlap="serial", kv_consume="stream"), stacks=4)
        c_hbf_staged = Clock(m8, g, geo, SystemOptions(weights="hbf", overlap="serial", kv_consume="staged"), stacks=4)
        c_hbf_pf = Clock(m8, g, geo, SystemOptions(weights="hbf", overlap="prefetch:1"), stacks=4)
        c_hbf_ideal = Clock(m8, g, geo, SystemOptions(weights="hbf", overlap="ideal"), stacks=4)

        s_hbm = c_hbm.step([4096, 4096])
        s_stream = c_hbf_stream.step([4096, 4096])
        s_staged = c_hbf_staged.step([4096, 4096])
        s_pf = c_hbf_pf.step([4096, 4096])
        s_ideal = c_hbf_ideal.step([4096, 4096])

        assert s_ideal.tpot_ns <= s_stream.tpot_ns <= s_staged.tpot_ns
        assert s_pf.tpot_ns <= s_staged.tpot_ns
        assert s_stream.rounds > s_hbm.rounds
        assert s_stream.h_ns > s_hbm.h_ns
        head_bytes = c_hbf_stream.weight_split.lm_head_hbf_bytes
        _, head_rounds = weight_pages_and_rounds(head_bytes, stacks=4, banks=c_hbf_stream.banks)
        head_ns = c_hbf_stream.layer_ns + head_rounds * c_hbf_stream.round_ns
        for step in (s_stream, s_staged, s_pf, s_ideal):
            assert sum(step.gaps_ns) == pytest.approx(step.tpot_ns - m8.layers * step.h_ns - head_ns)

        # Weights-in-HBF, KV-in-HBM (hbm_tokens == contexts): HBF time equals analytical weight read time!
        s_wonly = c_hbf_stream.step([4096], hbm_tokens=[4096], stack_policy="striped")
        assert math.isfinite(s_wonly.tpot_ns)
        # 15 GB / (4 stacks * 1024 banks * 4 KiB / 4.2 us) ~= 3.8 ms
        assert 2.0e6 < s_wonly.tpot_ns < 8.0e6

    def test_weights_in_trace_avoids_double_counting(self):
        from hbf.ext.system.evaluate import SystemOptions, evaluate
        from hbf.ext.system.gpu import load_gpu

        cfg = load_cfg("ocp-8ch", stacks=2, stack_interleave="page", blocks_per_plane=256)
        m = _small_dense_model(layers=4, hidden=1024, q_heads=8, kv_heads=4, head_dim=128, intermediate=2048, vocab=4096)
        g = load_gpu("b200")
        shape = Shape(m.layers, m.kv_heads, m.head_dim, 256)
        layout = LAYOUTS["striped_contiguous"](cfg, shape)
        accesses = list(generate(cfg, layout, "dense", steps=1))
        meta_t, chunk_iter = iter_trace(cfg, layout, accesses, expected_steps=(0,))
        kv_trace = AddressTrace(meta=meta_t, chunks=list(chunk_iter))
        combined, _ = attach_weights(cfg, kv_trace, m, weights="hbf", include_lm_head=True)

        kv_rows, _ = analyze_trace(cfg, kv_trace.chunks, timing=True)
        comb_rows, _ = analyze_trace(cfg, combined.chunks, timing=True)
        sys_meta_kv = {
            "batch": 1, "stacks": cfg.stacks, "analysis_batch": 1, "all_stacks": True,
            "selection": "static", "kv_format": "bf16",
            "hbf_banks": cfg.units, "hbf_read_ns": cfg.read_ns,
        }
        r_analytic = evaluate(kv_rows, m, g, SystemOptions(weights="hbf"), sys_meta_kv)
        r_traced = evaluate(comb_rows, m, g, SystemOptions(weights="hbf"), sys_meta_kv | {"weights_in_trace": True})
        assert [r["weight_burst_bytes"] for r in comb_rows] == [
            r["burst_bytes"] - kv["burst_bytes"] for r, kv in zip(comb_rows[:-1], kv_rows, strict=True)
        ] + [comb_rows[-1]["burst_bytes"]]
        assert [r["kv_bound_ns"] for r in comb_rows] == [r["bound_ns"] for r in kv_rows] + [0]
        assert all(r["weight_bound_ns"] > 0 for r in comb_rows)
        # Bound times (exact rounds * tR) should match closely between analytical weight model and rounds trace!
        rel = abs(r_analytic.steps[0]["hbf_read_bound_ns"] - r_traced.steps[0]["hbf_read_bound_ns"]) / r_traced.steps[0]["hbf_read_bound_ns"]
        assert rel < 0.05

    @pytest.mark.parametrize("intermediate", [16, 43_680, 65_536])
    def test_weight_read_readiness_in_single_stack_proxy(self, intermediate):
        from hbf.ext.system.evaluate import SystemOptions, evaluate
        from hbf.ext.system.gpu import load_gpu
        from hbf.frontend.addrtrace import LayerChunk, make_meta

        local = load_cfg("ocp-8ch", blocks_per_plane=16)
        full = replace(local, stacks=2)
        model = _small_dense_model(layers=2, hidden=16, q_heads=2, kv_heads=1, head_dim=8,
                                   intermediate=intermediate, vocab=16)
        placement = {"weights": "split", "weight_hbf_layers": 2}
        options = SystemOptions(**placement, kv_consume="staged")
        meta = {"batch": 2, "stacks": 2, "analysis_batch": 1, "selection": "dynamic",
                "hbf_banks": local.units, "hbf_read_ns": local.read_ns, "hbf_round_ns": local.read_ns,
                "weights_in_trace": True}
        gpu = load_gpu("b200")

        def analyze(cfg):
            trace = AddressTrace(make_meta(cfg), [LayerChunk(step=0, layer=i) for i in range(model.layers)])
            weighted, layout = attach_weights(cfg, trace, model, stacks=2, **placement)
            rows, _ = analyze_trace(cfg, weighted.chunks)
            return rows, layout

        proxy_rows, layout = analyze(local)
        full_rows, _ = analyze(full)
        proxy_result = evaluate(proxy_rows, model, gpu, options, meta)
        full_result = evaluate(full_rows, model, gpu, options, meta | {"all_stacks": True, "analysis_batch": 2})
        actual, expected = proxy_result.layers[1], full_result.layers[1]
        assert actual["hbf_pre_read_bound_ns"] == expected["hbf_pre_read_bound_ns"]
        if intermediate == 16:
            assert layout.split.layer_hbf_bytes == (3072, 3072)
            assert place(full, layout.layer_lpas(1)).stack.tolist() == [1]
            assert proxy_rows[1]["weight_burst_bytes"] == 0
            assert actual["hbm_staging_write_weight_bytes"] == 4096
            assert actual["hbf_pre_read_est_ns"] == actual["hbf_pre_read_bound_ns"] == 4096
        elif intermediate == 43_680:
            # 1,025 pages split [512, 513] across 2 stacks of 512 planes: stack 1 crosses into round 2.
            assert layout.layer_page_counts[1] == 1025
            assert proxy_rows[1]["weight_burst_bytes"] == 512 * local.page_bytes
            assert actual["hbf_pre_read_bound_ns"] == 2 * local.read_ns
            assert actual["hbf_pre_read_est_ns"] >= actual["hbf_pre_read_bound_ns"]
        else:
            assert proxy_rows[1]["weight_burst_bytes"] == layout.layer_page_counts[1] // 2 * local.page_bytes
            assert actual["hbf_pre_read_est_ns"] == proxy_rows[1]["weight_est_ns"]
            assert actual["hbf_pre_read_bound_ns"] == 2 * local.read_ns

    def test_system_cli_weights_flags(self, tmp_path):
        import json
        from hbf.ext.system.evaluate import main as sys_main
        from hbf.util import write_table

        m = load_model("llama-3.1-8b")
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        rows = [{"group": 1, "step": 0, "layer": l, "est_ns": 20000.0, "bound_ns": 16000.0,
                 "burst_bytes": 1_000_000, "hbm_bytes": 0, "attended_tokens": 2048, "dequant_ops": 0.0}
                for l in range(m.layers)]
        write_table(run_dir / "analysis_layers.csv", rows)
        (run_dir / "meta.json").write_text(json.dumps({
            "system": {"model": "llama-3.1-8b", "gpu": "b200", "batch": 4, "stacks": 4,
                       "analysis_batch": 1, "selection": "static", "kv_format": "bf16"},
        }))
        out_hbf = tmp_path / "out_hbf"
        res_hbf = sys_main([str(run_dir), "--attach", "hbf_only", "--weights", "hbf", "--strict-hbm-fit",
                            "--output", str(out_hbf)])
        assert math.isfinite(res_hbf.steps[0]["tpot_hbf_est_ns"])
        meta_out = json.loads((out_hbf / "meta.json").read_text())
        assert meta_out["system"]["weights"] == "hbf"
        assert meta_out["system"]["hbf_fits_hbm"] is True



class TestWeightLifetimeAndRefresh:
    def _closed_workload(self, name, *, concurrency=1, input_n=1024, output_n=128):
        from hbf.frontend.trace.requests import load_workload
        return load_workload(
            "long32k",
            concurrency=concurrency,
            input=f"fixed:{input_n}",
            output=f"fixed:{output_n}",
            seed=1,
        )

    def test_default_hbm_lifetime_unchanged(self):
        from hbf.ext.system.clock import Clock
        from hbf.ext.system.evaluate import SystemOptions
        from hbf.ext.system.gpu import load_gpu
        from hbf.lifetime.geometry import Device, geometry_for
        from hbf.lifetime.sim import SimOptions, simulate

        m = load_model("llama-3.1-8b")
        g = load_gpu("b200")
        geo, _ = geometry_for(m, "bf16")
        w = self._closed_workload("tiny", concurrency=2, input_n=1024, output_n=128)
        dev = Device(banks=1024, pages_per_block=256, capacity_gib=512.0)
        clk = Clock(m, g, geo, SystemOptions(weights="hbm"))
        sim = simulate(geo, clk, w, dev, SimOptions(hours=0.05, warmup_h=0.0, x=1e5, weights="hbm"), model=m, gpu=g)
        assert "weights" not in sim.result
        assert "weight_segments" not in sim.result

    def test_analytic_weight_refresh_rate_zero_kv_writes(self):
        """R14.6: with weights on HBF and zero KV writes, refresh interval matches X / (ppb * steps/s)."""
        from hbf.lifetime.clock import ConstantClock
        from hbf.lifetime.geometry import DAY, Device, geometry_for
        from hbf.lifetime.sim import SimOptions, simulate

        m = load_model("llama-3.1-8b")
        geo, _ = geometry_for(m, "bf16")
        # policy='hbm_decode' + input=1 (< tpp=16) writes 0 KV pages to HBF.
        w = self._closed_workload("weights_only", concurrency=1, input_n=1, output_n=500_000)
        # 50 steps/s (20 ms/step), X = 1e5, ppb = 256 -> analytic interval = 1e5 / (256 * 50) = 7.8125 s.
        dev = Device(banks=1024, pages_per_block=256, capacity_gib=512.0)
        clk = ConstantClock(tpot_ns=20_000_000.0, layers=m.layers)
        sim = simulate(
            geo, clk, w, dev,
            SimOptions(
                policy="hbm_decode", hours=0.25, warmup_h=0.0, x=1e5,
                retention_s=0.0, m5="off", share=0.1,  # sparse KV share=0.1 must NOT scale dense weight reads!
                weights="hbf",
            ),
            model=m,
        )
        res = sim.result
        assert res["kv_write_gb_s"] == 0.0
        assert res["weight_segments"] > 0
        # Analytic expected refresh rate per full weight segment: steps/s * ppb / X.
        steps_per_s = 50.0
        expected_interval_s = 1e5 / (256 * steps_per_s)  # 7.8125 s
        span_s = res["measured_h"] * 3600.0
        # Total weight pages across all weight segments divided by segment pages = effective full segments.
        eff_segs = sim.weight_pages_total / sim.P
        expected_refreshes_pages = eff_segs * (span_s / expected_interval_s) * sim.P
        actual_refresh_pages = res["weight_refresh_gb_s"] * 1e9 * span_s / dev.page_bytes
        rel_err = abs(actual_refresh_pages - expected_refreshes_pages) / expected_refreshes_pages
        assert rel_err < 0.02

        # Device-wide avg_pec_per_day should also match (eff_segs / S) * DAY / expected_interval_s.
        expected_dev_pec_day = (eff_segs / sim.S) * (DAY / expected_interval_s)
        assert abs(res["avg_pec_per_day"] - expected_dev_pec_day) / expected_dev_pec_day < 0.03

    def test_flint_fig14_sanity_check(self):
        """R14.6: FLINT params (X=1e6, ppb=1024, 50 tok/s) match Fig. 14 lifetime order of magnitude."""
        from hbf.lifetime.clock import ConstantClock
        from hbf.lifetime.geometry import DAY, Device, geometry_for
        from hbf.lifetime.sim import SimOptions, simulate

        m = load_model("llama-3.1-70b")
        geo, _ = geometry_for(m, "bf16")
        w = self._closed_workload("flint_check", concurrency=1, input_n=1, output_n=500_000)
        # FLINT: 8 stacks × 512 GiB = 4 TiB, 512 planes/stack, ppb=1024 (2 GiB/segment), X=1e6, 50 steps/s.
        dev = Device(banks=512, pages_per_block=1024, capacity_gib=512.0, dies=16, banks_per_die=32, host_channels=16)
        clk = ConstantClock(tpot_ns=20_000_000.0, layers=m.layers)  # 50 steps/s
        sim = simulate(
            geo, clk, w, dev,
            SimOptions(
                policy="hbm_decode", hours=0.5, warmup_h=0.0, x=1e6,
                retention_s=0.0, m5="off", stacks=8, weights="hbf",
            ),
            model=m,
        )
        res = sim.result
        # Analytic period = 1e6 / (1024 * 50) = 19.53125 s -> 4423.68 refreshes/day per full weight block
        # -> dedicated block life at 1e5 P/E = 22.6 days (FLINT Fig. 14: 29-day geomean, 7-33 day hot range).
        expected_block_pec_day = DAY / (1e6 / (1024 * 50.0))
        # Account for fractional tail segment (~8.8 segs -> 9 segs -> ~0.95x average across weight_segs_count).
        w_pec_day = res["weight_avg_pec_per_day"]
        assert 0.85 * expected_block_pec_day < w_pec_day < 1.05 * expected_block_pec_day
        days_at_1e5 = 1e5 / w_pec_day
        assert 15.0 < days_at_1e5 < 35.0  # matches FLINT Fig. 14 order of magnitude (~22.6 days vs 29 days)

    @pytest.mark.parametrize("policy", ("packed", "dedicated"))
    def test_weights_and_kv_never_share_segments(self, policy):
        """R14.4: resident weight segments and KV segments stay strictly segregated across refreshes."""
        from hbf.lifetime.clock import ConstantClock
        from hbf.lifetime.geometry import Device, geometry_for
        from hbf.lifetime.sim import SimOptions, simulate
        from hbf.lifetime.sim.options import WEIGHT

        m = load_model("llama-3.1-8b")
        geo, _ = geometry_for(m, "bf16")
        w = self._closed_workload("mixed", concurrency=4, input_n=2048, output_n=512)
        dev = Device(banks=1024, pages_per_block=256, capacity_gib=128.0)
        clk = ConstantClock(tpot_ns=20_000_000.0, layers=m.layers)
        sim = simulate(
            geo, clk, w, dev,
            SimOptions(policy=policy, hours=0.1, warmup_h=0.0, x=1e5, retention_s=0.0, m5="off", weights="hbf"),
            model=m,
        )
        assert sim.result["weight_refresh_events_rd"] > 0
        # Check occupancy rows: NO segment may contain both WEIGHT and non-WEIGHT live rows!
        n = sim.c_count
        valid = sim.c_v[:n]
        w_segs = set(sim.c_s[:n][valid & (sim.e_kind[sim.c_e[:n]] == WEIGHT)].tolist())
        kv_segs = set(sim.c_s[:n][valid & (sim.e_kind[sim.c_e[:n]] != WEIGHT)].tolist())
        assert w_segs
        assert w_segs.isdisjoint(kv_segs)
        assert len(w_segs) == sim.weight_segs_count
        for s in w_segs:
            assert sim.is_weight_seg[s]
        for s in kv_segs:
            assert not sim.is_weight_seg[s]

    def test_weight_capacity_error_in_simulator(self):
        from hbf.lifetime.clock import ConstantClock
        from hbf.lifetime.geometry import Device, geometry_for
        from hbf.lifetime.sim import CapacityError, SimOptions, simulate

        m = load_model("llama-3.1-70b")  # ~141 GB
        geo, _ = geometry_for(m, "bf16")
        w = self._closed_workload("tiny", concurrency=1, input_n=1024, output_n=64)
        dev = Device(banks=1024, pages_per_block=256, capacity_gib=64.0)  # < 141 GB
        clk = ConstantClock(tpot_ns=20_000_000.0, layers=m.layers)
        with pytest.raises(CapacityError, match="Resident HBF weights"):
            simulate(geo, clk, w, dev, SimOptions(hours=0.01, warmup_h=0.0, weights="hbf"), model=m)

    @pytest.mark.parametrize("stack_policy", ("striped", "per_request"))
    def test_multistack_weights_on_hbf(self, stack_policy):
        from hbf.ext.system.clock import Clock
        from hbf.ext.system.evaluate import SystemOptions
        from hbf.ext.system.gpu import load_gpu
        from hbf.lifetime.geometry import Device, geometry_for
        from hbf.lifetime.sim import SimOptions, simulate

        m = load_model("llama-3.1-8b")
        g = load_gpu("b200")
        geo, _ = geometry_for(m, "bf16")
        w = self._closed_workload("ms", concurrency=4, input_n=1024, output_n=256)
        dev = Device(banks=1024, pages_per_block=256, capacity_gib=128.0)
        clk = Clock(m, g, geo, SystemOptions(weights="hbf"), stacks=2)
        sim = simulate(
            geo, clk, w, dev,
            SimOptions(hours=0.05, warmup_h=0.0, x=1e5, retention_s=0.0, stacks=2,
                       stack_policy=stack_policy, weights="hbf"),
            model=m, gpu=g,
        )
        assert sim.result["weights"] == "hbf"
        assert sim.result["weight_segments"] >= 2
        assert sim.result["weight_refresh_events_rd"] > 0
        assert sim.result["hbm_fits"] is True

    def test_lifetime_cli_weights_hbf(self, tmp_path):
        from hbf.lifetime.cli import main as lifetime_main

        out = tmp_path / "run_w"
        lifetime_main([
            "--model", "llama-3.1-8b",
            "--workload", "chat",
            "--weights", "hbf",
            "--hours", "0.02",
            "--warmup-h", "0",
            "--rd-threshold", "1e5",
            "--no-calibrate",
            "--output", str(out),
        ])
        assert (out / "endurance_summary.csv").is_file()
        report_txt = (out / "report.md").read_text(encoding="utf-8")
        assert "权重放置 `hbf`" in report_txt
        assert "权重放置为 `hbf`" in report_txt


class TestMainCommandOptionWiring:
    """Verify shared cli_option wiring across system, lifetime, run, and sweep."""

    def test_shared_cli_options_registered_across_entries(self):
        from hbf.cli import build_run_parser
        from hbf.ext.system.evaluate import SystemOptions
        from hbf.frontend.weights import WeightOptions
        from hbf.lifetime.cli import build_parser as build_lifetime_parser
        from hbf.run import _lifetime_key_map, _run_key_map

        run_flags = {opt for a in build_run_parser()._actions for opt in a.option_strings}
        lt_flags = {opt for a in build_lifetime_parser()._actions for opt in a.option_strings}
        expected = {
            "--weights", "--weight-hbf-frac", "--weight-hbf-layers",
            "--overlap", "--kv-consume", "--timing",
            "--aic-framework", "--aic-version", "--aic-tables-dir",
            "--attach", "--hbm-stacks", "--base-die-sram-mib",
            "--shared-link-gb-s", "--strict-hbm-fit",
        }
        assert expected <= run_flags
        assert expected <= lt_flags
        run_km = _run_key_map()
        lt_km = _lifetime_key_map()
        for key in ("ext.system.weights", "ext.system.attach", "ext.system.hbm_stacks",
                    "ext.system.base_die_sram_mib", "ext.system.timing",
                    "ext.system.aic_framework", "ext.system.aic_version",
                    "ext.system.aic_tables_dir", "ext.system.strict_hbm_fit"):
            assert key in run_km and key in lt_km
        # WeightOptions and SystemOptions carry the single cli_option definitions.
        from hbf.config_options import _definitions
        assert {f.name for f, _, _ in _definitions(WeightOptions)} == {
            "weights", "weight_hbf_frac", "weight_hbf_layers",
        }
        assert {"attach", "hbm_stacks", "base_die_sram_mib", "timing",
                "aic_framework", "aic_version", "aic_tables_dir", "strict_hbm_fit"} <= {
            f.name for f, _, _ in _definitions(SystemOptions)
        }

    def test_lifetime_cli_packaging_and_aic_prefill(self, tmp_path, monkeypatch):
        import csv
        import json
        from hbf.lifetime.cli import main as lifetime_main
        from hbf.registry import REGISTRY

        # 1. replace + hbf_only + --set ext.system.* via lifetime CLI
        out_rep = tmp_path / "lt_replace"
        lifetime_main([
            "--set", "ext.system.attach=replace",
            "--set", "ext.system.hbm_stacks=4",
            "--set", "ext.system.weights=hbf",
            "--model", "llama-3.1-8b", "--workload", "chat",
            "--stacks", "4", "--hours", "0.02", "--warmup-h", "0",
            "--rd-threshold", "1e6", "--no-calibrate", "--output", str(out_rep),
        ])
        meta_rep = json.loads((out_rep / "meta.json").read_text())
        assert meta_rep["options"]["attach"] == "replace"
        assert meta_rep["options"]["hbm_stacks"] == 4
        assert meta_rep["options"]["weights"] == "hbf"
        cfg_rep = json.loads((out_rep / "config.json").read_text())
        assert cfg_rep["ext"]["system"]["attach"] == "replace"

        out_only = tmp_path / "lt_hbf_only"
        lifetime_main([
            "--model", "llama-3.1-8b", "--workload", "chat",
            "--attach", "hbf_only", "--base-die-sram-mib", "128",
            "--weights", "hbf", "--stacks", "2", "--hours", "0.02", "--warmup-h", "0",
            "--rd-threshold", "1e6", "--no-calibrate", "--output", str(out_only),
        ])
        rows_only = list(csv.DictReader((out_only / "endurance_summary.csv").open()))
        assert rows_only[0]["hbm_fits"] == "True"

        # 2. timing=aic invokes registered gpu_aic prefill rate on colocated prefill
        calls = []
        orig_aic = REGISTRY.prefill_rates["gpu_aic"]

        def spy_aic(model, gpu, tokens, **kwargs):
            calls.append((model.name, gpu.name, int(tokens), kwargs))
            return orig_aic(model, gpu, tokens, **kwargs)

        monkeypatch.setitem(REGISTRY.prefill_rates, "gpu_aic", spy_aic)
        out_aic = tmp_path / "lt_aic"
        lifetime_main([
            "--model", "llama-3.1-8b", "--workload", "chat",
            "--prefill", "colocated", "--timing", "aic",
            "--hours", "0.02", "--warmup-h", "0", "--rd-threshold", "1e6",
            "--no-calibrate", "--output", str(out_aic),
        ])
        assert len(calls) > 0, "Expected timing=aic colocated prefill to call registered gpu_aic"
        meta_aic = json.loads((out_aic / "meta.json").read_text())
        assert meta_aic["options"]["timing"] == "aic"

    def test_run_cli_weights_rounds_and_system_no_double_count(self, tmp_path):
        import csv
        import json
        from dataclasses import asdict
        from hbf.cli import main as hbf_main
        from hbf.ext.system.evaluate import main as sys_main

        tiny = _small_dense_model(layers=4, hidden=1024, q_heads=8, kv_heads=4,
                                  head_dim=128, intermediate=2048, vocab=4096)
        model_json = tmp_path / "tiny.json"
        model_json.write_text(json.dumps(asdict(tiny)))

        out_hbm = tmp_path / "run_hbm"
        hbf_main([
            "run", "--analysis-only", "--topology", "ocp-8ch",
            "--model", str(model_json), "--gpu", "b200",
            "--context", "256", "--batch", "1", "--stacks", "2",
            "--output", str(out_hbm),
        ])
        out_hbf = tmp_path / "run_hbf"
        hbf_main([
            "run", "--analysis-only", "--topology", "ocp-8ch",
            "--model", str(model_json), "--gpu", "b200",
            "--context", "256", "--batch", "1", "--stacks", "2",
            "--weights", "hbf", "--output", str(out_hbf),
        ])

        addr = json.loads((out_hbf / "addr.json").read_text())
        assert "weights" in addr and addr["weights"]["mode"] == "hbf"
        assert len(addr["resident"]) >= 2  # KV resident + disjoint weight resident

        meta_hbf = json.loads((out_hbf / "meta.json").read_text())
        assert meta_hbf["system"]["weights_in_trace"] is True
        assert meta_hbf["weights"]["mode"] == "hbf"

        steps_hbm = list(csv.DictReader((out_hbm / "analysis_steps.csv").open()))
        steps_hbf = list(csv.DictReader((out_hbf / "analysis_steps.csv").open()))
        assert int(steps_hbf[0]["pages"]) > int(steps_hbm[0]["pages"])
        assert float(steps_hbf[0]["bound_ns"]) > float(steps_hbm[0]["bound_ns"])

        # Re-evaluating with `hbf system` preserves weights_in_trace (no double counting)
        # and keeps HBM baseline TPOT invariant.
        sys_hbm_orig = list(csv.DictReader((out_hbm / "system_steps.csv").open()))[0]
        sys_hbf_orig = list(csv.DictReader((out_hbf / "system_steps.csv").open()))[0]
        assert float(sys_hbf_orig["tpot_hbm_ns"]) == pytest.approx(float(sys_hbm_orig["tpot_hbm_ns"]), rel=1e-9)

        re_out = tmp_path / "re_sys"
        sys_main([str(out_hbf), "--model", str(model_json), "--output", str(re_out)])
        sys_hbf_re = list(csv.DictReader((re_out / "system_steps.csv").open()))[0]
        assert float(sys_hbf_re["tpot_hbf_bound_ns"]) == pytest.approx(float(sys_hbf_orig["tpot_hbf_bound_ns"]), rel=1e-9)

        # Analytical weights=hbf on KV-only trace should closely match traced weights=hbf.
        an_out = tmp_path / "an_sys"
        sys_main([str(out_hbm), "--model", str(model_json), "--weights", "hbf", "--output", str(an_out)])
        sys_an = list(csv.DictReader((an_out / "system_steps.csv").open()))[0]
        assert float(sys_hbf_orig["hbf_read_bound_ns"]) > float(sys_hbm_orig["hbf_read_bound_ns"])
        assert float(sys_an["hbf_read_bound_ns"]) > float(sys_hbm_orig["hbf_read_bound_ns"])

        # Built-in preset with weights=split works end-to-end with `hbf system RUN_DIR` (no extra flags).
        out_split = tmp_path / "run_split"
        hbf_main([
            "run", "--analysis-only", "--topology", "ocp",
            "--model", "llama-3.1-8b", "--gpu", "b200",
            "--context", "256", "--batch", "1",
            "--weights", "split", "--weight-hbf-layers", "2",
            "--output", str(out_split),
        ])
        re_split = tmp_path / "re_split"
        sys_main([str(out_split), "--output", str(re_split)])
        s1 = list(csv.DictReader((out_split / "system_steps.csv").open()))[0]
        s2 = list(csv.DictReader((re_split / "system_steps.csv").open()))[0]
        assert float(s1["tpot_hbf_bound_ns"]) == pytest.approx(float(s2["tpot_hbf_bound_ns"]), rel=1e-9)

    def test_run_cli_weights_mqsim_and_sweep(self, tmp_path, binary):
        import csv
        import json
        from dataclasses import asdict
        from hbf.cli import main as hbf_main
        from hbf.sweep import main as sweep_main

        tiny = _small_dense_model(layers=2, hidden=128, q_heads=4, kv_heads=2,
                                  head_dim=32, intermediate=256, vocab=256)
        model_json = tmp_path / "tiny_mq.json"
        model_json.write_text(json.dumps(asdict(tiny)))

        out_mq = tmp_path / "run_mq"
        hbf_main([
            "run", "--topology", "ocp-8ch", "--blocks-per-plane", "16", "--pages-per-block", "16",
            "--model", str(model_json), "--gpu", "b200",
            "--context", "64", "--weights", "hbf", "--output", str(out_mq),
        ])
        mq_steps = list(csv.DictReader((out_mq / "steps.csv").open()))
        rd_steps = list(csv.DictReader((out_mq / "analysis_steps.csv").open()))
        step0_mq = next(r for r in mq_steps if int(r["step"]) == 0)
        assert int(step0_mq["read_pages"]) == int(rd_steps[0]["pages"])

        # Sweep config with weights & ext.system.attach
        grid = tmp_path / "grid.json"
        grid.write_text(json.dumps({
            "tool": "analysis",
            "base": {"topology": "ocp-8ch", "model": str(model_json), "gpu": "b200", "context": 64},
            "vary": {"ext.system.weights": ["hbm", "hbf"]},
        }))
        out_sw = tmp_path / "sweep_out"
        sweep_main([str(grid), "--output", str(out_sw), "--jobs", "1"])
        sw_rows = list(csv.DictReader((out_sw / "summary.csv").open()))
        assert len(sw_rows) == 2
        pages_by_w = {r["ext.system.weights"]: int(r["pages"]) for r in sw_rows}
        assert pages_by_w["hbf"] > pages_by_w["hbm"]








def test_serial_stream_waits_for_both_analytical_weight_phases():
    from hbf.ext.system.evaluate import SystemOptions, evaluate
    from hbf.ext.system.gpu import load_gpu

    model = _small_dense_model(layers=2, hidden=256, q_heads=4, kv_heads=2, head_dim=64, intermediate=512, vocab=1024)
    gpu = load_gpu("b200")
    data = [{"step": 0, "layer": layer, "est_ns": 4000, "bound_ns": 3000, "burst_bytes": 4096,
             "attended_tokens": 0, "attended_elements": 10**10} for layer in range(model.layers)]
    result = evaluate(data, model, gpu, SystemOptions(weights="split", weight_hbf_layers=1),
                      {"batch": 1, "selection": "static"})
    layer = result.layers[0]
    assert layer["attn_ns"] > layer["hbf_kv_read_est_ns"] == 4000
    assert layer["hbf_pre_read_est_ns"] > 0 and layer["hbf_post_read_est_ns"] > 0
    assert layer["wait_est_ns"] == pytest.approx(layer["hbf_pre_read_est_ns"] + layer["hbf_post_read_est_ns"])
    assert result.layers[1]["wait_est_ns"] == 0
    assert result.steps[0]["tpot_hbf_est_ns"] == pytest.approx(result.steps[0]["gpu_ns"] + layer["wait_est_ns"])


def test_subpage_weight_phases_each_need_a_full_round():
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.evaluate import SystemOptions, evaluate
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.geometry import geometry_for

    m = _small_dense_model(layers=1, hidden=16, q_heads=2, kv_heads=1, head_dim=8, intermediate=16, vocab=32)
    gpu = load_gpu("b200")
    options = SystemOptions(weights="split", weight_hbf_layers=1)
    split = resolve_weight_split(m, "split", weight_hbf_layers=1)
    assert split.layer_hbf_pre_bytes == (1024,) and split.layer_hbf_post_bytes == (2048,)
    data = [{"step": 0, "layer": 0, "est_ns": 0, "bound_ns": 0, "burst_bytes": 0, "attended_tokens": 0}]
    setup = {"batch": 1, "selection": "static", "hbf_read_ns": 4096, "hbf_layer_ns": 0, "hbf_round_ns": 4096}
    layer, = evaluate(data, m, gpu, options, setup).layers
    for phase in ("pre", "post"):
        assert layer[f"hbf_{phase}_read_bound_ns"] == layer[f"hbf_{phase}_read_est_ns"] == 4096
    geo, _ = geometry_for(m, "bf16")
    step = Clock(m, gpu, geo, options, read_ns=4096, layer_ns=0, round_ns=4096).step([16], hbm_tokens=[16])
    assert (step.rounds, step.read_pages, step.h_ns) == (2, 2, 8192)


def test_legacy_weight_page_padding_does_not_create_kv_traffic(tmp_path):
    import json
    from dataclasses import asdict
    from hbf.ext.system.evaluate import SystemOptions, evaluate, main
    from hbf.ext.system.gpu import load_gpu
    from hbf.frontend.addrtrace import make_meta, page_chunk, write_trace
    from hbf.util import write_table

    m = _small_dense_model(layers=1, hidden=16, q_heads=2, kv_heads=1, head_dim=8, intermediate=16, vocab=32)
    gpu = load_gpu("b200")
    options = SystemOptions(weights="split", weight_hbf_layers=1, kv_consume="staged")
    meta = {"batch": 5, "analysis_batch": 3, "stacks": 2, "selection": "static", "weights_in_trace": True}
    row = {"group": 1, "step": 0, "layer": 0, "est_ns": 5000, "bound_ns": 4096,
           "burst_bytes": 4096, "attended_tokens": 0}
    approx = evaluate([row], m, gpu, options, meta)
    assert approx.context["weight_traffic_approximate"]
    assert approx.steps[0]["hbm_staging_write_bytes"] == 4096
    assert approx.layers[0]["hbm_staging_write_kv_bytes"] == 0
    cfg = load_cfg("ocp", stacks=2)
    write_trace(tmp_path, make_meta(cfg), [page_chunk(cfg, 0, 0, np.array([0]), "R", "weight")])
    write_table(tmp_path / "analysis_layers.csv", [row])
    (tmp_path / "meta.json").write_text(json.dumps({"system": meta | asdict(options) | {
        "model_spec": asdict(m), "gpu_spec": asdict(gpu),
    }}))
    recovered = main([str(tmp_path)])
    assert not recovered.context["weight_traffic_approximate"]
    assert recovered.steps[0]["hbm_staging_write_bytes"] == 4096


def test_shared_prefix_is_staged_once_and_consumed_per_request():
    from hbf.ext.system.clock import Clock
    from hbf.ext.system.evaluate import SystemOptions, evaluate
    from hbf.ext.system.gpu import load_gpu
    from hbf.lifetime.clock import ReadPlacement
    from hbf.lifetime.geometry import geometry_for

    m = _small_dense_model(layers=1)
    gpu = load_gpu("b200")
    geo, _ = geometry_for(m, "bf16")
    options = SystemOptions(kv_consume="staged")
    clock = Clock(m, gpu, geo, options, stacks=2)
    ctx = np.array([16, 16])
    logical = geo.demand(ctx)["burst_bytes"]
    physical = logical / 2
    placement = ReadPlacement(np.array([[2, 0]]), np.array([2]), 2,
                              np.array([[physical, 0]]), np.array([physical]))
    placed = clock.step(ctx, stack_policy="per_request", req_stacks=[0, 1], read_placement=placement)
    plain = clock.step(ctx, stack_policy="per_request", req_stacks=[0, 1])
    assert placed.rounds == plain.rounds
    assert plain.tpot_ns - placed.tpot_ns == pytest.approx(physical / gpu.bandwidth * 1e9)
    demand = geo.demand(ctx)
    row, = evaluate([demand | {"step": 0, "layer": 0, "est_ns": 4096, "bound_ns": 4096,
                               "kv_link_bytes": logical, "kv_staging_bytes": physical}],
                    m, gpu, options, {"batch": 2, "stacks": 2, "analysis_batch": 2, "all_stacks": True}).layers
    assert row["hbm_staging_read_bytes"] == logical
    assert row["hbm_staging_write_kv_bytes"] == physical


def test_shared_link_floor_with_weights_in_trace_scales_kv_by_batch_share():
    """F1: with weights in the trace, the shared-link floor counts KV x (B / ceil(B/N)) plus the layer's
    total weight bytes, as without weights in the trace; B = 30 on N = 4 stacks is the uneven case."""
    from hbf.ext.system.evaluate import SystemOptions, evaluate
    from hbf.ext.system.gpu import load_gpu

    m = _small_dense_model(layers=4, hidden=1024, q_heads=8, kv_heads=4, head_dim=128, intermediate=2048, vocab=4096)
    split = resolve_weight_split(m, "hbf")
    batch, stacks, link_gb_s, kv_bytes = 30, 4, 50.0, 1_000_000
    analysis_batch = -(-batch // stacks)
    rows = [{"step": 0, "layer": layer, "est_ns": 1.0, "bound_ns": 1.0,
             "burst_bytes": kv_bytes + split.layer_hbf_bytes[layer] / stacks, "hbm_bytes": 0,
             "attended_tokens": analysis_batch * m.kv_heads * 256, "dequant_ops": 0}
            for layer in range(m.layers)]
    meta = {"batch": batch, "stacks": stacks, "analysis_batch": analysis_batch, "selection": "static",
            "kv_format": "bf16", "weights_in_trace": True}
    result = evaluate(rows, m, load_gpu("b200"), SystemOptions(weights="hbf", shared_link_gb_s=link_gb_s), meta)
    scale = batch / analysis_batch
    for layer, row in enumerate(result.layers):
        expected = (kv_bytes * scale + split.layer_hbf_bytes[layer]) / link_gb_s
        assert row["hbf_bound_ns"] == pytest.approx(expected)


def test_system_cli_rerun_in_place_reads_back_its_own_meta(tmp_path):
    """F5: hbf system writes meta.json back into the run directory; a later hbf system on that
    directory must read the same options back (no derived values under option names)."""
    import json
    from hbf.ext.system.evaluate import main as sys_main
    from hbf.util import write_table

    m = load_model("llama-3.1-8b")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [{"group": 1, "step": 0, "layer": l, "est_ns": 20000.0, "bound_ns": 16000.0,
             "burst_bytes": 1_000_000, "hbm_bytes": 0, "attended_tokens": 2048, "dequant_ops": 0.0}
            for l in range(m.layers)]
    write_table(run_dir / "analysis_layers.csv", rows)
    (run_dir / "meta.json").write_text(json.dumps({
        "system": {"model": "llama-3.1-8b", "gpu": "b200", "batch": 4, "stacks": 4,
                   "analysis_batch": 1, "selection": "static", "kv_format": "bf16"},
    }))
    first = sys_main([str(run_dir), "--weights", "hbf"])
    again = sys_main([str(run_dir)])  # used to fail: weight_hbf_frac 1.0 read back as an option
    assert again.steps == first.steps
    sys_main([str(run_dir), "--gpu", "h200"])  # used to fail too
    sram = sys_main([str(run_dir), "--attach", "hbf_only", "--base-die-sram-mib", "32"])
    sram_again = sys_main([str(run_dir)])
    assert sram_again.context["base_die_sram_mib"] == sram.context["base_die_sram_mib"] == 32 * 4
