"""Tests for R14: model weights on HBF (split, deterministic striping, timing, lifetime, capacity)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from hbf.backends.rounds.analysis import analyze_trace
from hbf.device.address import block_ids, place, split_stacks
from hbf.device.config import load as load_cfg
from hbf.frontend.addrtrace import AddressTrace, TraceValidator, iter_trace, trace_for_stack, validate
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.frontend.weights import (
    WeightLayout,
    attach_weights,
    resolve_weight_split,
    validate_weight_options,
    weight_chunks,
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
        assert comb_steps[0]["pages"] == kv_steps[0]["pages"] + wl.total_pages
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
        assert step0_mq["read_pages"] > wl.total_pages
        rel_err = abs(step0_rd["est_batches_ns"] - step0_mq["mqsim_ns"]) / step0_mq["mqsim_ns"]
        assert rel_err < 0.15

