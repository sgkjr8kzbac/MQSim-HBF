"""Tests for AIConfigurator lookup-table GPU timing (R13: hbf.ext.system.aic)."""
import csv
import json
import math
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hbf.ext.system import (
    Clock,
    SystemOptions,
    aic_prefill_tok_s,
    clear_aic_cache,
    default_tables_dir,
    evaluate,
    load_aic_tables,
    load_gpu,
    main,
    prefill_tok_s,
)
from hbf.lifetime.geometry import geometry_for
from hbf.models import load_model
from hbf.registry import REGISTRY

REAL_TABLES = default_tables_dir()

LLAMA8 = load_model("llama-3.1-8b")
LLAMA70 = load_model("llama-3.1-70b")
B200 = load_gpu("b200")
META = {"batch": 8, "stacks": 1, "selection": "static", "kv_format": "bf16", "attention_dense": True}


def _make_rows(layers=32, *, est_ns=200_000, bound_ns=150_000, burst_bytes=8 * 8 * 8192 * 256,
               hbm_bytes=0, attended_tokens=8 * 8 * 8192, dequant_ops=0.0):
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


def _build_synthetic_tables(root: Path, *, gen_attn_scale: float = 1.0, gemm_util: float = 0.5) -> Path:
    """Create a minimal synthetic AIC table directory (manifest.json + npz files) with no pyarrow."""
    tdir = root / "tables"
    entry_dir = tdir / "b200_sxm" / "vllm" / "0.24.0"
    entry_dir.mkdir(parents=True, exist_ok=True)

    hw = {
        "mem_bw": 7.7e12,
        "bfloat16_tc_flops": 2.25e15,
        "fp8_tc_flops": 4.5e15,
        "sm_version": 100,
    }

    # GEMM grid: m in [1, 8, 64, 1024, 4096], (n, k) sites covering Llama-3.1-8B shapes + off-grid transfer.
    ms_grid = [1, 8, 64, 1024, 4096]
    nk_sites = [
        (4096, 4096),
        (6144, 4096),
        (16384, 4096),
        (51200, 4096),
        (65536, 4096),
        (4096, 12288),
        (4096, 16384),
    ]
    g_dt, g_m, g_n, g_k, g_lat = [], [], [], [], []
    for dt_id, (bpe, flops) in enumerate([(2.0, hw["bfloat16_tc_flops"]), (1.0, hw["fp8_tc_flops"])]):
        for n, k in nk_sites:
            for m in ms_grid:
                sol = max(2.0 * m * n * k / flops, bpe * (m * n + m * k + n * k) / hw["mem_bw"]) * 1000.0
                g_dt.append(dt_id)
                g_m.append(m)
                g_n.append(n)
                g_k.append(k)
                g_lat.append(sol / gemm_util)

    np.savez_compressed(
        entry_dir / "gemm.npz",
        dtype_names=np.array(["bfloat16", "fp8"], dtype=str),
        dtype_id=np.array(g_dt, dtype=np.int8),
        m=np.array(g_m, dtype=np.int32),
        n=np.array(g_n, dtype=np.int32),
        k=np.array(g_k, dtype=np.int32),
        latency_ms=np.array(g_lat, dtype=np.float64),
    )

    # Context attention grid: quadratic in isl so sqrt-axis interpolation is exact.
    c_lane, c_kv, c_fmha, c_nh, c_nkv, c_hd, c_win, c_isl, c_b, c_lat = [], [], [], [], [], [], [], [], [], []
    for kv_id, kv_bpe in enumerate([2.0, 1.0]):
        for isl in (512, 2048, 8192):
            for b in (1, 4):
                # Quadratic scaling: lat = 1e-7 * b * isl^2 * (kv_bpe / 2) + 0.05 (above SOL)
                lat = 0.05 + 2e-8 * b * (isl ** 2) * (kv_bpe / 2.0)
                c_lane.append(0)
                c_kv.append(kv_id)
                c_fmha.append(0)
                c_nh.append(32)
                c_nkv.append(8)
                c_hd.append(128)
                c_win.append(0)
                c_isl.append(isl)
                c_b.append(b)
                c_lat.append(lat)

    np.savez_compressed(
        entry_dir / "context_attention.npz",
        lane_names=np.array(["vllm_flashinfer_trtllmprefill"], dtype=str),
        lane_id=np.array(c_lane, dtype=np.int8),
        kv_dtype_names=np.array(["bfloat16", "fp8"], dtype=str),
        kv_dtype_id=np.array(c_kv, dtype=np.int8),
        fmha_dtype_names=np.array(["bfloat16"], dtype=str),
        fmha_dtype_id=np.array(c_fmha, dtype=np.int8),
        num_heads=np.array(c_nh, dtype=np.int32),
        num_kv_heads=np.array(c_nkv, dtype=np.int32),
        head_dim=np.array(c_hd, dtype=np.int32),
        window_size=np.array(c_win, dtype=np.int32),
        isl=np.array(c_isl, dtype=np.int32),
        batch_size=np.array(c_b, dtype=np.int32),
        latency_ms=np.array(c_lat, dtype=np.float64),
    )

    # Generation attention grid: step = seq - 1, linear in batch and seq_len.
    d_lane, d_kv, d_fmha, d_nh, d_nkv, d_hd, d_win, d_step, d_b, d_lat = [], [], [], [], [], [], [], [], [], []
    for kv_id, kv_bpe in enumerate([2.0, 1.0]):
        for b in (1, 8, 64):
            for seq in (1024, 4096, 8192, 32768):
                kv_bytes = b * 2 * 8 * (seq - 1) * 128 * kv_bpe
                lat = max(kv_bytes / (hw["mem_bw"] * 0.5) * 1000.0, 0.02) * gen_attn_scale
                d_lane.append(0)
                d_kv.append(kv_id)
                d_fmha.append(0)
                d_nh.append(32)
                d_nkv.append(8)
                d_hd.append(128)
                d_win.append(0)
                d_step.append(seq - 1)
                d_b.append(b)
                d_lat.append(lat)

    np.savez_compressed(
        entry_dir / "generation_attention.npz",
        lane_names=np.array(["vllm_flashinfer_trtllmdecode"], dtype=str),
        lane_id=np.array(d_lane, dtype=np.int8),
        kv_dtype_names=np.array(["bfloat16", "fp8"], dtype=str),
        kv_dtype_id=np.array(d_kv, dtype=np.int8),
        fmha_dtype_names=np.array(["bfloat16"], dtype=str),
        fmha_dtype_id=np.array(d_fmha, dtype=np.int8),
        num_heads=np.array(d_nh, dtype=np.int32),
        num_kv_heads=np.array(d_nkv, dtype=np.int32),
        head_dim=np.array(d_hd, dtype=np.int32),
        window_size=np.array(d_win, dtype=np.int32),
        step=np.array(d_step, dtype=np.int32),
        batch_size=np.array(d_b, dtype=np.int32),
        latency_ms=np.array(d_lat, dtype=np.float64),
    )

    # Comm table
    np.savez_compressed(
        entry_dir / "comm.npz",
        custom_backend_names=np.array(["vllm_graph"], dtype=str),
        custom_backend_id=np.array([0, 0, 0], dtype=np.int8),
        custom_num_gpus=np.array([8, 8, 8], dtype=np.int32),
        custom_message_size=np.array([1024, 16384, 262144], dtype=np.int64),
        custom_latency_ms=np.array([0.01, 0.02, 0.08], dtype=np.float64),
        nccl_op_names=np.array(["all_reduce"], dtype=str),
        nccl_op_id=np.array([0, 0], dtype=np.int8),
        nccl_dtype_names=np.array(["half"], dtype=str),
        nccl_dtype_id=np.array([0, 0], dtype=np.int8),
        nccl_num_gpus=np.array([8, 8], dtype=np.int32),
        nccl_message_size=np.array([1024, 65536], dtype=np.int64),
        nccl_latency_ms=np.array([0.015, 0.06], dtype=np.float64),
    )

    manifest = {
        "schema_version": 1,
        "commit": "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39",
        "short_commit": "6cd6f9686ab7",
        "license": "Apache-2.0",
        "default_framework": "vllm",
        "default_version": "0.24.0",
        "gpu_aliases": {"b200": "b200_sxm", "b200_sxm": "b200_sxm"},
        "entries": {
            "b200_sxm/vllm/0.24.0": {
                "gpu": "b200_sxm",
                "framework": "vllm",
                "version": "0.24.0",
                "hardware": hw,
                "tables": {
                    "gemm": {"path": "b200_sxm/vllm/0.24.0/gemm.npz"},
                    "context_attention": {"path": "b200_sxm/vllm/0.24.0/context_attention.npz"},
                    "generation_attention": {"path": "b200_sxm/vllm/0.24.0/generation_attention.npz"},
                    "comm": {"path": "b200_sxm/vllm/0.24.0/comm.npz"},
                },
            }
        },
    }
    (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    clear_aic_cache()
    return tdir


def test_dense_aic_comparison_uses_attention_tables_when_supported(tmp_path, monkeypatch):
    from scripts import r13_aic_compare as compare

    for key, values in {"MODELS": (LLAMA8.name,), "FORMATS": ("bf16", "kivi2"),
                        "CONTEXTS": (8192,), "BATCHES": (8,), "OVERLAPS": ("serial",)}.items():
        monkeypatch.setattr(compare, key, values)
    bf16, kivi = compare.run_compare(tmp_path / "results.csv", aic_tables_dir=_build_synthetic_tables(tmp_path))
    assert bf16["read_unit"] == kivi["read_unit"] == "page"
    assert "generation_attention" not in bf16["aic_fallbacks"]
    assert "kv_format='kivi2' unsupported" in kivi["aic_fallbacks"]


def test_dense_attention_table_selection_for_page_reads(tmp_path):
    opts = SystemOptions(timing="aic", aic_tables_dir=_build_synthetic_tables(tmp_path))
    meta = META | {"read_unit": "page"}
    bf16 = evaluate(_make_rows(), LLAMA8, B200, opts, meta).context
    kivi = evaluate(_make_rows(), LLAMA8, B200, opts, meta | {"kv_format": "kivi2"}).context
    assert bf16["read_unit"] == kivi["read_unit"] == "page"
    assert not any("generation_attention" in reason for reason in bf16["aic_fallbacks"])
    assert any("kv_format='kivi2' unsupported" in reason for reason in kivi["aic_fallbacks"])


def test_synthetic_table_loading_and_interpolation_accuracy(tmp_path):
    """Constant-util synthetic GEMM recovers exact SOL/util on off-grid shapes & frontier LM head."""
    tdir = _build_synthetic_tables(tmp_path, gemm_util=0.5)
    tables = load_aic_tables("b200", tables_dir=tdir)
    assert tables is not None
    assert tables.commit == "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
    assert tables.framework == "vllm" and tables.version == "0.24.0"

    hw = tables.hardware
    # Exact site, off-grid gate_up (28672, 4096), off-grid down (4096, 14336), frontier lm_head (128256, 4096).
    for m, n, k in [(1, 4096, 4096), (32, 28672, 4096), (16, 4096, 14336), (8, 128256, 4096), (8192, 6144, 4096)]:
        got = tables.query_gemm_ms(m, n, k, dtype="bfloat16")
        sol = max(2.0 * m * n * k / hw["bfloat16_tc_flops"],
                  2.0 * (m * n + m * k + n * k) / hw["mem_bw"]) * 1000.0
        assert got == pytest.approx(sol / 0.5, rel=1e-6)

    # Monotonicity in m, isl, seq_len, batch, and comm message size.
    gemm_curve = [tables.query_gemm_ms(m, 28672, 4096) for m in (1, 8, 64, 512, 4096, 16384)]
    assert gemm_curve == sorted(gemm_curve) and gemm_curve[-1] > gemm_curve[0]

    ctx_curve = [tables.query_context_attention_ms(32, 8, 128, s, 1, include_fused_ops=False)
                 for s in (512, 1024, 2048, 4096, 8192, 16384)]
    assert ctx_curve == sorted(ctx_curve) and ctx_curve[-1] > ctx_curve[0]

    gen_curve = [tables.query_generation_attention_ms(32, 8, 128, s, 8)
                 for s in (1024, 2048, 8192, 16384, 65536)]
    assert gen_curve == sorted(gen_curve) and gen_curve[-1] > gen_curve[0]

    # Comm interpolation (custom all_reduce and NCCL)
    c_mid = tables.query_comm_ms("all_reduce", 8, 4096, backend="custom")
    assert 0.01 < c_mid < 0.02
    assert tables.query_comm_ms("all_reduce", 8, 8192, backend="nccl") == pytest.approx(
        math.sqrt(0.015 * 0.06), rel=1e-6
    )


def test_gemm_cache_reuses_interpolation_and_respects_table_hardware(tmp_path, monkeypatch):
    tables = load_aic_tables("b200", tables_dir=_build_synthetic_tables(tmp_path / "original"))
    other = load_aic_tables("b200", tables_dir=_build_synthetic_tables(tmp_path / "other", gemm_util=0.25))
    index = tables._load_gemm()["bfloat16"]
    curve = index._eval_curve
    calls = []

    def count_curve(*args, **kwargs):
        calls.append(1)
        return curve(*args, **kwargs)

    monkeypatch.setattr(index, "_eval_curve", count_curve)
    off_grid = (32, 28672, 4096)
    baseline = tables.query_gemm_ms(*off_grid)
    assert baseline is not None
    first_count = len(calls)
    assert first_count > 0
    assert tables.query_gemm_ms(*off_grid, hbm_bw_scale=0.5) == pytest.approx(2 * baseline)
    assert tables.query_gemm_ms(*off_grid) == baseline
    assert len(calls) == first_count
    assert other.commit == tables.commit
    assert other.query_gemm_ms(*off_grid) == pytest.approx(2 * baseline)
    restored = pickle.loads(pickle.dumps(other))
    assert restored.query_gemm_ms(*off_grid) == other.query_gemm_ms(*off_grid)

    with monkeypatch.context() as hardware:
        hardware.setitem(tables.hardware, "mem_bw", 1e9)
        assert tables.query_gemm_ms(*off_grid) != baseline
        bandwidth_count = len(calls)
        assert bandwidth_count > first_count
        hardware.setitem(tables.hardware, "bfloat16_tc_flops", 1e7)
        assert tables.query_gemm_ms(*off_grid) is not None
        assert len(calls) > bandwidth_count

    restored_count = len(calls)
    assert tables.query_gemm_ms(*off_grid) == baseline
    assert len(calls) == restored_count


def test_hbf_decode_attention_never_uses_generation_table(tmp_path):
    """Critical R13 rule: generation_attention table affects ONLY tpot_hbm_ns, NEVER HBF TPOT or attn_ns."""
    tdir_1x = _build_synthetic_tables(tmp_path / "run1", gen_attn_scale=1.0)
    tdir_5x = _build_synthetic_tables(tmp_path / "run5", gen_attn_scale=5.0)
    rows = _make_rows()

    for overlap in ("serial", "prefetch:1", "ideal"):
        res_1x = evaluate(rows, LLAMA8, B200, SystemOptions(overlap=overlap, timing="aic", aic_tables_dir=tdir_1x), META)
        res_5x = evaluate(rows, LLAMA8, B200, SystemOptions(overlap=overlap, timing="aic", aic_tables_dir=tdir_5x), META)

        s1, s5 = res_1x.steps[0], res_5x.steps[0]
        # HBF TPOT, bound TPOT, and HBF GPU compute MUST be bit-identical regardless of generation_attention table.
        assert s1["tpot_hbf_est_ns"] == s5["tpot_hbf_est_ns"]
        assert s1["tpot_hbf_bound_ns"] == s5["tpot_hbf_bound_ns"]
        assert s1["gpu_ns"] == s5["gpu_ns"]
        for l1, l5 in zip(res_1x.layers, res_5x.layers):
            assert l1["attn_ns"] == l5["attn_ns"]
            assert l1["attn_staged_ns"] == l5["attn_staged_ns"]
            assert l1["attn_compute_ns"] == l5["attn_compute_ns"]
            assert l5["hbm_layer_ns"] > l1["hbm_layer_ns"]
        # HBM baseline TPOT MUST increase when generation_attention table is scaled 5x.
        assert s5["tpot_hbm_ns"] > s1["tpot_hbm_ns"]
        mix1 = res_1x.context["gpu_timing_sources"][0]
        mix5 = res_5x.context["gpu_timing_sources"][0]
        assert mix1["hybrid"] == mix5["hybrid"]
        assert mix5["hbm"]["aic_ns"] > mix1["hbm"]["aic_ns"]
        assert mix5["hbm"]["analytic_ns"] == mix1["hbm"]["analytic_ns"]
        assert sum(mix5["hybrid"].values()) == pytest.approx(s5["gpu_ns"])
        assert sum(mix5["hbm"].values()) == pytest.approx(s5["tpot_hbm_ns"])


@pytest.mark.parametrize("selection,dense", [("static", True), ("static", False), ("dynamic", True)])
def test_hbm_only_attention_matches_reference_and_sparse_uses_roofline(tmp_path, selection, dense):
    tdir = _build_synthetic_tables(tmp_path, gen_attn_scale=5.0)
    opts = SystemOptions(timing="aic", aic_tables_dir=tdir)
    rows = [row | {"est_ns": 0, "bound_ns": 0, "hbm_bytes": row["burst_bytes"], "burst_bytes": 0}
            for row in _make_rows()]
    meta = META | {"attention_dense": dense, "selection": selection}
    result = evaluate(rows, LLAMA8, B200, opts, meta)
    assert result.steps[0]["tpot_hbf_est_ns"] == pytest.approx(result.steps[0]["tpot_hbm_ns"])
    sources = result.context["gpu_timing_sources"][0]
    assert sources["hybrid"] == pytest.approx(sources["hbm"])
    roofline = evaluate(rows, LLAMA8, B200, SystemOptions(), meta)
    if dense and selection == "static":
        assert result.layers[0]["attn_ns"] != roofline.layers[0]["attn_ns"]
    else:
        assert result.layers[0]["attn_ns"] == roofline.layers[0]["attn_ns"]
        assert any("sparse" in reason for reason in result.context["aic_fallbacks"])


def test_prefill_aic_rate_and_fallback(tmp_path):
    """gpu_aic prefill rate uses GEMM + context_attention tables and falls back to roofline when missing."""
    tdir = _build_synthetic_tables(tmp_path)
    rate_aic = aic_prefill_tok_s(LLAMA8, B200, 4096, tables_dir=tdir)
    rate_roof = prefill_tok_s(LLAMA8, B200, 4096)
    assert rate_aic > 0 and rate_aic != rate_roof

    # Missing tables dir -> falls back cleanly to roofline.
    rate_fb = aic_prefill_tok_s(LLAMA8, B200, 4096, tables_dir=tmp_path / "missing")
    assert rate_fb == rate_roof

    # Registered in core registry under "gpu_aic".
    assert REGISTRY.get_prefill_rate("gpu_aic") is aic_prefill_tok_s


def test_out_of_coverage_fallbacks_and_metadata(tmp_path):
    """Out-of-coverage GPU/format/model gracefully falls back to roofline and records metadata."""
    tdir = _build_synthetic_tables(tmp_path)
    rows = _make_rows()

    # 1. Missing tables dir -> full fallback to roofline (exact match with timing="roofline").
    roof = evaluate(rows, LLAMA8, B200, SystemOptions(), META)
    miss = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tmp_path / "nope"), META)
    assert miss.steps == roof.steps
    assert miss.context["timing"] == "aic"
    assert miss.context["aic_commit"] is None
    assert len(miss.context["aic_fallbacks"]) >= 1
    assert "gpu_timing_sources" not in roof.context
    mix = miss.context["gpu_timing_sources"][0]
    assert mix["hybrid"]["aic_ns"] == mix["hbm"]["aic_ns"] == 0.0
    assert mix["hybrid"]["analytic_ns"] == pytest.approx(roof.steps[0]["gpu_ns"])
    assert mix["hbm"]["analytic_ns"] == pytest.approx(roof.steps[0]["tpot_hbm_ns"])

    # 2. Unsupported kv_format="kivi2": linear layers STILL use AIC GEMM, HBM decode attn falls back to roofline.
    kivi_meta = META | {"kv_format": "kivi2"}
    res_kivi = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir), kivi_meta)
    res_bf16 = evaluate(rows, LLAMA8, B200, SystemOptions(timing="aic", aic_tables_dir=tdir), META)
    assert res_kivi.context["pre_ns"] == res_bf16.context["pre_ns"]  # GEMM still from AIC
    assert res_kivi.context["aic_commit"] == "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
    assert any("kivi2" in fb for fb in res_kivi.context["aic_fallbacks"])
    # HBM layer falls back to pre + attn_staged_ns + post
    assert res_kivi.layers[0]["hbm_layer_ns"] == pytest.approx(
        res_kivi.layers[0]["pre_ns"] + res_kivi.layers[0]["attn_staged_ns"] + res_kivi.layers[0]["post_ns"]
    )
    kivi_mix = res_kivi.context["gpu_timing_sources"][0]
    bf16_mix = res_bf16.context["gpu_timing_sources"][0]
    assert 0 < kivi_mix["hbm"]["aic_ns"] < bf16_mix["hbm"]["aic_ns"]
    assert kivi_mix["hbm"]["analytic_ns"] > bf16_mix["hbm"]["analytic_ns"]

    # 3. Invalid timing value raises ValueError.
    with pytest.raises(ValueError, match="timing"):
        SystemOptions(timing="invalid")


def test_timing_sources_track_hbf_resident_weights_and_fixed_overhead(tmp_path):
    tdir = _build_synthetic_tables(tmp_path)
    gpu = replace(B200, layer_overhead_ns=750)
    opts = SystemOptions(timing="aic", aic_tables_dir=tdir, weights="split", weight_hbf_layers=2)
    result = evaluate(_make_rows(dequant_ops=10_000), LLAMA8, gpu, opts, META | {"kv_format": "kivi2"})
    mixes = result.context["gpu_timing_sources"][0]
    assert 0 < mixes["hybrid"]["aic_ns"] < mixes["hbm"]["aic_ns"]
    for name, key in (("hybrid", "gpu_ns"), ("hbm", "tpot_hbm_ns")):
        assert mixes[name]["fixed_ns"] == LLAMA8.layers * 750
        assert sum(mixes[name].values()) == pytest.approx(result.steps[0][key])


def test_cli_records_aic_meta_and_preserves_roofline(tmp_path, monkeypatch):
    """evaluate.main --timing aic records aic_commit/framework/version in meta.json; roofline is byte-identical."""
    tdir = _build_synthetic_tables(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cols = ["group", "step", "layer", "pages", "rounds", "est_ns", "bound_ns", "burst_bytes", "hbm_bytes",
            "attended_tokens", "dequant_ops"]
    with (run_dir / "analysis_layers.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for layer in range(32):
            w.writerow([1, 0, layer, 2048, 2, 120_000, 100_000, 8 * 8 * 8192 * 256, 0, 8 * 8 * 8192, 0.0])
    orig_meta = {
        "shape": {"layers": 32, "kv_heads": 64, "head_dim": 128, "context": 8192},
        "system": {
            "model": "llama-3.1-8b", "gpu": "b200", "batch": 8, "analysis_batch": 8, "stacks": 1,
            "selection": "static", "kv_format": "bf16",
        },
    }
    orig_meta_text = json.dumps(orig_meta)
    (run_dir / "meta.json").write_text(orig_meta_text)

    # Default roofline run must NOT alter meta.json.
    out_roof = tmp_path / "out-roof"
    res_roof = main([str(run_dir), "--output", str(out_roof)])
    assert "timing" not in res_roof.context
    assert (run_dir / "meta.json").read_text() == orig_meta_text
    assert not (out_roof / "meta.json").exists()

    # AIC run records commit, framework, version in context, report, and output meta.json.
    out_aic = tmp_path / "out-aic"
    monkeypatch.chdir(tmp_path)
    aic_args = ["--timing", "aic", "--aic-tables-dir", str(tdir.relative_to(tmp_path))]
    res_aic = main([str(run_dir), *aic_args, "--output", str(out_aic)])
    assert res_aic.context["timing"] == "aic"
    assert res_aic.context["aic_commit"] == "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
    assert res_aic.context["aic_framework"] == "vllm"
    assert res_aic.context["aic_version"] == "0.24.0"
    saved_meta = json.loads((out_aic / "meta.json").read_text())
    assert saved_meta["system"]["timing"] == "aic"
    assert saved_meta["system"]["aic_commit"] == "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
    assert saved_meta["system"]["aic_framework"] == "vllm"
    assert saved_meta["system"]["aic_version"] == "0.24.0"
    assert saved_meta["system"]["aic_tables_dir"] == str(tdir)
    report = (out_aic / "system_report.md").read_text()
    assert "6cd6f9686ab7" in report
    assert "## GPU 计时来源" in report

    main([str(run_dir), *aic_args])
    monkeypatch.chdir(run_dir)
    monkeypatch.setenv("HBF_AIC_TABLES_DIR", str(tmp_path / "missing"))
    replayed = main([str(run_dir)])
    assert replayed.steps == res_aic.steps
    assert replayed.context["aic_commit"] == res_aic.context["aic_commit"]


def test_run_aic_replay_requires_explicit_source_change(tmp_path, monkeypatch, capsys):
    from hbf.cli import main as hbf_main

    run_dir = tmp_path / "run"
    tables_dir = tmp_path / "tables"
    monkeypatch.setenv("HBF_AIC_TABLES_DIR", str(tables_dir))
    hbf_main(["run", "--backend", "rounds", "--model", LLAMA8.name, "--context", "256",
              "--timing", "aic", "--output", str(run_dir)])
    meta_path, steps_path = run_dir / "meta.json", run_dir / "system_steps.csv"
    fallback = json.loads(meta_path.read_text())["system"]
    assert fallback["aic_commit"] is None and fallback["aic_tables_sha256"] is None
    assert fallback["aic_tables_dir"] == str(tables_dir)
    assert any("tables unavailable" in reason for reason in fallback["aic_fallbacks"])

    def assert_rejected():
        previous = meta_path.read_bytes(), steps_path.read_bytes()
        with pytest.raises(SystemExit, match="2"):
            main([str(run_dir)])
        assert "AIConfigurator timing source changed" in capsys.readouterr().err
        assert (meta_path.read_bytes(), steps_path.read_bytes()) == previous

    _build_synthetic_tables(tmp_path)
    assert_rejected()  # Previously the run used roofline fallback.
    evaluated = main([str(run_dir), "--timing", "aic"])
    saved = json.loads(meta_path.read_text())["system"]
    assert saved["aic_commit"] == evaluated.context["aic_commit"]
    assert saved["aic_gpu"] == "b200_sxm"
    assert len(saved["aic_tables_sha256"]) == 64
    assert main([str(run_dir)]).steps == evaluated.steps

    _build_synthetic_tables(tmp_path, gemm_util=0.25)
    assert_rejected()  # Same commit and path, different measured values.
    changed = main([str(run_dir), "--aic-tables-dir", str(tables_dir)])
    assert changed.context["aic_commit"] == evaluated.context["aic_commit"]
    assert changed.context["aic_tables_sha256"] != saved["aic_tables_sha256"]
    assert changed.steps != evaluated.steps

    tables_dir.rename(tmp_path / "unavailable")
    assert_rejected()
    assert main([str(run_dir), "--timing", "roofline"]).steps != changed.steps


def test_clock_with_aic_options(tmp_path):
    """Clock with SystemOptions(timing='aic') describes AIC metadata and computes AIC TPOT."""
    tdir = _build_synthetic_tables(tmp_path)
    geo, _ = geometry_for(LLAMA8, "bf16")
    opts = SystemOptions(timing="aic", aic_tables_dir=tdir)
    clk = Clock(LLAMA8, B200, geo, options=opts, stacks=1)
    desc = clk.describe()
    assert desc["timing"] == "aic"
    assert desc["aic_commit"] == "6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
    assert desc["aic_framework"] == "vllm" and desc["aic_version"] == "0.24.0"
    st = clk.step([8192, 8192])
    assert st is not None and st.tpot_ns > 0 and st.hbm_tpot_ns > 0


@pytest.mark.skipif(not (REAL_TABLES / "manifest.json").is_file(), reason="AIC tables not fetched in .build/")
def test_real_extracted_tables_integration():
    """Integration check against fetched .build/aiconfigurator/tables/ (zero pyarrow required)."""
    for gpu_name in ("b200", "h100-sxm", "h200"):
        tables = load_aic_tables(gpu_name)
        assert tables is not None
        # B200 small GEMM (1, 4096, 4096) measured ~9.7 us vs roofline ~5.2 us.
        lat_ms = tables.query_gemm_ms(1, 4096, 4096, dtype="bfloat16")
        assert lat_ms is not None and lat_ms > 0
        if gpu_name == "b200":
            assert 0.008 < lat_ms < 0.012
            # Off-grid Llama-3.1-8B gate_up (28672, 4096) and down (4096, 14336)
            assert 0.030 < tables.query_gemm_ms(1, 28672, 4096, dtype="bfloat16") < 0.055
            assert 0.015 < tables.query_gemm_ms(1, 4096, 14336, dtype="bfloat16") < 0.035

    # End-to-end evaluate on B200 for Llama-3.1-8B & 70B.
    for model in (LLAMA8, LLAMA70):
        rows = _make_rows(layers=model.layers)
        res = evaluate(rows, model, B200, SystemOptions(timing="aic"), META)
        assert res.context["aic_fallbacks"] == []
        assert res.steps[0]["tpot_hbf_est_ns"] > 0 and res.steps[0]["tpot_hbm_ns"] > 0
        assert aic_prefill_tok_s(model, B200, 4096) > 0


@pytest.mark.parametrize("data_dir", ["tests/fixtures", "evidence"])
def test_validation_csv_meets_5pct_threshold(data_dir):
    """Every point must match aiconfigurator-core==0.12.0 within 5%."""
    path = Path(__file__).resolve().parents[1] / data_dir / "r13-aic-validation.csv"
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 100
    ops = {r["op"] for r in rows}
    assert {"gemm", "context_attention", "generation_attention"} <= ops
    max_err = max(float(r["rel_err_pct"]) for r in rows)
    assert max_err <= 5.0, f"Max validation error {max_err:.3f}% exceeds 5.0%"
