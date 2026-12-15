"""Unit and integration tests for R17 scripts/knee_summary.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from hbf.sweep import sweep
from scripts.knee_summary import format_markdown, main as knee_main, summarize_knee


@pytest.mark.parametrize("strict", [True, False])
def test_strict_and_reporting_modes_keep_capacity_rejections(tmp_path, strict):
    model = dict(name="one-layer", layers=1, hidden=256, q_heads=2, kv_heads=1,
                 head_dim=128, intermediate=512, vocab=1024)
    gpu = dict(name="cap-probe", tensor_flops=1e15, vector_ops=1e14,
               hbm_bytes_s=1e12, hbm_capacity=2335392)
    grid = {"base": dict(model=model, gpu=gpu, context=16, strict_hbm_fit=strict),
            "vary": {"batch": [1, 64]}}
    out = tmp_path / "out"
    good, bad = sweep(grid, out, keep=False)
    assert good["status"] == "ok" and bad["hbm_fits_hbf"] is False
    assert (bad["status"] == "ok") == (not strict)
    _, [row] = summarize_knee(out, 100)
    assert row["knee_status"] == "knee" and row["knee_batch"] == 1
    assert row["tested_batches"] == "1,64"
    assert row["hbm_infeasible_batches"] == "64" and not row["failed_batches"]


def test_legacy_rejections_and_incomplete_seeds(tmp_path):
    (tmp_path / "summary.csv").write_text(
        "run,batch,seed,status,tpot_hbf_est_ns,tokens_per_s_hbf\n"
        "a,1,1,ok,10000000,200\n"
        "b,2,1,ok,10000000,200\n"
        "c,2,2,infeasible: HBM capacity exceeded,,\n"
        "d,4,1,ok,10000000,400\n"
        "e,4,2,error: other,,\n"
        "f,8,1,ok,nan,0\n")
    _, [row] = summarize_knee(tmp_path, 50)
    assert row["knee_batch"] == 1 and row["throughput_tok_s"] == 100
    assert row["knee_status"] == "incomplete"
    assert row["hbm_infeasible_batches"] == "2" and row["failed_batches"] == "4,8"


@pytest.mark.parametrize("options", [
    {"weights": "hbf", "stacks": 4},
    {"weights": "split", "weight_hbf_layers": 1, "read_unit": "wanted", "stacks": 4},
    {"kv_spec": "cla:share=2,reuse=hbm"},
])
def test_weight_traffic_and_resident_kv_in_kept_compact_and_legacy_runs(tmp_path, options):
    model = dict(name="tiny", layers=2, hidden=256, q_heads=4, kv_heads=2, head_dim=64,
                 intermediate=512, vocab=1000)
    grid = {"base": dict(model=model, context=128, **options), "vary": {"batch": [1, 5]}}
    out = tmp_path / "out"
    points = sweep(grid, out)
    sweep(grid, tmp_path / "compact", keep=False)
    expected = summarize_knee(out, 100)
    assert summarize_knee(tmp_path / "compact", 100) == expected
    for point in points:
        assert point["status"] == "ok"
        meta_path = out / "runs" / point["run"] / "meta.json"
        meta = json.loads(meta_path.read_text())
        weights = meta.get("weights")
        # KV is per request. Decode weights span all stacks exactly once, excluding embeddings.
        kv = point["batch"] * 128 * 2 * 64 * 2 * 2 * (1 if "kv_spec" in options else 2)
        w = (weights["total_pages"] - weights["embed_pages"]) * 4096 if weights else 0
        assert point["kv_bytes"] == point["hbf_kv_transfer_bytes"] == kv
        assert point["hbf_weight_transfer_bytes"] == w
        assert point["hbf_read_bytes"] == kv + w
        meta["system"].pop("hbf_kv_resident_bytes")
        meta_path.write_text(json.dumps(meta))
    # Simulate the prior summary format with the retained layout config.
    summary = out / "summary.csv"
    with summary.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["hbf_read_bytes"] = row.pop("hbf_kv_transfer_bytes")
        row.pop("hbf_weight_transfer_bytes")
        if "kv_spec" in options:
            row["kv_bytes"] = "0"
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert summarize_knee(out, 100) == expected
    (tmp_path / "compact" / "summary.csv").write_bytes(summary.read_bytes())
    _, [incomplete] = summarize_knee(tmp_path / "compact", 100)
    assert incomplete["kv_gib" if "kv_spec" in options else "hbf_bw_util"] is None


def test_knee_summary_handwritten_csv(tmp_path):
    """R17.2: unit test with a hand-written summary.csv covering knee, all_meet, none_meet, and multi-seed."""
    # 1 stack = 512 GiB, 1024 GB/s; 4096 B pages.
    # Group A (bf16, 32K): B=1 (10 ms), B=4 (40 ms), B=8 (80 ms) -> at SLO=50 ms, B*=4 (knee).
    # Group B (kivi2, 32K): B=1 (5 ms), B=4 (12 ms), B=8 (22 ms) -> at SLO=50 ms, B*=8 (all_meet, no extrapolation).
    # Group C (bf16, 128K): B=1 (60 ms), B=4 (200 ms) -> at SLO=50 ms, B*=None (none_meet).
    csv_path = tmp_path / "summary.csv"
    rows = [
        # index, run, format, context, batch, seed, status, pages, tpot_hbf_est_ns, tokens_per_s_hbf
        {"index": 0, "run": "0-a", "format": "bf16", "context": 32768, "batch": 1, "seed": 1, "status": "ok",
         "pages": 100000, "tpot_hbf_est_ns": 10e6, "tokens_per_s_hbf": 100.0},
        {"index": 1, "run": "1-a", "format": "bf16", "context": 32768, "batch": 4, "seed": 1, "status": "ok",
         "pages": 400000, "tpot_hbf_est_ns": 38e6, "tokens_per_s_hbf": 105.26},
        # Second seed for B=4 -> average tpot_hbf_est_ns = 40 ms, pages = 400000
        {"index": 2, "run": "2-a", "format": "bf16", "context": 32768, "batch": 4, "seed": 2, "status": "ok",
         "pages": 400000, "tpot_hbf_est_ns": 42e6, "tokens_per_s_hbf": 95.24},
        {"index": 3, "run": "3-a", "format": "bf16", "context": 32768, "batch": 8, "seed": 1, "status": "ok",
         "pages": 800000, "tpot_hbf_est_ns": 80e6, "tokens_per_s_hbf": 100.0},
        # Group B: all_meet
        {"index": 4, "run": "4-b", "format": "kivi2", "context": 32768, "batch": 1, "seed": 1, "status": "ok",
         "pages": 25000, "tpot_hbf_est_ns": 5e6, "tokens_per_s_hbf": 200.0},
        {"index": 5, "run": "5-b", "format": "kivi2", "context": 32768, "batch": 4, "seed": 1, "status": "ok",
         "pages": 100000, "tpot_hbf_est_ns": 12e6, "tokens_per_s_hbf": 333.33},
        {"index": 6, "run": "6-b", "format": "kivi2", "context": 32768, "batch": 8, "seed": 1, "status": "ok",
         "pages": 200000, "tpot_hbf_est_ns": 22e6, "tokens_per_s_hbf": 363.64},
        # Group C: none_meet + an infeasible point ignored
        {"index": 7, "run": "7-c", "format": "bf16", "context": 131072, "batch": 1, "seed": 1, "status": "ok",
         "pages": 400000, "tpot_hbf_est_ns": 60e6, "tokens_per_s_hbf": 16.67},
        {"index": 8, "run": "8-c", "format": "bf16", "context": 131072, "batch": 4, "seed": 1, "status": "ok",
         "pages": 1600000, "tpot_hbf_est_ns": 200e6, "tokens_per_s_hbf": 20.0},
        {"index": 9, "run": "9-c", "format": "bf16", "context": 131072, "batch": 16, "seed": 1,
         "status": "infeasible: exceeds capacity", "pages": "", "tpot_hbf_est_ns": "", "tokens_per_s_hbf": ""},
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    group_cols, out = summarize_knee(tmp_path, slo_ms=50.0)
    assert group_cols == ["format", "context"]
    assert len(out) == 3

    by_group = {(r["format"], r["context"]): r for r in out}

    # Group A: knee at B*=4
    a = by_group[("bf16", "32768")]
    assert a["knee_status"] == "knee"
    assert a["knee_batch"] == 4
    assert a["tpot_ms"] == pytest.approx(40.0)
    assert a["throughput_tok_s"] == pytest.approx(100.25)
    exp_kv_gib = 400_000 * 4096 / (1024 ** 3)
    assert a["kv_gib"] == pytest.approx(exp_kv_gib, rel=1e-4)
    assert a["capacity_util"] == pytest.approx(exp_kv_gib / 512.0, rel=1e-4)
    exp_bw_util = (400_000 * 4096) / (40e6 * 1024.0)
    assert a["hbf_bw_util"] == pytest.approx(exp_bw_util, rel=1e-4)

    # Group B: all_meet at B*=8 (no extrapolation)
    b = by_group[("kivi2", "32768")]
    assert b["knee_status"] == "all_meet"
    assert b["knee_batch"] == 8
    assert b["tpot_ms"] == pytest.approx(22.0)

    # Group C: none_meet -> B*=None
    c = by_group[("bf16", "131072")]
    assert c["knee_status"] == "none_meet"
    assert c["knee_batch"] is None
    assert c["tpot_ms"] is None

    md = format_markdown(group_cols, out)
    assert ">=8 (all_meet)" in md
    assert "— (none_meet)" in md

    # --slo is required
    with pytest.raises(SystemExit):
        knee_main([str(tmp_path)])


def test_knee_summary_on_real_small_sweep(tmp_path):
    """R17.2: run an actual 3-point hbf sweep grid and summarize with scripts/knee_summary.py."""
    sweep_dir = tmp_path / "sweep"
    grid = {
        "tool": "analysis",
        "base": {
            "topology": "ocp",
            "model": "llama-3.1-8b",
            "gpu": "b200",
            "stacks": 4,
            "context": 8192,
            "blocks_per_plane": 64,
        },
        "vary": {
            "batch": [4, 16, 64],
        },
    }
    sweep(grid, sweep_dir, jobs=1, keep=True, skip_access=True)

    out_csv = tmp_path / "knee.csv"
    knee_main([str(sweep_dir), "--slo", "15", "--output", str(out_csv)])
    assert out_csv.is_file()
    with out_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["knee_status"] == "knee"
    assert int(row["knee_batch"]) == 16
    assert float(row["tpot_ms"]) <= 15.0
    assert float(row["throughput_tok_s"]) > 0
    assert float(row["kv_gib"]) > 0
    # 4 stacks x (1024 planes x 64 blocks x 256 pages x 4096 B = 64 GiB/stack) = 256 GiB total
    assert float(row["hbf_capacity_gib"]) == pytest.approx(256.0)
    assert 0 < float(row["capacity_util"]) < 1.0
    assert 0 < float(row["hbf_bw_util"]) <= 1.0


def test_knee_summary_keeps_sparse_footprint_and_topology_with_no_keep(tmp_path):
    grid = {
        "base": {
            "topology": "ocp-8ch", "model": "llama-3.1-8b", "gpu": "b200",
            "context": 1024, "mode": "uniform_pages", "fraction": 0.25,
        },
        "vary": {"batch": [1]},
    }
    kept = tmp_path / "kept"
    compact = tmp_path / "compact"
    sweep(grid, kept)
    sweep(grid, compact, keep=False)
    assert summarize_knee(kept, 50) == summarize_knee(compact, 50)
    _, [row] = summarize_knee(compact, 50)
    assert row["kv_gib"] == 0.125
    assert row["hbf_capacity_gib"] == 256
    assert row["hbf_bw_util"] == pytest.approx(0.024763, abs=1e-5)


def test_knee_summary_excludes_hybrid_hbm_overflow(tmp_path):
    grid = {
        "base": {
            "model": "llama-3.1-70b", "gpu": "b200", "attach": "replace",
            "hbm_stacks": 4, "stacks": 4, "context": 256,
        },
        "vary": {"batch": [4]},
    }
    sweep_dir = tmp_path / "sweep"
    [point] = sweep(grid, sweep_dir)
    assert point["status"] == "ok"
    assert point["hbm_fits"] and point["hbm_fits_hbf"] is False
    assert point["tpot_hbf_est_ns"] < 100e6
    _, [row] = summarize_knee(sweep_dir, 100)
    assert row["knee_status"] == "none_meet"
    assert row["knee_batch"] is None
    assert row["hbm_infeasible_batches"] == "4"


def test_knee_reports_incomplete_coverage_without_meeting_point(tmp_path):
    (tmp_path / "summary.csv").write_text(
        "index,run,batch,seed,status,tpot_hbf_est_ns\n1,r1,1,1,ok,120000000\n2,r2,2,1,error,\n")
    cols, rows = summarize_knee(tmp_path, 100)
    assert rows[0]["knee_status"] == "none_meet"
    assert rows[0]["coverage_complete"] is False
    assert "incomplete" in format_markdown(cols, rows)
