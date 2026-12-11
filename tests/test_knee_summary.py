"""Unit and integration tests for R17 scripts/knee_summary.py."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from hbf.sweep import sweep
from scripts.knee_summary import format_markdown, main as knee_main, summarize_knee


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
