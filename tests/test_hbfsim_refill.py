"""HBFSim host submission: completion-driven refill against the per-sub-batch fence."""
from __future__ import annotations

import json

import numpy as np
import pytest

from hbf.backends.hbfsim.build import PIN
from hbf.backends.hbfsim.convert import hbfsim_geometry
from hbf.backends.hbfsim.parse import parse_block_counts
from hbf.backends.hbfsim.run import resolve_submit, simulate_trace
from hbf.cli import build_run_parser, configure, resolve_backend
from hbf.device.config import ROOT, load
from hbf.frontend.addrtrace import AddressTrace, make_meta, page_chunk
from hbf.run import config_to_run_argv, summarize_check


@pytest.fixture(scope="module")
def binary():
    path = ROOT / ".build" / "hbfsim" / PIN[:12] / "build" / "hbfsim"
    if not path.is_file():
        pytest.skip("HBFSim binary is not built (run scripts/hbfsim_build.sh)")
    return path


def _small(batch_pages=2048, **overrides):
    return load("ocp", blocks_per_plane=8, pages_per_block=8, batch_pages=batch_pages, **overrides)


def _run(cfg, binary, directory, chunks, resident, **kwargs):
    trace = AddressTrace(make_meta(cfg, resident=(resident,)), list(chunks))
    return simulate_trace(cfg, trace, directory, binary=binary, die_blocking=True,
                          initial_free_blocks_erased=True, **kwargs)


# ---------------------------------------------------------------------------
# Binary-free
# ---------------------------------------------------------------------------


def test_resolve_submit_defaults_and_validation():
    one = hbfsim_geometry(_small())
    assert resolve_submit(one, "refill", None, None) == ("refill", 2048, 256)  # two pages per plane
    four = hbfsim_geometry(load("ocp-16x64", stacks=4, stack_interleave="page"))
    assert resolve_submit(four, "refill", None, None) == ("refill", 8192, 1024)
    assert resolve_submit(four, "refill", 4096, None) == ("refill", 4096, 512)
    assert resolve_submit(four, "fence", None, None) == ("fence", None, None)
    with pytest.raises(ValueError, match="submit must be"):
        resolve_submit(one, "sliding", None, None)
    with pytest.raises(ValueError, match="only to submit='refill'"):
        resolve_submit(one, "fence", 1024, None)
    with pytest.raises(ValueError, match="inflight_pages"):
        resolve_submit(one, "refill", 0, None)
    with pytest.raises(ValueError, match="refill_pages"):
        resolve_submit(one, "refill", 1024, 2048)


def test_cli_submit_flags_and_config_mapping():
    parser = build_run_parser()
    args = parser.parse_args(["--backend", "hbfsim", "--layers", "1", "--context", "512"])
    assert configure(args)["hbfsim_submit"] == "refill"
    args = parser.parse_args(["--backend", "hbfsim", "--hbfsim-submit", "fence", "--layers", "1", "--context", "512"])
    assert configure(args)["hbfsim_submit"] == "fence"
    with pytest.raises(ValueError, match="require --backend hbfsim"):
        resolve_backend(parser.parse_args(["--backend", "mqsim", "--hbfsim-submit", "fence"]))
    with pytest.raises(ValueError, match="require --backend hbfsim"):
        resolve_backend(parser.parse_args(["--analysis-only", "--hbfsim-inflight-pages", "64"]))
    with pytest.raises(ValueError, match="apply only to --hbfsim-submit refill"):
        resolve_backend(parser.parse_args(["--backend", "hbfsim", "--hbfsim-submit", "fence",
                                           "--hbfsim-refill-pages", "8"]))
    argv = config_to_run_argv({"backend": {"name": "hbfsim", "hbfsim_submit": "refill",
                                           "hbfsim_inflight_pages": 512, "hbfsim_refill_pages": 64}})
    parsed = parser.parse_args(argv)
    assert (parsed.hbfsim_submit, parsed.hbfsim_inflight_pages, parsed.hbfsim_refill_pages) == ("refill", 512, 64)


def test_summarize_check_reference_follows_submit(tmp_path):
    (tmp_path / "analysis_steps.csv").write_text(
        "group,step,pages,est_batches_ns,est_ns,bound_ns\n1,0,16,1300,1100,1000\n", encoding="utf-8")
    (tmp_path / "steps.csv").write_text("step,read_pages,hbfsim_ns\n0,16,1000\n", encoding="utf-8")
    (tmp_path / "statistics.json").write_text(json.dumps({"submit": "refill"}), encoding="utf-8")
    summary = summarize_check(tmp_path)
    assert (summary["submit"], summary["reference"]) == ("refill", "est_ns")
    assert summary["steps"][0]["rel_error"] == pytest.approx(0.10)
    (tmp_path / "statistics.json").write_text(json.dumps({"submit": "fence"}), encoding="utf-8")
    summary = summarize_check(tmp_path)
    assert summary["reference"] == "est_batches_ns"
    assert summary["steps"][0]["rel_error"] == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# HBFSim binary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("submit", "streaming"), [("fence", False), ("refill", True)])
def test_single_plane_ocp_replays_distinct_and_last_stack_pages(binary, tmp_path, submit, streaming):
    cfg = _small(planes=1, chips=2, dies=1, stacks=4, stack_interleave="page")
    chunk = page_chunk(cfg, 0, 0, np.array([4, 192, 255], dtype=np.int64), "R", "kv")
    _, _, _, stats = _run(cfg, binary, tmp_path, [chunk], (0, cfg.total_units),
                          submit=submit, streaming=streaming)
    counts = parse_block_counts(tmp_path / "block_counts.csv")
    assert counts == {
        (0, 0, 3, 0, 0): (1, 0, 0),
        (0, 1, 0, 0, 0): (1, 0, 0),
        (3, 15, 3, 0, 0): (1, 0, 0),
    }
    assert stats["total_read_pages"] == stats["total_media_page_reads"] == stats["block_counts_blocks"] == 3


def test_refill_keeps_reads_flowing_across_subbatches(binary, tmp_path):
    cfg = _small()
    pages = 8192  # 8 pages per plane, four fenced sub-batches of 2,048
    chunk = page_chunk(cfg, 0, 0, np.arange(pages, dtype=np.int64), "R", "kv")
    fence = _run(cfg, binary, tmp_path / "fence", [chunk], (0, pages), submit="fence")
    refill = _run(cfg, binary, tmp_path / "refill", [chunk], (0, pages), submit="refill")

    f_rows, f_layers, _, f_stats = fence
    r_rows, r_layers, _, r_stats = refill
    assert [r["subbatch"] for r in r_rows] == [r["subbatch"] for r in f_rows] == [0, 1, 2, 3]
    for key in ("read_pages", "media_page_reads", "read_buffer_hits", "read_buffer_misses"):
        assert [r[key] for r in r_rows] == [r[key] for r in f_rows]
    assert r_layers[0]["hbfsim_ns"] == pytest.approx(sum(r["hbfsim_ns"] for r in r_rows))
    # Eight senses back to back instead of four drained pairs.
    assert r_layers[0]["hbfsim_ns"] < 0.85 * f_layers[0]["hbfsim_ns"]
    assert r_layers[0]["hbfsim_ns"] > pages / 1024 * cfg.read_ns
    assert (r_stats["submit"], r_stats["inflight_pages"], r_stats["refill_pages"]) == ("refill", 2048, 256)
    assert r_stats["peak_inflight_pages"] == 2048 and r_stats["submissions"] > 4
    assert f_stats["submit"] == "fence" and "inflight_pages" not in f_stats
    meta = json.loads((tmp_path / "refill" / "meta.json").read_text(encoding="utf-8"))
    assert (meta["submit"], meta["inflight_pages"]) == ("refill", 2048)
    assert (tmp_path / "refill" / "block_counts.csv").read_bytes() == (tmp_path / "fence" / "block_counts.csv").read_bytes()


def test_refill_equals_fence_when_the_window_holds_the_phase(binary, tmp_path):
    cfg = _small(batch_pages=4096)
    chunks = [page_chunk(cfg, 0, layer, np.arange(4096 * layer, 4096 * (layer + 1), dtype=np.int64), "R", "kv")
              for layer in range(2)]
    fence = _run(cfg, binary, tmp_path / "fence", chunks, (0, 8192), submit="fence")
    refill = _run(cfg, binary, tmp_path / "refill", chunks, (0, 8192), submit="refill",
                  inflight_pages=4096, refill_pages=4096)
    assert [r["hbfsim_ns"] for r in refill[1]] == pytest.approx([r["hbfsim_ns"] for r in fence[1]], abs=1e-3)


def test_refill_drains_write_subbatches_like_fence(binary, tmp_path):
    cfg = _small(batch_pages=1024)
    prefill = page_chunk(cfg, -1, -1, np.arange(2048, dtype=np.int64), "W", "prefill")
    reads = page_chunk(cfg, 0, 0, np.arange(2048, dtype=np.int64), "R", "kv")
    fence = _run(cfg, binary, tmp_path / "fence", [prefill, reads], (0, 0), submit="fence")
    refill = _run(cfg, binary, tmp_path / "refill", [prefill, reads], (0, 0), submit="refill")
    f_rows, r_rows = fence[0], refill[0]
    assert [r["write_pages"] for r in r_rows] == [r["write_pages"] for r in f_rows] == [1024, 1024, 0, 0]
    assert [r["page_programs"] for r in r_rows] == [r["page_programs"] for r in f_rows]
    assert [r["hbfsim_ns"] for r in r_rows[:2]] == pytest.approx([r["hbfsim_ns"] for r in f_rows[:2]], abs=1e-3)
    assert refill[3]["total_media_page_reads"] == fence[3]["total_media_page_reads"] == 2048


def test_refill_resyncs_after_zone_resets(binary, tmp_path):
    """A zone command runs after all issued work and resets the session origin."""
    cfg = _small(batch_pages=1024)
    pages = 8192  # one full block on every plane
    chunks = [page_chunk(cfg, -1, -1, np.arange(pages, dtype=np.int64), "W", "prefill"),
              page_chunk(cfg, 0, 0, np.arange(pages, dtype=np.int64), "R", "kv"),
              page_chunk(cfg, 1, 0, np.arange(1024, dtype=np.int64), "W", "kv"),  # page 0 again: reset
              page_chunk(cfg, 1, 1, np.arange(1024, dtype=np.int64), "R", "kv")]
    fence = _run(cfg, binary, tmp_path / "fence", chunks, (0, 0), submit="fence")
    refill = _run(cfg, binary, tmp_path / "refill", chunks, (0, 0), submit="refill")
    f_ns = {(r["step"], r["layer"]): r["hbfsim_ns"] for r in fence[1]}
    r_ns = {(r["step"], r["layer"]): r["hbfsim_ns"] for r in refill[1]}
    for key in ((-1, -1), (1, 0), (1, 1)):  # writes, and reads that fit one window
        assert r_ns[key] == pytest.approx(f_ns[key], abs=1e-3)
    assert r_ns[0, 0] < 0.8 * f_ns[0, 0]
    assert refill[3]["total_block_erases"] == fence[3]["total_block_erases"] == 1024


def test_refill_streaming_matches_eager(binary, tmp_path):
    cfg = load("ocp-8ch", stacks=4, stack_interleave="page", blocks_per_plane=4, pages_per_block=8, batch_pages=512)
    kv = page_chunk(cfg, 0, 0, np.arange(2048, dtype=np.int64), "R", "kv")
    weight = page_chunk(cfg, 0, 0, np.arange(2048, 3072, dtype=np.int64), "R", "weight",
                        subbatch=4 + np.arange(1024) // 512)
    meta = make_meta(cfg, resident=((0, 3072),))
    kwargs = dict(binary=binary, speed_grade=1, die_blocking=True, submit="refill")
    eager = simulate_trace(cfg, AddressTrace(meta, [kv, weight]), tmp_path / "eager", **kwargs)
    streamed = simulate_trace(cfg, AddressTrace(meta, iter([kv, weight])), tmp_path / "streamed",
                              streaming=True, **kwargs)
    assert streamed[:3] == eager[:3]
    assert len(eager[0]) == 6 and eager[3]["inflight_pages"] == 2 * hbfsim_geometry(cfg).total_planes
