"""Tests for R16: hbf run / hbf check HBFSim backend integration, option rejection, and host-side read_first."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from hbf.backends.hbfsim.build import PIN, build as build_hbfsim
from hbf.backends.hbfsim.convert import (
    ConvertedBatch,
    batches_to_converted,
    hbfsim_geometry,
)
from hbf.backends.hbfsim.run import (
    reorder_read_first,
    simulate_batches,
    validate_hbfsim_options,
    write_config,
)
from hbf.cli import _main_run, build_run_parser, configure, resolve_backend
from hbf.device.config import ROOT, Config, load
from hbf.frontend.pages import Batch, Request
from hbf.run import config_to_run_argv, summarize_check
from hbf.sweep import load_grid


@pytest.fixture(scope="module")
def hbfsim_bin_or_skip() -> Path:
    binary = ROOT / ".build" / "hbfsim" / PIN[:12] / "build" / "hbfsim"
    if not binary.is_file():
        pytest.skip("HBFSim binary is not built (run scripts/hbfsim_build.sh)")
    return build_hbfsim(target="hbfsim")


# ---------------------------------------------------------------------------
# Binary-free unit tests (never require compiled HBFSim binary)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("key", "value"), [
    ("hbf-stacks", 2),
    ("hbf-channels", 8),
    ("hbf-dies-per-channel", 2),
    ("hbf-planes-per-die", 32),
    ("hbf-blocks-per-plane", 2),
    ("hbf-pages-per-block", 32),
    ("hbf-page-size", 2048),
    ("hbf-speed-grade", 3),
    ("hbf-zone-size-blocks", 2),
    ("hbf-mapping-mode", "page"),
    ("hbf-die-blocking", True),
    ("hbf-initial-free-blocks-erased", True),
])
def test_hbfsim_cfg_rejects_conflicting_replay_overrides(tmp_path, key, value):
    cfg = load("ocp-16x64", blocks_per_plane=4, pages_per_block=8)
    path = tmp_path / "hbfsim.cfg"
    with pytest.raises(ValueError, match=key):
        write_config(cfg, path, overrides={key: value})
    assert not path.exists()


def test_hbfsim_cfg_keeps_timing_and_thermal_controls(tmp_path):
    cfg = load("ocp-16x32", blocks_per_plane=4, pages_per_block=8)
    path = tmp_path / "hbfsim.cfg"
    geom = write_config(cfg, path, speed_grade=3, die_blocking=True, overrides={
        "hbf-planes-per-die": 32,
        "hbf-tsv-bw": 2048,
        "hbf-oob-bytes": 0,
        "hbf-thermal-enable": True,
    })
    settings = dict(line.split("=", 1) for line in path.read_text().splitlines()[1:])
    assert geom.speed_grade == 3 and geom.planes_per_die == 32
    assert float(settings["hbf-channel-bw"]) == cfg.aggregate_gb_s / geom.channels_per_stack
    assert settings["hbf-tsv-bw"] == "2048"
    assert settings["hbf-thermal-enable"] == "true"
    with pytest.raises(ValueError, match="hbf-tsv-bw"):
        write_config(cfg, path, overrides={"hbf-tsv-bw": "1024\nhbf-channels=8"})


@pytest.mark.parametrize(("column", "bad_values"), [
    ("op", ["R"]),
    ("addr", [0, 4096, 8192]),
    ("bytes", [[4096], [4096]]),
    ("cls", "kv"),
])
def test_converted_batch_rejects_misaligned_columns(column, bad_values):
    columns = {
        "lpa": [0, 1], "op": ["R", "R"], "addr": [0, 4096], "bytes": [4096, 4096],
        "cls": ["kv", "kv"], "useful_bytes": [4096, 4096], "burst_bytes": [4096, 4096], "burst_runs": [1, 1],
    }
    with pytest.raises(ValueError, match=column):
        ConvertedBatch(0, 0, 0, 0, **(columns | {column: bad_values}))


@pytest.mark.parametrize("extra_flag,match", [
    (["--cache-read"], "--cache-read"),
    (["--read-plane-ns", "10"], "--read-plane-ns"),
    (["--coalesce-ns", "5"], "--coalesce-ns"),
    (["--plane-rule", "independent"], "--plane-rule"),
    (["--hbf-write"], "--hbf-write"),
    (["--physical"], "--physical"),
])
def test_rejects_mqsim_only_cli_flags_under_hbfsim(extra_flag, match):
    parser = build_run_parser()
    args = parser.parse_args(["--backend", "hbfsim", "--layers", "1", "--context", "512", *extra_flag])
    with pytest.raises(ValueError, match=match):
        configure(args)


def test_rejects_onfi_and_mqsim_config_overrides_under_hbfsim():
    base = load("ocp", blocks_per_plane=8, pages_per_block=8)
    # Default ocp preset without explicit MQSim CLI flags is valid.
    geom = validate_hbfsim_options(base)
    assert (geom.stacks, geom.channels_per_stack, geom.dies_per_channel, geom.planes_per_die) == (1, 16, 4, 16)

    for bad_cfg, match in (
        (load("ocp", onfi=(20, 25, 100, 20)), "onfi"),
        (load("ocp", dbsy_ns=100), "dbsy_ns"),
        (load("ocp", rb_ns=50), "rb_ns"),
        (load("ocp", host_ns=5), "host_ns"),
        (load("16x1", suspend="PROGRAM"), "suspend"),
        (load("ocp", scheduler="OUT_OF_ORDER", coalesce_ns=None, cache_read=False), "scheduler"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_hbfsim_options(bad_cfg)


def test_rejects_unmappable_topologies_under_hbfsim():
    parser = build_run_parser()
    # 64x16 has 64 CWDP channels != 16 OCP host channels.
    args_64x16 = parser.parse_args(["--backend", "hbfsim", "--topology", "64x16", "--context", "512"])
    with pytest.raises(ValueError, match="64x16"):
        configure(args_64x16)

    # Non-4096 B pages are rejected by HBFSim (kPageBytes == 4096).
    cfg_8k = Config(channels=16, chips=1, dies=1, planes=16, page_bytes=8192, aggregate_gb_s=1024,
                    blocks_per_plane=8, pages_per_block=8, address_map="ocp")
    with pytest.raises(ValueError, match="4096"):
        hbfsim_geometry(cfg_8k)

    # Valid topologies map cleanly.
    for topo in ("ocp", "ocp-8ch", "ocp-16x64", "ocp-16x32", "16x64"):
        args_ok = parser.parse_args(["--backend", "hbfsim", "--topology", topo, "--context", "512"])
        run = configure(args_ok)
        assert run["backend"] == "hbfsim"
        assert run["hbfsim_die_blocking"] is True


def test_backend_flag_resolution_and_config_mapping():
    parser = build_run_parser()

    # Defaults unchanged: no flags -> mqsim; --analysis-only -> rounds.
    assert resolve_backend(parser.parse_args([])) == "mqsim"
    assert resolve_backend(parser.parse_args(["--analysis-only"])) == "rounds"
    assert resolve_backend(parser.parse_args(["--backend", "rounds"])) == "rounds"
    assert resolve_backend(parser.parse_args(["--backend", "hbfsim"])) == "hbfsim"
    assert resolve_backend(parser.parse_args(["--analysis-only", "--backend", "rounds"])) == "rounds"

    # Conflicting flags rejected.
    with pytest.raises(ValueError, match="alias"):
        resolve_backend(parser.parse_args(["--analysis-only", "--backend", "hbfsim"]))
    with pytest.raises(ValueError, match="alias"):
        resolve_backend(parser.parse_args(["--analysis-only", "--backend", "mqsim"]))

    # hbf check rejects rounds.
    with pytest.raises(ValueError, match="hbf check"):
        resolve_backend(parser.parse_args(["--backend", "rounds"]), check_mode=True)
    with pytest.raises(ValueError, match="hbf check"):
        resolve_backend(parser.parse_args(["--analysis-only"]), check_mode=True)
    assert resolve_backend(parser.parse_args(["--backend", "hbfsim"]), check_mode=True) == "hbfsim"

    # --no-hbfsim-die-blocking rejected on non-hbfsim backends.
    with pytest.raises(ValueError, match="hbfsim-die-blocking"):
        resolve_backend(parser.parse_args(["--backend", "mqsim", "--no-hbfsim-die-blocking"]))
    with pytest.raises(ValueError, match="hbfsim-die-blocking"):
        resolve_backend(parser.parse_args(["--analysis-only", "--no-hbfsim-die-blocking"]))

    # [backend] name and [backend] hbfsim_die_blocking config mapping.
    argv_h = config_to_run_argv({"backend": {"name": "hbfsim", "hbfsim_die_blocking": False}})
    parsed_h = parser.parse_args(argv_h)
    assert parsed_h.backend == "hbfsim"
    assert parsed_h.hbfsim_die_blocking is False

    argv_r = config_to_run_argv({"backend": {"name": "rounds"}})
    assert resolve_backend(parser.parse_args(argv_r)) == "rounds"

    with pytest.raises(ValueError, match="Unknown backend.name"):
        config_to_run_argv({"backend": {"name": "bogus"}})

    # hbf sweep rejects backend key in this phase.
    with pytest.raises(ValueError, match="set by the sweep"):
        load_grid({"base": {"backend": "hbfsim"}, "vary": {"batch": [1, 2]}})


def test_reorder_read_first_stable_and_raw_fallback():
    # Pure read or pure write: no-op, not a fallback.
    order, fb = reorder_read_first(np.array(["R", "R"], dtype="U1"), np.array([10, 20]))
    assert order is None and fb is False
    order, fb = reorder_read_first(np.array(["W", "W"], dtype="U1"), np.array([10, 20]))
    assert order is None and fb is False

    # Disjoint mixed batch: all reads stably ahead of all writes.
    ops = np.array(["W", "R", "W", "R", "W"], dtype="U1")
    addrs = np.array([100, 200, 300, 400, 500], dtype=np.int64)
    order, fb = reorder_read_first(ops, addrs)
    assert fb is False
    assert order.tolist() == [1, 3, 0, 2, 4]
    assert ops[order].tolist() == ["R", "R", "W", "W", "W"]
    assert addrs[order].tolist() == [200, 400, 100, 300, 500]

    # Write-After-Read (R before W on same address): safe to keep R ahead of W.
    ops_war = np.array(["R", "W", "R"], dtype="U1")
    addrs_war = np.array([100, 100, 200], dtype=np.int64)
    order, fb = reorder_read_first(ops_war, addrs_war)
    assert fb is False
    assert order.tolist() == [0, 2, 1]

    # Read-After-Write (W before R on same address): must fall back to original order!
    ops_raw = np.array(["W", "R", "R"], dtype="U1")
    addrs_raw = np.array([100, 200, 100], dtype=np.int64)
    order, fb = reorder_read_first(ops_raw, addrs_raw)
    assert order is None and fb is True


def test_summarize_check_preserves_mqsim_and_supports_hbfsim(tmp_path):
    # MQSim directory: check.json must preserve exact historical keys (no extra 'backend' key).
    mq_dir = tmp_path / "mq"
    mq_dir.mkdir()
    (mq_dir / "analysis_steps.csv").write_text(
        "group,step,pages,est_batches_ns,est_ns,bound_ns\n1,0,16,1050,1050,1000\n", encoding="utf-8"
    )
    (mq_dir / "steps.csv").write_text(
        "step,read_pages,mqsim_ns\n-1,0,5000\n0,16,1000\n", encoding="utf-8"
    )
    s_mq = summarize_check(mq_dir)
    assert set(s_mq.keys()) == {"directory", "steps"}
    assert set(s_mq["steps"][0].keys()) == {
        "step", "read_pages", "mqsim_ns", "est_batches_ns", "est_ns", "bound_ns", "rel_error",
    }
    assert s_mq["steps"][0]["rel_error"] == pytest.approx(0.05)

    # HBFSim directory: reads hbfsim_ns and tags backend='hbfsim'.
    hs_dir = tmp_path / "hs"
    hs_dir.mkdir()
    (hs_dir / "analysis_steps.csv").write_text(
        "group,step,pages,est_batches_ns,est_ns,bound_ns\n1,0,16,1050,1050,1000\n", encoding="utf-8"
    )
    (hs_dir / "steps.csv").write_text(
        "step,read_pages,hbfsim_ns\n0,16,1000\n", encoding="utf-8"
    )
    s_hs = summarize_check(hs_dir)
    assert s_hs["backend"] == "hbfsim"
    assert s_hs["steps"][0]["hbfsim_ns"] == 1000.0
    assert s_hs["steps"][0]["rel_error"] == pytest.approx(0.05)


@pytest.mark.parametrize(("backend_rows", "expected_error"), [
    ("-1,0,5000\n1,16,1000\n", "Missing backend read timing for step 0"),
    ("0,15,1000\n", "Step 0 read page count mismatch.*16.*15"),
    ("0,16,1000\n0,16,1000\n", "Duplicate backend step 0"),
    ("0,16,1000\n3,16,1000\n", "Missing rounds analysis for backend step 3"),
])
def test_summarize_check_rejects_misaligned_read_steps(tmp_path, backend_rows, expected_error):
    (tmp_path / "analysis_steps.csv").write_text(
        "group,step,pages,est_batches_ns,est_ns,bound_ns\n"
        "1,0,16,1050,1050,1000\n1,1,0,0,0,0\n", encoding="utf-8",
    )
    (tmp_path / "steps.csv").write_text("step,read_pages,hbfsim_ns\n" + backend_rows, encoding="utf-8")
    with pytest.raises(ValueError, match=expected_error):
        summarize_check(tmp_path)
    assert not (tmp_path / "check.json").exists()


def test_summarize_check_ignores_steps_without_hbf_reads(tmp_path):
    (tmp_path / "analysis_steps.csv").write_text(
        "group,step,pages,est_batches_ns,est_ns,bound_ns\n"
        "1,0,0,0,0,0\n1,1,16,1050,1050,1000\n1,2,0,0,0,0\n", encoding="utf-8",
    )
    (tmp_path / "steps.csv").write_text(
        "step,read_pages,hbfsim_ns\n-1,0,5000\n1,16,1000\n2,0,2000\n", encoding="utf-8",
    )
    assert [row["step"] for row in summarize_check(tmp_path)["steps"]] == [1]


# ---------------------------------------------------------------------------
# Binary-gated integration tests (skipped when HBFSim binary is not built)
# ---------------------------------------------------------------------------


def test_hbf_run_and_check_hbfsim_end_to_end(hbfsim_bin_or_skip, tmp_path):
    """R16: hbf run/check --backend hbfsim skips batches_from_trace, writes ## HBFSim + block_counts.csv,
    supports --no-hbfsim-die-blocking, and works with --gpu b200 --stacks 4 + hbf system."""
    out_check = tmp_path / "check-hbfsim"
    with mock.patch("hbf.snapshot.batches_from_trace", side_effect=AssertionError("must not call batches_from_trace")):
        _main_run([
            "--backend", "hbfsim", "--layers", "2", "--heads", "4", "--context", "2048",
            "--blocks-per-plane", "32", "--output", str(out_check),
        ], force_mqsim=True)

    assert (out_check / "block_counts.csv").is_file()
    chk = json.loads((out_check / "check.json").read_text(encoding="utf-8"))
    assert chk["backend"] == "hbfsim"
    assert len(chk["steps"]) == 1 and chk["steps"][0]["hbfsim_ns"] > 0
    report = (out_check / "report.md").read_text(encoding="utf-8")
    assert "## HBFSim" in report
    cfg_json = json.loads((out_check / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["backend"] == {
        "name": "hbfsim", "hbfsim_die_blocking": True, "hbfsim_speed_grade": 2,
        "hbf_write": False, "hbfsim_event_timing": False, "write_order": None,
        "hbfsim_submit": "refill", "hbfsim_inflight_pages": 2048, "hbfsim_refill_pages": 256,
    }
    assert chk["submit"] == "refill" and chk["reference"] == "est_ns"
    assert "按完成补发" in report
    read_pages = chk["steps"][0]["read_pages"]
    assert "主机读取字节" in report
    assert f"| 0 | {read_pages} | {read_pages * load('ocp').page_bytes} |" in report

    # --no-hbfsim-die-blocking switch turns off die blocking.
    out_nodb = tmp_path / "run-nodb"
    _main_run([
        "--backend", "hbfsim", "--no-hbfsim-die-blocking",
        "--layers", "1", "--heads", "2", "--context", "512",
        "--blocks-per-plane", "16", "--output", str(out_nodb),
    ], force_mqsim=False)
    meta_nodb = json.loads((out_nodb / "meta.json").read_text(encoding="utf-8"))
    assert meta_nodb["die_blocking"] is False
    assert "0001-die-blocking.patch" not in meta_nodb["version"]["patches_enabled"]

    # --gpu b200 --stacks 4 runs cleanly and preserves meta.json for `hbf system`.
    out_4s = tmp_path / "b200-4stack"
    _main_run([
        "--backend", "hbfsim", "--model", "llama-3.1-8b", "--gpu", "b200",
        "--stacks", "4", "--batch", "4", "--context", "2048", "--blocks-per-plane", "32",
        "--output", str(out_4s),
    ], force_mqsim=True)
    assert (out_4s / "system_steps.csv").is_file()
    meta_4s = json.loads((out_4s / "meta.json").read_text(encoding="utf-8"))
    assert meta_4s["system"]["stacks"] == 4
    assert meta_4s["hbfsim_commit"] == PIN

    from hbf.ext.system import main as system_main
    system_main([str(out_4s)])
    with (out_4s / "system_steps.csv").open(newline="", encoding="utf-8") as f:
        srow = next(csv.DictReader(f))
    assert float(srow["tpot_hbf_est_ns"]) > 0


@pytest.mark.parametrize("kv_writes", (["--prefill"], ["--mode", "write_then_read"]))
def test_hbfsim_prefill_writes_kv_and_weights(hbfsim_bin_or_skip, tmp_path, kv_writes):
    from hbf.models import ModelSpec

    model = ModelSpec("test", 1, 128, 2, 1, 64, 256, 256)
    out = tmp_path / "prefill-weights"
    _main_run([
        "--backend", "hbfsim", *kv_writes, "--weights", "hbf", "--model", json.dumps(vars(model)),
        "--context", "32", "--count", "1", "--pages-per-block", "8", "--blocks-per-plane", "4", "--output", str(out),
    ], force_mqsim=False)

    with (out / "steps.csv").open() as stream:
        prefill, decode = csv.DictReader(stream)
    assert int(prefill["step"]) == -1 and int(decode["step"]) == 0
    stats = json.loads((out / "statistics.json").read_text())
    counts = stats["cls_counts"]
    assert stats["static_blocks_per_plane"] == 0
    assert counts["prefill"] > 0 and counts["weight"] > 0 and counts["kv"] > 0
    assert int(prefill["write_pages"]) > counts["prefill"]
    assert int(decode["read_pages"]) > counts["kv"]


@pytest.mark.parametrize(("grade", "topology", "channels"), [(1, "8x8", 8), (2, "16x4", 16), (3, "16x4", 16)])
def test_native_event_timing_four_stacks(hbfsim_bin_or_skip, tmp_path, grade, topology, channels):
    output = tmp_path / "native"
    args = config_to_run_argv({
        "device": {"topology": topology, "planes": 16, "aggregate_gb_s": 1024, "blocks_per_plane": 8},
        "backend": {"name": "hbfsim", "hbfsim_event_timing": True, "hbfsim_speed_grade": grade},
        "kv": {"model": "llama-3.1-8b", "context": 128, "layout": "striped_contiguous", "format": "bf16"},
        "placement": {"stacks": 4, "batch": 4},
        "ext": {"system": {"gpu": "b200", "attach": "replace", "hbm_stacks": 4, "weights": "split",
                           "weight_hbf_layers": 1, "kv_consume": "staged", "strict_hbm_fit": True}},
    })
    _main_run([*args, "--output", str(output)])

    stats = json.loads((output / "statistics.json").read_text())
    geometry = stats["geometry"]
    assert (geometry["speed_grade"], geometry["stacks"], geometry["channels_per_stack"]) == (grade, 4, channels)
    assert geometry["channels_per_stack"] * geometry["dies_per_channel"] == 64
    assert stats["cls_counts"] == {"kv": 4 * 128 * 32, "weight": 106496}
    with (output / "block_counts.csv").open(newline="") as stream:
        assert {int(row["stack"]) for row in csv.DictReader(stream) if int(row["reads"])} == {0, 1, 2, 3}
    with (output / "steps.csv").open(newline="") as stream:
        hbf_ns = float(next(csv.DictReader(stream))["hbfsim_ns"])
    with (output / "system_steps.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert float(row["hbf_read_est_ns"]) == pytest.approx(hbf_ns)
    staged_bytes = sum(stats["cls_counts"].values()) * geometry["page_bytes"]
    assert float(row["hbm_staging_write_bytes"]) == staged_bytes
    meta = json.loads((output / "meta.json").read_text())["system"]
    assert meta["hbf_timing"] == "hbfsim" and meta["all_stacks"] and meta["analysis_batch"] == 4
    assert meta["weights_in_trace"]

    from hbf.ext.system import main as system_main
    replayed = system_main([str(output), "--output", str(tmp_path / "replayed")])
    staged_ns = staged_bytes / replayed.context["gpu"].bandwidth * 1e9
    assert float(row["tpot_hbf_est_ns"]) == pytest.approx(float(row["gpu_ns"]) + hbf_ns + staged_ns)
    with (output / "layers.csv").open(newline="") as stream:
        first = next(csv.DictReader(stream))
    with (output / "batches.csv").open(newline="") as stream:
        first_batch = next(csv.DictReader(stream))
    assert float(first_batch["hbfsim_weight_ns"]) == float(first_batch["hbfsim_ns"]) > 0
    weight_ns = float(first["hbfsim_weight_ns"])
    assert 0 < weight_ns < float(first["hbfsim_ns"])
    assert replayed.layers[0]["hbf_pre_read_est_ns"] == pytest.approx(weight_ns)
    assert replayed.steps[0]["tpot_hbf_est_ns"] == pytest.approx(float(row["tpot_hbf_est_ns"]))


@pytest.mark.parametrize(("topology", "grade"), [("ocp-8ch", 1), ("ocp", 2)])
def test_hbfsim_implicit_link_grade_is_independent_of_nand_bandwidth(topology, grade):
    for bandwidth in (384, 512, 1024, 2048, 3072):
        assert hbfsim_geometry(load(topology, aggregate_gb_s=bandwidth)).speed_grade == grade


def test_native_event_timing_defaults_to_grade_two_for_slow_16_channel_nand(hbfsim_bin_or_skip, tmp_path):
    output = tmp_path / "slow-media"
    _main_run([
        "--backend", "hbfsim", "--hbfsim-event-timing", "--model", "llama-3.1-8b",
        "--topology", "ocp", "--aggregate-gb-s", "512", "--context", "32",
        "--blocks-per-plane", "8", "--output", str(output),
    ])
    statistics = json.loads((output / "statistics.json").read_text())
    assert statistics["geometry"]["speed_grade"] == 2
    config = json.loads((output / "config.json").read_text())
    assert config["backend"]["hbfsim_speed_grade"] == 2
    assert config["device"]["aggregate_gb_s"] == 512


def test_native_event_replay_uses_resolved_model_and_gpu(hbfsim_bin_or_skip, tmp_path, capsys):
    from hbf.ext.system import main as system_main

    output = tmp_path / "original"
    model = '{"preset":"llama-3.1-8b","weight_bits":8}'
    gpu = '{"preset":"b200","name":"test-gpu","memory_eff":0.65}'
    _main_run([
        "--backend", "hbfsim", "--hbfsim-event-timing", "--model", model, "--gpu", gpu,
        "--context", "32", "--blocks-per-plane", "8", "--output", str(output),
    ])

    replayed = tmp_path / "replayed"
    result = system_main([str(output), "--output", str(replayed)])
    assert result.context["model"].weight_bits == 8
    assert result.context["base_gpu"].memory_eff == 0.65
    for filename in ("system_steps.csv", "system_layers.csv"):
        assert (replayed / filename).read_bytes() == (output / filename).read_bytes()
    with pytest.raises(SystemExit):
        system_main([str(output), "--model", "llama-3.1-8b", "--output", str(replayed)])
    assert "--model must match the recorded HBFSim run" in capsys.readouterr().err
    fingerprints = json.loads((output / "meta.json").read_text())["hbf_event_artifact_sha256"]
    assert set(fingerprints) == {"analysis_layers.csv", "layers.csv"}
    for name in fingerprints:
        path = output / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n")  # same parsed rows and counts
        with pytest.raises(SystemExit):
            system_main([str(output), "--output", str(replayed)])
        assert f"HBFSim replay fingerprint mismatch for {name}" in capsys.readouterr().err
        path.write_bytes(original)


def test_hbfsim_write_order_read_first_in_simulator_and_raw_fallback(hbfsim_bin_or_skip, tmp_path):
    """R16.4: host-side read_first speeds up mixed sub-batch reads under die-blocking and falls back on RAW."""
    cfg = load(
        "ocp", channels=2, chips=2, dies=1, planes=16,
        blocks_per_plane=8, pages_per_block=8, aggregate_gb_s=100,
        read_ns=4096, program_ns=100_000, erase_ns=1_000_000,
    )
    geom = hbfsim_geometry(cfg)
    units = cfg.units
    ppb = cfg.pages_per_block

    # 1. Mixed sub-batch: write to block 1 page 0 on die 0 plane 0 BEFORE read of block 0 page 0 on die 0 plane 1.
    # Under die_blocking=True:
    # - fifo issues W then R -> R waits behind 100 us tPROG!
    # - read_first reorders R before W -> R completes in ~5 us without waiting for tPROG!
    prefill = Batch(-1, -1, 0, 0, tuple(Request(u, "W") for u in range(units)))
    mixed_disjoint = Batch(0, 0, 0, 10_000_000, (
        Request(0 + units * ppb, "W"),  # die 0 plane 0 block 1 page 0
        Request(1, "R"),                # die 0 plane 1 block 0 page 0
    ))
    conv_disjoint = batches_to_converted(cfg, [prefill, mixed_disjoint], geom=geom)

    _, _, _, st_fifo = simulate_batches(
        cfg, conv_disjoint, tmp_path / "fifo", binary=hbfsim_bin_or_skip,
        die_blocking=True, initial_free_blocks_erased=True, collect_completions=True, write_order="fifo",
    )
    _, _, _, st_rf = simulate_batches(
        cfg, conv_disjoint, tmp_path / "rf", binary=hbfsim_bin_or_skip,
        die_blocking=True, initial_free_blocks_erased=True, collect_completions=True, write_order="read_first",
    )
    r_fifo = next(c for c in st_fifo["completions"] if c["id"] == "b1/1")
    r_rf = next(c for c in st_rf["completions"] if c["id"] == "b1/0")
    lat_fifo = r_fifo["finish_ns"] - r_fifo["arrival_ns"]
    lat_rf = r_rf["finish_ns"] - r_rf["arrival_ns"]
    assert lat_fifo > cfg.program_ns
    assert lat_rf < 15_000.0
    assert st_rf["read_first_fallback_batches"] == 0

    # 2. RAW hazard: W then R to the EXACT same fresh page (block 1 page 0 on unit 0) inside one sub-batch.
    # Reordering R ahead of W would fail with 0x7 (unwritten page); fallback keeps original order and succeeds!
    raw_batch = Batch(0, 0, 0, 10_000_000, (
        Request(0 + units * ppb, "W"),
        Request(0 + units * ppb, "R"),
    ))
    conv_raw = batches_to_converted(cfg, [raw_batch], geom=geom)
    _, _, _, st_raw = simulate_batches(
        cfg, conv_raw, tmp_path / "raw-fb", binary=hbfsim_bin_or_skip,
        die_blocking=True, initial_free_blocks_erased=True, write_order="read_first",
    )
    assert st_raw["read_first_fallback_batches"] == 1
    stats_json = json.loads((tmp_path / "raw-fb" / "statistics.json").read_text(encoding="utf-8"))
    assert stats_json["read_first_fallback_batches"] == 1


def test_rounds_alias_byte_identical(tmp_path):
    """R16.6: --analysis-only and --backend rounds produce identical rounds artifacts."""
    d1 = tmp_path / "aonly"
    d2 = tmp_path / "brounds"
    common = ["--layers", "2", "--heads", "4", "--context", "1024", "--mode", "uniform_pages", "--fraction", "0.2"]
    _main_run([*common, "--analysis-only", "--output", str(d1)], force_mqsim=False)
    _main_run([*common, "--backend", "rounds", "--output", str(d2)], force_mqsim=False)
    for fname in ("analysis_layers.csv", "analysis_steps.csv", "config.json", "report.md"):
        assert (d1 / fname).read_bytes() == (d2 / fname).read_bytes()
