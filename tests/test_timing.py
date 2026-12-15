"""Read-time estimates (--timing): hand-computed values and MQSim-measured layers."""
import csv
from pathlib import Path

import numpy as np
import pytest

from hbf.frontend.addrtrace import AddressTrace, make_meta, page_chunk, validate
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate
from hbf.backends.rounds.analysis import Protocol, analyze_accesses, analyze_trace
from hbf.cli import main
from hbf.device.config import load

HBF_COMMANDS = {"read_plane_ns": 0, "coalesce_ns": 1, "cache_read": True}


def rows(cfg, shape, mode="dense", groups=(1,), protocol=None, layout="layer_contiguous", **generation):
    layout = LAYOUTS[layout](cfg, shape)
    return analyze_accesses(cfg, layout, list(generate(cfg, layout, mode, **generation)), groups,
                            protocol=protocol, timing=True)


def test_one_plane_queue_matches_mqsim():
    # 13 pages on plane 0 of a 16-plane die: 13 rounds of cmd 290 + tR 4096 + R/B 20, one transfer
    # (4 channels at 1,024 GB/s: 16 ns), the 1 ns window and 1 ns host time. MQSim (round 8, e19b): 57,296.
    cfg = load("4x1", planes=16, plane_rule="independent", **HBF_COMMANDS)
    (row,), (step,) = rows(cfg, Shape(1, 1, 128, 8192), "same_unit", count=13, unit=0)
    assert row["rounds"] == 13
    assert row["est_ns"] == row["est_batches_ns"] == 1 + 13 * (290 + 4096 + 20) + 16 + 1 == 57_296
    assert row["bound_ns"] == 13 * 4096 and row["bottleneck"] == "bank"
    assert step["est_ns"] == 57_296 and step["max_block_reads"] == 13


def test_repeated_reads_of_one_page_take_separate_independent_plane_rounds():
    cfg = load("ocp", **HBF_COMMANDS)
    meta = make_meta(cfg, resident=((0, 1),))
    chunk = page_chunk(cfg, 0, 0, np.zeros(4, dtype=np.int64), "R", "kv", subbatch=np.arange(4))
    trace = AddressTrace(meta, [chunk])
    validate(cfg, trace)
    (row,), (step,) = analyze_trace(cfg, trace.chunks)
    assert row["rounds"] == step["max_block_reads"] == 4
    assert row["est_ns"] == 1 + 4 * (290 + 4096 + 20) + cfg.transfer_ns + 1
    assert row["bound_ns"] <= row["est_ns"] <= row["est_batches_ns"]


@pytest.mark.parametrize("cache,expected,mqsim", [(True, 37_593, 37_624), (False, 47_001, 47_032)])
def test_dense_layer_at_grade_three(cache, expected, mqsim):
    cfg = load("ocp", aggregate_gb_s=3072, read_plane_ns=0, coalesce_ns=1000, cache_read=cache)
    (row,), _ = rows(cfg, Shape(1, 8, 128, 8192))
    assert row["est_ns"] == expected
    assert abs(expected / mqsim - 1) < .001  # MQSim, round 8 (e2_dense_3072_on/off)


def test_channel_bound_and_breakdown_add_up():
    cfg = load("ocp", aggregate_gb_s=384, **HBF_COMMANDS)
    (row,), _ = rows(cfg, Shape(1, 8, 128, 8192))
    assert cfg.transfer_ns == 340 and row["rounds"] == 8
    assert row["bound_ns"] == 256 * 340 == 87_040 and row["bottleneck"] == "channel"
    parts = ("t_balanced_ns", "t_imbalance_ns", "t_protocol_ns", "t_channel_ns", "t_overhead_ns")
    assert sum(row[key] for key in parts) == row["est_ns"]


def test_breakdown_with_credit_limits():
    cfg = load("ocp", **HBF_COMMANDS)
    cfg_8ch = load("ocp-8ch", **HBF_COMMANDS)
    shape = Shape(2, 8, 128, 8192)
    for target, protocol in ((cfg, Protocol(256)), (cfg_8ch, Protocol(256, ucie_grade=1)),
                             (cfg, Protocol(256, ucie_grade=2)), (cfg, Protocol(256, host_order="trigger"))):
        layers, steps = rows(target, shape, "uniform_tokens", protocol=protocol, fraction=.05, seed=4)
        for row in layers:
            parts = ("t_balanced_ns", "t_imbalance_ns", "t_protocol_ns", "t_channel_ns", "t_overhead_ns")
            assert sum(row[key] for key in parts) == row["est_ns"] >= row["bound_ns"]
            assert row["t_protocol_ns"] == (row["protocol_rounds"] - row["rounds"]) * target.read_ns or row["subbatches"] > 1
        assert steps[0]["est_ns"] == sum(row["est_ns"] for row in layers)
    (row, _), _ = rows(cfg, shape, "dense", protocol=Protocol(256))
    assert row["bottleneck"] == "credit" and row["protocol_rounds"] > row["rounds"]


@pytest.mark.parametrize(("grade", "limit"), [(1, 384), (2, 1504), (3, 3008)])
def test_lifetime_aggregate_link_honors_each_grade_channel_limit(grade, limit):
    from hbf.lifetime.clock import stack_link_floor_ns

    # A synthetic wide stack can place data on 64 hosts, but a grade can only
    # have 8 or 16 interface modules. 100 ns at the permitted payload rate.
    assert stack_link_floor_ns(100 * limit, 100 * limit,
                               ucie_grade=grade, host_channels=64) == pytest.approx(100)


@pytest.mark.parametrize("cap", [float("inf"), float("nan")])
def test_rounds_shared_link_requires_finite_bandwidth(cap):
    with pytest.raises(ValueError, match="shared_link_gb_s.*finite"):
        Protocol(shared_link_gb_s=cap)


def test_read_time_parameter_changes_channel_rounds(tmp_path):
    main(["run", "--topology", "ocp", "--layers", "1", "--context", "8192", "--analysis-only",
          "--read-ns", "8192", "--output", str(tmp_path / "r")])
    (row,) = csv.DictReader((tmp_path / "r" / "analysis_layers.csv").open())
    assert row["channel_rounds"] == "4"  # ceil(256 pages x 128 ns / 8,192 ns)
    assert row["bound_ns"] == str(8 * 8192)
    assert "未经验证" in (tmp_path / "r" / "report.md").read_text()


def test_chip_as_plane_has_no_estimate():
    (row,), (step,) = rows(load("16x64"), Shape(1, 8, 128, 8192))
    assert row["est_ns"] is None and step["est_ns"] is None and row["bound_ns"] == 8 * 4096


def test_plane_group_estimate_counts_offsets():
    cfg = load("4x1", planes=16, plane_rule="independent", **HBF_COMMANDS)
    (one, wide), _ = rows(cfg, Shape(1, 1, 128, 8192), "distinct_units", groups=(1, 16), count=4)
    # CWDP puts units 0-3 on the four channels: one page and one round per channel either way.
    assert one["rounds"] == wide["rounds"] == 1 and one["est_ns"] == wide["est_ns"] == 1 + 4406 + 16 + 1
    layout = LAYOUTS["layer_contiguous"](cfg, Shape(1, 1, 128, 8192))
    lpas = [cfg.inverse((0, 0, 0, plane), offset) for plane, offset in ((0, 0), (1, 0), (2, 1), (3, 1))]
    accesses = [layout.page_access(lpa) for lpa in lpas]
    (one, wide), _ = analyze_accesses(cfg, layout, accesses, (1, 16), timing=True)
    # Independent: one round of four planes. Lock-step: offsets 0 and 1 are two rounds of two pages.
    assert (one["rounds"], wide["rounds"]) == (1, 2)
    assert one["est_ns"] == 1 + 4406 + 4 * 16 + 1
    assert wide["est_ns"] == 1 + 4406 + max(4406, 2 * 16) + 2 * 16 + 1


def test_block_reads_accumulate_over_the_layers_of_a_step():
    # Dense 8K BF16 on ocp: 8 layers x 2 x 8 x 512 pages = 8 x 8,192 pages; 8,192 pages fill offsets 0-7
    # of every bank and one block holds 256 offsets, so a block sees 8 reads per layer.
    cfg = load("ocp")
    _, (step,) = rows(cfg, Shape(8, 8, 128, 8192))
    assert step["max_block_reads"] == 64


def test_ocp_default_enables_hbf_command_model(tmp_path):
    cfg = load()
    assert (cfg.address_map, cfg.plane_rule, cfg.read_plane_ns, cfg.coalesce_ns, cfg.cache_read) == (
        "ocp", "independent", 0, 1, True)
    main(["run", "--analysis-only", "--layers", "1", "--context", "8192", "--output", str(tmp_path / "def")])
    (row,) = csv.DictReader((tmp_path / "def" / "analysis_layers.csv").open())
    assert int(row["est_ns"]) > 0 and "未经验证" not in (tmp_path / "def" / "report.md").read_text()


@pytest.mark.parametrize("data_dir", ["tests/fixtures", "evidence"])
def test_calibration_evidence_within_five_percent(data_dir):
    path = Path(__file__).resolve().parents[1] / data_dir / "time-calibration.csv"
    with path.open(newline="") as stream:
        measured = list(csv.DictReader(stream))
    validated = [row for row in measured if row["hbf_command_model"] == "True"]
    assert len(validated) >= 40
    assert max(abs(float(row["error"])) for row in validated) < .05
    assert all(int(row["est_batches_ns"]) <= int(row["mqsim_ns"]) * 1.01 for row in validated)
