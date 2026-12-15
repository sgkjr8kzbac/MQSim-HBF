"""Static address mapping (hbf/device/address.py): scalar parity and MQSim I2 verification."""
import csv
import json
import random

import numpy as np
import pytest

from hbf.backends.mqsim.run import simulate
from hbf.frontend.pages import Batch, Request
from hbf.backends.rounds.analysis import locate
from hbf.device.address import (block_and_page, block_ids, block_page, device_lpa, device_lpas,
                                host_lpa, host_lpas, join_stacks, place, split_stacks)
from hbf.device.config import Config, load, xml_settings


@pytest.mark.parametrize("topology", ["ocp", "ocp-8ch"])
def test_ocp_tail_row_lbas_are_inside_device_capacity(topology):
    cfg = load(topology, op_ratio=0.07)
    cap = cfg.stack_capacity_pages
    start = cap - cap % cfg.units
    assert start < cap
    lpas = np.arange(start, cap)
    device = device_lpas(cfg, lpas)
    np.testing.assert_array_equal(np.sort(device), lpas)
    np.testing.assert_array_equal(host_lpas(cfg, device), lpas)
    np.testing.assert_array_equal(place(cfg, lpas).host, [cfg.host_channel(int(lpa)) for lpa in lpas])
    assert all(cfg.lba(int(lpa)) + cfg.spp <= cfg.capacity_sectors for lpa in lpas)
    assert [cfg.lba(int(lpa)) // cfg.spp for lpa in lpas] == device.tolist()
    with pytest.raises(ValueError, match="logical capacity"):
        cfg.lba(cap)


@pytest.mark.parametrize("topology", ["ocp", "2x2"])
def test_row_interleave_tail_fits_each_local_stack(topology):
    cfg = load(topology, stacks=3, stack_interleave="row", op_ratio=0.07)
    cap = cfg.stack_capacity_pages
    start = cap - cap % cfg.units
    assert start < cap
    lpas = np.arange((start - cfg.units) * cfg.stacks, cfg.total_capacity_pages)
    stacks, local = split_stacks(cfg, lpas)
    np.testing.assert_array_equal(join_stacks(cfg, stacks, local), lpas)
    for stack in range(cfg.stacks):
        np.testing.assert_array_equal(local[stacks == stack], np.arange(start - cfg.units, cap))
    assert [cfg.stack_and_local(int(lpa)) for lpa in lpas] == list(zip(stacks, local))
    assert all(cfg.lba(int(lpa)) + cfg.spp <= cfg.capacity_sectors for lpa in lpas)


@pytest.mark.parametrize("topology,extra", [
    ("ocp", {}),
    ("ocp-8ch", {}),
    ("ocp-16x64", {}),
    ("ocp-16x32", {}),
    ("64x16", {}),
    ("16x64", {}),
    ("256x4", {}),
    ("4x1", {"planes": 16, "plane_rule": "independent"}),
])
def test_vectorized_mapping_matches_scalar_config(topology, extra):
    cfg = load(topology, **extra)
    rng = random.Random(42)
    cap = min(cfg.capacity_sectors // cfg.spp, cfg.units * 300)
    lpas = np.array(sorted(rng.sample(range(cap), 256)), dtype=np.int64)
    dev = device_lpas(cfg, lpas)
    assert dev.tolist() == [cfg.device_lpa(int(x)) for x in lpas]
    assert dev.tolist() == [device_lpa(cfg, int(x)) for x in lpas]
    assert host_lpas(cfg, dev).tolist() == lpas.tolist()
    assert [host_lpa(cfg, int(d)) for d in dev] == lpas.tolist()

    placed = place(cfg, lpas)
    blks, pgs = block_and_page(cfg, placed)
    assert block_ids(cfg, placed).tolist() == blks.tolist()
    for i, x in enumerate(lpas.tolist()):
        ch, chip, die, plane = cfg.physical(x)
        h_die, h_plane, offset = locate(cfg, x)
        u, b, p = block_page(cfg, x)
        assert (int(placed.die[i]), int(placed.plane[i]), int(placed.offset[i])) == (h_die, h_plane, offset)
        assert int(placed.channel[i]) == ch and int(placed.unit[i]) == cfg.unit(x) == u
        assert int(placed.host[i]) == cfg.host_channel(x)
        assert int(blks[i]) == u + cfg.units * b and int(pgs[i]) == p


def test_static_mapping_matches_mqsim_i2_physical_reads(binary, tmp_path):
    """After a block-aligned prefill, random reads in MQSim I2 (physical.csv) match address.place."""
    cfg = load("ocp", channels=4, chips=2, planes=4, aggregate_gb_s=128,
               pages_per_block=8, blocks_per_plane=16)
    span = cfg.units * cfg.pages_per_block  # 1 full block per plane
    rng = random.Random(19)
    sample = sorted(rng.sample(range(span), 48))
    batches = [
        Batch(-1, -1, 0, 0, tuple(Request(lpa, "W") for lpa in range(span))),
        Batch(0, 0, 0, cfg.interval_ns, tuple(Request(lpa, "R") for lpa in sample)),
    ]
    out = tmp_path / "i2-addr"
    simulate(cfg, batches, out, binary, physical=True)

    placed = place(cfg, np.array(sample, dtype=np.int64))
    _, expected_pages = block_and_page(cfg, placed)
    expected = {
        sample[i]: (int(placed.channel[i]), int(placed.die[i]), int(placed.plane[i]), int(expected_pages[i]))
        for i in range(len(sample))
    }
    seen = {}
    for row in csv.reader((out / "physical.csv").open()):
        if row[1] == "issue" and row[2] in {"48", "50"}:
            ch, chip, die, plane, _block, page, dev = map(int, row[3:10])
            lpa = host_lpa(cfg, dev)
            hbf_die = (ch * cfg.chips + chip) * cfg.dies + die
            seen[lpa] = (ch, hbf_die, plane, page)
    assert seen == expected


@pytest.mark.parametrize("preset,exp_dies,exp_bpd,exp_units", [
    ("ocp-16x64", 16, 64, 1024),
    ("ocp-16x32", 16, 32, 512),
])
def test_new_ocp_presets_validate_and_match_mqsim(binary, tmp_path, preset, exp_dies, exp_bpd, exp_units):
    """R10.3: ocp-16x64 and ocp-16x32 pass addrtrace.validate(), partition by die, and match MQSim."""
    from hbf.cli import pipeline
    from hbf.device.config import topology_name
    from hbf.frontend.addrtrace import read_trace, validate
    from hbf.frontend.kv.placement import partition_geometry
    from hbf.frontend.kv.tensors import Shape

    cfg = load(preset, blocks_per_plane=64, pages_per_block=64)
    assert (cfg.hbf_dies, cfg.banks_per_die, cfg.units) == (exp_dies, exp_bpd, exp_units)
    assert cfg.host_channels == 16 and cfg.dies_per_host_channel == 1
    assert topology_name(cfg) == preset
    parts, seg_banks, _ = partition_geometry(cfg, "die")
    assert (parts, seg_banks) == (exp_dies, exp_bpd)

    out = tmp_path / preset
    _, layers, _, _ = pipeline(cfg, Shape(1, 8, 128, 4096), "striped_contiguous", out, binary,
                               mode="dense", prefill_layout=True, plane_groups=(1, exp_bpd))
    trace = read_trace(out)
    validate(cfg, trace)
    with (out / "analysis_steps.csv").open() as f:
        est_row = next(r for r in csv.DictReader(f) if r["group"] == "1" and r["step"] == "0")
    mq_row = next(r for r in layers if r["step"] == 0)
    est_ns = float(est_row["est_batches_ns"])
    mq_ns = float(mq_row["mqsim_ns"])
    assert abs(est_ns - mq_ns) / mq_ns < 0.05, f"{preset}: est={est_ns} vs mqsim={mq_ns}"


def test_ocp_single_plane_partitions_and_times_each_die_separately(tmp_path):
    from hbf.backends.hbfsim.convert import hbfsim_geometry, physical_coords_array
    from hbf.backends.rounds.analysis import locate, plane_geometry
    from hbf.cli import main
    from hbf.frontend.kv.placement import partition_geometry

    cfg = load("ocp", planes=1)
    assert plane_geometry(cfg) == (64, 1)
    assert hbfsim_geometry(cfg).dies_per_channel == 4
    parts, banks, to_lpa = partition_geometry(cfg, "die")
    assert (parts, banks) == (64, 1)
    first_pages = to_lpa(np.arange(parts), 0)
    assert sorted(first_pages.tolist()) == list(range(cfg.units))
    addresses = to_lpa(0, np.arange(4))
    assert [locate(cfg, int(lpa)) for lpa in addresses] == [(0, 0, p) for p in range(4)]
    _, _, dies, planes, _, _, _ = physical_coords_array(cfg, addresses)
    assert dies.tolist() == planes.tolist() == [0] * 4

    out = tmp_path / "rounds"
    main(["run", "--backend", "rounds", "--topology", "ocp", "--planes", "1", "--layers", "1",
          "--heads", "1", "--context", "64", "--alloc", "packed", "--partition", "die", "--check-writes",
          "--output", str(out)])
    with (out / "analysis_layers.csv").open() as stream:
        assert float(next(csv.DictReader(stream))["est_ns"]) > 0
    assert json.loads((out / "meta.json").read_text())["batch"]["write_check"]["legal"]


def test_lifetime_die_partition_uses_preset_banks_per_die(tmp_path):
    """R10.3: lifetime --partition die uses each preset's banks_per_die (16 / 64 / 32)."""
    from hbf.lifetime.cli import build_parser, configure, run as run_lifetime
    from hbf.lifetime.geometry import Device

    for preset, exp_banks, exp_dies, exp_bpd in (
        ("ocp", 1024, 64, 16),
        ("ocp-16x64", 1024, 16, 64),
        ("ocp-16x32", 512, 16, 32),
    ):
        cfg = load(preset)
        dev = Device.from_config(cfg, partition="die")
        assert (dev.banks, dev.effective_dies, dev.effective_banks_per_die) == (exp_banks, exp_dies, exp_bpd)
        assert (dev.segment_banks, dev.parts) == (exp_bpd, exp_dies)

        args = build_parser().parse_args([
            "--analytic", "--no-calibrate", "--topology", preset, "--partition", "die",
            "--workload", "long32k", "--rd-threshold", "1e6", "--output", str(tmp_path / preset),
        ])
        run_cfg = configure(args)
        assert (run_cfg["banks"], run_cfg["dies"], run_cfg["banks_per_die"]) == (exp_banks, exp_dies, exp_bpd)
        rows = run_lifetime(tmp_path / preset, **run_cfg)
        assert len(rows) == 1
        assert {"tpot_m5_die_ms", "max_step_extra_die_ms", "tpot_m5_bank_ms", "max_step_extra_bank_ms"} <= set(rows[0])
        report = (tmp_path / preset / "report.md").read_text()
        assert preset in report and "TPOT′(die)" in report and "TPOT′(bank)" in report


def test_ocp_presets_have_512_gib_capacity():
    """R10 review fix: ocp, ocp-16x64, and ocp-16x32 all represent a 512 GiB HBF stack."""
    from hbf.lifetime.geometry import Device

    assert Config(16, 64).op_ratio == 0.0
    expected_bytes = 512 * 1024**3
    for preset in ("ocp", "ocp-16x64", "ocp-16x32"):
        cfg = load(preset, stacks=4, stack_interleave="page")
        physical_bytes = cfg.units * cfg.blocks_per_plane * cfg.pages_per_block * cfg.page_bytes
        assert physical_bytes == expected_bytes, (
            f"{preset}: expected {expected_bytes} B (512 GiB), got {physical_bytes} B"
        )
        assert cfg.op_ratio == xml_settings(cfg)["Overprovisioning_Ratio"] == 0.0
        assert cfg.stack_capacity_pages * cfg.page_bytes == physical_bytes
        assert cfg.stack_capacity_pages == Device(topology=preset).capacity_pages
        assert cfg.total_capacity_pages * cfg.page_bytes == 2**41
        assert cfg.lba(cfg.total_capacity_pages - 1) + cfg.spp == cfg.capacity_sectors
        with pytest.raises(ValueError, match="logical capacity"):
            cfg.lba(cfg.total_capacity_pages)


def test_lifetime_device_topology_resolution_and_mismatch_guard():
    """R10 review fix: Device(topology=...) resolves preset geometry and rejects conflicting banks."""
    from hbf.lifetime.geometry import Device

    for preset in ("ocp", "ocp-16x64", "ocp-16x32"):
        via_preset = Device(topology=preset, partition="die")
        via_config = Device.from_config(load(preset), partition="die")
        assert via_preset == via_config

    assert Device() == Device(topology="ocp")
    # Scaled-down tests with default topology="ocp" and explicit banks remain supported.
    scaled = Device(banks=64, pages_per_block=8, capacity_gib=1.0)
    assert (scaled.banks, scaled.effective_dies, scaled.effective_banks_per_die) == (64, 4, 16)
    # Conflicting explicit banks with a non-default topology must raise.
    with pytest.raises(ValueError, match="conflicts with topology"):
        Device(topology="ocp-16x32", banks=1024)
    with pytest.raises(ValueError, match="conflicts with topology"):
        Device(topology="ocp-16x64", banks=512)
