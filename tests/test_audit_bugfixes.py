"""Regression coverage for cache identity, read accounting, and replay ordering."""
import argparse
import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hbf.backends.hbfsim.convert import convert_trace, hbfsim_geometry
from hbf.backends.hbfsim.run import write_config
from hbf.config_options import add_options, option_overrides
from hbf.device.address import place
from hbf.device.config import load
from hbf.ext.kv_terms.kvspec import KVGroup, KVSpec
from hbf.ext.system import SystemOptions
from hbf.frontend.addrtrace import AddressTrace, make_meta, page_chunk
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.pages import iter_layer_pages
from hbf.frontend.trace.synthetic import generate
from hbf.lifetime import cli, clock
from hbf.lifetime.geometry import geometry_for, row_burst_bytes, shared_read_load
from hbf.models import ModelSpec


MODEL = ModelSpec("fixture", 1, 512, 4, 2, 128, 1024, 256)
PADDED = "int4:group=128,fused=1,pow2=1"


def test_calibration_device_mapping_identity(tmp_path, monkeypatch):
    fit = Mock(side_effect=lambda root, inputs, *args: {"directory": root.name, "inputs": inputs})
    monkeypatch.setattr(clock, "_fit_calibration", fit)
    first = clock.calibrate(tmp_path, MODEL.name, batches=(1, 2), device={"read_ns": 4096, "pages_per_block": 16})
    second = clock.calibrate(tmp_path, MODEL.name, batches=(1, 2), device={"read_ns": 8192, "pages_per_block": 16})
    again = clock.calibrate(tmp_path, MODEL.name, batches=(1, 2), device={"pages_per_block": 16, "read_ns": 4096})
    assert first["directory"] != second["directory"]
    assert again == first and fit.call_count == 2
    legacy = clock.calibrate(tmp_path, MODEL.name, batches=(1, 2), device=("--topology", "ocp"))
    inputs = legacy["inputs"]
    assert inputs["device"] == ["--topology", "ocp"]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    assert legacy["directory"] == f"calib-{digest}"


@pytest.mark.parametrize("n", [1, 5, 16, 19, 32])
@pytest.mark.parametrize("grouped", [False, True])
def test_padded_bursts_match_frontend(n, grouped):
    cfg = load("ocp")
    spec = KVSpec("all", {}, (KVGroup("all", (0,)),)) if grouped else None
    geo, fmt = geometry_for(MODEL, PADDED, kv_spec=spec)
    assert fmt.tensors[0].token_bytes == 256
    assert fmt.tensors[0].useful_token_bytes == 136
    layout = LAYOUTS["layer_contiguous"](cfg, Shape(1, 1, 128, n), tensors=fmt.tensors)
    (pages,) = iter_layer_pages(cfg, layout, generate(cfg, layout, "dense"))
    expected = int(pages.burst.sum())
    assert expected == n * 192
    assert geo.demand(np.array([n]))["burst_bytes"] / MODEL.kv_heads == expected
    assert geo.per_request_burst_bytes(np.array([n]))[0, 0] / MODEL.kv_heads == expected
    _, shared = geo.shared_prefix_read_load(np.array([n]), np.array([0]), np.array([n]))
    assert shared[0, 0] / MODEL.kv_heads == (n // 16) * 3072


@pytest.mark.parametrize("token_bytes,useful", [(256, 136), (40, 24), (17, 9)])
def test_padded_shared_page_burst_union(token_bytes, useful):
    tpp = 4096 // token_bytes
    for lo, hi in [(0, tpp), (1, 5), (3, tpp + 2), (tpp - 1, 2 * tpp), (4, 4)]:
        chunks = {(k // tpp, b) for k in range(lo, hi)
                  for b in range((k % tpp) * token_bytes // 64,
                                 -(-((k % tpp) * token_bytes + useful) // 64))}
        pages, wire = shared_read_load(lo, hi, 0, 2 * tpp, 0, tpp, token_bytes, useful)
        assert wire == len(chunks) * 64
        assert pages == len({page for page, _ in chunks})
    assert row_burst_bytes(2 * tpp + 5, tpp, token_bytes, token_bytes) == row_burst_bytes(
        2 * tpp + 5, tpp, token_bytes)


@pytest.mark.parametrize("weight_args,active", [
    (["--weights", "hbm"], False),
    (["--weights", "hbf"], True),
    (["--weights", "split", "--weight-hbf-layers", "1"], True),
    (["--weights", "split", "--weight-hbf-frac", "0.25"], True),
    (["--weights", "split"], True),
])
def test_lifetime_analytic_comparison_requires_weightless_hbf(tmp_path, monkeypatch, weight_args, active):
    config = cli.configure(cli.build_parser().parse_args([
        "--model", json.dumps(asdict(MODEL)), "--no-calibrate", "--hours", "0.01", "--warmup-h", "0",
        *weight_args]))
    geo, _ = geometry_for(MODEL)
    monkeypatch.setattr(cli, "make_clock", lambda *args: (clock.ConstantClock(1e6), geo, None))
    monkeypatch.setattr(cli, "simulate", lambda *args, **kwargs: SimpleNamespace(
        result={}, timeseries=[], request_times=None, segment_rows=lambda: []))
    reference = {"avg_pec_per_day": 1, "refresh_to_kv": 2, "kv_write_gb_s": 3, "req_per_s": 4}
    analytic = Mock(return_value=[reference])
    monkeypatch.setattr(cli, "analytic", analytic)
    rows, _ = cli._simulation_run(tmp_path, config)
    assert rows
    for row in rows:
        for key, value in reference.items():
            assert row[f"analytic_{key}"] == (None if active else value)
    assert bool(analytic.call_count) is not active


def test_boolean_false_overrides_saved_true():
    overrides = option_overrides(argparse.Namespace(strict_hbm_fit=False), SystemOptions, {"strict_hbm_fit": True})
    assert overrides["strict_hbm_fit"] is False


@pytest.mark.parametrize("argv,expected", [([], True), (["--strict-hbm-fit"], True),
                                           (["--no-strict-hbm-fit"], False)])
def test_optional_boolean_cli_overrides(argv, expected):
    parser = argparse.ArgumentParser()
    add_options(parser, SystemOptions, defaults_to_none=True)
    args = parser.parse_args(argv)
    assert args.strict_hbm_fit is (None if not argv else expected)
    assert option_overrides(args, SystemOptions, {"strict_hbm_fit": True})["strict_hbm_fit"] is expected


@pytest.mark.parametrize("stacks,interleave,allocation", [
    (stacks, interleave, allocation)
    for stacks, interleave in [(4, "page"), (4, "request"), (4, "row"), (1, "page")]
    for allocation in (["packed", "dedicated"] if stacks > 1 else ["packed", "dedicated", "vllm_pool"])
])
def test_virtual_prefix_copies_preserve_stack_and_bank(stacks, interleave, allocation):
    cfg = load("ocp-16x64", stacks=stacks, stack_interleave=interleave)
    shape = Shape(2, 2, 128, 1)
    batch = BatchSpec(tuple(BatchRequest(512) for _ in range(4)), allocation=allocation,
                      prefix_tokens=256, prefix_reads="per_request", align="row")
    layout = PageTableLayout(cfg, shape, batch)
    virtual_count = 0
    for r, layer, head, tensor, block in np.argwhere(layout.snapshot.table >= 0):
        if block >= layout.snapshot.prefix_blocks[r, tensor]:
            continue
        primary = int(layout.snapshot.table[r, layer, head, tensor, block])
        virtual = layout.lpa(layer, r * shape.kv_heads + head, tensor, block)
        physical = place(cfg, np.array([primary, virtual]))
        assert physical.stack[0] == physical.stack[1]
        assert physical.unit[0] == physical.unit[1]
        virtual_count += primary != virtual
        if primary != virtual:
            assert layout.decode(virtual) == (layer, r * shape.kv_heads + head, tensor, block)
    assert virtual_count > 0


def test_small_prefix_page_interleave_preserves_bank():
    cfg = load("ocp-16x64", stacks=4, stack_interleave="page")
    batch = BatchSpec((BatchRequest(16),) * 2, prefix_tokens=16, prefix_reads="per_request", align="row")
    layout = PageTableLayout(cfg, Shape(1, 1, 128, 1), batch)
    physical = place(cfg, np.array([layout.lpa(0, r, 0, 0) for r in range(2)]))
    assert physical.stack[0] == physical.stack[1]
    assert physical.unit[0] == physical.unit[1]


@pytest.mark.parametrize("key,value", [("hbf-capacity-gb", 128), ("hbf-capacity-bytes", 2**37),
                                       ("hbf-capacity-ratio", 2)])
def test_replay_rejects_capacity_overrides(tmp_path, key, value):
    cfg = load("ocp-16x64", blocks_per_plane=4)
    path = tmp_path / "replay.cfg"
    with pytest.raises(ValueError, match=key):
        write_config(cfg, path, overrides={key: value})
    assert not path.exists()


@pytest.mark.parametrize("field", ["stacks", "channels_per_stack", "dies_per_channel", "planes_per_die",
                                    "blocks_per_plane", "pages_per_block", "speed_grade"])
def test_replay_rejects_mismatched_explicit_geometry(tmp_path, field):
    cfg = load("ocp-16x64", blocks_per_plane=4)
    geom = hbfsim_geometry(cfg)
    mismatched = replace(geom, **{field: getattr(geom, field) + 1})
    with pytest.raises(ValueError, match="geometry"):
        write_config(cfg, tmp_path / "replay.cfg", geom=mismatched)
    assert write_config(cfg, tmp_path / "valid.cfg", geom=hbfsim_geometry(cfg, speed_grade=3),
                        speed_grade=3).speed_grade == 3


@pytest.mark.parametrize("ops,subbatches,rejected", [
    (["R", "R", "R"], [0, 1, 0], False),
    (["W", "R", "R"], [0, 1, 0], True),
    (["R", "W", "R"], [0, 1, 0], True),
    (["R", "R", "W"], [0, 1, 0], True),
    (["W", "R", "R"], [0, 0, 1], False),
])
def test_replay_subbatch_dependency_order(ops, subbatches, rejected):
    cfg = load("ocp-16x64", blocks_per_plane=4)
    chunk = page_chunk(cfg, 0, 0, np.array([0, 0, 0]), np.array(ops), "kv",
                       subbatch=np.array(subbatches))
    trace = AddressTrace(make_meta(cfg), [chunk])
    if rejected:
        with pytest.raises(ValueError, match="contiguous subbatch.*dependencies"):
            convert_trace(cfg, trace)
    else:
        converted = convert_trace(cfg, trace)
        assert [b.subbatch for b in converted.batches] == [0, 1]
        assert sum(len(b.lpa) for b in converted.batches) == 3
