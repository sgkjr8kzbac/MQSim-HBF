import numpy as np
import pytest

from hbf.backends.rounds.analysis import Protocol, analyze_trace, locate
from hbf.device.address import join_stack
from hbf.device.config import load
from hbf.frontend.addrtrace import page_chunk


def test_rounds_link_bound_uses_continuous_transfer_time():
    cfg = load("ocp-8ch", read_ns=4096)
    lpas = np.arange(49) * cfg.host_channels
    chunk = page_chunk(cfg, 0, 0, lpas, "R", "kv")

    (row,), _ = analyze_trace(cfg, [chunk], protocol=Protocol(None, ucie_grade=1))

    link_ns = 49 * cfg.page_bytes / 48
    assert row["rounds"] == 1
    assert row["link_rounds"] == row["protocol_rounds"] == 2
    assert row["bound_ns"] == pytest.approx(link_ns)
    assert row["t_protocol_ns"] == pytest.approx(link_ns - cfg.read_ns)
    assert row["t_channel_ns"] == 0
    assert row["bottleneck"] == "link"


@pytest.mark.parametrize("interleave", ["page", "row", "request"])
def test_rounds_lockstep_offsets_are_local_to_each_stack(interleave):
    cfg = load("ocp-16x64", stacks=2, stack_interleave=interleave)
    lpas = np.array([join_stack(cfg, stack, local)
                     for stack, offset in [(0, 0), (1, 1)]
                     for local in (offset * cfg.units, offset * cfg.units + 32 * cfg.host_channels)])
    chunk = page_chunk(cfg, 0, 0, lpas, "R", "kv")

    assert [locate(cfg, int(lpa)) for lpa in lpas] == [
        (0, 0, 0), (0, 32, 0), (0, 0, 1), (0, 32, 1),
    ]
    (row,), _ = analyze_trace(cfg, [chunk], groups=(64,), protocol=Protocol(None))
    assert row["rounds"] == row["protocol_rounds"] == 1
    assert row["bound_ns"] == cfg.read_ns


def test_addrtrace_validate_rejects_mismatched_burst_mask():
    from hbf.device.config import Config
    from hbf.frontend.addrtrace import AddressTrace, LayerChunk, make_meta, validate

    cfg = Config(channels=1, chips=1, planes=2, blocks_per_plane=4, pages_per_block=4)
    chunk = LayerChunk(
        step=0, layer=0,
        subbatch=np.array([0, 0], dtype=np.int64),
        request=np.array([0, 0], dtype=np.int64),
        op=np.array(["R", "R"], dtype="U1"),
        lpa=np.array([0, 1], dtype=np.int64),
        useful_bytes=np.array([64, 64], dtype=np.int64),
        burst_bytes=np.array([64, 64], dtype=np.int64),
        burst_runs=np.array([1, 1], dtype=np.int64),
        cls=np.array(["kv", "kv"], dtype="U8"),
        burst_mask=np.array([1], dtype=np.uint64),
    )
    trace = AddressTrace(meta=make_meta(cfg, resident=((0, 2),)), chunks=[chunk])
    with pytest.raises(ValueError, match="Burst masks"):
        validate(cfg, trace)


def test_trace_for_stack_row_interleave_preserves_tail_row_resident():
    from hbf.device.config import Config
    from hbf.frontend.addrtrace import AddressTrace, make_meta, trace_for_stack, validate

    cfg = Config(channels=1, chips=1, planes=4, stacks=2, stack_interleave="row",
                 blocks_per_plane=2, pages_per_block=2, op_ratio=0.07)
    # Each stack has 14 pages = 3 full rows (12) + 2-page tail row; stack 1 tail is global [26, 28).
    chunk = page_chunk(cfg, 0, 0, np.array([26, 27], dtype=np.int64), "R", "kv")
    trace = AddressTrace(meta=make_meta(cfg, resident=((0, 28),)), chunks=[chunk])
    sliced = trace_for_stack(cfg, trace, 1)
    assert sliced.meta["resident"] == [[0, 14]]
    from dataclasses import replace
    validate(replace(cfg, stacks=1), sliced)
