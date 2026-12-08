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
