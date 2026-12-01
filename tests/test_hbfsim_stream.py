"""Regression coverage for converting and sending one HBFSim layer at a time."""
from pathlib import Path

import numpy as np
import pytest

from hbf.backends.hbfsim import run
from hbf.backends.hbfsim.build import PIN
from hbf.device.config import ROOT, load
from hbf.frontend.addrtrace import AddressTrace, LayerChunk, make_meta, page_chunk


def _read_chunks(cfg):
    first = page_chunk(
        cfg, 0, 0, np.arange(12, dtype=np.int64),
        np.array(["R"] * 11 + ["D"]), "kv",
        subbatch=np.array([2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 2]),
    )
    second = page_chunk(
        cfg, 0, 2, np.arange(8, 20, dtype=np.int64), "R", "weight",
        subbatch=np.repeat([0, 1, 2], 4),
    )
    return first, LayerChunk(step=0, layer=1), second


def test_hbfsim_streaming_preserves_results_and_submits_before_consuming_next_layer(tmp_path, monkeypatch):
    binary = ROOT / ".build" / "hbfsim" / PIN[:12] / "build" / "hbfsim"
    if not binary.is_file():
        pytest.skip("HBFSim binary is not built (run scripts/hbfsim_build.sh)")
    cfg = load("ocp-8ch", stacks=4, stack_interleave="page", blocks_per_plane=4, pages_per_block=8)
    chunks = _read_chunks(cfg)
    meta = make_meta(cfg, resident=((0, 20),))
    kwargs = dict(binary=binary, speed_grade=1, die_blocking=True)
    eager = run.simulate_trace(cfg, AddressTrace(meta, list(chunks)), tmp_path / "eager", **kwargs)

    batches = []
    sessions = []
    original_session = run.HbfSimSession

    class ObservedSession(original_session):
        def __enter__(self):
            sessions.append(self)
            return super().__enter__()

        def run_physical_batch(self, batch_id, *args, **kwargs):
            batches.append(batch_id)
            return super().run_physical_batch(batch_id, *args, **kwargs)

    monkeypatch.setattr(run, "HbfSimSession", ObservedSession)

    def feed():
        yield chunks[0]
        assert batches == ["batch_0", "batch_1"]
        yield chunks[1]
        yield chunks[2]
        assert batches == ["batch_0", "batch_1", "batch_2", "batch_3", "batch_4"]

    streamed = run.simulate_trace(
        cfg, AddressTrace(meta, feed()), tmp_path / "streamed", streaming=True, **kwargs,
    )

    assert len(sessions) == 1
    assert streamed[:3] == eager[:3]
    assert {k: v for k, v in streamed[3].items() if k != "wall_seconds"} == {
        k: v for k, v in eager[3].items() if k != "wall_seconds"
    }
    assert streamed[3]["geometry"]["stacks"] == 4
    assert streamed[3]["geometry"]["speed_grade"] == 1
    assert streamed[3]["dropped_releases"] == 1
    assert streamed[3]["cls_counts"] == {"kv": 11, "weight": 12}
    for filename in ("batches.csv", "layers.csv", "steps.csv", "block_counts.csv"):
        assert (tmp_path / "eager" / filename).read_bytes() == (tmp_path / "streamed" / filename).read_bytes()


def test_hbfsim_streaming_rejects_writes_and_closes_session(tmp_path, monkeypatch):
    cfg = load("ocp-8ch")
    chunk = page_chunk(cfg, 0, 0, np.array([0], dtype=np.int64), "W", "prefill")
    closed = []

    class WritesRejectedSession:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def run_physical_batch(self, *args, **kwargs):
            pytest.fail("The unsupported write reached HBFSim")

    monkeypatch.setattr(run, "HbfSimSession", WritesRejectedSession)
    with pytest.raises(ValueError, match="read-only trace"):
        run.simulate_trace(cfg, AddressTrace(make_meta(cfg), iter([chunk])), tmp_path,
                           binary=Path("unused"), streaming=True)
    assert closed == [True]


@pytest.mark.parametrize("flag", ["write_replay", "collect_completions"])
def test_hbfsim_streaming_rejects_replay_and_full_completion_exports(tmp_path, flag):
    cfg = load("ocp-8ch")
    with pytest.raises(ValueError, match="streaming does not support"):
        run.simulate_trace(
            cfg, AddressTrace(make_meta(cfg), iter(())), tmp_path,
            binary=Path("unused"), streaming=True, **{flag: True},
        )
