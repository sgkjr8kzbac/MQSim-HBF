"""Address trace interface (hbf/frontend/addrtrace.py): serialization, validation, and backend consumption."""
from collections import Counter

import numpy as np
import pytest

from hbf.backends.mqsim.run import simulate
from hbf.backends.mqsim.schedule import batches_from_trace
from hbf.backends.rounds.analysis import Protocol, analyze_trace
from hbf.device.config import load
from hbf.frontend.addrtrace import (AddressTrace, LayerChunk, iter_trace, make_meta, read_trace,
                                    validate, write_trace)
from hbf.frontend.kv.layouts import LAYOUTS
from hbf.frontend.kv.placement import BatchRequest, BatchSpec, PageTableLayout, generate_batch
from hbf.frontend.kv.tensors import Shape
from hbf.frontend.trace.synthetic import generate


def _chunk(step, layer, ops, lpas, *, sb=None, cls="kv"):
    n = len(lpas)
    return LayerChunk(
        step=step, layer=layer,
        subbatch=np.zeros(n, dtype=np.int64) if sb is None else np.asarray(sb, dtype=np.int64),
        request=np.zeros(n, dtype=np.int64),
        op=np.array(ops, dtype="U1"),
        lpa=np.asarray(lpas, dtype=np.int64),
        useful_bytes=np.full(n, 4096, dtype=np.int64),
        burst_bytes=np.full(n, 4096, dtype=np.int64),
        burst_runs=np.ones(n, dtype=np.int64),
        cls=np.full(n, cls, dtype="U8"),
    )


def test_addrtrace_roundtrip_and_both_backends(binary, tmp_path):
    """Write addr.npz/layers.npz/addr.json, read them back, and drive both MQSim and rounds backends."""
    cfg = load("ocp", channels=4, chips=2, planes=4, aggregate_gb_s=128,
               pages_per_block=8, blocks_per_plane=16)
    shape = Shape(2, 2, 128, 128)
    layout = LAYOUTS["striped_contiguous"](cfg, shape)
    accesses = list(generate(cfg, layout, "uniform_tokens", fraction=0.25, seed=9))
    proto = Protocol(256, host_order="trigger", ucie_grade=2)
    meta, chunks = iter_trace(cfg, layout, accesses, prefill=True, expected_steps=(0,),
                              protocol=proto, layout_name="striped_contiguous")
    out = tmp_path / "trace"
    out.mkdir()
    write_trace(out, meta, chunks)
    assert (out / "addr.npz").is_file() and (out / "layers.npz").is_file() and (out / "addr.json").is_file()

    loaded = read_trace(out)
    validate(cfg, loaded)
    assert loaded.meta["resident"] == [] and loaded.meta["protocol"]["mocs"] == 256

    layers_r, steps_r = analyze_trace(cfg, loaded.chunks, (1, 4), protocol=proto)
    assert len(layers_r) == 4 and len(steps_r) == 2

    batches = batches_from_trace(cfg, loaded.chunks)
    _, layers_m, _, stats = simulate(cfg, batches, tmp_path / "mqsim", binary)
    assert stats["unwritten_reads"] == 0 and any(r["step"] == 0 for r in layers_m)


def test_write_trace_preserves_npz_column_order_and_dtypes(tmp_path):
    first = _chunk(-1, 0, ["W", "W"], [2, 4], cls="prefill")
    first.lpa = np.arange(2, 6, dtype=">i4")[::2]
    first.cls = first.cls.astype("U7")
    second = _chunk(0, 1, ["R"], [4])

    write_trace(tmp_path, {}, iter((first, LayerChunk(0, 0, hbm_bytes=4096), second)))

    with np.load(tmp_path / "addr.npz") as archive:
        assert archive.files == ["step", "layer", "subbatch", "request", "op", "lpa",
                                 "useful_bytes", "burst_bytes", "burst_runs", "cls"]
        assert archive["step"].tolist() == [-1, -1, 0]
        assert archive["layer"].tolist() == [0, 0, 1]
        assert archive["lpa"].dtype == np.dtype("int64")
        assert archive["lpa"].tolist() == [2, 4, 4]
        assert archive["cls"].dtype == np.dtype("U8")
        assert archive["cls"].tolist() == ["prefill", "prefill", "kv"]


def test_address_trace_attributes_private_and_shared_snapshot_pages(tmp_path):
    cfg = load("ocp")
    spec = BatchSpec((BatchRequest(64, 16), BatchRequest(64, 16)), prefix_tokens=32)
    layout = PageTableLayout(cfg, Shape(1, 1, 128, 80), spec)
    requests = [set(int(lpa) for lpa in table[table >= 0]) for table in layout.snapshot.table]
    expected = {lpa: r for r, pages in enumerate(requests) for lpa in pages}
    expected.update(dict.fromkeys(requests[0] & requests[1], -1))
    assert set(expected.values()) == {-1, 0, 1}
    accesses = list(generate_batch(cfg, layout, "dense"))
    meta, chunks = iter_trace(cfg, layout, accesses, emit_placement_writes=True)
    write_trace(tmp_path, meta, chunks)
    trace = read_trace(tmp_path)
    validate(cfg, trace)
    prefill, reads = trace.chunks
    assert dict(zip(reads.lpa.tolist(), reads.request.tolist(), strict=True)) == expected
    assert dict(zip(prefill.lpa.tolist(), prefill.request.tolist(), strict=True)) == {
        int(lpa): expected.get(int(lpa), -1) for lpa in prefill.lpa
    }
    _, stream = iter_trace(cfg, layout, accesses, stream_reads=True)
    assert next(stream).request.tolist() == reads.request.tolist()


def test_read_trace_loads_npz_columns_once_and_preserves_layer_data(tmp_path, monkeypatch):
    chunks = [
        _chunk(-1, 0, ["W"], [10], cls="prefill"),
        _chunk(-1, 0, ["W"], [11], cls="prefill"),
        _chunk(-1, -1, ["W"], [20], cls="prefill"),
        LayerChunk(0, 0, hbm_bytes=4096, attended_tokens=16, tensor_tokens={"kv": 16}),
        _chunk(0, 1, ["R", "R"], [10, 20], sb=[0, 1]),
    ]
    write_trace(tmp_path, {"source": "test"}, chunks)
    with np.load(tmp_path / "addr.npz") as archive:
        archive_type = type(archive)
    get_member = archive_type.__getitem__
    accesses = Counter()

    def count_access(self, key):
        accesses[key] += 1
        return get_member(self, key)

    monkeypatch.setattr(archive_type, "__getitem__", count_access)
    loaded = read_trace(tmp_path)

    assert accesses["step"] == accesses["layer"] == 2  # one of each column per archive
    assert len(accesses) == 16
    assert all(count == 1 for key, count in accesses.items() if key not in ("step", "layer"))
    assert loaded.meta == {"source": "test"}
    assert [(c.step, c.layer, c.lpa.tolist()) for c in loaded.chunks] == [
        (-1, -1, [20]), (-1, 0, [10, 11]), (0, 0, []), (0, 1, [10, 20]),
    ]
    assert loaded.chunks[1].op.tolist() == ["W", "W"]
    assert loaded.chunks[1].cls.tolist() == ["prefill", "prefill"]
    assert loaded.chunks[2].hbm_bytes == 4096
    assert loaded.chunks[2].attended_tokens == 16
    assert loaded.chunks[2].tensor_tokens == {"kv": 16}
    assert loaded.chunks[3].subbatch.tolist() == [0, 1]


def test_read_trace_keeps_compatibility_with_minimal_empty_archives(tmp_path):
    (tmp_path / "addr.json").write_text("{}")
    empty = np.empty(0, dtype=np.int64)
    np.savez(tmp_path / "addr.npz", step=empty, layer=empty)
    np.savez(tmp_path / "layers.npz", step=empty)
    assert read_trace(tmp_path).chunks == []


@pytest.mark.parametrize(("filename", "column", "shape"), [
    ("addr.npz", "op", (1,)),
    ("addr.npz", "lpa", (3,)),
    ("addr.npz", "layer", (2, 1)),
    ("addr.npz", "step", ()),
    ("addr.npz", "step", (0,)),
    ("layers.npz", "hbm_bytes", (1,)),
])
def test_read_trace_rejects_mismatched_column_shapes(tmp_path, filename, column, shape):
    write_trace(tmp_path, {}, [_chunk(0, 0, ["R", "R"], [0, 1]),
                               LayerChunk(0, 1, hbm_bytes=4096)])
    path = tmp_path / filename
    with np.load(path) as archive:
        columns = {name: archive[name] for name in archive.files}
    columns[column] = np.resize(columns[column], shape)
    np.savez(path, **columns)

    reported = "layer" if column == "step" and shape == (0,) else column
    with pytest.raises(ValueError, match=rf"{filename}.*{reported}.*shape"):
        read_trace(tmp_path)


def test_read_trace_rejects_noncontiguous_pages_for_the_same_layer(tmp_path):
    chunks = [
        _chunk(-1, 0, ["W"], [10], cls="prefill"),
        _chunk(-1, -1, ["W"], [20], cls="prefill"),
        _chunk(-1, 0, ["W"], [30], cls="prefill"),
    ]
    write_trace(tmp_path, {}, chunks)
    with pytest.raises(ValueError, match=r"addr\.npz.*non-contiguous.*step -1, layer 0"):
        read_trace(tmp_path)


def test_read_trace_rejects_duplicate_layer_side_rows(tmp_path):
    write_trace(tmp_path, {}, [LayerChunk(0, 1, hbm_bytes=4096), LayerChunk(0, 1, hbm_bytes=8192)])
    with pytest.raises(ValueError, match=r"layers\.npz.*duplicate.*step 0, layer 1"):
        read_trace(tmp_path)


def test_addrtrace_validate_rejects_violations_and_allows_release_then_rewrite():
    cfg = load("ocp", channels=2, chips=2, planes=2, aggregate_gb_s=64,
               pages_per_block=4, blocks_per_plane=8)
    cap = cfg.capacity_sectors // cfg.spp
    b0 = [cfg.unit_lpa(0, p) for p in range(4)]

    # 1. LPA out of range
    t_oob = AddressTrace(make_meta(cfg, resident=[(0, cap)]), [_chunk(0, 0, ["R"], [cap])])
    with pytest.raises(ValueError, match="out of range"):
        validate(cfg, t_oob)

    # 2. Read of unwritten page (section 5.4.3 / error 0x7)
    t_unwritten = AddressTrace(make_meta(cfg, resident=[]), [_chunk(0, 0, ["R"], [b0[0]])])
    with pytest.raises(ValueError, match="unwritten"):
        validate(cfg, t_unwritten)

    # 3. Skip page in block (section 5.4.1)
    t_skip = AddressTrace(make_meta(cfg, resident=[]), [_chunk(-1, 0, ["W", "W"], [b0[0], b0[2]], cls="prefill")])
    with pytest.raises(ValueError, match="Out-of-order"):
        validate(cfg, t_skip)

    # 4. Page-0 rewrite while block still has live pages (section 5.4.1)
    t_live_erase = AddressTrace(make_meta(cfg, resident=[]), [
        _chunk(-1, 0, ["W", "W"], [b0[0], b0[1]], cls="prefill"),
        _chunk(0, 0, ["D"], [b0[0]], cls="refresh"),
        _chunk(1, 0, ["W"], [b0[0]], cls="refresh"),
    ])
    with pytest.raises(ValueError, match="live pages"):
        validate(cfg, t_live_erase)

    # 5. Releasing all live pages with 'D' allows clean page-0 auto-erase and sequential rewrite,
    #    and reading a released page after rewrite of only page 0 fails as unwritten.
    t_ok = AddressTrace(make_meta(cfg, resident=[]), [
        _chunk(-1, 0, ["W", "W"], [b0[0], b0[1]], cls="prefill"),
        _chunk(0, 0, ["R", "R", "D", "D"], [b0[0], b0[1], b0[0], b0[1]]),
        _chunk(1, 0, ["W", "R"], [b0[0], b0[0]], cls="refresh"),
    ])
    validate(cfg, t_ok)

    t_read_after_erase = AddressTrace(make_meta(cfg, resident=[]), [
        _chunk(-1, 0, ["W", "W"], [b0[0], b0[1]], cls="prefill"),
        _chunk(0, 0, ["D", "D"], [b0[0], b0[1]]),
        _chunk(1, 0, ["W", "R"], [b0[0], b0[1]]),
    ])
    with pytest.raises(ValueError, match="unwritten"):
        validate(cfg, t_read_after_erase)
