"""Convert AddressTrace / Batch sequences into HBFSim raw-physical requests and replay traces.

Physical byte address encoding matches HBFSim's ``HbfController::decode``
(``src/host/hbf_controller.cpp:1473``):

    ppn = ((((stack * C + channel) * D + die) * P + plane) * B + block) * PPB + page
    byte_addr = ppn * page_bytes

Coordinates ``(host_channel, die, plane, block, page)`` are derived exclusively from
``hbf/device/address.py`` (OCP HBF v0.7.0 section 4.6 mapping).
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from ...device.address import device_lpa, place, split_stack
from ...device.config import topology_name
from ...frontend.pages import BURST_BYTES, burst_mask_runs, group_subbatches

READ_BYTES_MODES = ("burst", "useful", "page")

# OCP HBF v0.7.0 Table 2/4 limits enforced by HBFSim's HbfDevice constructor.
SPEED_GRADES = {
    1: {"max_channels": 8, "max_dies": 8, "payload_gb_s_per_ch": 48.0},
    2: {"max_channels": 16, "max_dies": 16, "payload_gb_s_per_ch": 96.0},
    3: {"max_channels": 16, "max_dies": 16, "payload_gb_s_per_ch": 192.0},
}


@dataclass(frozen=True)
class HbfSimGeometry:
    """Resolved HBFSim physical geometry matching a ``hbf.device.config.Config``."""
    stacks: int
    channels_per_stack: int
    dies_per_channel: int
    planes_per_die: int
    blocks_per_plane: int
    pages_per_block: int
    page_bytes: int
    speed_grade: int

    @property
    def total_channels(self) -> int:
        return self.stacks * self.channels_per_stack

    @property
    def total_dies(self) -> int:
        return self.total_channels * self.dies_per_channel

    @property
    def total_planes(self) -> int:
        return self.total_dies * self.planes_per_die

    @property
    def total_blocks(self) -> int:
        return self.total_planes * self.blocks_per_plane

    @property
    def total_pages(self) -> int:
        return self.total_blocks * self.pages_per_block

    @property
    def capacity_bytes(self) -> int:
        return self.total_pages * self.page_bytes


@dataclass(frozen=True)
class ConvertedRequest:
    """One contiguous HBFSim raw-physical transaction within a page."""
    lpa: int
    op: str
    addr: int
    bytes: int
    cls: str = "kv"
    useful_bytes: int = 4096
    burst_bytes: int = 4096
    burst_runs: int = 1
    page_first: bool = True


class ConvertedBatch:
    """One sub-batch of HBFSim raw-physical requests stored as NumPy columns.

    Columns: ``lpa``, ``op``, ``addr``, ``bytes``, ``cls``, ``useful_bytes``,
    ``burst_bytes``, ``burst_runs``. ``page_first`` identifies the first transaction
    from each source page when any page produced multiple transactions. The byte and
    run metadata describes the source page. Accessing ``.requests`` materializes a tuple of
    ``ConvertedRequest`` objects on demand for compatibility with legacy callers.
    """

    __slots__ = (
        "step",
        "layer",
        "subbatch",
        "arrival_ns",
        "lpa",
        "op",
        "addr",
        "bytes",
        "cls",
        "useful_bytes",
        "burst_bytes",
        "burst_runs",
        "page_first",
    )

    def __init__(
        self,
        step: int,
        layer: int,
        subbatch: int,
        arrival_ns: int,
        lpa=None,
        op=None,
        addr=None,
        bytes=None,
        cls=None,
        useful_bytes=None,
        burst_bytes=None,
        burst_runs=None,
        *,
        requests=None,
        page_first=None,
    ) -> None:
        # Backward-compatible 5-arg construction: ConvertedBatch(step, layer, sb, arrival_ns, requests)
        if requests is None and op is None and isinstance(lpa, (tuple, list)):
            requests = lpa
            lpa = None
        if requests is not None:
            reqs = tuple(requests)
            n = len(reqs)
            lpa_arr = np.fromiter((r.lpa for r in reqs), dtype=np.int64, count=n)
            op_arr = np.array([r.op for r in reqs], dtype="U1") if n else np.empty(0, dtype="U1")
            addr_arr = np.fromiter((r.addr for r in reqs), dtype=np.int64, count=n)
            bytes_arr = np.fromiter((r.bytes for r in reqs), dtype=np.int32, count=n)
            cls_arr = np.array([r.cls for r in reqs], dtype="U8") if n else np.empty(0, dtype="U8")
            useful_arr = np.fromiter((r.useful_bytes for r in reqs), dtype=np.int32, count=n)
            burst_arr = np.fromiter((r.burst_bytes for r in reqs), dtype=np.int32, count=n)
            runs_arr = np.fromiter((r.burst_runs for r in reqs), dtype=np.int32, count=n)
            starts = np.fromiter((r.page_first for r in reqs), dtype=bool, count=n)
            page_first = None if starts.all() else starts
        else:
            lpa_arr = np.asarray(lpa, dtype=np.int64)
            op_arr = np.asarray(op)
            addr_arr = np.asarray(addr, dtype=np.int64)
            bytes_arr = np.asarray(bytes, dtype=np.int32)
            cls_arr = np.asarray(cls)
            useful_arr = np.asarray(useful_bytes)
            burst_arr = np.asarray(burst_bytes)
            runs_arr = np.asarray(burst_runs)
        object.__setattr__(self, "step", int(step))
        object.__setattr__(self, "layer", int(layer))
        object.__setattr__(self, "subbatch", int(subbatch))
        object.__setattr__(self, "arrival_ns", int(arrival_ns))
        shape = (lpa_arr.size,)
        if page_first is not None and (page_first.shape != shape or page_first.dtype != bool):
            raise ValueError("HBFSim page_first must have one Boolean per transaction")
        object.__setattr__(self, "page_first", page_first)
        for name, column in (
            ("lpa", lpa_arr), ("op", op_arr), ("addr", addr_arr), ("bytes", bytes_arr),
            ("cls", cls_arr), ("useful_bytes", useful_arr), ("burst_bytes", burst_arr), ("burst_runs", runs_arr),
        ):
            if column.shape != shape:
                raise ValueError(f"HBFSim batch column {name!r} has shape {column.shape}, expected {shape}")
            object.__setattr__(self, name, column)

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __len__(self) -> int:
        return int(len(self.lpa))

    @property
    def requests(self) -> tuple[ConvertedRequest, ...]:
        """Materialize ``ConvertedRequest`` tuples on demand from the columnar arrays."""
        return tuple(
            ConvertedRequest(
                lpa=l,
                op=o,
                addr=a,
                bytes=nb,
                cls=c,
                useful_bytes=u,
                burst_bytes=b,
                burst_runs=r,
                page_first=first,
            )
            for l, o, a, nb, c, u, b, r, first in zip(
                self.lpa.tolist(),
                self.op.tolist(),
                self.addr.tolist(),
                self.bytes.tolist(),
                self.cls.tolist(),
                self.useful_bytes.tolist(),
                self.burst_bytes.tolist(),
                self.burst_runs.tolist(),
                [True] * len(self) if self.page_first is None else self.page_first.tolist(),
                strict=True,
            )
        )


@dataclass(frozen=True)
class ConvertedTrace:
    """Complete converted raw-physical trace ready for HBFSim execution."""
    geometry: HbfSimGeometry
    batches: tuple[ConvertedBatch, ...]
    resident: tuple[tuple[int, int], ...]
    resident_blocks_per_plane: int
    dropped_releases: int = 0
    cls_counts: dict[str, int] = None


def infer_speed_grade(cfg) -> int:
    """Default to Grade 1 for up to eight host channels, otherwise Grade 2."""
    return 1 if cfg.host_channels <= SPEED_GRADES[1]["max_channels"] else 2


def _check_page_geometry(cfg, geom=None):
    if cfg.page_bytes != 4096:
        raise ValueError(
            f"HBFSim requires 4096-byte pages; topology {topology_name(cfg)!r} has page_bytes={cfg.page_bytes}"
        )
    if geom is not None and geom.page_bytes != cfg.page_bytes:
        raise ValueError(f"HBFSim geometry page size {geom.page_bytes} differs from cfg.page_bytes={cfg.page_bytes}")


def hbfsim_geometry(cfg, speed_grade: int | None = None) -> HbfSimGeometry:
    """Map ``hbf.device.config.Config`` onto an HBFSim physical geometry.

    With ``hbf/patches/hbfsim/0002-relax-geometry-limits.patch``, one OCP HBF stack
    (``ocp`` 16×4×16, ``ocp-16x64`` 16×1×64, ``ocp-16x32`` 16×1×32, ``ocp-8ch`` 8×4×16)
    maps directly to ``stacks = cfg.stacks`` with exact §4.6 coordinates.
    """
    grade = infer_speed_grade(cfg) if speed_grade is None else int(speed_grade)
    if grade not in SPEED_GRADES:
        raise ValueError(f"Unsupported HBF speed grade {grade}; expected 1, 2, or 3")
    _check_page_geometry(cfg)

    if cfg.address_map == "ocp":
        total_ch = cfg.host_channels
        dies_per_ch = cfg.dies_per_host_channel
        planes_per_die = cfg.planes
    elif cfg.dies == 1 and cfg.planes == 1:
        total_ch = cfg.channels
        dies_per_ch = 1
        planes_per_die = cfg.chips
    else:
        total_ch = cfg.channels
        dies_per_ch = cfg.chips * cfg.dies
        planes_per_die = cfg.planes

    if total_ch != cfg.host_channels:
        raise ValueError(
            f"Topology {topology_name(cfg)!r} (address_map={cfg.address_map!r}, channels={cfg.channels}) "
            f"cannot map cleanly to HBFSim: {total_ch} channels per stack != {cfg.host_channels} host channels "
            "(use ocp, ocp-8ch, ocp-16x64, ocp-16x32, or a topology with <= 16 channels)"
        )

    geom = HbfSimGeometry(
        stacks=cfg.stacks,
        channels_per_stack=total_ch,
        dies_per_channel=dies_per_ch,
        planes_per_die=planes_per_die,
        blocks_per_plane=cfg.blocks_per_plane,
        pages_per_block=cfg.pages_per_block,
        page_bytes=cfg.page_bytes,
        speed_grade=grade,
    )
    if geom.total_planes != cfg.total_units:
        raise ValueError(
            f"Topology {topology_name(cfg)!r} cannot map losslessly to HBFSim "
            f"({geom.total_planes} mapped planes != {cfg.total_units} config units)"
        )
    return geom


def _resolve_geometry(cfg, geom):
    expected = hbfsim_geometry(cfg)
    if geom is None:
        return expected
    _check_page_geometry(cfg, geom)
    for field in ("stacks", "channels_per_stack", "dies_per_channel", "planes_per_die",
                  "blocks_per_plane", "pages_per_block"):
        actual, required = getattr(geom, field), getattr(expected, field)
        if actual != required:
            raise ValueError(f"HBFSim geometry {field}={actual} differs from the configured {required}")
    return geom


def encode_physical_address(
    geom: HbfSimGeometry,
    stack: int,
    channel: int,
    die: int,
    plane: int,
    block: int,
    page: int,
    offset: int = 0,
) -> int:
    """Encode ``(stack, channel, die, plane, block, page, offset)`` to HBFSim byte address."""
    ppn = (
        ((((stack * geom.channels_per_stack + channel) * geom.dies_per_channel + die)
          * geom.planes_per_die + plane)
         * geom.blocks_per_plane + block)
        * geom.pages_per_block + page
    )
    return ppn * geom.page_bytes + offset


def decode_physical_address(geom: HbfSimGeometry, byte_addr: int) -> tuple[int, int, int, int, int, int]:
    """Decode HBFSim physical byte address into ``(stack, channel, die, plane, block, page)``."""
    unit = byte_addr // geom.page_bytes
    page = unit % geom.pages_per_block
    unit //= geom.pages_per_block
    block = unit % geom.blocks_per_plane
    unit //= geom.blocks_per_plane
    plane = unit % geom.planes_per_die
    unit //= geom.planes_per_die
    die = unit % geom.dies_per_channel
    unit //= geom.dies_per_channel
    channel = unit % geom.channels_per_stack
    unit //= geom.channels_per_stack
    stack = unit % geom.stacks
    return stack, channel, die, plane, block, page


def physical_coords(cfg, lpa: int, *, geom: HbfSimGeometry | None = None) -> tuple[int, int, int, int, int, int]:
    """Scalar ``(stack, channel, die, plane, block, page)`` of global host ``lpa`` via ``device/address.py``."""
    _resolve_geometry(cfg, geom)
    stack, local = split_stack(cfg, lpa)
    if cfg.address_map == "ocp":
        dev = device_lpa(cfg, local)
        cph = cfg.core_channels_per_host
        core_ch = dev % cfg.channels
        chip = (dev // cfg.channels) % cfg.chips
        plane = (dev // (cfg.channels * cfg.chips)) % cfg.planes
        host_ch = core_ch // cph
        die = (core_ch % cph) + cph * chip
    else:
        ch, chip, die_idx, plane = cfg.physical(lpa)
        if cfg.dies == 1 and cfg.planes == 1:
            host_ch, die, plane = ch, 0, chip
        else:
            host_ch, die = ch, chip * cfg.dies + die_idx
    block, page = divmod(local // cfg.units, cfg.pages_per_block)
    return stack, host_ch, die, plane, block, page


def _physical_plane_coords(cfg, lpas):
    placed = place(cfg, lpas)
    if cfg.address_map == "ocp":
        cph = cfg.core_channels_per_host
        host_ch = placed.host
        core_ch = placed.channel
        if cfg.planes == 1:
            # The shared placement flattens chips into planes for this geometry.
            # OCP HBFSim keeps the chip in the die coordinate and plane is always zero.
            chip = (placed.unit // cfg.channels) % cfg.chips
            plane = np.zeros_like(core_ch)
        else:
            chip = placed.die % cfg.chips
            plane = placed.plane
        die = (core_ch % cph) + cph * chip
    else:
        if cfg.dies == 1 and cfg.planes == 1:
            host_ch = placed.die
            die = np.zeros_like(host_ch)
            plane = placed.plane
        else:
            host_ch = placed.channel
            die = placed.die % (cfg.chips * cfg.dies)
            plane = placed.plane
    return placed, host_ch, die, plane


def physical_coords_array(cfg, lpas, *, geom: HbfSimGeometry | None = None):
    """Vectorized ``(stack, channel, die, plane, block, page, byte_addr)`` via ``device/address.py``."""
    geom = _resolve_geometry(cfg, geom)
    placed, channel, die, plane = _physical_plane_coords(cfg, lpas)
    stack = placed.stack
    block = placed.offset // cfg.pages_per_block
    page = placed.offset % cfg.pages_per_block
    ppn = (
        ((((stack * geom.channels_per_stack + channel) * geom.dies_per_channel + die)
          * geom.planes_per_die + plane)
         * geom.blocks_per_plane + block)
        * geom.pages_per_block + page
    )
    byte_addr = ppn * geom.page_bytes
    return stack, channel, die, plane, block, page, byte_addr


def _physical_byte_addresses(cfg, lpas, geom):
    """Encode byte addresses without materializing the individual coordinate columns."""
    placed, host_ch, die, plane = _physical_plane_coords(cfg, lpas)
    channel = placed.stack * geom.channels_per_stack + host_ch
    physical_plane = (channel * geom.dies_per_channel + die) * geom.planes_per_die + plane
    return (physical_plane * (geom.blocks_per_plane * geom.pages_per_block) + placed.offset) * geom.page_bytes


def resident_block_count(cfg, resident) -> int:
    """Minimum prefix of blocks per plane ``[0, N)`` covering all ``resident`` LPA intervals."""
    if not resident:
        return 0
    max_offset = -1
    for lo, hi in resident:
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            continue
        last = hi - 1
        if cfg.stacks == 1:
            local_max = last
        elif cfg.stack_interleave == "page":
            local_max = last // cfg.stacks
        elif cfg.stack_interleave == "row":
            last_row = last // cfg.units
            local_max = (last_row // cfg.stacks) * cfg.units + (last % cfg.units)
        else:  # "request"
            s_lo = lo // cfg.stack_capacity_pages
            s_hi = last // cfg.stack_capacity_pages
            local_max = (cfg.stack_capacity_pages - 1) if s_hi > s_lo else (last % cfg.stack_capacity_pages)
        max_offset = max(max_offset, local_max // cfg.units)
    if max_offset < 0:
        return 0
    return int(max_offset // cfg.pages_per_block) + 1


def _request_bytes(op: str, useful_bytes: int, burst_bytes: int, page_bytes: int, read_bytes: str) -> int:
    """Resolve HBFSim TX ``bytes``: full page for writes; partial-page burst/useful bytes for reads."""
    if read_bytes not in READ_BYTES_MODES:
        raise ValueError(f"read_bytes must be one of {READ_BYTES_MODES}, got {read_bytes!r}")
    if op != "R" or read_bytes == "page":
        return page_bytes
    if read_bytes == "useful":
        val = useful_bytes if useful_bytes > 0 else (burst_bytes if burst_bytes > 0 else page_bytes)
    else:  # "burst": 64 B-aligned burst bytes covering wanted tokens (OCP §4.1)
        val = burst_bytes if burst_bytes > 0 else (useful_bytes if useful_bytes > 0 else page_bytes)
    return max(1, min(page_bytes, int(val)))


def _request_bytes_array(
    ops: np.ndarray,
    useful: np.ndarray,
    burst: np.ndarray,
    page_bytes: int,
    read_bytes: str,
) -> np.ndarray:
    """Vectorized HBFSim TX ``bytes``: full page for writes; partial-page burst/useful for reads."""
    if read_bytes not in READ_BYTES_MODES:
        raise ValueError(f"read_bytes must be one of {READ_BYTES_MODES}, got {read_bytes!r}")
    n = len(ops)
    if read_bytes == "page":
        return np.full(n, page_bytes, dtype=np.int32)
    if read_bytes == "useful":
        val = np.where(useful > 0, useful, np.where(burst > 0, burst, page_bytes))
    else:  # "burst": 64 B-aligned burst bytes covering wanted tokens (OCP §4.1)
        val = np.where(burst > 0, burst, np.where(useful > 0, useful, page_bytes))
    val = np.clip(val, 1, page_bytes).astype(np.int32, copy=False)
    return np.where(ops == "R", val, np.int32(page_bytes))


def convert_trace(
    cfg,
    trace,
    *,
    geom: HbfSimGeometry | None = None,
    interval_ns: int | None = None,
    read_bytes: str = "burst",
) -> ConvertedTrace:
    """Convert an ``AddressTrace`` into a ``ConvertedTrace`` for HBFSim raw-physical execution.

    * ``op == 'D'`` release records are dropped (raw-physical mode rejects logical invalidation).
    * ``burst`` submits every contiguous 64 B-aligned run at its page offset. Legacy
      traces with only byte counts use a page prefix, as does the synthetic ``useful``
      mode. ``page`` mode and all writes submit whole pages.
    * Arrival timestamps are assigned in ``(step, layer, subbatch)`` order spaced by
      ``interval_ns`` (default ``cfg.interval_ns``), matching MQSim's batch schedule.
    * ``cls`` is preserved on every request for write/erase attribution.
    """
    conversion = _TraceConversion(cfg, trace, geom, interval_ns, read_bytes, read_only=False)
    batches = tuple(conversion.batches)
    return ConvertedTrace(
        geometry=conversion.geometry,
        batches=batches,
        resident=conversion.resident,
        resident_blocks_per_plane=conversion.resident_blocks_per_plane,
        dropped_releases=conversion.dropped_releases,
        cls_counts=conversion.cls_counts,
    )


class _TraceConversion:
    """One-shot conversion with counters populated as the batches are consumed."""

    def __init__(self, cfg, trace, geom, interval_ns, read_bytes, *, read_only):
        if read_bytes not in READ_BYTES_MODES:
            raise ValueError(f"read_bytes must be one of {READ_BYTES_MODES}, got {read_bytes!r}")
        self.geometry = _resolve_geometry(cfg, geom)
        self.resident = tuple((int(lo), int(hi)) for lo, hi in trace.meta.get("resident", ()))
        self.resident_blocks_per_plane = resident_block_count(cfg, self.resident)
        self.dropped_releases = 0
        self.cls_counts: dict[str, int] = {}
        step_interval = cfg.interval_ns if interval_ns is None else int(interval_ns)
        self.batches = _iter_trace_batches(cfg, trace.chunks, self, step_interval, read_bytes, read_only)


def _class_counts(labels):
    """Count request classes in lexical order without sorting a homogeneous or two-run column."""
    if type(labels) is np.ndarray and labels.ndim == 1 and labels.dtype.kind == "U" and len(labels):
        changes = labels[1:] != labels[:-1]
        runs = int(np.count_nonzero(changes)) + 1
        if runs == 1:
            return [(str(labels[0]), len(labels))]
        if runs == 2:
            split = int(changes.argmax()) + 1
            return sorted(((str(labels[0]), split), (str(labels[split]), len(labels) - split)))
    tags, counts = np.unique(labels, return_counts=True)
    return zip(tags.tolist(), counts.tolist(), strict=True)


def _iter_trace_batches(cfg, chunks, conversion, step_interval, read_bytes, read_only):
    batch_index = 0
    counts = conversion.cls_counts
    for chunk in chunks:
        n = len(chunk)
        if not n:
            continue
        raw_ops = chunk.op
        masks = chunk.burst_mask
        if masks is not None and (masks.shape != raw_ops.shape or masks.dtype != np.uint64):
            raise ValueError("Burst masks must contain one unsigned 64-bit value per request")
        keep = raw_ops != "D"
        n_keep = int(keep.sum())
        if n_keep != n and masks is not None and np.any(masks[~keep]):
            raise ValueError("Burst mask belongs to a non-read request")
        conversion.dropped_releases += n - n_keep
        if n_keep == 0:
            continue
        if n_keep == n:
            ops = raw_ops
            sbs = chunk.subbatch
            lpas = chunk.lpa
            useful = chunk.useful_bytes
            burst = chunk.burst_bytes
            runs = chunk.burst_runs
            cls_arr = chunk.cls
        else:
            ops = raw_ops[keep]
            sbs = chunk.subbatch[keep]
            lpas = chunk.lpa[keep]
            useful = chunk.useful_bytes[keep]
            burst = chunk.burst_bytes[keep]
            runs = chunk.burst_runs[keep]
            cls_arr = chunk.cls[keep]
            if masks is not None:
                masks = masks[keep]

        bad = ~((ops == "R") | (ops == "W"))
        if np.any(bad):
            bad_op = str(ops[np.flatnonzero(bad)[0]])
            raise ValueError(f"Unsupported address trace op {bad_op!r}")

        if read_only and np.any(ops == "W"):
            raise ValueError("HBFSim streaming requires a read-only trace")

        if np.any(ops == "W"):
            # Gathering repeated IDs can move a read across a dependent write.
            sb_runs = sbs[np.r_[True, sbs[1:] != sbs[:-1]]]
            if len(np.unique(sb_runs)) != len(sb_runs):
                raise ValueError("Chunks containing writes require contiguous subbatch IDs; "
                                 "regrouping noncontiguous IDs could reorder read/write dependencies")

        for tag, cnt in _class_counts(cls_arr):
            counts[tag] = counts.get(tag, 0) + cnt

        addrs = _physical_byte_addresses(cfg, lpas, conversion.geometry)
        nbytes = _request_bytes_array(ops, useful, burst, cfg.page_bytes, read_bytes)

        sb_ids, slices = group_subbatches(sbs)
        for sb, sel in zip(sb_ids, slices):
            yield _convert_batch(
                None if masks is None else masks[sel], cfg.page_bytes, read_bytes,
                step=chunk.step,
                layer=chunk.layer,
                subbatch=sb,
                arrival_ns=batch_index * step_interval,
                lpa=lpas[sel],
                op=ops[sel],
                addr=addrs[sel],
                bytes=nbytes[sel],
                cls=cls_arr[sel],
                useful_bytes=useful[sel],
                burst_bytes=burst[sel],
                burst_runs=runs[sel],
            )
            batch_index += 1


def _convert_batch(masks, page_bytes, read_bytes, **columns):
    """Submit one address/length pair per burst run, keeping the source page metadata."""
    if masks is None:
        return ConvertedBatch(**columns)
    if masks.dtype != np.uint64:
        raise ValueError("Burst masks must be unsigned 64-bit integers")
    lengths = columns["bytes"]
    full_mask = (1 << (page_bytes // BURST_BYTES)) - 1
    specified = masks != 0
    if np.any(specified & ((masks > full_mask) | (columns["op"] != "R"))):
        raise ValueError("Burst mask selects units outside the page or belongs to a non-read request")
    full = masks == full_mask
    if np.any(full & ((columns["burst_bytes"] != page_bytes) | (columns["burst_runs"] != 1))):
        raise ValueError("Burst mask does not match the page's burst byte and run counts")
    has_offsets = specified & ~full
    partial = np.flatnonzero(has_offsets)
    if not len(partial):
        return ConvertedBatch(**columns)

    counts = np.ones(len(lengths), dtype=np.int64)
    offsets, sizes = [], []
    for index in partial:
        mask = int(masks[index])
        runs = (mask & ~(mask << 1)).bit_count()
        if runs != columns["burst_runs"][index] or mask.bit_count() * BURST_BYTES != columns["burst_bytes"][index]:
            raise ValueError("Burst mask does not match the page's burst byte and run counts")
        if read_bytes == "burst":
            counts[index] = runs
            for offset, size in burst_mask_runs(mask):
                offsets.append(offset)
                sizes.append(size)

    if read_bytes != "burst":
        return ConvertedBatch(**columns)

    first = np.cumsum(counts) - counts
    if np.all(counts == 1):
        columns["addr"][partial] += offsets
        return ConvertedBatch(**columns)
    repeated = np.repeat(np.arange(len(lengths)), counts)
    positions = np.flatnonzero(has_offsets[repeated])
    for name in ("lpa", "op", "addr", "bytes", "cls", "useful_bytes", "burst_bytes", "burst_runs"):
        columns[name] = columns[name][repeated]
    columns["addr"][positions] += offsets
    columns["bytes"][positions] = sizes
    page_first = np.zeros(len(repeated), dtype=bool)
    page_first[first] = True
    return ConvertedBatch(**columns, page_first=page_first)


def batches_to_converted(
    cfg,
    batches,
    *,
    geom: HbfSimGeometry | None = None,
    resident=(),
    read_bytes: str = "burst",
) -> ConvertedTrace:
    """Convert explicit ``Batch`` objects (preserving their exact ``arrival_ns``) to ``ConvertedTrace``."""
    if read_bytes not in READ_BYTES_MODES:
        raise ValueError(f"read_bytes must be one of {READ_BYTES_MODES}, got {read_bytes!r}")
    geom = _resolve_geometry(cfg, geom)
    resident_t = tuple((int(lo), int(hi)) for lo, hi in resident)
    out_batches: list[ConvertedBatch] = []
    cls_counts: dict[str, int] = {}
    for batch in batches:
        reqs, masks = [], []
        for req in batch.requests:
            mask = req.burst_mask
            if isinstance(mask, bool) or not isinstance(mask, Integral):
                raise ValueError("Burst mask must be an integer")
            mask = int(mask)
            if not 0 <= mask < 2**64:
                raise ValueError("Burst mask is outside the unsigned 64-bit page bitmap")
            if req.op == "D":
                if mask:
                    raise ValueError("Burst mask belongs to a non-read request")
            else:
                reqs.append(req)
                masks.append(mask)
        if not reqs:
            continue
        m = len(reqs)
        lpa = np.fromiter((req.lpa for req in reqs), dtype=np.int64, count=m)
        op = np.array([req.op for req in reqs], dtype="U1")
        useful = np.fromiter((req.useful_bytes for req in reqs), dtype=np.int32, count=m)
        burst = np.fromiter((req.burst_bytes for req in reqs), dtype=np.int32, count=m)
        runs = np.fromiter((req.burst_runs for req in reqs), dtype=np.int32, count=m)
        addr = _physical_byte_addresses(cfg, lpa, geom)
        nbytes = _request_bytes_array(op, useful, burst, cfg.page_bytes, read_bytes)
        cls_arr = np.where(op == "W", "prefill", "kv").astype("U8")
        for tag, cnt in _class_counts(cls_arr):
            cls_counts[tag] = cls_counts.get(tag, 0) + cnt
        out_batches.append(
            _convert_batch(
                np.asarray(masks, dtype=np.uint64) if any(masks) else None, cfg.page_bytes, read_bytes,
                step=batch.step,
                layer=batch.layer,
                subbatch=batch.subbatch,
                arrival_ns=batch.arrival_ns,
                lpa=lpa,
                op=op,
                addr=addr,
                bytes=nbytes,
                cls=cls_arr,
                useful_bytes=useful,
                burst_bytes=burst,
                burst_runs=runs,
            )
        )
    return ConvertedTrace(
        geometry=geom,
        batches=tuple(out_batches),
        resident=resident_t,
        resident_blocks_per_plane=resident_block_count(cfg, resident_t),
        dropped_releases=0,
        cls_counts=cls_counts,
    )


# Semantic class mapping for hbfsim-reference Ramulator-compatible text traces
# (HBFSim docs/guides/workload-replay.md section 2).
_REPLAY_SEMANTIC_KIND = {
    "kv": "shared_context",
    "prefill": "generated_context",
    "flush": "generated_context",
    "refresh": "generated_context",
    "relocate": "generated_context",
}


def write_replay_trace(path: Path, converted: ConvertedTrace) -> Path:
    """Write a Ramulator-compatible text trace (`0xADDR R|W bytes=... kind=... layer=...`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# HBFSim raw-physical replay trace generated by hbf.backends.hbfsim.convert\n")
        for batch in converted.batches:
            layer_idx = max(0, batch.layer)
            lines = [
                f"0x{addr:x} {op} bytes={nb} kind={_REPLAY_SEMANTIC_KIND.get(c, 'unknown')} layer={layer_idx}\n"
                for addr, op, nb, c in zip(
                    batch.addr.tolist(),
                    batch.op.tolist(),
                    batch.bytes.tolist(),
                    batch.cls.tolist(),
                )
            ]
            stream.writelines(lines)
    return path
