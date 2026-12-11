"""Address trace: the sole interface between the Python frontend and all backends (MQSim and rounds).

An address trace has three parts (docs/design/restructure.md section 3.1):
- ``addr.npz``: per-page records (step, layer, subbatch, request, op, lpa, useful_bytes,
  burst_bytes, burst_runs, cls). No arrival timestamps (backends assign arrival times in
  (step, layer, subbatch) order). Within the same (step, layer), writes precede reads.
- ``layers.npz``: per-(step, layer) side table covering every (step, layer), including layers
  with zero HBF pages (hbm_bytes, attended_tokens, attended_elements, hbf_elements, dequant_ops,
  tensor_tokens).
- ``addr.json``: device config digest, layout metadata, generation config, protocol options, and
  ``resident`` LPA intervals already stored in HBF at run start.
"""
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..device.address import _row_tail, block_and_page, join_stack, place, split_stacks, stack_block_page
from ..util import dump
from .pages import BURST_BYTES, UNATTRIBUTED_REQUEST, LayerPages, check_prefill_base, iter_layer_pages, schedule

VALID_OPS = frozenset(("R", "W", "D"))

EMPTY_I64 = np.zeros(0, dtype=np.int64)
EMPTY_OP = np.zeros(0, dtype="U1")
EMPTY_CLS = np.zeros(0, dtype="U8")

_PAGE_COLUMNS = ("subbatch", "request", "op", "lpa", "useful_bytes", "burst_bytes", "burst_runs", "cls")
_LAYER_COLUMNS = ("layer", "hbm_bytes", "attended_tokens", "attended_elements", "hbf_elements",
                  "dequant_ops", "tensor_tokens")


@dataclass
class LayerChunk:
    """One (step, layer) slice of an address trace (page arrays + side-table demand row)."""
    step: int
    layer: int
    subbatch: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    request: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    op: np.ndarray = field(default_factory=lambda: EMPTY_OP)
    lpa: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    useful_bytes: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    burst_bytes: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    burst_runs: np.ndarray = field(default_factory=lambda: EMPTY_I64)
    cls: np.ndarray = field(default_factory=lambda: EMPTY_CLS)
    hbm_bytes: int = 0
    attended_tokens: int = 0
    attended_elements: int = 0
    hbf_elements: int = 0
    dequant_ops: float = 0.0
    tensor_tokens: dict = field(default_factory=dict)
    burst_mask: np.ndarray | None = None  # optional uint64 bitmap per 4 KiB page

    def __len__(self):
        return len(self.lpa)

    def read_pages(self, select=None):
        """Return a ``LayerPages`` view of the read (op == 'R') records in this chunk."""
        subbatch = self.subbatch if len(self.subbatch) else None
        burst_mask = self.burst_mask
        request_ids = self.request if len(self.request) else None
        if select is None and len(self.lpa) and (self.op == "R").all():
            lpa, useful, burst, runs = self.lpa, self.useful_bytes, self.burst_bytes, self.burst_runs
        else:
            mask = self.op == "R" if select is None else (self.op == "R") & select
            lpa = self.lpa[mask]
            useful = self.useful_bytes[mask]
            burst = self.burst_bytes[mask]
            runs = self.burst_runs[mask]
            if request_ids is not None:
                request_ids = request_ids[mask]
            if subbatch is not None:
                subbatch = subbatch[mask]
            if burst_mask is not None:
                burst_mask = burst_mask[mask]
        return LayerPages(
            self.step, self.layer, lpa, np.zeros(len(lpa), dtype=np.int64),
            useful, burst, runs,
            hbm_bytes=self.hbm_bytes, attended_tokens=self.attended_tokens,
            tensor_tokens=self.tensor_tokens, dequant_ops=self.dequant_ops,
            attended_elements=self.attended_elements, hbf_elements=self.hbf_elements, subbatch=subbatch,
            burst_mask=burst_mask, request_ids=request_ids,
        )


def page_chunk(cfg, step, layer, lpa, op, cls, *, subbatch=None, request=0):
    """``LayerChunk`` of whole-page records: useful and burst bytes are one page, one burst run each.

    ``op``, ``cls``, and ``request`` are one value for every record or per-record arrays; ``subbatch`` defaults to
    consecutive sub-batches of ``cfg.batch_pages`` records.
    """
    n = len(lpa)
    return LayerChunk(
        step=step, layer=layer,
        subbatch=np.arange(n, dtype=np.int64) // cfg.batch_pages if subbatch is None else subbatch,
        request=np.full(n, request, dtype=np.int64),
        op=np.full(n, op, dtype="U1") if isinstance(op, str) else op,
        lpa=lpa,
        useful_bytes=np.full(n, cfg.page_bytes, dtype=np.int64),
        burst_bytes=np.full(n, cfg.page_bytes, dtype=np.int64),
        burst_runs=np.ones(n, dtype=np.int64),
        cls=np.full(n, cls, dtype="U8") if isinstance(cls, str) else cls,
    )


@dataclass
class AddressTrace:
    """Address trace metadata and ordered layers, optionally streamed by a backend that supports it."""
    meta: dict
    chunks: list[LayerChunk] | Iterator[LayerChunk]


def device_digest(cfg):
    """Stable SHA-256 digest of a device ``Config``."""
    payload = json.dumps(asdict(cfg), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def make_meta(cfg, *, layout_meta=None, config_meta=None, protocol=None, resident=()):
    return {
        "device_sha256": device_digest(cfg),
        "stacks": cfg.stacks,
        "stack_interleave": cfg.stack_interleave,
        "layout": layout_meta,
        "config": config_meta,
        "protocol": None if protocol is None else asdict(protocol),
        "resident": [[int(lo), int(hi)] for lo, hi in resident],
    }


class TraceValidator:
    """Streaming validator for address-trace invariants (section 3.1, §5.4.1, §5.4.3).

    Checks:
    1. Every LPA is within ``[0, capacity_pages)``.
    2. Every read (``op == 'R'``) hits a page that is either in ``resident`` (and not released)
       or currently written (OCP §5.4.3, Table 12 error 0x7).
    3. Every write (``op == 'W'``) obeys sequential in-block write order (§5.4.1) with liveness:
       writing page 0 of a block requires all pages of that block to be either released (``D``)
       or never written; writing page ``p > 0`` requires ``p == next_page`` of that block.
    """

    def __init__(self, cfg, resident=()):
        self.cfg = cfg
        self.cap = cfg.total_capacity_pages
        self.ppb = cfg.pages_per_block
        self.resident = tuple((int(lo), int(hi)) for lo, hi in resident)
        # Per-block state for blocks touched by W or D (lazily initialised from resident intervals):
        # (stack, unit, block) -> [next_page, live_set]
        self._blocks = {}

    def _in_resident(self, lpa):
        for lo, hi in self.resident:
            if lo <= lpa < hi:
                return True
        return False

    def _resident_pages_in_block(self, stack, unit, block):
        """Return set of pages [0..ppb) of (stack, unit, block) that lie in ``self.resident``."""
        if not self.resident:
            return set()
        pages = set()
        for p in range(self.ppb):
            # The last physical block can be only partly addressable after capacity reservation.
            try:
                local = self.cfg.unit_lpa(unit, block * self.ppb + p)
            except ValueError:
                break
            if self.cfg.stack_interleave == "request" and local >= self.cfg.stack_capacity_pages:
                break
            lpa = join_stack(self.cfg, stack, local)
            if lpa >= self.cap:
                break
            if self._in_resident(lpa):
                pages.add(p)
        return pages

    def _get_block(self, stack, unit, block):
        key = (stack, unit, block)
        state = self._blocks.get(key)
        if state is None:
            live = self._resident_pages_in_block(stack, unit, block)
            nxt = (max(live) + 1) if live else 0
            state = [nxt, live]
            self._blocks[key] = state
        return state

    def feed(self, chunk: LayerChunk):
        if not isinstance(chunk.lpa, np.ndarray) or chunk.lpa.ndim != 1:
            raise ValueError("Address trace lpa must be a one-dimensional array")
        n = len(chunk.lpa)
        shape = (n,)
        for name in ("subbatch", "request", "op", "useful_bytes", "burst_bytes", "burst_runs", "cls"):
            column = getattr(chunk, name)
            if not isinstance(column, np.ndarray) or column.shape != shape:
                raise ValueError(f"Address trace {name} must contain one value per record")
        masks = chunk.burst_mask
        if masks is not None:
            if not isinstance(masks, np.ndarray) or masks.shape != shape or masks.dtype != np.uint64:
                raise ValueError("Burst masks must contain one unsigned 64-bit value per record")
            specified = masks != 0
            full_mask = (1 << min(self.cfg.page_bytes // BURST_BYTES, 64)) - 1
            if np.any(specified & ((masks > full_mask) | (chunk.op != "R"))):
                raise ValueError("Burst mask selects units outside the page or belongs to a non-read record")
            full = specified & (masks == full_mask)
            if np.any(full & ((chunk.burst_bytes != full_mask.bit_count() * BURST_BYTES) |
                              (chunk.burst_runs != 1))):
                raise ValueError("Burst mask does not match the record's burst byte and run counts")
            for i in np.flatnonzero(specified & ~full):
                mask = int(masks[i])
                runs = (mask & ~(mask << 1)).bit_count()
                if chunk.burst_bytes[i] != mask.bit_count() * BURST_BYTES or chunk.burst_runs[i] != runs:
                    raise ValueError("Burst mask does not match the record's burst byte and run counts")
        if n == 0:
            return
        lpas = chunk.lpa
        if int(lpas.min()) < 0 or int(lpas.max()) >= self.cap:
            bad = int(lpas[(lpas < 0) | (lpas >= self.cap)][0])
            raise ValueError(f"Address trace LPA {bad} out of range [0, {self.cap})")
        ops = chunk.op
        # Fast path: pure-read chunk where every LPA lies inside untouched resident intervals.
        if (ops == "R").all() and not self._blocks and self.resident:
            lo_min, hi_max = int(lpas.min()), int(lpas.max())
            if any(lo <= lo_min and hi_max < hi for lo, hi in self.resident):
                return
            if len(self.resident) > 1:
                covered = np.zeros(n, dtype=bool)
                for lo, hi in self.resident:
                    covered |= (lpas >= lo) & (lpas < hi)
                if covered.all():
                    return
        # Fast path: pure-write chunk that writes contiguous LPAs starting on block page 0 on clean blocks.
        if (ops == "W").all() and not self.resident and not self._blocks:
            placed = place(self.cfg, lpas)
            blks, pgs = block_and_page(self.cfg, placed)
            # Validate sequential order per block via numpy when every block starts at page 0.
            order = np.lexsort((np.arange(n, dtype=np.int64), blks))
            sb, sp = blks[order], pgs[order]
            starts = np.empty(n, dtype=bool)
            starts[0] = True
            starts[1:] = sb[1:] != sb[:-1]
            idx = np.flatnonzero(starts)
            counts = np.diff(np.append(idx, n))
            expected_pg = np.arange(n, dtype=np.int64) - np.repeat(idx, counts)
            if (sp == expected_pg).all():
                st_arr = placed.stack[order]
                u_arr = placed.unit[order]
                b_in_plane = (placed.offset[order] // self.ppb)
                for start_i, cnt in zip(idx.tolist(), counts.tolist()):
                    st = int(st_arr[start_i])
                    u = int(u_arr[start_i])
                    b = int(b_in_plane[start_i])
                    self._blocks[st, u, b] = [cnt, set(range(cnt))]
                return
        # General element-wise validation (handles mixed W/R/D, auto-erase, liveness).
        for op, lpa in zip(ops.tolist(), lpas.tolist()):
            if op not in VALID_OPS:
                raise ValueError(f"Invalid address trace op {op!r}")
            stack, unit, block, page = stack_block_page(self.cfg, lpa)
            if op == "R":
                state = self._blocks.get((stack, unit, block))
                if state is not None:
                    live = page in state[1]
                else:
                    live = self._in_resident(lpa)
                if not live:
                    raise ValueError(f"Read of unwritten page LPA {lpa} (stack {stack}, unit {unit}, block {block}, "
                                     f"page {page}; OCP section 5.4.3 / Table 12 error 0x7)")
            elif op == "D":
                state = self._get_block(stack, unit, block)
                state[1].discard(page)
            else:  # "W"
                state = self._get_block(stack, unit, block)
                nxt, live = state
                if page == 0:
                    if live:
                        raise ValueError(f"Write to page 0 of block (stack {stack}, unit {unit}, block {block}) "
                                         f"would erase {len(live)} live pages (OCP section 5.4.1)")
                    state[0] = 1
                    state[1] = {0}
                else:
                    if page != nxt:
                        raise ValueError(f"Out-of-order write to (stack {stack}, unit {unit}, block {block}, "
                                         f"page {page}); expected page {nxt} (OCP section 5.4.1)")
                    state[0] = page + 1
                    live.add(page)


def trace_for_stack(cfg, trace: AddressTrace, stack_id: int) -> AddressTrace:
    """Slice a multi-stack ``AddressTrace`` down to a single stack with stack-local LPAs.

    Useful for single-stack MQSim verification of one stack of a multi-stack trace.
    """
    from dataclasses import replace
    if not 0 <= stack_id < cfg.stacks:
        raise ValueError(f"stack_id {stack_id} out of range [0, {cfg.stacks})")
    single_cfg = replace(cfg, stacks=1)
    resident_local = []
    for lo, hi in trace.meta.get("resident", ()):
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            continue
        if cfg.stacks == 1:
            resident_local.append((lo, hi))
        elif cfg.stack_interleave == "page":
            first = lo + (stack_id - lo) % cfg.stacks
            last = hi - 1 - (hi - 1 - stack_id) % cfg.stacks
            if first <= last:
                resident_local.append((first // cfg.stacks, last // cfg.stacks + 1))
        elif cfg.stack_interleave == "request":
            s_lo = stack_id * cfg.stack_capacity_pages
            s_hi = (stack_id + 1) * cfg.stack_capacity_pages
            a, b = max(lo, s_lo), min(hi, s_hi)
            if a < b:
                resident_local.append((a - s_lo, b - s_lo))
        else:  # "row"
            # Full rows interleave across stacks; any final partial row is packed per stack.
            u = cfg.units
            tail_start, tail = _row_tail(cfg)
            full_end = tail_start * cfg.stacks
            parts = []
            if lo < full_end:
                f_hi = min(hi, full_end)
                r_lo = lo // u
                r_hi = (f_hi - 1) // u
                first_r = r_lo + (stack_id - r_lo) % cfg.stacks
                last_r = r_hi - (r_hi - stack_id) % cfg.stacks
                if first_r <= last_r:
                    a = (first_r // cfg.stacks) * u + (lo % u if first_r == r_lo else 0)
                    b = (last_r // cfg.stacks) * u + ((f_hi - 1) % u if last_r == r_hi else u - 1) + 1
                    parts.append((a, b))
            if tail and hi > full_end:
                t_lo = full_end + stack_id * tail
                t_hi = t_lo + tail
                a, b = max(lo, t_lo), min(hi, t_hi)
                if a < b:
                    parts.append((tail_start + a - t_lo, tail_start + b - t_lo))
            if len(parts) == 2 and parts[0][1] == parts[1][0]:
                resident_local.append((parts[0][0], parts[1][1]))
            else:
                resident_local.extend(parts)
    meta = dict(trace.meta)
    meta["device_sha256"] = device_digest(single_cfg)
    meta["stacks"] = 1
    meta["resident"] = [[int(a), int(b)] for a, b in resident_local]
    meta["source_stack"] = int(stack_id)
    out_chunks = []
    for ch in trace.chunks:
        if not len(ch):
            out_chunks.append(ch)
            continue
        stacks, local = split_stacks(cfg, ch.lpa)
        mask = stacks == stack_id
        if mask.any():
            out_chunks.append(LayerChunk(
                step=ch.step, layer=ch.layer,
                subbatch=ch.subbatch[mask], request=ch.request[mask],
                op=ch.op[mask], lpa=local[mask],
                useful_bytes=ch.useful_bytes[mask], burst_bytes=ch.burst_bytes[mask],
                burst_runs=ch.burst_runs[mask], cls=ch.cls[mask],
                burst_mask=None if ch.burst_mask is None else ch.burst_mask[mask],
                hbm_bytes=ch.hbm_bytes, attended_tokens=ch.attended_tokens,
                attended_elements=ch.attended_elements, hbf_elements=ch.hbf_elements,
                dequant_ops=ch.dequant_ops, tensor_tokens=ch.tensor_tokens,
            ))
        else:
            out_chunks.append(LayerChunk(
                step=ch.step, layer=ch.layer,
                hbm_bytes=ch.hbm_bytes, attended_tokens=ch.attended_tokens,
                attended_elements=ch.attended_elements, hbf_elements=ch.hbf_elements,
                dequant_ops=ch.dequant_ops, tensor_tokens=ch.tensor_tokens,
            ))
    return AddressTrace(meta=meta, chunks=out_chunks)


def validate(cfg, trace: AddressTrace):
    """Validate an ``AddressTrace`` against ``cfg``; raises ``ValueError`` on any violation."""
    validator = TraceValidator(cfg, trace.meta.get("resident", ()))
    for chunk in trace.chunks:
        validator.feed(chunk)


def iter_trace(cfg, layout, accesses, *, prefill=False, emit_placement_writes=False, expected_steps=(),
               protocol=None, layout_name=None, config_meta=None, stream_reads=False, request_heads=None):
    """Build ``(meta, chunk_iterator)`` streaming by ``(step, layer)`` from logical accesses.

    * Read-only runs without prefill set ``resident = [(layout.base, layout.base + layout.span)]``.
    * Runs with prefill, placement write history (``emit_placement_writes``), or explicit write
      accesses set ``resident = []`` and emit ``op='W'`` records (before any ``op='R'`` records
      within the same ``(step, layer)``).
    * Every ``(step, layer)`` in ``expected_steps x range(layout.shape.layers)`` (plus any step
      seen in ``accesses``) yields a ``LayerChunk``, even when it has zero HBF pages.
    * ``request_heads`` identifies the KV heads per request in emulated batches. An operation with
      no single request owner, such as a coalesced read shared by several requests, has ID -1.
    """
    accesses = list(accesses)
    if request_heads is None:
        request_heads = getattr(layout, "heads", layout.shape.kv_heads)
    use_placement_writes = bool(emit_placement_writes and hasattr(layout, "snapshot"))
    has_writes = prefill or use_placement_writes or any(a.op == "W" for a in accesses)
    resident = () if has_writes else ((layout.base, layout.base + layout.span),)
    meta = make_meta(
        cfg,
        layout_meta={"name": layout_name, "base": layout.base, "span": layout.span,
                     "layers": layout.shape.layers, "kv_heads": layout.shape.kv_heads,
                     "head_dim": layout.shape.head_dim, "context": layout.shape.context},
        config_meta=config_meta,
        protocol=protocol,
        resident=resident,
    )

    if stream_reads:
        if has_writes:
            raise ValueError("Streaming address traces require read-only accesses")
        return meta, _iter_read_chunks(cfg, layout, accesses, expected_steps, request_heads)

    def _chunks():
        limit = cfg.batch_pages
        # 1a. Placement snapshot write history (prefill/padding + decode flush + aged-out releases).
        if use_placement_writes:
            snap = layout.snapshot
            w_lpas_parts, w_cls_parts, w_request_parts = [], [], []
            for arr, kind, owner in zip(snap.history, snap.history_kinds, snap.history_requests, strict=True):
                if len(arr):
                    w_lpas_parts.append(arr)
                    tag = "flush" if kind == "decode" else "prefill"
                    w_cls_parts.append(np.full(len(arr), tag, dtype="U8"))
                    w_request_parts.append(np.broadcast_to(owner, arr.shape))
            if w_lpas_parts:
                w_lpas = np.concatenate(w_lpas_parts)
                w_cls = np.concatenate(w_cls_parts)
                n_w = len(w_lpas)
                w_sb = np.arange(n_w, dtype=np.int64) // limit
                w_op = np.full(n_w, "W", dtype="U1")
                dead = snap.dead_lpas()
                request_ids = np.concatenate(w_request_parts + [
                    np.broadcast_to(owner, arr.shape)
                    for arr, owner in zip(snap.dead, snap.dead_requests, strict=True)
                ])
                if len(dead):
                    next_sb = int(w_sb[-1]) + 1
                    n_d = len(dead)
                    lpas = np.concatenate([w_lpas, dead])
                    sb = np.concatenate([w_sb, next_sb + np.arange(n_d, dtype=np.int64) // limit])
                    op = np.concatenate([w_op, np.full(n_d, "D", dtype="U1")])
                    cls_arr = np.concatenate([w_cls, np.full(n_d, "kv", dtype="U8")])
                else:
                    lpas, sb, op, cls_arr = w_lpas, w_sb, w_op, w_cls
                yield page_chunk(cfg, -1, -1, lpas, op, cls_arr, subbatch=sb, request=request_ids)
        # 1b. Prefill writes at step -1, layer -1 (if requested).
        elif prefill:
            if any(a.op == "W" for a in accesses):
                raise ValueError("--prefill writes the whole layout; the accesses must not contain writes")
            check_prefill_base(cfg, layout)
            yield page_chunk(cfg, -1, -1, np.arange(layout.base, layout.base + layout.span, dtype=np.int64),
                             "W", "prefill",
                             request=UNATTRIBUTED_REQUEST if request_heads < layout.shape.kv_heads else 0)

        # 2. Explicit writes (e.g. write_then_read at step -1), scheduled via schedule().
        write_accesses = [a for a in accesses if a.op == "W"]
        writes_by_sl = {}
        if write_accesses:
            for batch in schedule(cfg, layout, write_accesses, request_heads=request_heads):
                writes_by_sl.setdefault((batch.step, batch.layer), []).append(batch)

        # 3. Read pages by (step, layer) via iter_layer_pages (which validates all accesses).
        reads_by_sl = {}
        for lp in iter_layer_pages(cfg, layout, accesses, request_heads=request_heads):
            reads_by_sl[lp.step, lp.layer] = lp

        # Determine all (step, layer) keys in sorted order.
        seen_steps = {s for s, _ in reads_by_sl} | {s for s, _ in writes_by_sl}
        read_steps = sorted(set(expected_steps) | {s for s in seen_steps if s >= 0})
        write_only_keys = sorted(k for k in writes_by_sl if k[0] < 0)

        def _emit_key(step, layer, include_empty_layer):
            w_batches = writes_by_sl.pop((step, layer), ())
            lp = reads_by_sl.pop((step, layer), None)
            if not w_batches and lp is None and not include_empty_layer:
                return None
            parts_sb, parts_op, parts_lpa, parts_u, parts_b, parts_r, parts_cls, parts_req = [], [], [], [], [], [], [], []
            sb_offset = 0
            if w_batches:
                for idx, batch in enumerate(w_batches):
                    m = len(batch.requests)
                    parts_sb.append(np.full(m, idx, dtype=np.int64))
                    parts_op.append(np.full(m, "W", dtype="U1"))
                    parts_lpa.append(np.fromiter((req.lpa for req in batch.requests), dtype=np.int64, count=m))
                    parts_u.append(np.fromiter((req.useful_bytes for req in batch.requests), dtype=np.int64, count=m))
                    parts_b.append(np.fromiter((req.burst_bytes for req in batch.requests), dtype=np.int64, count=m))
                    parts_r.append(np.fromiter((req.burst_runs for req in batch.requests), dtype=np.int64, count=m))
                    parts_cls.append(np.full(m, "prefill", dtype="U8"))
                    parts_req.append(np.fromiter((req.request_id for req in batch.requests), dtype=np.int64, count=m))
                sb_offset = len(w_batches)
            if lp is not None and len(lp):
                m = len(lp)
                parts_sb.append(sb_offset + np.arange(m, dtype=np.int64) // limit)
                parts_op.append(np.full(m, "R", dtype="U1"))
                parts_lpa.append(lp.lpa)
                parts_u.append(lp.useful)
                parts_b.append(lp.burst)
                parts_r.append(lp.runs)
                parts_cls.append(np.full(m, "kv", dtype="U8"))
                parts_req.append(lp.request_ids if lp.request_ids is not None else np.zeros(m, dtype=np.int64))
            if parts_lpa:
                sb, op, lpa, u, b, r, cls, req_ids = (
                    parts[0] if len(parts) == 1 else np.concatenate(parts)
                    for parts in (parts_sb, parts_op, parts_lpa, parts_u, parts_b, parts_r, parts_cls, parts_req)
                )
            else:
                sb = req_ids = lpa = u = b = r = EMPTY_I64
                op = EMPTY_OP
                cls = EMPTY_CLS
            burst_mask = lp.burst_mask if lp is not None else None
            if burst_mask is not None and w_batches:
                burst_mask = np.concatenate((np.zeros(len(lpa) - len(lp), dtype=np.uint64), burst_mask))
            return LayerChunk(
                step=step, layer=layer, subbatch=sb, request=req_ids, op=op, lpa=lpa,
                useful_bytes=u, burst_bytes=b, burst_runs=r, cls=cls,
                burst_mask=burst_mask,
                hbm_bytes=lp.hbm_bytes if lp is not None else 0,
                attended_tokens=lp.attended_tokens if lp is not None else 0,
                attended_elements=lp.attended_elements if lp is not None else 0,
                hbf_elements=lp.hbf_elements if lp is not None else 0,
                dequant_ops=lp.dequant_ops if lp is not None else 0.0,
                tensor_tokens=lp.tensor_tokens if lp is not None else {},
            )

        for step, layer in write_only_keys:
            chunk = _emit_key(step, layer, include_empty_layer=False)
            if chunk is not None:
                yield chunk
        for step in read_steps:
            for layer in range(layout.shape.layers):
                chunk = _emit_key(step, layer, include_empty_layer=True)
                if chunk is not None:
                    yield chunk

    return meta, _chunks()


def _iter_read_chunks(cfg, layout, accesses, expected_steps, request_heads):
    """Yield one decoded layer at a time, including layers with no device reads."""
    steps = sorted(set(expected_steps) | {access.step for access in accesses if access.step >= 0})
    pages = (page for page in iter_layer_pages(cfg, layout, accesses, request_heads=request_heads) if page.step >= 0)
    current = next(pages, None)
    for step in steps:
        for layer in range(layout.shape.layers):
            if current is None or (current.step, current.layer) != (step, layer):
                yield LayerChunk(step, layer)
                continue
            n = len(current.lpa)
            yield LayerChunk(
                step, layer, subbatch=np.arange(n, dtype=np.int64) // cfg.batch_pages,
                request=current.request_ids if current.request_ids is not None else np.zeros(n, dtype=np.int64),
                op=np.full(n, "R", dtype="U1"), lpa=current.lpa,
                useful_bytes=current.useful, burst_bytes=current.burst, burst_runs=current.runs,
                burst_mask=current.burst_mask,
                cls=np.full(n, "kv", dtype="U8"), hbm_bytes=current.hbm_bytes,
                attended_tokens=current.attended_tokens, attended_elements=current.attended_elements,
                hbf_elements=current.hbf_elements, dequant_ops=current.dequant_ops, tensor_tokens=current.tensor_tokens,
            )
            current = next(pages, None)


def _write_trace_column(archive, name, values):
    # Match np.savez's uncompressed .npy members, including support for large columns.
    with archive.open(name + ".npy", "w", force_zip64=True) as member:
        np.lib.format.write_array(member, values)


def write_trace(directory: Path, meta: dict, chunks):
    """Write ``addr.json``, ``addr.npz`` and ``layers.npz`` into ``directory``."""
    directory = Path(directory)
    chunks = list(chunks)
    dump(directory / "addr.json", meta)

    page_chunks = [c for c in chunks if len(c)]
    counts = [len(c) for c in page_chunks]
    empty_columns = {"op": EMPTY_OP, "cls": EMPTY_CLS}
    with ZipFile(directory / "addr.npz", "w") as archive:
        for name in ("step", "layer"):
            keys = np.array([getattr(c, name) for c in page_chunks], dtype=np.int64)
            _write_trace_column(archive, name, np.repeat(keys, counts))
        # Build and emit one column at a time so the concatenated arrays never coexist.
        for name in _PAGE_COLUMNS:
            values = (np.concatenate([getattr(c, name) for c in page_chunks])
                      if page_chunks else empty_columns.get(name, EMPTY_I64))
            _write_trace_column(archive, name, values)
            del values
        if any(c.burst_mask is not None for c in page_chunks):
            masks = [c.burst_mask if c.burst_mask is not None else np.zeros(len(c), dtype=np.uint64)
                     for c in page_chunks]
            _write_trace_column(archive, "burst_mask", np.concatenate(masks))

    layer_chunks = [c for c in chunks if c.step >= 0]
    np.savez(
        directory / "layers.npz",
        step=np.array([c.step for c in layer_chunks], dtype=np.int64),
        layer=np.array([c.layer for c in layer_chunks], dtype=np.int64),
        hbm_bytes=np.array([c.hbm_bytes for c in layer_chunks], dtype=np.int64),
        attended_tokens=np.array([c.attended_tokens for c in layer_chunks], dtype=np.int64),
        attended_elements=np.array([c.attended_elements for c in layer_chunks], dtype=np.int64),
        hbf_elements=np.array([c.hbf_elements for c in layer_chunks], dtype=np.int64),
        dequant_ops=np.array([c.dequant_ops for c in layer_chunks], dtype=np.float64),
        tensor_tokens=np.array([json.dumps(c.tensor_tokens, sort_keys=True) for c in layer_chunks], dtype="U"),
    )


def _read_trace_columns(path, names, optional=()):
    """Load each NPZ column once and check that it has one value per row."""
    with np.load(path) as archive:
        steps = archive["step"]
        if steps.ndim != 1:
            raise ValueError(f"{path.name} column 'step' has shape {steps.shape}, expected a one-dimensional column")
        columns = {}
        for name in (*names, *(name for name in optional if name in archive.files)):
            # Older empty archives may omit unused columns. Check any columns that are present.
            if not len(steps) and name not in archive.files:
                continue
            values = archive[name]
            if values.shape != steps.shape:
                raise ValueError(f"{path.name} column {name!r} has shape {values.shape}, expected {steps.shape}")
            columns[name] = values
    return steps, columns


def read_weight_burst_bytes(path: Path) -> dict[tuple[int, int], int]:
    """Physical weight-read bytes by step and layer in a saved address trace."""
    steps, columns = _read_trace_columns(path, ("layer", "op", "cls", "burst_bytes"))
    if not len(steps):
        return {}
    weight = (steps >= 0) & (columns["op"] == "R") & (columns["cls"] == "weight")
    keys = np.column_stack((steps[weight], columns["layer"][weight]))
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    totals = np.zeros(len(unique), dtype=np.int64)
    np.add.at(totals, inverse, columns["burst_bytes"][weight])
    return {tuple(key): nbytes for key, nbytes in zip(unique.tolist(), totals.tolist())}


def read_trace(directory: Path) -> AddressTrace:
    """Read ``addr.json``, ``addr.npz`` and ``layers.npz`` from ``directory`` into an ``AddressTrace``."""
    directory = Path(directory)
    meta = json.loads((directory / "addr.json").read_text())

    # Group page records by (step, layer).
    by_sl = {}
    p_step, page_columns = _read_trace_columns(directory / "addr.npz", ("layer", *_PAGE_COLUMNS),
                                               optional=("burst_mask",))
    if len(p_step):
        p_layer = page_columns.pop("layer")
        change = np.empty(len(p_step), dtype=bool)
        change[0] = True
        change[1:] = (p_step[1:] != p_step[:-1]) | (p_layer[1:] != p_layer[:-1])
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(p_step))
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            sl = (int(p_step[s_i]), int(p_layer[s_i]))
            if sl in by_sl:
                raise ValueError(f"addr.npz has non-contiguous page records for step {sl[0]}, layer {sl[1]}")
            by_sl[sl] = slice(s_i, e_i)

    # Index side-table rows by (step, layer).
    side = {}
    steps, layers = _read_trace_columns(directory / "layers.npz", _LAYER_COLUMNS)
    for i, step in enumerate(steps):
        sl = (int(step), int(layers["layer"][i]))
        if sl in side:
            raise ValueError(f"layers.npz has a duplicate row for step {sl[0]}, layer {sl[1]}")
        side[sl] = (
            int(layers["hbm_bytes"][i]),
            int(layers["attended_tokens"][i]),
            int(layers["attended_elements"][i]),
            int(layers["hbf_elements"][i]),
            float(layers["dequant_ops"][i]),
            json.loads(str(layers["tensor_tokens"][i])),
        )

    all_keys = sorted(set(by_sl) | set(side))
    chunks = []
    for sl in all_keys:
        slc = by_sl.get(sl)
        sd = side.get(sl)
        kw = {name: column[slc] for name, column in page_columns.items()} if slc is not None else {}
        if sd is not None:
            hbm_b, att_t, att_e, hbf_e, dq, tt = sd
        else:
            hbm_b = att_t = att_e = hbf_e = 0
            dq = 0.0
            tt = {}
        chunks.append(LayerChunk(
            step=sl[0], layer=sl[1], **kw,
            hbm_bytes=hbm_b, attended_tokens=att_t, attended_elements=att_e,
            hbf_elements=hbf_e, dequant_ops=dq, tensor_tokens=tt,
        ))
    return AddressTrace(meta=meta, chunks=chunks)
