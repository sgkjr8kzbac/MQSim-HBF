"""Frontend read-disturb and retention refresh insertion on an AddressTrace.

Tracks per-block read counts and elapsed time across ``AddressTrace`` chunks and inserts
OCP HBF v0.7.0 §5.4.1 / §11.5 legal refresh operations:
- ``relocate=False`` (in-place replay): read live pages (``op='R', cls='refresh'``), release
  old pages (``op='D', cls='refresh'``), rewrite sequentially from page 0 (``op='W', cls='relocate'``),
  which triggers ``T-HBFW2`` auto-erase on page 0.
- ``relocate=True`` (relocate to fresh block): read live pages (``op='R', cls='refresh'``),
  write sequentially to a clean destination block on the same unit (``op='W', cls='relocate'``),
  release old pages (``op='D', cls='refresh'``), and remap subsequent accesses to the moved LPAs.

The resulting ``AddressTrace`` is validated before it is returned.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from ..device.address import block_page, join_stack, split_stack
from ..frontend.addrtrace import AddressTrace
from .trace import TraceValidator, validate


@dataclass
class _RefreshBlock:
    born_ns: float
    next_page: int = 0
    reads: int = 0
    live: dict[int, int] = field(default_factory=dict)  # physical page offset -> input logical LPA


def insert_refreshes(cfg, trace: AddressTrace, *, rd_threshold=None, retention_ns=None,
                     step_ns=None, relocate=False, spare_block_start=None):
    """Return ``(refreshed_trace, summary)`` after inserting triggered read-disturb/retention refreshes."""
    if rd_threshold is not None and rd_threshold < 1:
        raise ValueError("rd_threshold must be >= 1")
    if retention_ns is not None and (retention_ns <= 0 or step_ns is None or step_ns <= 0):
        raise ValueError("retention_ns requires positive retention_ns and step_ns")

    ppb = cfg.pages_per_block
    cap = cfg.total_capacity_pages
    resident = tuple((int(lo), int(hi)) for lo, hi in trace.meta.get("resident", ()))

    # State is keyed by the physical (unit, block).
    blocks = {}
    used_blocks_per_unit = {}

    def _mark_used(unit, block):
        used_blocks_per_unit.setdefault(unit, set()).add(block)

    # Seed resident blocks so retention/RD tracking sees every resident page accurately.
    for lo, hi in resident:
        for lpa in range(lo, hi):
            u, b, p = block_page(cfg, lpa)
            if relocate:
                _mark_used(u, b)
            key = (u, b)
            st = blocks.get(key)
            if st is None:
                st = blocks[key] = _RefreshBlock(0)
            st.live[p] = lpa
            st.next_page = max(st.next_page, p + 1)

    # Relocation needs a lookahead over the source addresses. Retain this pass for iterator inputs.
    chunks = list(trace.chunks) if relocate else trace.chunks
    if relocate:
        for chunk in chunks:
            for lpa in chunk.lpa.tolist():
                u, b, _ = block_page(cfg, lpa)
                _mark_used(u, b)

    next_spare = {}

    def _lpa_at(unit, block, page):
        stack, local_unit = divmod(unit, cfg.units)
        return join_stack(cfg, stack, cfg.unit_lpa(local_unit, block * ppb + page))

    def _alloc_spare(unit):
        if unit not in next_spare:
            base = (spare_block_start if spare_block_start is not None
                    else max(used_blocks_per_unit.get(unit, ()), default=-1) + 1)
            next_spare[unit] = base
        b = next_spare[unit]
        while b in used_blocks_per_unit.get(unit, ()):
            b += 1
        # The last page must fit in both the intended stack and the global trace.
        try:
            last = _lpa_at(unit, b, ppb - 1)
        except ValueError as error:
            raise ValueError(f"No spare block available on unit {unit} for refresh relocation") from error
        stack, local = split_stack(cfg, last)
        if last >= cap or stack != unit // cfg.units or local >= cfg.stack_capacity_pages:
            raise ValueError(f"No spare block available on unit {unit} for refresh relocation")
        next_spare[unit] = b + 1
        _mark_used(unit, b)
        return b

    remap = {}  # logical LPA -> current physical LPA, for live pages that moved
    relocated_blocks = {}  # original (unit, block) -> physical block for nonzero-page appends
    source_validator = TraceValidator(cfg, resident)
    new_chunks = []
    summary = {"refresh_events": 0, "rd_refreshes": 0, "retention_refreshes": 0,
               "refresh_reads": 0, "relocate_writes": 0, "releases": 0}
    limit = cfg.batch_pages

    def _bind(logical, physical):
        if logical == physical:
            remap.pop(logical, None)
        else:
            remap[logical] = physical

    for chunk in chunks:
        source_validator.feed(chunk)
        now_ns = max(0, (chunk.step + 1) * step_ns) if step_ns is not None and chunk.step >= 0 else 0
        next_sb = (int(chunk.subbatch.max()) + 1) if len(chunk.subbatch) else 0
        lpas = chunk.lpa.astype(np.int64, copy=True)
        dropped_releases = []
        # Process each input event in order, because a release and reuse can share a chunk.
        for i, (op, logical) in enumerate(zip(chunk.op.tolist(), chunk.lpa.tolist(), strict=True)):
            if op == "W":
                u, source_block, source_page = block_page(cfg, logical)
                source = (u, source_block)
                if source_page == 0:
                    relocated_blocks.pop(source, None)
                b = relocated_blocks.get(source, source_block)
                key = (u, b)
                st = blocks.get(key)
                if st is None:
                    st = blocks[key] = _RefreshBlock(now_ns)
                p = st.next_page
                if source_page == 0:
                    p = 0
                    st.reads = 0
                    st.born_ns = now_ns
                physical = logical if (b, p) == (source_block, source_page) else _lpa_at(u, b, p)
                st.next_page = p + 1
                st.live[p] = logical
                _bind(logical, physical)
            else:
                physical = remap.get(logical, logical)
                u, b, p = block_page(cfg, physical)
                if op == "R":
                    blocks[u, b].reads += 1
                else:  # D is a no-op if the logical page is absent.
                    st = blocks.get((u, b))
                    owner = None if st is None else st.live.get(p)
                    if owner == logical:
                        del st.live[p]
                        remap.pop(logical, None)
                    elif owner is not None:
                        # Its untranslatable old address now belongs to a different logical page.
                        dropped_releases.append(i)
            lpas[i] = physical

        keep = slice(None)
        if dropped_releases:
            keep = np.ones(len(lpas), dtype=bool)
            keep[dropped_releases] = False
        chunk = replace(chunk, lpa=lpas[keep], subbatch=chunk.subbatch[keep].copy(),
                        request=chunk.request[keep].copy(), op=chunk.op[keep].copy(),
                        useful_bytes=chunk.useful_bytes[keep].copy(), burst_bytes=chunk.burst_bytes[keep].copy(),
                        burst_runs=chunk.burst_runs[keep].copy(), cls=chunk.cls[keep].copy(),
                        burst_mask=None if chunk.burst_mask is None else chunk.burst_mask[keep].copy(),
                        tensor_tokens=dict(chunk.tensor_tokens))

        # Check whether any live block triggers read-disturb or retention refresh after this chunk.
        triggered = []
        if chunk.step >= 0:
            for key in sorted(blocks):
                st = blocks[key]
                if not st.live:
                    continue
                rd_hit = rd_threshold is not None and st.reads >= rd_threshold
                ret_hit = (retention_ns is not None and step_ns is not None
                           and (now_ns - st.born_ns) >= retention_ns)
                if rd_hit or ret_hit:
                    triggered.append((key, rd_hit, ret_hit))

        if not triggered:
            new_chunks.append(chunk)
            continue

        # Append refresh operations as additional subbatches at the end of this (step, layer) chunk.
        extra_sb, extra_op, extra_lpa, extra_cls = [], [], [], []

        def _append_ops(op_code, cls_name, lpa_list):
            nonlocal next_sb
            if not lpa_list:
                return
            arr = np.asarray(lpa_list, dtype=np.int64)
            sbs = next_sb + np.arange(len(arr), dtype=np.int64) // limit
            next_sb = int(sbs[-1]) + 1
            extra_sb.append(sbs)
            extra_op.append(np.full(len(arr), op_code, dtype="U1"))
            extra_lpa.append(arr)
            extra_cls.append(np.full(len(arr), cls_name, dtype="U8"))

        for (u, b), rd_hit, ret_hit in triggered:
            st = blocks[u, b]
            live_pages = sorted(st.live)
            logical_pages = [st.live[p] for p in live_pages]
            src_lpas = [_lpa_at(u, b, p) for p in live_pages]
            summary["refresh_events"] += 1
            summary["rd_refreshes"] += int(rd_hit)
            summary["retention_refreshes"] += int(ret_hit)
            summary["refresh_reads"] += len(src_lpas)
            summary["relocate_writes"] += len(src_lpas)
            summary["releases"] += len(src_lpas)

            dst_b = _alloc_spare(u) if relocate else b
            dst_lpas = [_lpa_at(u, dst_b, p) for p in range(len(live_pages))]
            _append_ops("R", "refresh", src_lpas)
            if relocate:
                _append_ops("W", "relocate", dst_lpas)
                _append_ops("D", "refresh", src_lpas)
                _, source_block, _ = block_page(cfg, logical_pages[0])
                relocated_blocks[u, source_block] = dst_b
                st.live.clear()
                st.reads = 0
            else:
                # In-place replay: read live pages -> release block -> write pages 0..k-1 (auto-erase on page 0).
                _append_ops("D", "refresh", src_lpas)
                _append_ops("W", "relocate", dst_lpas)
            for logical, physical in zip(logical_pages, dst_lpas, strict=True):
                _bind(logical, physical)
            blocks[u, dst_b] = _RefreshBlock(now_ns, next_page=len(live_pages), live=dict(enumerate(logical_pages)))

        ex_sb = np.concatenate(extra_sb)
        ex_op = np.concatenate(extra_op)
        ex_lpa = np.concatenate(extra_lpa)
        ex_cls = np.concatenate(extra_cls)
        n_ex = len(ex_lpa)
        ex_req = np.zeros(n_ex, dtype=np.int64)
        ex_u = np.full(n_ex, cfg.page_bytes, dtype=np.int64)
        ex_b = np.full(n_ex, cfg.page_bytes, dtype=np.int64)
        ex_r = np.ones(n_ex, dtype=np.int64)
        merged_mask = (None if chunk.burst_mask is None else
                       np.concatenate([chunk.burst_mask, np.zeros(n_ex, dtype=np.uint64)]))

        if len(chunk):
            merged_sb = np.concatenate([chunk.subbatch, ex_sb])
            merged_req = np.concatenate([chunk.request, ex_req])
            merged_op = np.concatenate([chunk.op, ex_op])
            merged_lpa = np.concatenate([chunk.lpa, ex_lpa])
            merged_u = np.concatenate([chunk.useful_bytes, ex_u])
            merged_b = np.concatenate([chunk.burst_bytes, ex_b])
            merged_r = np.concatenate([chunk.burst_runs, ex_r])
            merged_cls = np.concatenate([chunk.cls, ex_cls])
        else:
            merged_sb, merged_req, merged_op, merged_lpa = ex_sb, ex_req, ex_op, ex_lpa
            merged_u, merged_b, merged_r, merged_cls = ex_u, ex_b, ex_r, ex_cls

        new_chunks.append(replace(
            chunk, subbatch=merged_sb, request=merged_req,
            op=merged_op, lpa=merged_lpa, useful_bytes=merged_u, burst_bytes=merged_b,
            burst_runs=merged_r, cls=merged_cls, burst_mask=merged_mask,
        ))

    out = AddressTrace(meta=dict(trace.meta), chunks=new_chunks)
    validate(cfg, out)
    return out, summary
