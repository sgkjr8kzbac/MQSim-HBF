"""Page-level request-stream timeline frontend (R6a).

Expands a serving ``Workload`` stream (closed-loop, Poisson, or scripted; single-turn or
multi-call agentic sessions; optional shared prefixes) into a step-by-step LPA-level
``AddressTrace`` suitable for both the rounds backend and MQSim (``T-HBFW1``..``T-HBFW4``).

Policy semantics intentionally mirror ``hbf.lifetime.sim`` (segment-level event simulator):
- Segment ``s`` covers LPAs ``[s * P, (s + 1) * P)`` where ``P = cfg.units * cfg.pages_per_block``,
  i.e. block ``s`` across every bank ``0 .. cfg.units - 1`` in ascending page order ``0 .. ppb - 1``.
- Prefill writes (``cls='prefill'``), decode flushes (``cls='flush'``), completions/expiries
  (``op='D', cls='kv'``), read-disturb & retention refreshes (``R`` ``cls='refresh'``,
  ``W`` ``cls='relocate'``, ``D`` ``cls='refresh'``), and greedy segment reclaim all follow
  OCP HBF v0.7.0 §5.4.1 sequential in-block write order.
"""
import heapq
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..device.address import block_page
from ..frontend.addrtrace import AddressTrace, LayerChunk, make_meta, page_chunk
from ..frontend.kv.policy import LIFETIME_BUCKETS, PREFIX_SCOPES, frontier_bucket
from ..frontend.trace.requests import Stream
from .trace import validate


@dataclass
class _Entry:
    eid: int
    kind: str  # "private", "prefix", "session"
    state: str = "active"  # "active", "idle", "dead"
    readers: int = 0
    ttl: float = math.inf
    stored_tokens: int = 0
    # Per-segment live LPAs owned by this entry: seg_id -> list[int]
    seg_lpas: dict = None
    # Oldest write timestamp per segment for retention tracking: seg_id -> float
    seg_born: dict = None
    # Dedicated segments owned exclusively by this entry (policy == "dedicated")
    owned_segs: list = None
    dseg: int = -1
    key: tuple | None = None
    bucket: int = 0
    epoch: int = -1

    def __post_init__(self):
        if self.seg_lpas is None:
            self.seg_lpas = {}
        if self.seg_born is None:
            self.seg_born = {}
        if self.owned_segs is None:
            self.owned_segs = []

    def all_lpas(self):
        out = []
        for s in sorted(self.seg_lpas):
            out.extend(self.seg_lpas[s])
        return out

    def total_pages(self):
        return sum(len(v) for v in self.seg_lpas.values())


@dataclass
class _Slot:
    req: object
    entry: _Entry
    prefix: _Entry | None
    ctx: int
    end: int
    staged: int = 0
    dead: int = 0


@dataclass
class _Prefill:
    slot: _Slot
    start_s: float
    end_s: float
    prefix_pages: int
    private_pages: int
    align_private: bool
    retire_pages: int = 0
    written: int = 0

    @property
    def pages(self):
        return self.prefix_pages + self.private_pages


_WRITE_CLASS = {"prefill": "prefill", "decode": "flush", "refresh_rd": "relocate", "refresh_ret": "relocate",
                "compaction": "relocate", "replay": "relocate"}  # trace class of the pages each cause writes


def build_timeline(cfg, geometry, workload, *, steps, step_s, policy="packed",
                   x=None, retention_s=0.0, refresh="relocate", wear="dynamic",
                   align="row", prefix_reads="per_request", low_watermark=None,
                   reclaim="evict", refresh_idle="relocate", stagger=True,
                   slots=None, max_segments=None, validate_trace=True,
                   prefill_mode="instant", prefill_rate=None, prefill_transfer_gb_s=None,
                   prefix_scope="stack", separate_prefix=False, lifetime_bucket="none",
                   lifetime_bucket_bounds=(64, 256, 1024), lifetime_bucket_count=4, lifetime_bucket_window_s=10.0):
    """Expand ``workload`` over ``steps`` decode steps into ``(AddressTrace, stats)``.

    ``geometry`` supplies ``layers`` and ``stored_pages(np.ndarray)`` (e.g.
    ``hbf.lifetime.geometry.Geometry``). A sliding HBF geometry also supplies ``written_pages``
    and ``dead_pages``, plus ``live_prefix_pages`` for shared prefixes. ``step_s`` is the physical duration (seconds) of one
    decode step used to advance request arrivals, session think times, and retention timers.
    ``duration_s`` includes the final step's completion events. A half-open simulator window
    comparing instant-prefill counts must end after that boundary and before the next step
    completes; use the same observation duration when normalizing both sets of counts.

    Timed prefill uses one FIFO compute or transfer resource. ``colocated`` spreads new KV
    writes over uncached tokens / ``prefill_rate`` (tokens/s). ``disaggregated`` uses new KV
    bytes / ``prefill_transfer_gb_s`` (decimal GB/s). A request can decode at the first step
    boundary at or after its prefill finishes. Other requests can decode during that interval.
    Timed modes use a fixed step calendar, including empty steps. They return ``prefill_events``
    as (start_s, end_s, KV pages) for the M5 model. Allocator padding is accounted separately.
    The verification timeline supports one stack across all its banks.
    """
    return _Timeline(
        cfg, geometry, workload, steps=steps, step_s=step_s, policy=policy, x=x, retention_s=retention_s,
        refresh=refresh, wear=wear, align=align, prefix_reads=prefix_reads, low_watermark=low_watermark,
        reclaim=reclaim, refresh_idle=refresh_idle, stagger=stagger, slots=slots, max_segments=max_segments,
        validate_trace=validate_trace, prefill_mode=prefill_mode, prefill_rate=prefill_rate,
        prefill_transfer_gb_s=prefill_transfer_gb_s, prefix_scope=prefix_scope, separate_prefix=separate_prefix,
        lifetime_bucket=lifetime_bucket, lifetime_bucket_bounds=lifetime_bucket_bounds,
        lifetime_bucket_count=lifetime_bucket_count, lifetime_bucket_window_s=lifetime_bucket_window_s,
    ).run()


class _Timeline:
    """State of one ``build_timeline`` run: segments, cache entries, request slots and the trace being built.

    Segment ``s`` covers LPAs ``[s * P, (s + 1) * P)``. Every method that changes flash state appends
    ``(op, cls, lpa)`` records to ``cur_ops``; ``run`` packs them into the step's ``LayerChunk``s.
    """

    def __init__(self, cfg, geometry, workload, *, steps, step_s, policy, x, retention_s, refresh, wear, align,
                 prefix_reads, low_watermark, reclaim, refresh_idle, stagger, slots, max_segments, validate_trace,
                 prefill_mode, prefill_rate, prefill_transfer_gb_s, prefix_scope, separate_prefix, lifetime_bucket,
                 lifetime_bucket_bounds, lifetime_bucket_count, lifetime_bucket_window_s):
        if policy not in ("packed", "dedicated"):
            raise ValueError(f"timeline supports policy 'packed' or 'dedicated', got {policy!r}")
        if cfg.stacks != 1:
            raise ValueError("The page-level verification timeline supports one stack only (cfg.stacks=1)")
        if prefix_scope not in PREFIX_SCOPES or lifetime_bucket not in LIFETIME_BUCKETS:
            raise ValueError(f"timeline prefix_scope must be one of {PREFIX_SCOPES} and lifetime_bucket one of {LIFETIME_BUCKETS}")
        if lifetime_bucket == "start_time" and (lifetime_bucket_count < 2 or lifetime_bucket_window_s <= 0):
            raise ValueError("time frontiers need at least two buckets and a positive window")
        if refresh not in ("relocate", "replay"):
            raise ValueError(f"refresh must be 'relocate' or 'replay', got {refresh!r}")
        if wear not in ("dynamic", "none"):
            raise ValueError(f"wear must be 'dynamic' or 'none', got {wear!r}")
        if align not in ("row", "none"):
            raise ValueError(f"align must be 'row' or 'none', got {align!r}")
        if steps < 1 or not math.isfinite(step_s) or step_s <= 0:
            raise ValueError("steps must be >= 1 and step_s > 0")
        if prefill_mode not in ("instant", "colocated", "disaggregated"):
            raise ValueError("prefill_mode must be instant, colocated, or disaggregated")
        if prefill_mode == "colocated" and (prefill_rate is None or not math.isfinite(prefill_rate) or prefill_rate <= 0):
            raise ValueError("colocated prefill needs a positive finite prefill_rate in tokens/s")
        if prefill_mode == "disaggregated" and (prefill_transfer_gb_s is None or not math.isfinite(prefill_transfer_gb_s)
                                               or prefill_transfer_gb_s <= 0):
            raise ValueError("disaggregated prefill needs a positive finite prefill_transfer_gb_s")
        self.cfg, self.geometry, self.workload = cfg, geometry, workload
        self.sliding = getattr(geometry, "has_hbf_sliding_window", False)
        self.steps, self.step_s, self.policy, self.x, self.retention_s = steps, step_s, policy, x, retention_s
        self.refresh, self.wear, self.align, self.prefix_reads = refresh, wear, align, prefix_reads
        self.reclaim, self.refresh_idle, self.validate_trace = reclaim, refresh_idle, validate_trace
        self.prefill_mode, self.prefill_rate, self.prefill_transfer_gb_s = prefill_mode, prefill_rate, prefill_transfer_gb_s
        self.separate_prefix = separate_prefix
        self.lifetime_bucket, self.lifetime_bucket_bounds = lifetime_bucket, lifetime_bucket_bounds
        self.lifetime_bucket_window_s = lifetime_bucket_window_s
        self.timed_prefill = prefill_mode != "instant"

        self.row = row = cfg.units
        self.P = P = row * cfg.pages_per_block
        cap_pages = cfg.capacity_sectors // cfg.spp
        S = cap_pages // P
        if max_segments is not None:
            S = min(S, int(max_segments))
        if S < 2:
            raise ValueError(f"Need at least 2 segments of {P} pages (capacity={cap_pages} pages)")
        self.S = S
        self.layers = int(geometry.layers)
        self.cap_slots = slots or (workload.concurrency if workload.arrival == "closed" else workload.max_batch)
        self.low_wm = low_watermark if low_watermark is not None else min(2, max(1, S // 2))
        self.page_cache = {}

        # Segment state
        self.seg_state = ["free"] * S  # "free", "open", "full"
        self.seg_fill = [0] * S  # next offset in [0, P]
        self.seg_live = [0] * S  # number of currently live pages in segment
        self.seg_pec = [0] * S  # opens (for wear-leveling heap key)
        self.seg_ever_written = [False] * S  # True once written at least once (for auto-erase counting)
        self.seg_owner = [-1] * S  # entry id for dedicated, -1 for shared
        self.seg_frontier = [None] * S
        self.seg_busy = [False] * S
        self.seg_padding = [[] for _ in range(S)]  # written padding LPAs awaiting release on segment free
        self.seg_block_reads = [[0] * row for _ in range(S)]  # per-block read counts within each segment
        self.seg_max_reads = [0] * S
        self.seg_entries = [set() for _ in range(S)]  # entries occupying each segment: seg -> set[eid]
        self.free_heap = [self._heap_key(s) for s in range(S)]
        heapq.heapify(self.free_heap)
        self.free_set = set(range(S))
        self.frontiers = {}
        self.frontier_epochs = {}
        self.n_buckets = (len(lifetime_bucket_bounds) + 1 if lifetime_bucket == "output_len" else lifetime_bucket_count)

        # Cache entries and request slots
        self.entries = {}
        self.next_eid = 0
        self.prefix_map = {}
        self.session_map = {}
        self.protected = set()
        self.active_slots = []
        self.pending_prefills = deque()
        self.pending_prefixes = set()
        self.prefill_events = []
        self.prefill_busy_until = 0.0
        self.queue = []
        self.stream = Stream(workload, stagger=stagger)

        # Stats tracking (exact Python counts matching both T-HBFW4 and Simulator semantics)
        self.programs_by_cause = {"prefill": 0, "decode": 0, "refresh_rd": 0, "refresh_ret": 0,
                                  "compaction": 0, "replay": 0, "padding": 0}
        self.seg_opens = 0
        self.seg_erases_actual = 0  # actual page-0 rewrites of previously-written segments
        self.completed = 0
        self.admitted = 0
        self.refresh_events_rd = 0
        self.refresh_events_ret = 0
        self.compaction_events = 0

        self.cur_ops = []  # (op, cls, lpa) records of the current step, not yet packed into chunks
        self.cur_t = 0.0
        self.chunks = []

    def stored_pages(self, tokens):
        tokens = int(tokens)
        hit = self.page_cache.get(tokens)
        if hit is None:
            hit = self.page_cache[tokens] = int(self.geometry.stored_pages(np.array([tokens], dtype=np.int64))[0])
        return hit

    def _written_pages(self, start, end):
        if self.sliding:
            return int(self.geometry.written_pages(start, end))
        return max(0, self.stored_pages(end) - self.stored_pages(start))

    def _dead_pages(self, start, end):
        return int(self.geometry.dead_pages(start, end)) if self.sliding else 0

    def _heap_key(self, s):
        return (self.seg_pec[s], s) if self.wear == "dynamic" else (0, s)

    def _emit(self, op, cls_name, lpas):
        for lpa in lpas:
            self.cur_ops.append((op, cls_name, int(lpa)))

    # -- segments ------------------------------------------------------------------------------

    def _release_segment_if_empty(self, s):
        if (s in self.free_set or self.seg_busy[s] or self.seg_state[s] == "open" or self.seg_owner[s] != -1
                or self.seg_live[s] > 0):
            return
        if self.seg_padding[s]:
            self._emit("D", "kv", self.seg_padding[s])
            self.seg_padding[s].clear()
        self.seg_state[s] = "free"
        self.seg_fill[s] = 0
        self.seg_block_reads[s] = [0] * self.row
        self.seg_max_reads[s] = 0
        self.free_set.add(s)
        heapq.heappush(self.free_heap, self._heap_key(s))

    def _close_segment(self, s):
        self.seg_state[s] = "full"
        key = self.seg_frontier[s]
        if key is not None and self.frontiers.get(key) == s:
            del self.frontiers[key]
        self.seg_frontier[s] = None
        o = self.seg_owner[s]
        if o >= 0 and o in self.entries and self.entries[o].dseg == s:
            self.entries[o].dseg = -1
        self._release_segment_if_empty(s)

    def _take_free(self):
        while self.free_heap:
            _, s = heapq.heappop(self.free_heap)
            if s in self.free_set:
                self.free_set.remove(s)
                return s
        return -1

    def _open_segment(self, cause, owner=-1, key=0, epoch=-1):
        s = self._take_free()
        if s < 0:
            self._reclaim(force=True)
            if owner < 0 and key in self.frontiers:
                return self.frontiers[key]
            s = self._take_free()
        if s < 0:
            raise RuntimeError(f"No free segment available ({self.S} segments of {self.P} pages); "
                               "increase blocks_per_plane")
        self.seg_pec[s] += 1
        self.seg_opens += 1
        if self.seg_ever_written[s]:
            self.seg_erases_actual += 1
        self.seg_state[s] = "open"
        self.seg_fill[s] = 0
        self.seg_owner[s] = owner
        self.seg_block_reads[s] = [0] * self.row
        self.seg_max_reads[s] = 0
        if owner >= 0:
            self.entries[owner].owned_segs.append(s)
        else:
            self.frontiers[key] = s
            self.seg_frontier[s] = key
            self.frontier_epochs[key] = max(epoch, self.frontier_epochs.get(key, -1))
        return s

    def _write_pages(self, entry, n, cause, now_s, do_align=False):
        """Append ``n`` pages for ``entry`` and emit ``op='W'`` records."""
        if n <= 0:
            return
        P, row = self.P, self.row
        cls_name = _WRITE_CLASS[cause]
        key = -1 if self.separate_prefix and entry.kind == "prefix" else entry.bucket
        rem = int(n)
        while rem > 0:
            if self.policy == "dedicated":
                s = entry.dseg
                if s < 0:
                    s = self._open_segment(cause, owner=entry.eid)
                    entry.dseg = s
            else:
                s = self.frontiers.get(key, -1)
                if s >= 0 and cause == "prefill" and entry.epoch > self.frontier_epochs[key]:
                    self._close_segment(s)
                    s = -1
                if s >= 0 and do_align and self.align == "row":
                    pad = (-self.seg_fill[s]) % row
                    if pad > 0:
                        pad_lpas = [s * P + self.seg_fill[s] + i for i in range(pad)]
                        self.seg_fill[s] += pad
                        self.seg_padding[s].extend(pad_lpas)
                        self.programs_by_cause["padding"] += pad
                        self._emit("W", "prefill", pad_lpas)
                        self.seg_ever_written[s] = True
                        if self.seg_fill[s] >= P:
                            self._close_segment(s)
                            s = -1
                if s < 0:
                    s = self._open_segment(cause, key=key, epoch=entry.epoch)
                do_align = False
            k = min(rem, P - self.seg_fill[s])
            lpas = [s * P + self.seg_fill[s] + i for i in range(k)]
            self.seg_fill[s] += k
            self.seg_live[s] += k
            self.seg_ever_written[s] = True
            self.seg_entries[s].add(entry.eid)
            entry.seg_lpas.setdefault(s, []).extend(lpas)
            if s not in entry.seg_born:
                entry.seg_born[s] = now_s
            self.programs_by_cause[cause] += k
            self._emit("W", cls_name, lpas)
            if self.seg_fill[s] >= P:
                self._close_segment(s)
            rem -= k

    def _drop_entry_from_seg(self, entry, s, cls_name="kv"):
        lpas = entry.seg_lpas.pop(s, [])
        entry.seg_born.pop(s, None)
        self.seg_entries[s].discard(entry.eid)
        if lpas:
            self._emit("D", cls_name, lpas)
            self.seg_live[s] -= len(lpas)
            if self.seg_live[s] <= 0:
                self.seg_live[s] = 0
                self._release_segment_if_empty(s)
        return lpas

    def _retire_dead(self, entry, pages):
        """Release the oldest live pages, returning those still waiting on a decode flush."""
        if pages <= 0:
            return 0
        for s in sorted(entry.seg_lpas, key=entry.seg_born.__getitem__):
            lpas = entry.seg_lpas[s]
            if len(lpas) <= pages:
                pages -= len(lpas)
                self._drop_entry_from_seg(entry, s)
                if pages == 0:
                    return 0
            else:
                self._emit("D", "kv", lpas[:pages])
                del lpas[:pages]
                self.seg_live[s] -= pages
                return 0
        return pages

    def _kill_entry(self, entry):
        for s in list(entry.seg_lpas):
            self._drop_entry_from_seg(entry, s, cls_name="kv")
        for s in list(entry.owned_segs):
            if self.seg_owner[s] == entry.eid:
                self.seg_owner[s] = -1
                if self.seg_state[s] == "open":
                    self.seg_state[s] = "full"
                self._release_segment_if_empty(s)
        entry.owned_segs.clear()
        entry.dseg = -1
        if entry.key is not None:
            ktype, kval = entry.key
            table = self.prefix_map if ktype == "prefix" else self.session_map
            if table.get(kval) is entry:
                del table[kval]
        entry.state = "dead"
        self.entries.pop(entry.eid, None)

    def _relocate_segment(self, s, cause, now_s):
        self.seg_busy[s] = True
        o = self.seg_owner[s]
        if o >= 0 and o in self.entries:
            if s in self.entries[o].owned_segs:
                self.entries[o].owned_segs.remove(s)
            self.seg_owner[s] = -1
            if self.entries[o].dseg == s:
                self.entries[o].dseg = -1
        if self.seg_state[s] == "open":
            self._close_segment(s)
        evict = (self.reclaim == "evict") if cause == "compaction" else (self.refresh_idle == "evict")
        moves = []
        for eid in sorted(list(self.seg_entries[s])):
            ent = self.entries.get(eid)
            if ent is None:
                continue
            if evict and ent.state == "idle" and eid not in self.protected:
                self._kill_entry(ent)
                continue
            lpas = ent.seg_lpas.get(s, [])
            if lpas:
                self._emit("R", "refresh", lpas)
                moves.append((ent, len(lpas)))
        # Drop old pages from segment s after reading them, then write relocated copies.
        for ent, _ in moves:
            self._drop_entry_from_seg(ent, s, cls_name="refresh")
        # Release any remaining padding on segment s so it becomes cleanly empty.
        if self.seg_padding[s]:
            self._emit("D", "refresh", self.seg_padding[s])
            self.seg_padding[s].clear()
        moved_ids = {ent.eid for ent, _ in moves}
        self.protected.update(moved_ids)
        try:
            for ent, cnt in moves:
                self._write_pages(ent, cnt, cause, now_s, do_align=False)
        finally:
            self.protected.difference_update(moved_ids)
        self.seg_busy[s] = False
        self.seg_block_reads[s] = [0] * self.row
        self.seg_max_reads[s] = 0
        self._release_segment_if_empty(s)

    def _replay_segment(self, s, now_s):
        """In-place replay of segment s: read live, release all, rewrite 0..fill-1 (OCP section 5.7)."""
        P = self.P
        old_fill = self.seg_fill[s]
        live_entries = []
        for eid in sorted(list(self.seg_entries[s])):
            ent = self.entries.get(eid)
            if ent is not None and ent.seg_lpas.get(s):
                live_entries.append((ent, list(ent.seg_lpas[s])))
        # 1. Read all live pages of segment s.
        for _, lpas in live_entries:
            self._emit("R", "refresh", lpas)
        # 2. Release all live pages and padding on segment s so every block has 0 live pages.
        for ent, lpas in live_entries:
            self._emit("D", "refresh", lpas)
            ent.seg_lpas[s] = []
        if self.seg_padding[s]:
            self._emit("D", "refresh", self.seg_padding[s])
            self.seg_padding[s].clear()
        # 3. Rewrite sequentially starting at offset 0 (page 0 triggers T-HBFW2 auto-erase on every bank).
        #    Per OCP section 5.7, in-place replay rewrites the full written span (0..old_fill-1),
        #    so any dead slots in the segment are rewritten as padding and released when the segment frees.
        self.seg_pec[s] += 1
        self.seg_opens += 1
        if self.seg_ever_written[s]:
            self.seg_erases_actual += 1
        self.seg_fill[s] = 0
        self.seg_live[s] = 0
        for ent, lpas in live_entries:
            k = len(lpas)
            new_lpas = [s * P + self.seg_fill[s] + i for i in range(k)]
            self.seg_fill[s] += k
            self.seg_live[s] += k
            ent.seg_lpas[s] = new_lpas
            ent.seg_born[s] = now_s
            self.programs_by_cause["replay"] += k
            self._emit("W", "relocate", new_lpas)
        if self.seg_fill[s] < old_fill:
            dead_tail = old_fill - self.seg_fill[s]
            pad_lpas = [s * P + self.seg_fill[s] + i for i in range(dead_tail)]
            self.seg_fill[s] = old_fill
            self.seg_padding[s].extend(pad_lpas)
            self.programs_by_cause["replay"] += dead_tail
            self._emit("W", "relocate", pad_lpas)
        self.seg_ever_written[s] = True
        self.seg_block_reads[s] = [0] * self.row
        self.seg_max_reads[s] = 0

    def _reclaim(self, force=False, target=None):
        for _ in range(self.S):
            if not force and len(self.free_set) >= self.low_wm:
                break
            if force and (target() if target is not None else len(self.free_set) >= 1):
                break
            # Greedy victim: full unowned (or idle-owned) non-busy segment with fewest live pages.
            cands = []
            for s in range(self.S):
                if s in self.free_set or self.seg_busy[s] or self.seg_live[s] <= 0:
                    continue
                owner = self.seg_owner[s]
                if self.seg_state[s] == "full" and owner == -1:
                    cands.append((self.seg_live[s], s))
                elif (owner >= 0 and owner in self.entries and self.entries[owner].state == "idle"
                      and owner not in self.protected):
                    cands.append((0, s))
            if not cands:
                break
            cands.sort()
            victim = cands[0][1]
            owner = self.seg_owner[victim]
            if owner >= 0 and owner in self.entries:
                self._kill_entry(self.entries[owner])
            else:
                self.compaction_events += 1
                self._relocate_segment(victim, "compaction", self.cur_t)

    def _record_reads(self, lpas):
        for lpa in lpas:
            u, b, _ = block_page(self.cfg, lpa)
            if 0 <= b < self.S:
                val = self.seg_block_reads[b][u] + 1
                self.seg_block_reads[b][u] = val
                if val > self.seg_max_reads[b]:
                    self.seg_max_reads[b] = val

    # -- requests ------------------------------------------------------------------------------

    def _admission_segments(self, writes, decode):
        """Count new segments for aligned prefill and all outstanding decode appends."""
        fills, epochs = {}, {}
        needed = 0

        def append(entry, pages, align=False, prefill=False):
            nonlocal needed
            if pages <= 0:
                return
            if self.policy == "dedicated":
                key, segment = ("owner", entry.eid), entry.dseg
            else:
                key = -1 if self.separate_prefix and entry.kind == "prefix" else entry.bucket
                segment = self.frontiers.get(key, -1)
            if key not in fills:
                fills[key] = self.seg_fill[segment] if segment >= 0 else 0
                epochs[key] = self.frontier_epochs.get(key, -1)
            fill = fills[key]
            if self.policy != "dedicated":
                if prefill and 0 <= epochs[key] < entry.epoch:
                    fill = 0
                if align and self.align == "row":
                    fill = math.ceil(fill / self.row) * self.row
            total = fill + pages
            needed += max(0, math.ceil(total / self.P) - int(fill > 0))
            fills[key] = total % self.P
            if prefill:
                epochs[key] = max(epochs[key], entry.epoch)

        for transfer in self.pending_prefills:
            sl = transfer.slot
            append(sl.prefix, max(0, transfer.prefix_pages - transfer.written),
                   transfer.written == 0, True)
            append(sl.entry, transfer.private_pages - max(0, transfer.written - transfer.prefix_pages),
                   transfer.align_private and transfer.written <= transfer.prefix_pages, True)
        for entry, pages, align in writes:
            append(entry, pages, align, True)
        slots = [*self.active_slots, *(t.slot for t in self.pending_prefills)]
        for sl in slots:
            append(sl.entry, self._written_pages(sl.ctx, sl.end) + sl.staged)
        append(writes[-1][0], decode)
        return needed

    def _new_entry(self, kind, req, now_s, key=None):
        eid = self.next_eid
        self.next_eid += 1
        bucket, epoch = frontier_bucket(self.lifetime_bucket, start=now_s, output=req.output,
                                        bounds=self.lifetime_bucket_bounds, window=self.lifetime_bucket_window_s,
                                        slots=self.n_buckets, prefix=kind == "prefix",
                                        separate_prefix=self.separate_prefix)
        ent = _Entry(eid=eid, kind=kind, key=key, bucket=bucket, epoch=epoch)
        self.entries[eid] = ent
        return ent

    def _admit_one(self, req, now_s, group):
        stored_pages = self.stored_pages
        pre_tokens = group[1] if group is not None else 0
        start = pre_tokens + req.history + req.input
        end = start + req.output
        sess = self.session_map.get(req.session) if req.session >= 0 else None
        pre = self.prefix_map.get(group)
        new_prefix = group is not None and pre is None
        have = sess.stored_tokens if sess is not None else pre_tokens
        own = min(self._written_pages(have, start), stored_pages(start)) if have > 0 else stored_pages(start)
        pre_need = stored_pages(pre_tokens) if new_prefix else 0
        retire = min(self._dead_pages(have, start), sess.total_pages()) if sess is not None and self.sliding else 0
        if self.sliding and pre_tokens:
            shared = int(self.geometry.live_prefix_pages(start, 0, pre_tokens))
            private_pages = max(0, stored_pages(start) - shared)
            own = min(own, private_pages) if sess is not None else private_pages
            if sess is not None:
                expired = int(self.geometry.live_prefix_pages(have, 0, pre_tokens)) - shared
                retire = min(max(0, self._dead_pages(have, start) - expired), sess.total_pages())
        keep = [e.eid for e in (sess, pre) if e is not None]
        self.protected.update(keep)
        try:
            # Plan against the actual frontiers without allocating entries or LPAs yet.
            bucket, epoch = frontier_bucket(
                self.lifetime_bucket, start=now_s, output=req.output,
                bounds=self.lifetime_bucket_bounds, window=self.lifetime_bucket_window_s,
                slots=self.n_buckets)
            private = sess or _Entry(-1, "private", bucket=bucket, epoch=epoch)
            writes = []
            if new_prefix:
                pre_bucket, pre_epoch = frontier_bucket(
                    self.lifetime_bucket, start=now_s, output=req.output,
                    bounds=self.lifetime_bucket_bounds, window=self.lifetime_bucket_window_s,
                    slots=self.n_buckets, prefix=True, separate_prefix=self.separate_prefix)
                writes.append((_Entry(-2, "prefix", bucket=pre_bucket, epoch=pre_epoch), pre_need, True))
            writes.append((private, own, sess is None))
            decode = self._written_pages(start, end)
            fits = lambda: len(self.free_set) >= self._admission_segments(writes, decode) + self.low_wm - 1
            if not fits():
                for s in list(self.frontiers.values()):
                    if self.seg_live[s] == 0:
                        self._close_segment(s)
                        if fits():
                            break
            if not fits():
                self._reclaim(force=True, target=fits)
            if len(self.free_set) < self._admission_segments(writes, decode):
                return False
            if group is not None:
                if pre is None:
                    pre = self._new_entry("prefix", req, now_s, key=("prefix", group))
                    self.prefix_map[group] = pre
                    if not self.timed_prefill:
                        self._write_pages(pre, pre_need, "prefill", now_s, do_align=True)
                    pre.stored_tokens = pre_tokens
                else:
                    # Prefill reads existing prefix pages once.
                    lpas = pre.all_lpas()
                    self._emit("R", "kv", lpas)
                    self._record_reads(lpas)
                pre.state = "active"
                pre.ttl = math.inf
                pre.readers += 1
            if sess is not None:
                ent = sess
                lpas = ent.all_lpas()
                self._emit("R", "kv", lpas)
                self._record_reads(lpas)
            else:
                ent = self._new_entry("session" if req.session >= 0 else "private", req, now_s,
                                      key=("session", req.session) if req.session >= 0 else None)
                if req.session >= 0:
                    self.session_map[req.session] = ent
            ent.state = "active"
            ent.readers = 1
            ent.ttl = math.inf
            ent.stored_tokens = start
            if not self.timed_prefill:
                self._retire_dead(ent, retire)
                self._write_pages(ent, own, "prefill", now_s, do_align=(sess is None))
        finally:
            self.protected.difference_update(keep)
        slot = _Slot(req=req, entry=ent, prefix=pre, ctx=start, end=end)
        duration = 0.0
        if self.prefill_mode == "colocated":
            uncached = max(0, start - have) + (pre_tokens if new_prefix else 0)
            duration = uncached / self.prefill_rate
        elif self.prefill_mode == "disaggregated":
            duration = (pre_need + own) * (self.cfg.page_bytes / 1e9) / self.prefill_transfer_gb_s
        if duration > 0.0 or (self.timed_prefill and pre_need + own + retire > 0):
            start_s = max(now_s, self.prefill_busy_until)
            end_s = start_s + duration
            if not math.isfinite(end_s):
                raise ValueError("prefill duration exceeds the timeline's time range")
            self.prefill_busy_until = end_s
            transfer = _Prefill(slot, start_s, end_s, pre_need, own, sess is None, retire)
            self.pending_prefills.append(transfer)
            if new_prefix:
                self.pending_prefixes.add(group)
            if transfer.pages:
                self.prefill_events.append((start_s, end_s, transfer.pages))
        else:
            self.active_slots.append(slot)
        self.admitted += 1
        return True

    def _admit_pending(self, now_s, until_s=None):
        queue = self.queue
        queue.extend(self.stream.arrived(now_s if until_s is None else until_s))
        if self.workload.arrival == "closed" and not self.workload.sessions:
            while len(self.active_slots) + len(self.pending_prefills) + len(queue) < self.cap_slots:
                queue.append(self.stream.closed_new(now_s))
        while queue and len(self.active_slots) + len(self.pending_prefills) < self.cap_slots:
            req = queue[0]
            group = (req.prefix, req.prefix_tokens or self.workload.prefix_tokens) if req.prefix >= 0 else None
            if group in self.pending_prefixes:
                break
            if not self._admit_one(req, max(now_s, req.arrival) if self.timed_prefill else now_s, group):
                break
            queue.pop(0)

    def _advance_prefills(self, now_s):
        # Allocate LPAs only as whole pages finish. Prefix pages are written before private
        # pages, and a later request can only reuse a prefix once its producer has completed.
        while self.pending_prefills:
            transfer = self.pending_prefills[0]
            if now_s < transfer.start_s:
                break
            slot = transfer.slot
            ready = math.nextafter(now_s, math.inf) >= transfer.end_s
            if ready:
                target = transfer.pages
            else:
                elapsed = (now_s - transfer.start_s) / (transfer.end_s - transfer.start_s)
                target = int(math.nextafter(transfer.pages * elapsed, math.inf))
            prefix = transfer.prefix_pages
            prefix_delta = min(target, prefix) - min(transfer.written, prefix)
            private_delta = max(0, target - prefix) - max(0, transfer.written - prefix)
            if ready:
                self._retire_dead(slot.entry, transfer.retire_pages)
            if prefix_delta:
                self._write_pages(slot.prefix, prefix_delta, "prefill", now_s, do_align=transfer.written == 0)
            if private_delta:
                self._write_pages(slot.entry, private_delta, "prefill", now_s,
                                  do_align=transfer.align_private and transfer.written <= prefix)
            transfer.written = target
            if not ready:
                break
            if slot.prefix is not None:
                self.pending_prefixes.discard(slot.prefix.key[1])
            self.active_slots.append(slot)
            self.pending_prefills.popleft()

    def _flush_slot_decode(self, sl, pages, now_s):
        sl.staged -= pages
        self._write_pages(sl.entry, pages, "decode", now_s)
        sl.dead = self._retire_dead(sl.entry, sl.dead)

    def _flush_decode(self, now_s):
        row = self.row
        if self.policy == "dedicated":
            for sl in self.active_slots:
                whole = (sl.staged // row) * row
                if whole > 0:
                    self._flush_slot_decode(sl, whole, now_s)
            return
        total = sum(sl.staged for sl in self.active_slots)
        whole = (total // row) * row
        if whole <= 0:
            return
        rem = whole
        for sl in self.active_slots:
            if rem <= 0:
                break
            take = min(sl.staged, rem)
            if take > 0:
                self._flush_slot_decode(sl, take, now_s)
                rem -= take

    def _complete_slot(self, sl, now_s):
        if sl.staged > 0:
            self._flush_slot_decode(sl, sl.staged, now_s)
        sl.entry.stored_tokens = sl.end
        self.completed += 1
        if sl.prefix is not None:
            sl.prefix.readers -= 1
            if sl.prefix.readers <= 0:
                if self.workload.retain_s > 0:
                    sl.prefix.state = "idle"
                    sl.prefix.ttl = now_s + self.workload.retain_s
                else:
                    self._kill_entry(sl.prefix)
        if sl.req.session >= 0 and not sl.req.last:
            sl.entry.state = "idle"
            sl.entry.readers = 0
            sl.entry.ttl = math.inf
        elif sl.req.retain_s > 0:
            sl.entry.state = "idle"
            sl.entry.readers = 0
            sl.entry.ttl = now_s + sl.req.retain_s
        else:
            self._kill_entry(sl.entry)
        self.stream.call_done(sl.req, now_s)

    def _housekeeping(self, now_s):
        # 1. Idle TTL expiry
        for ent in list(self.entries.values()):
            if ent.state == "idle" and ent.ttl <= now_s + 1e-12:
                self._kill_entry(ent)
        # 2. Read-disturb refresh
        if self.x is not None:
            for s in range(self.S):
                if self.seg_max_reads[s] >= self.x:
                    if self.seg_live[s] > 0:
                        self.refresh_events_rd += 1
                        if self.refresh == "replay":
                            self._replay_segment(s, now_s)
                        else:
                            self._relocate_segment(s, "refresh_rd", now_s)
                    elif self.seg_state[s] == "open" and self.seg_owner[s] == -1:
                        self._close_segment(s)
        # 3. Retention refresh
        if self.retention_s > 0:
            for s in range(self.S):
                if self.seg_live[s] <= 0:
                    continue
                oldest = min((self.entries[eid].seg_born[s] for eid in self.seg_entries[s]
                              if eid in self.entries and s in self.entries[eid].seg_born), default=math.inf)
                if oldest <= now_s - self.retention_s + 1e-9:
                    self.refresh_events_ret += 1
                    if self.refresh == "replay":
                        self._replay_segment(s, now_s)
                    else:
                        self._relocate_segment(s, "refresh_ret", now_s)
        # 4. Background reclaim
        if len(self.free_set) < self.low_wm:
            self._reclaim(force=False)

    # -- trace ---------------------------------------------------------------------------------

    def _ops_to_chunk(self, step_idx, layer_idx, op_groups):
        """Pack a list of (op, cls, lpa) subbatch-groups into a single ``LayerChunk``."""
        limit = self.cfg.batch_pages
        sb_parts, op_parts, lpa_parts, cls_parts = [], [], [], []
        next_sb = 0
        for group in op_groups:
            if not group:
                continue
            # Keep distinct (op, cls) transitions or duplicate LPAs in separate subbatches so
            # MQSim never sees duplicate (arrival_ns, lba) in a single subbatch!
            seen = set()
            buf_op, buf_cls, buf_lpa = [], [], []

            def _flush_buf():
                nonlocal next_sb
                if not buf_lpa:
                    return
                m = len(buf_lpa)
                sb_parts.append(np.full(m, next_sb, dtype=np.int64))
                op_parts.append(np.array(buf_op, dtype="U1"))
                lpa_parts.append(np.array(buf_lpa, dtype=np.int64))
                cls_parts.append(np.array(buf_cls, dtype="U8"))
                next_sb += 1
                seen.clear()
                buf_op.clear()
                buf_cls.clear()
                buf_lpa.clear()

            for op_c, cls_c, lpa_c in group:
                # Start a new subbatch on op change, capacity limit, or duplicate LPA (e.g. R+D+W).
                if buf_lpa and (op_c != buf_op[-1] or lpa_c in seen or len(buf_lpa) >= limit):
                    _flush_buf()
                buf_op.append(op_c)
                buf_cls.append(cls_c)
                buf_lpa.append(lpa_c)
                seen.add(lpa_c)
            _flush_buf()

        if not lpa_parts:
            return LayerChunk(step=step_idx, layer=layer_idx)
        sb = np.concatenate(sb_parts)
        op = np.concatenate(op_parts)
        lpa = np.concatenate(lpa_parts)
        cls_arr = np.concatenate(cls_parts)
        return page_chunk(self.cfg, step_idx, layer_idx, lpa, op, cls_arr, subbatch=sb)

    def _take_ops(self):
        """The current step's pending (op, cls, lpa) records; starts a new buffer."""
        ops, self.cur_ops = self.cur_ops, []
        return ops

    def _step(self, step_idx):
        """Run decode step ``step_idx`` and append its ``LayerChunk``s (one per layer)."""
        layers, chunks = self.layers, self.chunks
        # Advance idle clock if no active requests (e.g. agentic think time), then run this decode step.
        if not self.active_slots and not self.timed_prefill:
            nxt = self.stream.next_time()
            self.cur_t = max(self.cur_t + self.step_s, nxt if nxt < math.inf else self.cur_t + self.step_s)
            self._housekeeping(self.cur_t)
            self._admit_pending(self.cur_t)
            if not self.active_slots:
                if self.cur_ops:
                    chunks.append(self._ops_to_chunk(step_idx, 0, [self._take_ops()]))
                else:
                    chunks.append(LayerChunk(step=step_idx, layer=0))
                for lyr in range(1, layers):
                    chunks.append(LayerChunk(step=step_idx, layer=lyr))
                return

        # Pre-step ops (e.g. admissions that happened right after idle jump) go before reads on layer 0.
        pre_ops = self._take_ops()

        # Collect active LPAs for this decode step, partitioned evenly across layers (idx % layers).
        per_layer_reads = [[] for _ in range(layers)]
        seen_prefix = {}
        shared_deaths = {}
        for sl in self.active_slots:
            for lpa in sl.entry.all_lpas():
                per_layer_reads[lpa % layers].append(("R", "kv", lpa))
            if sl.prefix is not None:
                pre = sl.prefix
                if self.sliding:
                    current, following = self.geometry.live_prefix_pages(
                        np.array([sl.ctx, sl.ctx + 1]), 0, pre.stored_tokens)
                    shared_deaths[sl.entry.eid] = int(current - following)
                    # Readers share nested suffixes. Emit only pages missing from
                    # previously processed readers, preserving segment insertion order.
                    seen = seen_prefix.get(pre.eid, 0)
                    if current <= seen:
                        continue
                    lpas = [lpa for segment in pre.seg_lpas.values() for lpa in segment]
                    lpas = lpas[len(lpas) - int(current):len(lpas) - seen]
                else:
                    if pre.eid in seen_prefix:
                        continue
                    lpas = pre.all_lpas()
                if self.prefix_reads != "per_request":
                    seen_prefix[pre.eid] = seen_prefix.get(pre.eid, 0) + len(lpas)
                for lpa in lpas:
                    per_layer_reads[lpa % layers].append(("R", "kv", lpa))

        for lyr in range(layers):
            self._record_reads([lpa for _, _, lpa in per_layer_reads[lyr]])

        # Advance active slots by 1 decode step.
        next_t = (step_idx + 1) * self.step_s if self.timed_prefill else self.cur_t + self.step_s
        finished = []
        deaths = []
        for sl in self.active_slots:
            new_ctx = sl.ctx + 1
            sl.staged += self._written_pages(sl.ctx, new_ctx)
            dead = self._dead_pages(sl.ctx, new_ctx) - shared_deaths.get(sl.entry.eid, 0)
            if dead:
                deaths.append((sl, dead))
            sl.ctx = new_ctx
            if sl.ctx >= sl.end:
                finished.append(sl)

        if self.timed_prefill:
            # Arrivals between grid boundaries retain their timestamps, but cannot use slots
            # that are still decoding in this step.
            self._admit_pending(self.cur_t, until_s=next_t)
        self.cur_t = next_t
        # Complete finished slots, flush staged decode pages, run housekeeping, admit pending.
        for sl, dead in deaths:
            sl.dead += self._retire_dead(sl.entry, dead)
        for sl in finished:
            self.active_slots.remove(sl)
            self._complete_slot(sl, self.cur_t)
        self._flush_decode(self.cur_t)
        self._housekeeping(self.cur_t)
        if self.timed_prefill:
            self._advance_prefills(self.cur_t)
        if not self.timed_prefill or step_idx + 1 < self.steps:
            self._admit_pending(self.cur_t)
        post_ops = self._take_ops()

        # Emit per-layer chunks for this step; attach pre-step ops to layer 0 and post-step ops to last layer.
        for lyr in range(layers):
            groups = []
            if lyr == 0 and pre_ops:
                groups.append(pre_ops)
            groups.append(per_layer_reads[lyr])
            if lyr == layers - 1 and post_ops:
                groups.append(post_ops)
            chunks.append(self._ops_to_chunk(step_idx, lyr, groups))

    def run(self):
        """Admit the first requests, run every decode step, and return ``(AddressTrace, stats)``."""
        cfg, S, P = self.cfg, self.S, self.P
        self._admit_pending(self.cur_t)
        if self.cur_ops:
            self.chunks.append(self._ops_to_chunk(-1, -1, [self._take_ops()]))
        for step_idx in range(self.steps):
            self._step(step_idx)

        meta = make_meta(
            cfg,
            layout_meta={"name": f"timeline:{self.policy}", "base": 0, "span": S * P,
                         "layers": self.layers, "segments": S, "segment_pages": P},
            config_meta={"workload": self.workload.name, "policy": self.policy, "steps": self.steps,
                         "step_s": self.step_s, "x": self.x, "retention_s": self.retention_s, "refresh": self.refresh},
            resident=(),
        )
        if self.timed_prefill:
            meta["config"].update(prefill_mode=self.prefill_mode, prefill_rate=self.prefill_rate,
                                  prefill_transfer_gb_s=self.prefill_transfer_gb_s)
        trace = AddressTrace(meta=meta, chunks=self.chunks)
        if self.validate_trace:
            validate(cfg, trace)

        programs_by_cause = self.programs_by_cause
        host_programs = programs_by_cause["prefill"] + programs_by_cause["decode"]
        refresh_programs = (programs_by_cause["refresh_rd"] + programs_by_cause["refresh_ret"]
                            + programs_by_cause["replay"])
        stats = {
            "steps": self.steps,
            "duration_s": self.cur_t,
            "segments": S,
            "segment_pages": P,
            "total_blocks": S * self.row,
            "admitted": self.admitted,
            "completed": self.completed,
            "programs_by_cause": programs_by_cause,
            "host_programs": host_programs,
            "refresh_programs": refresh_programs,
            "total_programs": sum(programs_by_cause.values()),
            "refresh_to_kv": refresh_programs / host_programs if host_programs else 0.0,
            "segment_opens": self.seg_opens,
            "segment_erases_actual": self.seg_erases_actual,
            "refresh_events_rd": self.refresh_events_rd,
            "refresh_events_ret": self.refresh_events_ret,
            "compaction_events": self.compaction_events,
        }
        if self.timed_prefill:
            stats["prefill_events"] = self.prefill_events
        return trace, stats
