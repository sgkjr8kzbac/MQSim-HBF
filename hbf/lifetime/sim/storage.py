"""Segment, entry, row, read-counter, and vLLM storage helpers for Simulator."""
import heapq
import math

import numpy as np

from ...frontend.kv.policy import choose_partition, frontier_bucket, request_stack_key
from .options import ACTIVE, CAUSE, EPS, FULL, IDLE, OPEN, PREFIX, WEIGHT, CapacityError

def row_edges(lo, hi, width):
    first, last = lo % width, hi % width
    if abs(first - last) <= EPS:
        return None
    return first, last


def add_edges(counts, edges, scale):
    first, last = edges
    lo, hi = sorted((first, last))
    start, stop = int(lo), math.ceil(hi) - 1
    signed = scale if last > first else -scale
    if start == stop:
        counts[start] += signed * (hi - lo)
        return
    counts[start] += signed * (start + 1 - lo)
    counts[start + 1:stop] += signed
    counts[stop] += signed * (hi - stop)


WRITTEN_CACHE_MAX = 1 << 16  # entries of the per-simulator _written cache


class _StorageMixin:
    def _key(self, s):
        if self.opt.wear == "none":
            return (0, s)
        if self.opt.wear == "remap":
            return (int(self.remap_epoch[s]), s)
        return (int(self.pec[s]), s)

    def pages(self, tokens):
        """Full HBF pages of ``tokens`` tokens of one request (cached)."""
        tokens = int(tokens)
        hit = self.page_cache.get(tokens)
        if hit is None:
            hit = self.page_cache[tokens] = float(self.geo.stored_pages(np.array([tokens]))[0])
        return hit

    def _written(self, c0, c1):
        """Full HBF pages one request writes as its context grows from ``c0`` to ``c1``.

        Cached, because the scalar NumPy call dominates admission time; the cache is cleared when it
        reaches ``WRITTEN_CACHE_MAX`` entries so long runs with many distinct lengths stay bounded.
        """
        key = int(c0), int(c1)
        hit = self.written_cache.get(key)
        if hit is None:
            if hasattr(self.geo, "written_pages"):
                hit = float(self.geo.written_pages(np.array([key[0]]), np.array([key[1]]))[0])
            else:
                hit = max(0.0, self.pages(key[1]) - self.pages(key[0]))
            if len(self.written_cache) >= WRITTEN_CACHE_MAX:
                self.written_cache.clear()
            self.written_cache[key] = hit
        return hit

    def _dead(self, c0, c1):
        if not hasattr(self.geo, "dead_pages"):
            return 0.0
        return float(self.geo.dead_pages(np.array([int(c0)]), np.array([int(c1)]))[0])

    def _retire_dead(self, e, n):
        """Expire ``n`` oldest live pages of entry ``e`` (sliding window deaths). Returns unretired remainder."""
        if n <= EPS or not self.e_rows.get(e):
            return max(0.0, float(n))
        self._entry_reads(e)
        rows = sorted(self.e_rows[e].values(), key=lambda i: (self.c_t[i], i))
        rem = float(n)
        retired = 0.0
        for i in rows:
            if rem <= EPS:
                break
            avail = float(self.c_n[i])
            if avail <= rem + EPS:
                _, dropped = self._drop(i)
                rem -= dropped
                retired += dropped
            else:
                s = int(self.c_s[i])
                p = self.part_of[s]
                self._trim_runs(i, rem, newest=False)
                self.c_n[i] -= rem
                self.e_pages[e] -= rem
                self.live[s] -= rem
                self.part_live[p] -= rem
                self.drops += 1
                self.part_ver[p] += 1
                if self.live[s] < EPS:
                    self.live[s] = 0.0
                    self._release(s)
                retired += rem
                rem = 0.0
        self.n["dead_pages"] += retired
        return max(0.0, rem)

    def _retire_newest(self, e, n):
        """Drop ``n`` newest live pages of entry ``e`` (used by ``retain_kv='prompt'`` to drop decode output)."""
        if n <= EPS or not self.e_rows.get(e):
            return max(0.0, float(n))
        self._entry_reads(e)
        rows = sorted(self.e_rows[e].values(), key=lambda i: (-self.c_t[i], -i))
        rem = float(n)
        for i in rows:
            if rem <= EPS:
                break
            avail = float(self.c_n[i])
            if avail <= rem + EPS:
                _, dropped = self._drop(i)
                rem -= dropped
            else:
                s = int(self.c_s[i])
                p = self.part_of[s]
                self._trim_runs(i, rem, newest=True)
                self.c_n[i] -= rem
                self.e_pages[e] -= rem
                self.live[s] -= rem
                self.part_live[p] -= rem
                self.drops += 1
                self.part_ver[p] += 1
                if self.live[s] < EPS:
                    self.live[s] = 0.0
                    self._release(s)
                rem = 0.0
        return max(0.0, rem)

    def _max_request_pages(self):
        w = self.workload

        def top(length):
            if length is None:
                return 0.0
            return float(length.get("n")) if length.kind == "fixed" else float(length._grid()[-1])
        if w.arrival == "script":
            tokens = max(
                int(item["input"]) + int(item["output"])
                + (int(item.get("prefix_tokens", w.prefix_tokens)) if int(item.get("prefix", -1)) >= 0 else 0)
                for item in w.script
            )
            return self.pages(int(tokens))
        if w.sessions:
            tokens = top(w.history) + w.calls * (top(w.input) + top(w.output))
        else:
            tokens = top(w.input) + top(w.output)
        return self.pages(int(tokens + w.prefix_tokens))

    def _grow_entries(self, new):
        fields = (("e_pages", float, 0), ("e_readers", float, 0), ("e_state", np.int8, 0),
                  ("e_ttl", float, math.inf), ("e_kind", np.int8, 0), ("e_part", np.int64, 0),
                  ("e_dseg", np.int64, -1), ("e_tokens", float, 0), ("e_steps", float, 0),
                  ("e_stored", np.int64, 0), ("e_bucket", np.int64, 0),
                  ("e_epoch", np.int64, -1), ("e_last_used", float, 0.0),
                  ("e_depth", np.int64, 0))  # e_stored: context position up to which the entry is on HBF
        old = self.e_cap
        for name, kind, fill in fields:
            grown = np.full(new, fill, dtype=kind)
            if old:
                grown[:old] = getattr(self, name)
            setattr(self, name, grown)
        self.free_entries.extend(range(new - 1, old - 1, -1))
        self.e_cap = new

    def _new_entry(self, kind, part, tokens, *, bucket=0, epoch=-1):
        if not self.free_entries:
            self._grow_entries(2 * self.e_cap)
        e = self.free_entries.pop()
        self.e_pages[e] = self.e_readers[e] = self.e_steps[e] = 0.0
        self.e_state[e], self.e_ttl[e], self.e_kind[e] = ACTIVE, math.inf, kind
        self.e_part[e], self.e_dseg[e], self.e_tokens[e], self.e_stored[e] = part, -1, tokens, 0
        self.e_bucket[e], self.e_epoch[e], self.e_last_used[e], self.e_depth[e] = int(bucket), int(epoch), self.t, 0
        self.e_rows[e], self.e_owned[e] = {}, []
        return e

    def _bucket_for(self, req, *, is_prefix=False):
        o = self.opt
        return frontier_bucket(o.lifetime_bucket, start=self.t, output=req.output, bounds=o.lifetime_bucket_bounds,
                               window=o.lifetime_bucket_window_s, slots=self.n_buckets, prefix=is_prefix,
                               separate_prefix=o.separate_prefix)

    def _program(self, cause, n):
        self.programs[CAUSE[cause]] += n

    # ---- occupancy rows --------------------------------------------------------------------
    def _row(self, e, s, n, start=0.0):
        rows = self.e_rows[e]
        i = rows.get(s)
        if i is None:
            if self.c_count == len(self.c_e):
                if self.dead_rows > self.c_count // 2:
                    self._compact_rows()
                else:
                    for name in ("c_e", "c_s", "c_n", "c_t", "c_v", "c_full"):
                        array = getattr(self, name)
                        grown = np.zeros(2 * len(array), dtype=array.dtype)
                        grown[:len(array)] = array
                        setattr(self, name, grown)
            i = self.c_count
            self.c_e[i], self.c_s[i], self.c_n[i], self.c_t[i], self.c_v[i] = e, s, 0.0, self.t, True
            self.c_full[i] = 0.0
            self.c_count += 1
            rows[s] = i
            self.c_runs[i] = []
        runs = self.c_runs[i]
        stop = start + n
        if runs and abs(runs[-1][1] - start) <= EPS:
            runs[-1] = (runs[-1][0], stop)
        else:
            runs.append((start, stop))
        self.c_n[i] += n
        self.c_full[i] += int(stop // self.row) - int(start // self.row)
        self._add_read_edge(i, start, stop)

    def _add_read_edge(self, i, lo, hi):
        edges = row_edges(lo, hi, self.row)
        if edges is not None:
            arr = self.c_edges.get(i)
            if arr is None:
                arr = self.c_edges[i] = np.zeros(self.row)
            add_edges(arr, edges, 1.0)

    def _trim_runs(self, i, pages, *, newest):
        self._entry_reads(int(self.c_e[i]))
        runs = self.c_runs[i]
        at = -1 if newest else 0
        while pages > EPS and runs:
            lo, hi = runs[at]
            if hi - lo <= pages + EPS:
                pages -= hi - lo
                runs.pop(at)
            else:
                runs[at] = (lo, hi - pages) if newest else (lo + pages, hi)
                break
        self.c_full[i] = 0
        self.c_edges.pop(i, None)
        for lo, hi in runs:
            self.c_full[i] += int(hi // self.row) - int(lo // self.row)
            self._add_read_edge(i, lo, hi)

    def _compact_rows(self):
        self._flush_reads()
        keep = np.flatnonzero(self.c_v[:self.c_count])
        for name in ("c_e", "c_s", "c_n", "c_t", "c_v", "c_full"):
            array = getattr(self, name)
            array[:len(keep)] = array[keep]
        self.c_runs = {i: self.c_runs[old] for i, old in enumerate(keep.tolist())}
        self.c_edges = {i: self.c_edges[old] for i, old in enumerate(keep.tolist()) if old in self.c_edges}
        self.c_v[len(keep):] = False
        self.c_count, self.dead_rows = len(keep), 0
        for rows in self.e_rows.values():
            rows.clear()
        for i, (e, s) in enumerate(zip(self.c_e[:len(keep)].tolist(), self.c_s[:len(keep)].tolist())):
            self.e_rows[e][s] = i

    def _drop(self, i):
        """Invalidate occupancy row i; returns (entry, pages)."""
        e, s, n = int(self.c_e[i]), int(self.c_s[i]), float(self.c_n[i])
        self._entry_reads(e)
        self.c_v[i] = False
        self.c_runs.pop(i)
        self.c_edges.pop(i, None)
        self.dead_rows += 1
        self.drops += 1
        p = self.part_of[s]
        self.part_ver[p] += 1
        del self.e_rows[e][s]
        self.e_pages[e] -= n
        self.live[s] -= n
        self.part_live[p] -= n
        if self.live[s] < EPS:
            self.live[s] = 0.0
            self._release(s)
        return e, n

    # ---- segments --------------------------------------------------------------------------
    def _release(self, s):
        """Mark segment s free when it is closed, unowned and holds no live data."""
        if (self.is_free[s] or self.busy[s] or self.state[s] == OPEN or self.owner[s] != -1
                or self.live[s] > EPS):
            return
        self.is_weight_seg[s] = False
        self.is_free[s] = True
        p = self.part_of[s]
        heapq.heappush(self.heaps[p], self._key(s))
        self.free_count[p] += 1
        self.drops += 1
        self.part_ver[p] += 1

    def _take(self, part):
        heap = self.heaps[part]
        while heap:
            s = heapq.heappop(heap)[1]
            if self.is_free[s]:
                self.is_free[s] = False
                self.remap_epoch[s] += 1
                self.free_count[part] -= 1
                self.free_min = min(self.free_min, int(self.free_count.sum()))
                return s
        return -1

    def _erase(self, s, cause):
        """Row-0 write of segment s: every block of it is auto-erased (spec section 5.4.1 item 5)."""
        c = CAUSE[cause]
        self.pec[s] += 1
        self.part_pec[self.part_of[s]] += 1
        self.erases[s, c] += 1
        self.seg_erases[c] += 1
        self.block_erases += self.row
        if not self.opt.pre_open or cause == "replay":
            self.stack_erases[self.stack_of[s]] += self.row
            if self.opt.m5 != "off":
                self.m5_pending.append((s, 0.0, float(self.row), True, self.t))
        self._reset_reads(s)

    def _open(self, part, cause, owner=-1, prefix=False, bucket=0, epoch=-1, weight=False):
        """Take a free segment of ``part`` and write its row 0 (an erase), reclaiming first when none is free."""
        if weight:
            front = self.weight_frontier
        else:
            front = self.prefix_frontier if (prefix and self.opt.separate_prefix) else self.bucket_frontiers[bucket]
        s = self._take(part)
        if s < 0 and not self.guard:
            self._reclaim(part, force=True, target=lambda: self.free_count[part] >= 1 or (owner < 0 and front[part] >= 0))
            if owner < 0 and front[part] >= 0:  # compaction opened a frontier: continue there
                return front[part]
            s = self._take(part)
        if s < 0:
            raise CapacityError(f"No free segment in partition {part} at t = {self.t:.1f} s "
                                f"({self.S} segments of {self.P} pages); raise --capacity-gib or --low-watermark")
        self._erase(s, cause)
        self.is_weight_seg[s] = bool(weight)
        self.state[s], self.owner[s], self.fill[s] = OPEN, owner, 0.0
        if owner >= 0:
            self.e_owned[owner].append(s)
        else:
            front[part] = s
            if not weight and not (prefix and self.opt.separate_prefix) and epoch >= 0:
                self.bucket_epoch[bucket][part] = max(self.bucket_epoch[bucket][part], epoch)
        return s

    def _close(self, s):
        self.state[s] = FULL
        p = self.part_of[s]
        for b in range(self.n_buckets):
            if self.bucket_frontiers[b][p] == s:
                self.bucket_frontiers[b][p] = -1
        if self.prefix_frontier[p] == s:
            self.prefix_frontier[p] = -1
        if self.weight_frontier[p] == s:
            self.weight_frontier[p] = -1
        o = self.owner[s]
        if o >= 0:
            if self.e_dseg[o] == s:
                self.e_dseg[o] = -1
            dsegs = self.e_dsegs.get(o)
            if dsegs is not None:
                st = int(self.stack_of[s])
                if dsegs[st] == s:
                    dsegs[st] = -1
        self.part_ver[p] += 1
        self._release(s)

    # ---- writes ----------------------------------------------------------------------------
    def _write_part(self, e, part, n, cause, align=False):
        """Append ``n`` pages of entry ``e`` onto a single partition ``part``."""
        is_weight = self.e_kind[e] == WEIGHT
        dedicated = (self.opt.policy == "dedicated") and not is_weight
        use_prefix = (not is_weight) and self.opt.separate_prefix and self.e_kind[e] == PREFIX
        bucket = 0 if (is_weight or use_prefix) else int(self.e_bucket[e])
        epoch = -1 if (is_weight or use_prefix) else int(self.e_epoch[e])
        front = (self.weight_frontier if is_weight
                 else (self.prefix_frontier if use_prefix else self.bucket_frontiers[bucket]))
        st = int(self.stack_of_part[part])
        while n > EPS:
            if dedicated:
                if self.striped_stacks:
                    dsegs = self.e_dsegs.setdefault(e, [-1] * self.n_stacks)
                    s = dsegs[st]
                    if s < 0:
                        s = self._open(part, cause, owner=e)
                        dsegs[st] = s
                else:
                    s = int(self.e_dseg[e])
                    if s < 0:
                        s = self._open(part, cause, owner=e)
                        self.e_dseg[e] = s
            else:
                s = front[part]
                if (s >= 0 and not is_weight and not use_prefix and cause == "prefill"
                        and self.opt.lifetime_bucket == "start_time"
                        and epoch >= 0 and self.bucket_epoch[bucket][part] >= 0
                        and epoch > self.bucket_epoch[bucket][part]):
                    self._close(s)
                    s = -1
                if s >= 0 and align and self.opt.align == "row":
                    pad = math.ceil(self.fill[s] / self.row - 1e-9) * self.row - self.fill[s]
                    if pad > EPS:
                        self._program_span(s, "padding", self.fill[s], pad)
                        self.fill[s] += pad
                        if self.fill[s] >= self.P - EPS:
                            self._close(s)
                            s = -1
                if s < 0:
                    s = self._open(part, cause, prefix=use_prefix, bucket=bucket, epoch=epoch, weight=is_weight)
                align = False
            k = min(n, self.P - self.fill[s])
            start = self.fill[s]
            self.fill[s] += k
            self.live[s] += k
            self.part_live[self.part_of[s]] += k
            tot_live = float(self.part_live.sum())
            if tot_live > self.peak_live_pages:
                self.peak_live_pages = tot_live
            self.e_pages[e] += k
            self._row(e, s, k, start)
            self._program_span(s, cause, start, k)
            if is_weight and cause in ("refresh_rd", "refresh_ret"):
                self.weight_refresh_pages += k
            n -= k
            if self.fill[s] >= self.P - EPS:
                self._close(s)

    def _write(self, e, n, cause, align=False, *, target_part=None):
        """Append n pages of entry e: per-stack 1/N frontiers for striped multi-stack, or one partition."""
        self._entry_reads(e)
        if target_part is not None:
            self._write_part(e, int(target_part), n, cause, align=align)
            return
        if self.striped_stacks:
            lp = int(self.e_part[e]) % self.intra_parts
            per_stack = n / self.n_stacks
            for st in range(self.n_stacks):
                self._write_part(e, st * self.intra_parts + lp, per_stack, cause, align=align)
            return
        self._write_part(e, int(self.e_part[e]), n, cause, align=align)

    def _program_span(self, s, cause, start, pages):
        self._program(cause, pages)
        stack = self.stack_of[s]
        self.stack_programs[stack] += pages
        if cause in ("prefill", "decode"):
            self.stack_kv_programs[stack] += pages
        if self.opt.m5 != "off":
            pending = self.m5_pending
            stop = start + pages
            if pending:
                last, lo, hi, erase, when = pending[-1]
                if last == s and not erase and when == self.t and abs(hi - start) <= EPS:
                    pending.pop()
                    start = lo
            pending.append((s, start, stop, False, self.t))
        if cause == "prefill" and self.opt.prefill_write_model == "arrival" and self._decode_slots().size:
            self.acc["prefill_decode_pages"] += pages

    def _reset_reads(self, s):
        self.reads[s] = self.read_base[s] = 0.0
        self.read_edges.pop(s, None)

    def _read_row(self, i, scale):
        s = int(self.c_s[i])
        self.read_base[s] += self.c_full[i] * scale
        corr = self.c_edges.get(i)
        if corr is not None:
            corrections = self.read_edges.get(s)
            if corrections is None:
                self.read_edges[s] = corr * scale
            else:
                corrections += corr * scale
        self.reads[s] = self.read_base[s] + (self.read_edges[s].max() if s in self.read_edges else 0.0)

    def _read_once(self, e):
        for i in self.e_rows[e].values():
            self._read_row(i, self.read_mult)

    def _read_weights_once(self):
        for e in self.weight_entries:
            for i in self.e_rows[e].values():
                self._read_row(i, self.weight_read_scale)

    def _read_load(self, entry_steps):
        base = np.zeros(self.S)
        partial = {}
        active = np.flatnonzero(entry_steps > 0)
        if not len(active):
            return base, partial
        c_full = self.c_full
        c_edges = self.c_edges
        e_rows = self.e_rows
        read_scale = self.read_scale
        has_weights = bool(self.weight_entries)
        e_kind = self.e_kind if has_weights else None
        w_scale = self.weight_read_scale if has_weights else 0.0
        for e in active.tolist():
            scale = w_scale if (has_weights and e_kind[e] == WEIGHT) else read_scale
            w = float(entry_steps[e]) * scale
            if w <= 0.0:
                continue
            for s, i in e_rows[e].items():
                full = c_full[i]
                if full:
                    base[s] += full * w
                corr = c_edges.get(i)
                if corr is not None:
                    if s not in partial:
                        partial[s] = corr * w
                    else:
                        partial[s] += corr * w
        return base, partial

    def _flush_reads(self):
        """Apply completed steps to the banks which supplied those reads."""
        if not self.pending_reads:
            self.pending_read_upper = 0.0
            return
        active = np.flatnonzero(self.e_steps > 0)
        if len(active):
            c_full = self.c_full
            c_edges = self.c_edges
            e_rows = self.e_rows
            read_scale = self.read_scale
            read_base = self.read_base
            read_edges = self.read_edges
            reads = self.reads
            has_weights = bool(self.weight_entries)
            e_kind = self.e_kind if has_weights else None
            w_scale = self.weight_read_scale if has_weights else 0.0
            touched = set()
            for e in active.tolist():
                scale = w_scale if (has_weights and e_kind[e] == WEIGHT) else read_scale
                w = float(self.e_steps[e]) * scale
                if w <= 0.0:
                    continue
                for s, i in e_rows[e].items():
                    full = c_full[i]
                    if full:
                        read_base[s] += full * w
                        reads[s] += full * w
                    corr = c_edges.get(i)
                    if corr is not None:
                        if s not in read_edges:
                            read_edges[s] = corr * w
                        else:
                            read_edges[s] += corr * w
                        touched.add(s)
            for s in touched:
                reads[s] = read_base[s] + read_edges[s].max()
            self.e_steps[active] = 0.0
        self.pending_reads = False
        self.pending_read_upper = 0.0

    def _entry_reads(self, e):
        steps = self.e_steps[e]
        if steps:
            scale = self.weight_read_scale if self.e_kind[e] == WEIGHT else self.read_scale
            for i in self.e_rows[e].values():
                self._read_row(i, steps * scale)
            self.e_steps[e] = 0.0

    def _window_prefix_pages(self, on, dead=None):
        extents = self._prefix_extents(on)
        if extents is None:
            return ()
        reader, entry, first, end = extents
        ctx = self.sl_ctx[on[reader]]
        pages = self.geo.live_prefix_pages(ctx, first, end)
        if dead is not None:
            # Sliding windows advance exactly one step at a time. A page leaving a
            # reader's shared extent stays cached and must not retire a private page.
            remaining = self.geo.live_prefix_pages(ctx + 1, first, end)
            np.subtract.at(dead, reader, pages - remaining)
        return zip(reader.tolist(), entry.tolist(), pages.tolist(), strict=True)

    def _prefix_runs(self, entry, pages):
        """Live spans under the entry's FIFO model, with each striped stack holding its share.

        The allocator stores aggregate pages without tensor IDs. Assign earliest
        expiry first, so even a mixed entry's full-history pages remain in the suffix.
        """
        if pages <= 0:
            return
        skip = max(0.0, self.e_pages[entry] - pages)
        per_stack = skip / self.n_stacks if self.striped_stacks else skip
        skipped = {}
        for segment, i in self.e_rows[entry].items():
            stack = self.stack_of[segment]
            remaining = skipped.get(stack, per_stack)
            for lo, hi in self.c_runs[i]:
                if remaining < hi - lo - EPS:
                    yield segment, lo + remaining, hi
                    remaining = 0.0
                else:
                    remaining = max(0.0, remaining - (hi - lo))
            skipped[stack] = remaining

    def _add_window_reads(self, on, base, edges, dead=None):
        """Apply active prefix spans to per-bank read rates or to a completed decode step."""
        coalesced = self.opt.prefix_reads != "per_request"
        cross_global = self.multi_stack and not self.striped_stacks and self.opt.prefix_scope == "global"
        reads, forwarded = {}, {}
        for reader, entry, pages in self._window_prefix_pages(on, dead):
            if not pages:
                continue
            # Active portions of the same prefix are nested. The longest suffix
            # covers every reader for a coalesced read, regardless of arrival order.
            key = (entry, None if coalesced else reader)
            reads[key] = max(reads.get(key, 0), pages)
            if cross_global and dead is not None:
                dest = self.sl_part[on[reader]] // self.intra_parts
                if dest != self.e_part[entry] // self.intra_parts:
                    forwarded[key, dest] = max(forwarded.get((key, dest), 0), pages)
        if forwarded:
            self.n["cross_stack_read_pages"] += sum(forwarded.values())
        for (entry, _), pages in reads.items():
            for s, lo, hi in self._prefix_runs(entry, pages):
                base[s] += (int(hi // self.row) - int(lo // self.row)) * self.read_scale
                edge = row_edges(lo, hi, self.row)
                if edge is not None:
                    if s not in edges:
                        edges[s] = np.zeros(self.row)
                    add_edges(edges[s], edge, self.read_scale)
                if dead is not None:
                    self.reads[s] = base[s] + (edges[s].max() if s in edges else 0.0)

    def _rates(self):
        """Block reads per decode step per segment for the current running set."""
        on = self._decode_slots()
        rate = np.zeros(self.e_cap)
        np.add.at(rate, self.sl_entry[on], 1.0)
        if self.weight_entries and len(on):
            rate[self.weight_entry_idx] = 1.0
        if self.sliding:
            base, edges = self._read_load(rate)
            self._add_window_reads(on, base, edges)
            return base, edges
        pre = self.sl_prefix[on]
        pre = pre[pre >= 0]
        if len(pre):
            if self.opt.prefix_reads == "per_request":
                np.add.at(rate, pre, 1.0)
            else:
                rate[np.unique(pre)] = 1.0
        if self.opt.prefix_mode == "block":
            seen = set()
            for slot in on.tolist():
                for be in self.sl_prefix_blocks[slot]:
                    if self.opt.prefix_reads == "per_request":
                        rate[be] += 1.0
                    elif be not in seen:
                        seen.add(be)
                        rate[be] = 1.0
        return self._read_load(rate)

    def _m5_reader_banks(self, on):
        """Physical banks supplying the private, shared and weight pages for each reader."""
        total_banks = self.n_stacks * self.dev.banks
        n_parts = self.parts
        row = self.row
        part_of = self.part_of
        e_rows = self.e_rows
        c_runs = self.c_runs
        weight_entries = self.weight_entries
        sl_entry = self.sl_entry
        sl_prefix = self.sl_prefix
        sl_prefix_blocks = self.sl_prefix_blocks
        readers = np.zeros((len(on), total_banks), dtype=bool)
        if self.sliding:
            for reader, entry, pages in self._window_prefix_pages(on):
                for segment, lo, hi in self._prefix_runs(entry, pages):
                    start = int(part_of[segment]) * row
                    span = readers[reader, start:start + row]
                    first, stop = int(lo) % row, math.ceil(hi) - (int(lo) // row) * row
                    span[first:stop] = True
                    if stop > row:
                        span[:stop - row] = True
        for idx, slot in enumerate(on.tolist()):
            banks = readers[idx]
            entries = [int(sl_entry[slot])]
            pb = sl_prefix_blocks[slot]
            if pb and not self.sliding:
                entries.extend(pb)
            if weight_entries:
                entries.extend(weight_entries)
            pre = int(sl_prefix[slot])
            if pre >= 0 and not self.sliding:
                entries.append(pre)
            full_parts = [False] * n_parts
            full_count = 0
            for e in entries:
                if full_count == n_parts:
                    break
                for s, i in e_rows[e].items():
                    part = int(part_of[s])
                    if full_parts[part]:
                        continue
                    start = part * row
                    span = banks[start:start + row]
                    for lo, hi in c_runs[i]:
                        if hi - lo >= row - EPS:
                            span[:] = True
                            full_parts[part] = True
                            full_count += 1
                            break
                        first, stop = int(lo) % row, math.ceil(hi) - (int(lo) // row) * row
                        span[first:stop] = True
                        if stop > row:
                            span[:stop - row] = True
                    if full_count == n_parts:
                        break
        return readers

    # ---- admission and completion ------------------------------------------------------------
    def _partition(self, req):
        opts = self.opt
        routed = self.multi_stack and not self.striped_stacks
        key = request_stack_key(req, opts.stack_hash_key) if routed and opts.stack_assign == "hash" else None
        live = self.part_live
        if self.prefill_queue.pending:
            live = live.copy()
            for job in self.prefill_queue.pending:
                live[self.sl_part[job.slot]] += sum(write.pages for write in job.writes)
        return choose_partition(
            live, stacks=self.n_stacks, stack_policy=opts.stack_policy, hash_key=key,
            wear=self.part_pec if opts.wear != "none" else None,
            running_parts=self.sl_part[self.sl_on] if routed and key is None else (), tolerance=EPS,
        )

    def _outstanding(self, part):
        """Remaining decode appends paired with their owner."""
        if not self.writes_decode:
            return []
        on = np.flatnonzero(self.sl_on & ((self.sl_part % self.intra_parts == part % self.intra_parts)
                                         if self.striped_stacks else (self.sl_part == part)))
        ctx, end = self.sl_ctx[on], self.sl_end[on]
        if hasattr(self.geo, "written_pages"):
            remain = self.geo.written_pages(ctx, end)
        else:
            remain = self.geo.stored_pages(end) - self.geo.stored_pages(ctx)
        remain = remain + self.sl_staged[on]
        return list(zip(self.sl_entry[on].tolist(), remain.tolist()))

    def _frontier_rem(self, part, prefix=False, bucket=0):
        if self.opt.policy == "dedicated":
            return 0.0
        front = self.prefix_frontier if (prefix and self.opt.separate_prefix) else self.bucket_frontiers[bucket]
        s = front[part]
        return (self.P - self.fill[s]) if s >= 0 else 0.0

    def _room(self, part, prefix=False, bucket=0):
        return float(self.free_count[part] * self.P) + self._frontier_rem(part, prefix, bucket)

    def _close_empty_frontiers(self, part, fits):
        frontiers = [self.prefix_frontier[part], *(f[part] for f in self.bucket_frontiers)]
        for s in frontiers:
            if s >= 0 and self.live[s] <= EPS:
                self._close(s)
                if fits():
                    break

    def _space(self, part, writes, decode):
        """Reserve the pending prefill sequence and future decode against their actual frontiers."""
        scale = self.n_stacks if self.striped_stacks else 1
        targets = range(part % self.intra_parts, self.parts, self.intra_parts) if self.striped_stacks else (part,)
        return all(self._space_part(target, writes, decode, scale) for target in targets)

    def _space_part(self, part, writes, decode, scale):
        pending = [write for job in self.prefill_queue.pending
                   if self.sl_part[job.slot] == (part % self.intra_parts if self.striped_stacks else part)
                   for write in job.writes]
        outstanding = self._outstanding(part)
        added = (sum(w.pages for w in (*pending, *writes)) + decode + sum(n for _, n in outstanding)) / scale
        reserve = self.low_wm - 1

        def segments_needed():
            dedicated = self.opt.policy == "dedicated"
            fills, epochs = {}, {}
            segments = 0

            def append(owner, prefix, bucket, epoch, pages, align, prefill):
                nonlocal segments
                if pages <= EPS:
                    return
                if dedicated:
                    key = ("owner", owner)
                    if owner < 0:
                        segment = -1
                    elif self.striped_stacks:
                        segment = self.e_dsegs.get(owner, [-1] * self.n_stacks)[part // self.intra_parts]
                    else:
                        segment = self.e_dseg[owner]
                elif prefix and self.opt.separate_prefix:
                    key, segment = ("prefix", 0), self.prefix_frontier[part]
                else:
                    key, segment = ("bucket", bucket), self.bucket_frontiers[bucket][part]
                if key not in fills:
                    fills[key] = self.fill[segment] if segment >= 0 else 0.0
                    epochs[key] = self.bucket_epoch[bucket][part]
                fill = fills[key]
                if (not dedicated and key[0] == "bucket" and prefill and 0 <= epochs[key] < epoch):
                    fill = 0.0
                if not dedicated and align and self.opt.align == "row":
                    fill = math.ceil(fill / self.row - 1e-9) * self.row
                total = fill + pages / scale
                segments += max(0, math.ceil(total / self.P - 1e-9) - int(fill > EPS))
                fills[key] = total % self.P
                if fills[key] >= self.P - EPS:
                    fills[key] = 0.0
                if prefill:
                    epochs[key] = max(epochs[key], epoch)

            # Timed prefills may be interleaved with decode writes. Account for the extra
            # alignment a decode flush can introduce before a future aligned append.
            deferred = self.opt.prefill == "disaggregated" and self.opt.prefill_write_model == "arrival"
            decode_buckets = {int(self.e_bucket[e]) for e, n in outstanding if n > EPS}
            extra_padding = dict.fromkeys(decode_buckets, 0.0)
            for k, write in enumerate((*pending, *writes)):
                owner = write.entry if write.entry >= 0 else -k - 1
                append(owner, write.prefix, write.bucket, write.epoch, write.pages, write.align, True)
                if (deferred and not dedicated and write.align and write.pages > EPS and self.opt.align == "row"
                        and not (write.prefix and self.opt.separate_prefix) and write.bucket in extra_padding):
                    extra_padding[write.bucket] += self.row * scale - (0 if self.striped_stacks else 1)
            for owner, n in outstanding:
                append(owner, False, int(self.e_bucket[owner]), -1, n, False, False)
            for bucket, pages in extra_padding.items():
                append(-1, False, bucket, -1, pages, False, False)
            last = writes[-1]
            owner = last.entry if last.entry >= 0 else -len(pending) - len(writes)
            append(owner, False, last.bucket, -1, decode, False, False)
            return segments

        if self.opt.admission_cap:
            usable = max(0, self.part_segs - self.low_wm) * self.P
            if self.part_live[part] + added > usable + EPS:
                self._evict_idle(part, target_live=max(0.0, usable - added))
                if self.part_live[part] + added > usable + EPS:
                    return False
        fits = lambda: self.free_count[part] >= segments_needed() + reserve
        if fits():
            return True
        if self.evict_free_wm is not None:
            self._evict_idle(part, target_free=segments_needed() + reserve)
        if not fits():
            self._close_empty_frontiers(part, fits)
        if not fits():
            self._reclaim(part, force=True, target=fits)
        if self.opt.admission_cap:
            return fits() and self.part_live[part] + added <= usable + EPS
        return self.free_count[part] >= segments_needed()

    def _vllm_tokens(self, tokens):
        return max(0, int(tokens) - self._vllm_residual)

    def _vllm_outstanding(self):
        """vLLM block ids that currently running requests will still allocate during decode."""
        if self.vllm is None or not self.writes_decode:
            return 0
        on = np.flatnonzero(self.sl_on)
        if not len(on):
            return 0
        bt, res = self.block_tokens, self._vllm_residual
        end_ids = np.maximum(0, self.sl_end[on] - res) // bt
        ctx_ids = np.maximum(0, self.sl_ctx[on] - res) // bt
        pending_ids = sum(self._vllm_tokens(w.hi) // bt - self._vllm_tokens(w.lo) // bt
                          for job in self.prefill_queue.pending for w in job.writes)
        return int((end_ids - ctx_ids).sum()) + pending_ids

    def _vllm_ensure(self, need_ids):
        """Evict oldest idle entries when the vLLM free queue lacks ``need_ids`` ids."""
        if self.vllm is None or need_ids <= len(self.vllm.queue):
            return True
        idle = [e for e in np.flatnonzero(self.e_state == IDLE).tolist()
                if e not in self.protected and e in self.e_ids]
        idle.sort(key=lambda e: min((self.c_t[i] for i in self.e_rows[e].values()), default=math.inf))
        for e in idle:
            self._kill(e, evicted=True)
            if need_ids <= len(self.vllm.queue):
                return True
        return need_ids <= len(self.vllm.queue)

    def _vllm_write(self, e, lo, hi):
        """vllm_pool: allocate and write the ids of full vLLM blocks in HBF tokens [lo, hi) of entry e."""
        if self.vllm is None:
            return
        bt = self.block_tokens
        count = self._vllm_tokens(hi) // bt - self._vllm_tokens(lo) // bt
        if count > 0:
            self._vllm_ensure(count)
            self.e_ids.setdefault(e, []).extend(self.vllm.allocate(count))
            self.vllm_dirty = True

    def _update_stranded(self, dt):
        """Integrate time-averaged stranded fraction over ``dt`` seconds (vllm_pool only)."""
        if self.vllm is not None and dt > 0:
            if self.vllm_dirty:
                self.vllm_stranded = self.vllm.stranded()
                self.vllm_dirty = False
            self.acc["stranded_s"] += self.vllm_stranded * dt

