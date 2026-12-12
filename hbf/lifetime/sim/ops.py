"""Request admission/completion, waves, refresh, relocation, and reclaim for Simulator."""
import hashlib
import math
from dataclasses import replace

import numpy as np

from ...frontend.kv.policy import prefix_key
from ..geometry import resolve_prefill_tok_s
from .options import ACTIVE, EPS, FULL, IDLE, OPEN, PREFIX, PRIVATE, SESSION
from .prefill import PrefillWrite


class _OpsMixin:
    def _req_block_chain(self, req, pre_tokens, start):
        """Return ordered ``[(chain_hash, tok_lo, tok_hi), ...]`` for block-level prefix caching (R12.4)."""
        bt = self.opt.prefix_block_tokens
        max_blocks = start // bt
        if max_blocks <= 0:
            return []
        raw_hashes = getattr(req, "prefix_hashes", ())
        if raw_hashes:
            src_bt = getattr(req, "prefix_hash_block_tokens", 512)
            if type(src_bt) is not int or src_bt < 1:
                raise ValueError("prefix_hash_block_tokens must be a positive integer")
            n_blk = min(max_blocks, len(raw_hashes) * src_bt // bt)
            # A target block can straddle source blocks. Every overlapping hash
            # must match, and identical hash IDs at different widths are ambiguous.
            seq = (("trace", src_bt, tuple(raw_hashes[lo // src_bt:(lo + bt - 1) // src_bt + 1]))
                   for lo in range(0, n_blk * bt, bt))
        elif req.prefix >= 0 and pre_tokens >= bt:
            seq = (("g", req.prefix, pre_tokens, k) for k in range(min(max_blocks, pre_tokens // bt)))
        else:
            return []
        chain = []
        parent = b""
        for k, h in enumerate(seq):
            tok_lo = k * bt
            tok_hi = (k + 1) * bt
            cur = hashlib.blake2b(parent + f"|{h}".encode("utf-8"), digest_size=16).digest()
            chain.append((cur, tok_lo, tok_hi))
            parent = cur
        return chain

    def _admit(self, req):
        """Start a request: prefix and session entries, prefill writes. False when space is short."""
        w = self.workload
        pre_tokens = (req.prefix_tokens or w.prefix_tokens) if req.prefix >= 0 else 0
        start = pre_tokens + req.history + req.input
        end = start + req.output
        sess = self.session_entry.get(req.session, -1) if req.session >= 0 else -1
        if self.strict_hbm and not self.hbm_observer.admits(self, start, end):
            self.hbm_blocked_request = (start, end)
            return False
        part = int(self.e_part[sess]) if sess >= 0 else self._partition(req)
        st = part // self.intra_parts
        cross_global = self.multi_stack and not self.striped_stacks and self.opt.prefix_scope == "global"

        use_block_prefix = self.opt.prefix_mode == "block" and sess < 0
        req_bucket, req_epoch = self._bucket_for(req, is_prefix=False)
        pre_bucket, pre_epoch = self._bucket_for(req, is_prefix=True)

        if use_block_prefix:
            chain = self._req_block_chain(req, pre_tokens, start)
            hit_entries = []
            for chash, _, _ in chain:
                bkey = prefix_key(chash, st, self.n_stacks, self.opt.stack_policy, self.opt.prefix_scope)
                be = self.block_prefix_entry.get(bkey, -1)
                if be < 0:
                    break
                hit_entries.append(be)
            hit_n = len(hit_entries)
            miss_chain = chain[hit_n:]
            hit_tokens = hit_n * self.opt.prefix_block_tokens
            chain_tokens = len(chain) * self.opt.prefix_block_tokens
            own = min(self._written(chain_tokens, start), self.pages(start)) if chain_tokens else self._written(0, start)
            if self.sliding and chain:
                boundaries = np.arange(0, chain_tokens + 1, self.opt.prefix_block_tokens)
                shared = self.geo.live_prefix_pages(start, boundaries[:-1], boundaries[1:])
                own = max(0, self.pages(start) - shared.sum())
            prefixes = [PrefillWrite(-1, self._written(lo, hi), lo, hi, k == 0 and hit_n == 0,
                                     True, pre_bucket, pre_epoch)
                        for k, (_, lo, hi) in enumerate(miss_chain)]
            private = PrefillWrite(-1, own, chain_tokens, start, True, False, req_bucket, req_epoch)
            decode = self._written(start, end) if self.writes_decode else 0.0
            if not self._reserve(part, prefixes + [private], decode, end, hit_entries):
                return False
            for be in hit_entries:
                self.e_state[be], self.e_ttl[be], self.e_last_used[be] = ACTIVE, math.inf, self.t
                self.e_readers[be] += 1
                self.n["prefix_blocks_hit"] += 1
                if cross_global and (int(self.e_part[be]) // self.intra_parts) != st:
                    self.n["cross_stack_read_pages"] += float(self.e_pages[be])
            new_entries = []
            for k, ((chash, lo, hi), write) in enumerate(zip(miss_chain, prefixes, strict=True)):
                be = self._new_entry(PREFIX, part, hi - lo, bucket=pre_bucket, epoch=pre_epoch)
                self.e_depth[be] = hit_n + k
                bkey = prefix_key(chash, st, self.n_stacks, self.opt.stack_policy, self.opt.prefix_scope)
                self.block_prefix_entry[bkey] = be
                self.e_key[be] = ("block_prefix", bkey)
                prefixes[k] = replace(write, entry=be)
                self.e_readers[be] = 1.0
                self.n["prefix_blocks_miss"] += 1
                new_entries.append(be)
            e = self._new_entry(PRIVATE, part, start - chain_tokens, bucket=req_bucket, epoch=req_epoch)
            self.e_readers[e], self.e_stored[e] = 1.0, start
            writes = (*prefixes, replace(private, entry=e))
            return self._occupy_slot(req, e, -1, part, hit_entries + new_entries, own, start, end,
                                     start - hit_tokens, hit_tokens + start, writes, hit_entries)

        pre_key = prefix_key((req.prefix, pre_tokens), st, self.n_stacks, self.opt.stack_policy, self.opt.prefix_scope)
        pre = self.prefix_entry.get(pre_key, -1) if req.prefix >= 0 else -1
        new_prefix = req.prefix >= 0 and pre < 0
        # A session's history is on HBF up to e_stored (under hbm_decode the last call's output is not:
        # it is written with this call's prompt); an evicted history is recomputed and rewritten.
        have = int(self.e_stored[sess]) if sess >= 0 else pre_tokens
        own = min(self._written(have, start), self.pages(start)) if have > 0 else self._written(0, start)
        retire = self._dead(have, start) if sess >= 0 and have > 0 else 0.0
        if self.sliding and pre_tokens:
            shared = self.geo.live_prefix_pages(start, 0, pre_tokens)
            private_pages = max(0, self.pages(start) - shared)
            own = min(own, private_pages) if sess >= 0 else private_pages
            if sess >= 0:
                expired = self.geo.live_prefix_pages(have, 0, pre_tokens) - shared
                retire = max(0, retire - expired)
        prefixes = ([PrefillWrite(-1, self.pages(pre_tokens), 0, pre_tokens, True,
                                  True, pre_bucket, pre_epoch)] if new_prefix else [])
        private = PrefillWrite(sess, own, have, start, sess < 0, False,
                               int(self.e_bucket[sess]) if sess >= 0 else req_bucket,
                               int(self.e_epoch[sess]) if sess >= 0 else req_epoch)
        decode = self._written(start, end) if self.writes_decode else 0.0
        cached = tuple(entry for entry in (pre, sess) if entry >= 0)
        if not self._reserve(part, prefixes + [private], decode, end, cached):
            return False
        if req.prefix >= 0:
            if pre >= 0:
                if cross_global and (int(self.e_part[pre]) // self.intra_parts) != st:
                    self.n["cross_stack_read_pages"] += float(self.e_pages[pre])
            else:
                pre = self._new_entry(PREFIX, part, pre_tokens, bucket=pre_bucket, epoch=pre_epoch)
                self.prefix_entry[pre_key], self.e_key[pre] = pre, ("prefix", pre_key)
                prefixes[0] = replace(prefixes[0], entry=pre)
            self.e_state[pre], self.e_ttl[pre], self.e_last_used[pre] = ACTIVE, math.inf, self.t
            self.e_readers[pre] += 1
        e = sess
        if e < 0:
            e = self._new_entry(SESSION if req.session >= 0 else PRIVATE, part, 0,
                                bucket=req_bucket, epoch=req_epoch)
            if req.session >= 0:
                self.session_entry[req.session], self.e_key[e] = e, ("session", req.session)
                self.n["recompute_tokens"] += req.history
        self.e_state[e], self.e_readers[e], self.e_ttl[e] = ACTIVE, 1.0, math.inf
        self.e_tokens[e], self.e_stored[e] = start - pre_tokens, start
        uncached = req.input + (pre_tokens if new_prefix else 0) + (req.history if sess < 0 else 0)
        writes = (*prefixes, replace(private, entry=e))
        return self._occupy_slot(req, e, pre, part, [], own, start, end, uncached, 2 * start - uncached,
                                 writes, cached, retire)

    def _reserve(self, part, writes, decode, end, keep):
        """Check the append plan and protect reused entries during reclaim."""
        self.protected.update(keep)
        try:
            if not self._space(part, writes, decode):
                return False
            if self.vllm is None:
                return True
            bt = self.block_tokens
            need = sum(self._vllm_tokens(w.hi) // bt - self._vllm_tokens(w.lo) // bt for w in writes)
            if self.writes_decode:
                need += self._vllm_tokens(end) // bt - self._vllm_tokens(writes[-1].hi) // bt
            return self._vllm_ensure(need + self._vllm_outstanding())
        finally:
            self.protected.difference_update(keep)

    def _occupy_slot(self, req, e, pre, part, prefix_blocks, own, start, end, uncached, context,
                     writes, cached, retire=0.0):
        """Reserve entry lifetimes at admission and queue prefill work."""
        slot = self.free_slots.pop()
        self.sl_on[slot], self.sl_req[slot], self.sl_ready[slot] = True, req, False
        self.sl_entry[slot], self.sl_prefix[slot], self.sl_part[slot] = e, pre, part
        self.sl_prefix_blocks[slot] = prefix_blocks
        self.sl_prompt_pages[slot] = own
        self.sl_ctx[slot], self.sl_end[slot], self.sl_gen[slot], self.sl_staged[slot] = start, end, 0, 0.0
        self.sl_dead[slot] = 0.0
        self._time_prefill(slot, uncached, context, writes, cached, retire)
        self.n_running += 1
        self.n["admitted"] += 1
        if self.request_times is not None:
            self.request_times[req.id]["admission_s"] = self.t
        return True

    def _time_prefill(self, slot, uncached, context, writes, cached, retire):
        opts = self.opt
        duration = 0.0
        if opts.prefill == "colocated":
            if uncached > 0:
                scale = 1 if opts.stack_policy is not None else opts.stacks
                clock_opts = getattr(self.clock, "options", None)
                duration = scale * uncached / resolve_prefill_tok_s(
                    self.model, self.gpu, context,
                    prefill_rate=opts.prefill_rate,
                    timing=getattr(clock_opts, "timing", "roofline"),
                    aic_framework=getattr(clock_opts, "aic_framework", None),
                    aic_version=getattr(clock_opts, "aic_version", None),
                    aic_tables_dir=getattr(clock_opts, "aic_tables_dir", None),
                    kv_format=getattr(self.clock, "kv_format", "bf16"),
                )
                self.acc["prefill_s"] += duration
        elif opts.prefill_write_model == "arrival":
            prompt = int(self.sl_ctx[slot])
            wire_bytes = sum(write.pages for write in writes) * self.dev.page_bytes
            wire_bytes += self.geo.prefill_hbm_bytes(prompt)
            duration = wire_bytes / (opts.prefill_transfer_gb_s * 1e9)
        self.prefill_queue.schedule(slot, self.t, duration, writes, cached, retire,
                                    bool(self.weight_entries and uncached > 0))

    def _commit_prefill(self):
        pending = self.prefill_queue.pending
        while pending and pending[0].ready <= self.t:
            job = pending.popleft()
            readers = None
            if self.opt.m5 != "off" and any(write.pages > EPS for write in job.writes):
                on = self._decode_slots()
                if on.size:
                    # A concurrent prefill can contend with the existing decode batch. Capture
                    # its read path before publishing the new request and its freshly written pages.
                    readers = self._m5_reader_banks(on).any(axis=0)
                    self._collect_writes()
            for e in job.cached:
                self._read_once(e)
            if job.retire > EPS:
                self._retire_dead(int(self.sl_entry[job.slot]), job.retire)
            for write in job.writes:
                self._write(write.entry, write.pages, "prefill", align=write.align)
                self._vllm_write(write.entry, write.lo, write.hi)
                if write.prefix:
                    self.n["prefix_write_pages"] += write.pages
            if job.read_weights:
                self._read_weights_once()
            if readers is not None:
                self._collect_writes(readers)
            self.sl_ready[job.slot] = True
            if self.request_times is not None:
                self.request_times[self.sl_req[job.slot].id]["prefill_ready_s"] = self.t
            self.blocked = None

    def _complete(self, slot):
        req, e, pre = self.sl_req[slot], int(self.sl_entry[slot]), int(self.sl_prefix[slot])
        if self.request_times is not None:
            self.request_times[req.id]["completion_s"] = self.t
        pre_blks = self.sl_prefix_blocks[slot]
        prompt_pages = float(self.sl_prompt_pages[slot])
        self._entry_reads(e)
        if self.sl_staged[slot] > EPS:  # the request's last staged full pages (a partial row)
            self._write(e, float(self.sl_staged[slot]), "decode")
        if self.sl_dead[slot] > EPS:
            self._retire_dead(e, float(self.sl_dead[slot]))
            self.sl_dead[slot] = 0.0
        if self.writes_decode:
            self.e_stored[e] = self.sl_end[slot]
            self.e_tokens[e] = self.sl_end[slot] - ((req.prefix_tokens or self.workload.prefix_tokens) if pre >= 0 else 0)
        self.sl_on[slot], self.sl_req[slot], self.sl_staged[slot], self.sl_dead[slot] = False, None, 0.0, 0.0
        self.sl_prefix_blocks[slot] = []
        self.sl_prompt_pages[slot] = 0.0
        self.free_slots.append(slot)
        self.n_running -= 1
        self.blocked = None
        self.n["completed"] += 1
        if self.striped_stacks:
            self.stack_completed += 1 / self.n_stacks
        else:
            self.stack_completed[self.sl_part[slot] // self.intra_parts] += 1
        w = self.workload
        if pre >= 0:
            self.e_readers[pre] -= 1
            if self.e_readers[pre] <= 0:
                if w.retain_s > 0 and self.opt.retain_kv != "none":
                    self._idle(pre, self.t + w.retain_s)
                else:
                    self._kill(pre)
        for be in pre_blks:
            if self.e_state[be] == 0:
                continue
            self._entry_reads(be)
            self.e_readers[be] -= 1
            if self.e_readers[be] <= 0:
                if w.retain_s > 0 and self.opt.retain_kv != "none":
                    self._idle(be, self.t + w.retain_s)
                else:
                    self._kill(be)
        if req.session >= 0 and not req.last:
            self._idle(e, math.inf)
        elif self.opt.retain_kv == "none" or req.retain_s <= 0:
            self._kill(e)
        elif self.opt.retain_kv == "prompt":
            drop_p = float(self.e_pages[e]) - prompt_pages
            if drop_p > EPS:
                self._retire_newest(e, drop_p)
            if self.e_pages[e] > EPS:
                self._idle(e, self.t + req.retain_s)
            else:
                self._kill(e)
        else:
            self._idle(e, self.t + req.retain_s)
        self.stream.call_done(req, self.t)

    def _idle(self, e, ttl):
        self.e_state[e], self.e_readers[e], self.e_ttl[e], self.e_last_used[e] = IDLE, 0.0, ttl, self.t
        self.part_ver[self.e_part[e]] += 1

    def _kill(self, e, evicted=False):
        self._entry_reads(e)
        if evicted:
            self.n["evicted_pages"] += self.e_pages[e]
            self.n["recompute_tokens"] += self.e_tokens[e]
        for i in list(self.e_rows[e].values()):
            self._drop(i)
        for s in self.e_owned.pop(e, ()):
            if self.owner[s] == e:
                self.owner[s] = -1
                if self.state[s] == OPEN:
                    self.state[s] = FULL
                self._release(s)
        if self.vllm is not None and e in self.e_ids:
            self.vllm.free(self.e_ids.pop(e))
            self.vllm_dirty = True
        key = self.e_key.pop(e, None)
        if key is not None:
            if key[0] == "prefix":
                table = self.prefix_entry
            elif key[0] == "block_prefix":
                table = self.block_prefix_entry
            else:
                table = self.session_entry
            if table.get(key[1]) == e:
                del table[key[1]]
        del self.e_rows[e]
        self.e_dsegs.pop(e, None)
        self.e_state[e], self.e_readers[e], self.e_pages[e], self.e_dseg[e] = 0, 0.0, 0.0, -1
        self.e_ttl[e], self.e_steps[e] = math.inf, 0.0
        self.free_entries.append(e)

    def _enqueue_arrivals(self):
        arrivals = self.stream.arrived(self.t)
        self.queue.extend(req for req in arrivals if req.arrival < self.horizon)
        if self.request_times is not None:
            for req in arrivals:
                if req.arrival < self.horizon:
                    self.request_times[req.id] = dict(request_id=req.id, arrival_s=req.arrival, admission_s=None,
                                                      prefill_ready_s=None, first_token_s=None, completion_s=None)
    def _admit_pending(self):
        self._enqueue_arrivals()
        w = self.workload
        if w.arrival == "closed" and not w.sessions:
            while self.n_running + len(self.queue) < self.cap:
                self.queue.append(self.stream.closed_new(self.t))
        if self.blocked == self.drops:
            return
        while self.queue and self.free_slots:
            self.hbm_blocked_request = None
            if not self._admit(self.queue[0]):
                self.n["stalls"] += 1
                self.n["hbm_stalls"] += self.hbm_blocked_request is not None
                self.blocked = self.drops
                return
            self.queue.popleft()
            self._commit_prefill()
        self.blocked = None

    # ---- refresh and reclaim -----------------------------------------------------------------
    def _refresh(self, s, cause):
        self.n[cause] += 1
        was_weight = bool(self.is_weight_seg[s])
        if was_weight:
            if cause == "refresh_rd":
                self.weight_refresh_rd += 1
            elif cause == "refresh_ret":
                self.weight_refresh_ret += 1
            self.weight_erases += 1
        if self.refresh == "replay":
            if was_weight:
                self.weight_refresh_pages += float(self.fill[s])
            self._replay(s)
        else:
            self._relocate(s, cause)

    def _replay(self, s):
        """Rewrite rows 0 .. fill - 1 of segment s in place, dead pages included (spec section 5.7)."""
        self._flush_reads()
        self._erase(s, "replay")
        self._program_span(s, "replay", 0.0, self.fill[s])
        n = self.c_count
        self.c_t[:n][self.c_v[:n] & (self.c_s[:n] == s)] = self.t

    def _relocate(self, s, cause):
        """Move the live pages of segment s (refresh or compaction); idle entries may be evicted instead.

        The pages go to the partition's frontier, or to the owner's own segment (dedicated). Segment s
        is free afterwards; its erase is counted at its next row-0 write.
        """
        self._flush_reads()
        was_weight = bool(self.is_weight_seg[s])
        self.busy[s] = True
        src_part = int(self.part_of[s])
        o = int(self.owner[s])
        if o >= 0:
            self.e_owned[o].remove(s)
            self.owner[s] = -1
            if self.e_dseg[o] == s:
                self.e_dseg[o] = -1
            dsegs = self.e_dsegs.get(o)
            if dsegs is not None and dsegs[int(self.stack_of[s])] == s:
                dsegs[int(self.stack_of[s])] = -1
        if self.state[s] == OPEN:
            self._close(s)
        evict = self.opt.reclaim == "evict" if cause == "compaction" else self.opt.refresh_idle == "evict"
        n = self.c_count
        moves = []
        for i in np.flatnonzero(self.c_v[:n] & (self.c_s[:n] == s)).tolist():
            if not self.c_v[i]:
                continue
            e = int(self.c_e[i])
            if evict and self.e_state[e] == IDLE and e not in self.protected:
                self._kill(e, evicted=True)
                continue
            moves.append(self._drop(i))
        moved = {e for e, _ in moves}
        self.protected.update(moved)
        try:
            for e, pages in moves:
                self._write(e, pages, cause, target_part=src_part)
            if was_weight and self.weight_frontier[src_part] >= 0:
                self._close(self.weight_frontier[src_part])
        finally:
            self.protected.difference_update(moved)
        self.busy[s] = False
        self._reset_reads(s)
        self._release(s)

    def _victim_state(self):
        """Per-segment copy counts and idle-owner mask for victim selection (shared across partitions)."""
        n = self.c_count
        e = self.c_e[:n]
        v = self.c_v[:n]
        if self.opt.reclaim == "compact":
            keep = (self.e_state[e] > 0) & v
        else:
            keep = (self.e_state[e] == ACTIVE) & v
            if self.protected:
                keep |= np.isin(e, list(self.protected)) & v
        multi_front = self.opt.separate_prefix or self.n_buckets > 1
        if multi_front:
            is_pre = (self.e_kind[e] == PREFIX) if self.opt.separate_prefix else np.zeros(n, dtype=bool)
            copy_pre = (np.bincount(self.c_s[:n][keep & is_pre], self.c_n[:n][keep & is_pre], self.S)
                        if self.opt.separate_prefix else np.zeros(self.S))
            copy_buckets = []
            eb = self.e_bucket[e]
            for b in range(self.n_buckets):
                mask_b = keep & ~is_pre & (eb == b)
                copy_buckets.append(np.bincount(self.c_s[:n][mask_b], self.c_n[:n][mask_b], self.S))
            copy = copy_pre.copy()
            for cb in copy_buckets:
                copy += cb
        else:
            copy_buckets = copy_pre = None
            copy = np.bincount(self.c_s[:n][keep], self.c_n[:n][keep], self.S)
        owner_idle = np.zeros(self.S, dtype=bool)
        owned = self.owner >= 0
        if owned.any():
            owner_idle[owned] = (self.e_state[self.owner[owned]] == IDLE)
            if self.protected:
                owner_idle[owned] &= ~np.isin(self.owner[owned], list(self.protected))
            copy[owner_idle] = 0.0
            if multi_front:
                copy_pre[owner_idle] = 0.0
                for cb in copy_buckets:
                    cb[owner_idle] = 0.0
        return [copy, owner_idle, None, copy_buckets, copy_pre]

    def _oldest_times(self, state):
        if state[2] is None:
            n = self.c_count
            v = self.c_v[:n]
            oldest = np.full(self.S, math.inf)
            np.minimum.at(oldest, self.c_s[:n][v], self.c_t[:n][v])
            state[2] = oldest
        return state[2]

    def _victim(self, part, state=None):
        """Reclaim victim of ``part``: fewest pages to copy (greedy) or highest (1 - u) * age / (1 + u)."""
        if state is None:
            state = self._victim_state()
        copy, owner_idle, _, copy_buckets, copy_pre = state
        sl = slice(part, self.S, self.parts)
        cand = (~self.busy[sl] & ~self.is_free[sl] & ~self.is_weight_seg[sl] & (self.live[sl] > EPS)
                & (((self.state[sl] == FULL) & (self.owner[sl] == -1)) | owner_idle[sl]))
        local = np.flatnonzero(cand)
        if not len(local):
            return -1
        index = part + local * self.parts
        if copy_buckets is not None:
            segs_need = np.zeros(len(index), dtype=float)
            for b, cb in enumerate(copy_buckets):
                rem_b = self._frontier_rem(part, prefix=False, bucket=b)
                cm = cb[index]
                segs_need += np.where(cm > EPS, np.maximum(0, np.ceil((cm - rem_b) / self.P - 1e-9)), 0)
            if self.opt.separate_prefix:
                rem_pre = self._frontier_rem(part, prefix=True)
                cp = copy_pre[index]
                segs_need += np.where(cp > EPS, np.maximum(0, np.ceil((cp - rem_pre) / self.P - 1e-9)), 0)
            fits = (copy[index] < self.P - EPS) & (segs_need <= self.free_count[part])
            index = index[fits]
            if not len(index):
                return -1
        else:
            room = self._room(part)
            if self.opt.victim == "cost_benefit":
                index = index[(copy[index] < self.P - EPS) & (copy[index] <= room + EPS)]
                if not len(index):
                    return -1
            else:
                c_idx = copy[index]
                c_min = float(c_idx.min())
                if c_min >= self.P - EPS or c_min > room + EPS:
                    return -1
                least = index[c_idx <= c_min + EPS]
                if len(least) > 1:  # ties: the segment with the oldest data (least recently written first)
                    oldest = self._oldest_times(state)
                    least = least[np.argsort(oldest[least], kind="stable")]
                return int(least[0])
        if self.opt.victim == "cost_benefit":
            oldest = self._oldest_times(state)
            u = copy[index] / self.P
            age = np.maximum(self.t - oldest[index], 1e-6)
            score = (1.0 - u) * age / (1.0 + u)
            best_score = float(score.max())
            top = index[score >= best_score - 1e-12 * max(1.0, best_score)]
            if len(top) > 1:
                top = top[np.argsort(copy[top], kind="stable")]
            return int(top[0])
        c_idx = copy[index]
        c_min = float(c_idx.min())
        least = index[c_idx <= c_min + EPS]
        if len(least) > 1:
            oldest = self._oldest_times(state)
            least = least[np.argsort(oldest[least], kind="stable")]
        return int(least[0])

    def _evict_idle(self, part, *, target_free=None, target_occ=None, target_live=None):
        """Logically evict oldest (LRU) idle entries in ``part`` without copying active pages.
        Returns True if any idle entry was evicted."""
        idle_mask = self.e_state == IDLE
        if not idle_mask.any():
            return False
        if self.striped_stacks:
            lp = part % self.intra_parts
            cands = [e for e in np.flatnonzero(idle_mask & ((self.e_part % self.intra_parts) == lp)).tolist()
                     if e not in self.protected]
        else:
            cands = [e for e in np.flatnonzero(idle_mask & (self.e_part == part)).tolist()
                     if e not in self.protected]
        if not cands:
            return False
        cands.sort(key=lambda e: (float(self.e_last_used[e]), -int(self.e_depth[e]), e))
        evicted = False
        max_live = (target_occ * self.part_segs * self.P) if target_occ is not None else None
        for e in cands:
            done_free = target_free is None or self.free_count[part] >= target_free
            done_occ = max_live is None or self.part_live[part] <= max_live + EPS
            done_live = target_live is None or self.part_live[part] <= target_live + EPS
            if target_occ is not None and target_free is not None:
                if done_free and done_occ:
                    break
            elif done_free and done_occ and done_live:
                break
            if self.e_state[e] == IDLE:
                self._kill(e, evicted=True)
                evicted = True
        return evicted

    def _reclaim(self, part, force=False, target=None, state=None, target_free=None):
        """Free segments of ``part``: while fewer than ``target_free`` (default ``low_wm``), or (forced) until ``target`` holds.
        Returns True if any segment was reclaimed."""
        if self.guard:
            return False
        if not force and not self.protected and self.reclaim_blocked[part] == self.part_ver[part]:
            return False
        goal = self.low_wm if target_free is None else target_free
        free_before = self.free_count[part]
        if not force:
            state = self._victim_state() if state is None else state
            local = slice(part, self.S, self.parts)
            weights = self.is_weight_seg[local]
            kept = math.ceil(float(state[0][local][~weights].sum()) / self.P - 1e-9)
            goal = min(goal, len(weights) - int(weights.sum()) - kept)
            if self.free_count[part] < goal:
                self._close_empty_frontiers(part, lambda: self.free_count[part] >= goal)
        changed = self.free_count[part] > free_before
        self.guard = True
        try:
            for _ in range(self.S):
                if force:
                    if target is not None and (target() if callable(target) else self._room(part) >= target):
                        break
                elif self.free_count[part] >= goal:
                    break
                victim = self._victim(part, state)
                if victim < 0:
                    if not self.protected:
                        self.reclaim_blocked[part] = self.part_ver[part]
                    break
                changed = True
                state = None  # partition state changed; recompute if another victim is needed
                self.n["reclaims"] += 1
                owner = int(self.owner[victim])
                if owner >= 0:  # dedicated: an idle owner is evicted with all its segments
                    self._kill(owner, evicted=True)
                else:
                    self.n["compaction"] += 1
                    self._relocate(victim, "compaction")
        finally:
            self.guard = False
        return changed

