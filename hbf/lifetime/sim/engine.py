"""Segment-level event simulation engine (M4b)."""
import math
import time

import numpy as np

from ...frontend.trace.requests import Stream
from ...frontend.weights import resolve_weight_split
from ..clock import ReadPlacement
from ..geometry import CAUSES, DAY, GIB, Device, sci, threshold_steps, validate_lifetime_policy
from ..interference import interference
from .hbm import HbmObserver
from .ops import _OpsMixin
from .options import (ACTIVE, CAUSE, EPS, FULL, IDLE, OPEN, WEIGHT,
                      CapacityError, SimOptions)
from .prefill import PrefillArrivals
from .storage import _StorageMixin
from .vllm import VllmTracker


class Simulator(_StorageMixin, _OpsMixin):
    """Segment-level event simulation of one HBF stack (design-B section 4); ``simulate`` runs it.

    A segment is one block index across the banks of a partition (a superblock of 1,024 banks, a
    channel block of 64 or a die block of 16). Placement is row-aligned, so an entry with n pages
    in a segment puts n / banks pages in each of its blocks and segment-level counts are exact.

    State (struct of arrays): segments (fill, live, pec, block reads since erase x hot, state,
    owner: a dedicated entry, erases per cause); entries (a request's own
    KV, a shared prefix or a session history: pages, readers, active or idle, idle deadline);
    occupancy rows (entry, segment, pages, oldest write time) in COO arrays; running requests in
    slot arrays (context, end context, staged decode pages, entry, prefix entry, partition).

    One quantum: step time T from the Clock plus the previous quantum's M5 extra; n = quantum / T
    steps, cut at the earliest predicted read-threshold or retention crossing (not below rd_slack
    of the fastest segment's threshold in steps); requests complete and arrive at their exact step
    inside it. Then block reads are applied, staged decode pages are written in whole rows, and
    idle expiry, read-disturb refresh, retention refresh and reclaim run (design-B section 4.2).
    """

    def __init__(self, geometry, clock, workload, device=None, options=None, model=None, gpu=None):
        self.geo, self.clock, self.workload = geometry, clock, workload
        self.dev = d = device or Device()
        self.opt = o = options or SimOptions()
        validate_lifetime_policy(geometry, o.policy)
        self.model = model if model is not None else getattr(clock, "model", None)
        self.gpu = gpu if gpu is not None else getattr(clock, "gpu", None)
        if o.policy == "vllm_pool" and d.partition != "none":
            raise ValueError(f"{o.policy} uses the whole device (no partition)")
        if o.prefill == "colocated" and o.prefill_rate is None and (self.model is None or self.gpu is None):
            raise ValueError("prefill='colocated' needs prefill_rate, or model and gpu (from Clock or arguments)")
        self.refresh = "relocate" if o.refresh == "auto" else o.refresh
        self.writes_decode = o.policy in ("packed", "dedicated", "vllm_pool")
        self.hbm_out = o.policy == "hbm_decode"
        self.multi_stack = o.stack_policy is not None and o.stacks > 1
        self.n_stacks = o.stacks if o.stack_policy is not None else 1
        self.striped_stacks = self.multi_stack and o.stack_policy == "striped"
        self.intra_parts = d.parts
        self.parts, self.row, self.P = self.n_stacks * d.parts, d.segment_banks, d.segment_pages
        self.S = S = self.n_stacks * (d.capacity_pages // self.P)
        if S < 2 * self.parts:
            raise ValueError(f"The device holds {S} segments of {self.P} pages: need at least 2 per partition")
        self.read_mult = float(getattr(self.geo, "read_multiplier", 1.0))
        self.read_scale = o.share * o.hot * self.read_mult / self.row
        # segments
        self.fill, self.live, self.reads = np.zeros(S), np.zeros(S), np.zeros(S)
        self.pec = np.zeros(S, dtype=np.int64)
        self.remap_epoch = np.zeros(S, dtype=np.int64)
        self.state = np.zeros(S, dtype=np.int8)
        self.owner = np.full(S, -1, dtype=np.int64)
        self.busy = np.zeros(S, dtype=bool)
        self.part_of = np.arange(S) % self.parts
        self.stack_of_part = np.arange(self.parts, dtype=np.int64) // self.intra_parts
        self.stack_of = self.part_of // self.intra_parts
        self.erases = np.zeros((S, len(CAUSES)), dtype=np.int64)
        self.is_free = np.ones(S, dtype=bool)
        self.heaps = [[self._key(s) for s in range(p, S, self.parts)] for p in range(self.parts)]
        self.free_count = np.array([len(heap) for heap in self.heaps], dtype=np.int64)
        self.part_live = np.zeros(self.parts)
        self.part_pec = np.zeros(self.parts)  # sum of segment PECs per partition (tie-break for new entries)
        self.part_ver = np.zeros(self.parts, dtype=np.int64)
        self.reclaim_blocked = np.full(self.parts, -1, dtype=np.int64)
        if o.lifetime_bucket == "output_len":
            self.n_buckets = len(o.lifetime_bucket_bounds) + 1
        elif o.lifetime_bucket == "start_time":
            self.n_buckets = int(o.lifetime_bucket_count)
        else:
            self.n_buckets = 1
        self.bucket_frontiers = [[-1] * self.parts for _ in range(self.n_buckets)]
        self.bucket_epoch = [[-1] * self.parts for _ in range(self.n_buckets)]
        self.frontier = self.bucket_frontiers[0]
        self.prefix_frontier = [-1] * self.parts
        self.weight_frontier = [-1] * self.parts
        self.is_weight_seg = np.zeros(S, dtype=bool)
        self.weight_read_scale = o.hot / self.row
        self.weight_split = None
        self.weight_entries = ()
        self.weight_entry_idx = np.zeros(0, dtype=np.int64)
        self.weight_segs_count = 0
        self.weight_pages_total = 0.0
        self.weight_refresh_rd = 0
        self.weight_refresh_ret = 0
        self.weight_refresh_pages = 0.0
        self.weight_erases = 0
        # entries
        self.e_cap = 0
        self.free_entries = []
        self._grow_entries(256)
        self.e_rows, self.e_owned, self.e_key, self.e_ids, self.e_dsegs = {}, {}, {}, {}, {}
        self.prefix_entry, self.block_prefix_entry, self.session_entry = {}, {}, {}
        self.protected = set()
        # occupancy rows
        self.c_e = np.zeros(4096, dtype=np.int64)
        self.c_s = np.zeros(4096, dtype=np.int64)
        self.c_n = np.zeros(4096)
        self.c_t = np.zeros(4096)
        self.c_v = np.zeros(4096, dtype=bool)
        self.c_count = self.dead_rows = 0
        # running requests
        w = workload
        self.cap = cap = o.slots or (w.concurrency if w.arrival == "closed" else w.max_batch)
        self.sl_on = np.zeros(cap, dtype=bool)
        self.sl_req = [None] * cap
        self.sl_entry = np.full(cap, -1, dtype=np.int64)
        self.sl_prefix = np.full(cap, -1, dtype=np.int64)
        self.sl_prefix_blocks = [[] for _ in range(cap)]
        self.sl_prompt_pages = np.zeros(cap)
        self.sl_ctx = np.zeros(cap, dtype=np.int64)
        self.sl_end = np.zeros(cap, dtype=np.int64)
        self.sl_gen = np.zeros(cap, dtype=np.int64)
        self.sl_part = np.zeros(cap, dtype=np.int64)
        self.sl_staged = np.zeros(cap)
        self.sl_dead = np.zeros(cap)
        self.free_slots = list(range(cap - 1, -1, -1))
        self.n_running = 0
        self.queue = []
        self.stream = Stream(workload, stagger=o.stagger)
        self.prefill_arrivals = PrefillArrivals(cap, self.n_stacks) if o.prefill_write_model == "arrival" else None
        # vLLM free-list tracker (runs alongside packed wear when policy == "vllm_pool")
        self.vllm = None
        self.block_tokens = 0
        self._vllm_residual = 0
        self.vllm_stranded = 0.0
        self.vllm_dirty = False
        if o.policy == "vllm_pool":
            self._init_vllm_pool()
        # clocks and counters
        self.t = 0.0
        self.page_cache = {}
        self.written_cache = {}
        self.programs = np.zeros(len(CAUSES))
        self.seg_erases = np.zeros(len(CAUSES), dtype=np.int64)
        self.block_erases = 0
        self.m5_erases = 0
        self.stack_programs = np.zeros(self.n_stacks)
        self.stack_erases = np.zeros(self.n_stacks, dtype=np.int64)
        self.acc = dict.fromkeys(("steps", "tokens", "batch_s", "ctx_s", "decode_s", "tpot_s", "m5_s",
                                  "m5_die_s", "m5_bank_s", "m5_affected_s", "m5_active_s",
                                  "stranded_s", "prefill_s"), 0.0)
        self.n = dict.fromkeys(("completed", "admitted", "refresh_rd", "refresh_ret", "compaction", "evicted_pages",
                                "recompute_tokens", "stalls", "reclaims", "waves", "quanta", "dead_pages",
                                "prefix_write_pages", "cross_stack_read_pages",
                                "prefix_blocks_hit", "prefix_blocks_miss"), 0.0)
        self.prefill_dt = 0.0
        if self.prefill_arrivals is not None:
            self.acc.update(m5_average_s=0.0, prefill_decode_pages=0.0)
        self.guard = False
        self.pending_reads = False
        self.drops = 0  # bumps whenever live data dies or moves (retry point of a stalled admission)
        self.blocked = None
        self.m5_extra = self.m5_extra_die = self.m5_extra_bank = 0.0
        self.m5_affected_frac = 0.0
        self.m5_any_write = False
        self.max_step_extra = self.max_step_extra_die = self.max_step_extra_bank = self.staging_peak = 0.0
        self.m5_mark = (0.0, 0)
        self.stack_m5_mark = (np.zeros(self.n_stacks), np.zeros(self.n_stacks, dtype=np.int64))
        self.tpot_samples = []
        self.imb_samples = []
        self.free_min = int(self.free_count.sum())
        self.warm = None
        self.timeseries = []
        max_req_p = self._max_request_pages() / (self.n_stacks if self.striped_stacks else 1)
        part_segs = S // self.parts
        self.part_segs = part_segs
        if o.weights != "hbm":
            self._place_resident_weights(part_segs)
        self.hbm_observer = HbmObserver(self) if o.observe_hbm else None
        kv_part_segs = part_segs - (self.weight_segs_count // self.parts if self.weight_segs_count else 0)
        self.low_wm = o.low_watermark or min(2 + math.ceil(max_req_p / self.P - 1e-9),
                                             max(1, kv_part_segs // 2))
        self.evict_free_wm = (max(1, math.ceil((1.0 - o.evict_watermark) * part_segs - 1e-9))
                              if o.evict_watermark is not None else None)
        self.compact_free_wm = (max(1, math.ceil((1.0 - o.compact_watermark) * part_segs - 1e-9))
                                if o.compact_watermark is not None else self.low_wm)
        if self.weight_segs_count == 0:
            self.peak_live_pages = 0.0
        self.wall_s = 0.0

    # ---- setup -----------------------------------------------------------------------------
    def _init_vllm_pool(self):
        """vLLM free-list tracker for ``policy="vllm_pool"``: block size, residual window and block ids."""
        o, d = self.opt, self.dev
        if hasattr(self.geo, "is_uniform") and not self.geo.is_uniform:
            raise ValueError("vllm_pool requires uniform layers (not heterogeneous --kv-spec)")
        bt = o.block_tokens or math.lcm(*self.geo.tpp)
        if any(bt % tpp for tpp in self.geo.tpp):
            raise ValueError("vllm_pool block_tokens must be a multiple of every HBF tensor's tokens per page")
        self.block_tokens = bt
        windows = {spec.window for spec in self.geo.hbf}
        if len(windows) == 1:
            win = next(iter(windows))
            if win is not None and win[0] in (None, 0) and win[1] is not None and win[1] < 0:
                self._vllm_residual = -win[1]
        per_id = self.geo.heads * sum(bt // tpp for tpp in self.geo.tpp)
        pool_pages = self.S * self.P // self.geo.layers
        n_ids = pool_pages // per_id
        if n_ids < 1:
            raise ValueError("vllm_pool capacity too small for even one block id")
        self.vllm = VllmTracker(n_ids, per_id, d.pages_per_block, d.banks, o.free_order, o.vllm_reuse)

    def _place_resident_weights(self, part_segs):
        """Resolve the HBF weight split and fill each partition's first segments with resident weights."""
        o, d = self.opt, self.dev
        if self.model is None:
            raise ValueError(
                f"weights={o.weights!r} requires a model (pass model=... or a Clock with .model)"
            )
        self.weight_split = resolve_weight_split(
            self.model, o.weights,
            weight_hbf_frac=o.weight_hbf_frac,
            weight_hbf_layers=o.weight_hbf_layers,
        )
        sim_w_bytes = self.weight_split.total_hbf_bytes * (self.n_stacks / o.stacks)
        sim_w_pages = float(math.ceil(sim_w_bytes / d.page_bytes)) if sim_w_bytes > 0 else 0.0
        part_w_pages = sim_w_pages / self.parts if self.parts else 0.0
        w_segs_per_part = math.ceil(part_w_pages / self.P - 1e-9) if part_w_pages > EPS else 0
        if part_segs - w_segs_per_part < 2:
            raise CapacityError(
                f"Resident HBF weights ({sim_w_bytes / 1e9:.2f} GB, {w_segs_per_part} segments/partition) "
                f"leave only {part_segs - w_segs_per_part} KV segments per partition (need >= 2); "
                f"raise --capacity-gib or --stacks"
            )
        entries = []
        for p in range(self.parts):
            we = self._new_entry(WEIGHT, p, 0)
            self.e_state[we] = ACTIVE
            self.e_readers[we] = 1.0
            rem = part_w_pages
            while rem > EPS:
                s = self._take(p)
                if s < 0:
                    raise CapacityError(f"Insufficient segments in partition {p} for resident weights")
                k = min(rem, float(self.P))
                self.is_weight_seg[s] = True
                self.state[s] = FULL
                self.fill[s] = k
                self.live[s] = k
                self.part_live[p] += k
                self.e_pages[we] += k
                self._row(we, s, k)
                rem -= k
            entries.append(we)
        self.weight_entries = tuple(entries)
        self.weight_entry_idx = np.array(entries, dtype=np.int64)
        self.weight_segs_count = w_segs_per_part * self.parts
        self.weight_pages_total = sim_w_pages
        self.free_min = int(self.free_count.sum())
        self.peak_live_pages = float(self.live.sum())

    # ---- one quantum ---------------------------------------------------------------------------
    def _next_retention(self):
        if not self.opt.retention_s:
            return math.inf
        n = self.c_count
        valid = self.c_v[:n]
        return float(self.c_t[:n][valid].min()) + self.opt.retention_s if valid.any() else math.inf

    def _next_ttl(self):
        idle = self.e_state == IDLE
        return float(self.e_ttl[idle].min()) if idle.any() else math.inf

    def _decode_slots(self):
        if self.prefill_arrivals is None:
            return np.flatnonzero(self.sl_on)
        return np.flatnonzero(self.sl_on & (self.prefill_arrivals.ready_s <= self.t + 1e-12))

    def _next_prefill_ready(self):
        if self.prefill_arrivals is None:
            return math.inf
        ready = self.prefill_arrivals.ready_s
        return float(ready[self.sl_on & (ready > self.t + 1e-12)].min(initial=math.inf))

    def _prefix_read_placement(self, on):
        coalesced = self.opt.prefix_reads != "per_request"
        cross_stack = self.multi_stack and not self.striped_stacks and self.opt.prefix_scope == "global"
        if not (coalesced or cross_stack or self.intra_parts > 1):
            return None
        reads = []
        for reader, slot in enumerate(on):
            group = int(self.sl_prefix[slot])
            if group >= 0:
                reads.append((reader, group, 0, int(self.e_tokens[group])))
            for i, entry in enumerate(self.sl_prefix_blocks[slot]):
                end = (i + 1) * self.opt.prefix_block_tokens
                reads.append((reader, entry, end - self.opt.prefix_block_tokens, end))
        if not reads:
            return None
        reader, entry, first, end = np.array(reads, dtype=np.int64).T
        parts = self.sl_part[on]
        source = self.e_part[entry]
        ctx = self.sl_ctx[on] - self.sl_gen[on] if self.hbm_out else self.sl_ctx[on]
        prefix_pages, prefix_bursts = self.geo.shared_prefix_read_load(ctx[reader], first, end)
        full_pages = (self.geo.per_request_layer_row_pages(ctx) if hasattr(self.geo, "per_request_layer_row_pages")
                      else self.geo.per_request_row_pages(ctx)[None, :])
        # Striped entries occupy the same partition of every stack.
        nparts = self.intra_parts if self.striped_stacks else self.parts
        destinations = parts[reader] // self.intra_parts
        remote = destinations != source // self.intra_parts
        if coalesced:
            _, local_idx, local_inv = np.unique(entry, return_index=True, return_inverse=True)
            _, remote_inv = np.unique(entry[remote] * self.n_stacks + destinations[remote], return_inverse=True)

        def place(full, prefix):
            partition_loads = np.empty((len(full), nparts))
            remote_loads = np.empty(len(full))
            for layer, (total, shared) in enumerate(zip(full, prefix, strict=True)):
                private = np.maximum(0, total - np.bincount(reader, weights=shared, minlength=len(on)))
                loads = np.bincount(parts, weights=private, minlength=nparts)
                if coalesced:
                    sensed = np.zeros(len(local_idx))
                    forwarded = np.zeros(int(remote_inv.max()) + 1 if remote_inv.size else 0)
                    np.maximum.at(sensed, local_inv, shared)
                    np.maximum.at(forwarded, remote_inv, shared[remote])
                    loads += np.bincount(source[local_idx], weights=sensed, minlength=nparts)
                    remote_loads[layer] = forwarded.sum()
                else:
                    loads += np.bincount(source, weights=shared, minlength=nparts)
                    remote_loads[layer] = shared[remote].sum()
                partition_loads[layer] = loads
            if self.striped_stacks:
                partition_loads = np.tile(partition_loads / self.n_stacks, (1, self.n_stacks))
            return partition_loads, remote_loads

        partition_pages, remote_pages = place(full_pages, prefix_pages)
        partition_bursts, remote_bursts = place(self.geo.per_request_burst_bytes(ctx), prefix_bursts)
        stack_bursts = partition_bursts.reshape(len(partition_bursts), self.n_stacks, self.intra_parts).sum(axis=2)
        return ReadPlacement(partition_pages, remote_pages, self.n_stacks, stack_bursts, remote_bursts)

    def _stack_imbalance(self, on, read_placement=None):
        """Instantaneous max/mean HBF read-load ratio across all N stacks for the running set."""
        if not self.multi_stack or self.striped_stacks or not len(on):
            return 1.0
        if read_placement is not None:
            loads = read_placement.stack_pages().mean(axis=0)
        else:
            hbf_ctx = self.sl_ctx[on] - self.sl_gen[on] if self.hbm_out else self.sl_ctx[on]
            per_req = (self.geo.per_request_layer_row_pages(hbf_ctx).mean(axis=0)
                       if hasattr(self.geo, "per_request_layer_row_pages") else self.geo.per_request_row_pages(hbf_ctx))
            st = self.sl_part[on] // self.intra_parts
            loads = np.bincount(st, weights=per_req, minlength=self.n_stacks)
        mean_l = float(loads.mean())
        return float(loads.max() / mean_l) if mean_l > 0 else 1.0

    def _clock_step(self, on=None, read_placement=None):
        if on is None:
            on = self._decode_slots()
            read_placement = self._prefix_read_placement(on)
        hbm = self.sl_gen[on] if self.hbm_out else None
        placement = {"read_placement": read_placement} if read_placement is not None else {}
        if not self.multi_stack:
            parts = self.sl_part[on] if self.parts > 1 else None
            return self.clock.step(self.sl_ctx[on], parts, self.row if parts is not None else None, hbm, **placement)
        intra = (self.sl_part[on] % self.intra_parts) if self.intra_parts > 1 else None
        req_stacks = None if self.striped_stacks else (self.sl_part[on] // self.intra_parts)
        return self.clock.step(
            self.sl_ctx[on],
            intra,
            self.row if intra is not None else None,
            hbm,
            req_stacks=req_stacks,
            stack_policy=self.opt.stack_policy,
            **placement,
        )

    def _limit(self, n, T, horizon, warm):
        """Cut the quantum at the earliest predicted threshold crossing, retention deadline, warm-up end or horizon."""
        o, t = self.opt, self.t
        rates = self._rates()
        read = rates > 0
        if read.any():
            rate = rates[read]
            floor = max(1, int(o.rd_slack * o.x / rate.max()))
            first = float(((o.x - self.reads[read]) / rate).min())
            n = min(n, max(floor, math.ceil(first - 1e-9)))
        for deadline in (self._next_retention(), warm if self.warm is None else math.inf, horizon):
            if deadline < math.inf:
                n = min(n, max(1, math.ceil((deadline - t) / T - 1e-9)))
        return n

    def _advance(self, on, k, T):
        ctx0 = self.sl_ctx[on]
        ctx1 = ctx0 + k
        dt = k * T
        self._update_stranded(dt)
        if self.writes_decode:
            if hasattr(self.geo, "written_pages"):
                self.sl_staged[on] += self.geo.written_pages(ctx0, ctx1)
            else:
                self.sl_staged[on] += self.geo.stored_pages(ctx1) - self.geo.stored_pages(ctx0)
        if hasattr(self.geo, "dead_pages"):
            dead = self.geo.dead_pages(ctx0, ctx1)
            if dead.any():
                for idx in np.flatnonzero(dead).tolist():
                    slot = int(on[idx])
                    rem = self._retire_dead(int(self.sl_entry[slot]), float(dead[idx]))
                    if rem > EPS:
                        self.sl_dead[slot] += rem
        if self.vllm is not None:
            for idx, slot in enumerate(on.tolist()):
                self._vllm_write(int(self.sl_entry[slot]), int(ctx0[idx]), int(ctx1[idx]))
        np.add.at(self.e_steps, self.sl_entry[on], k)
        if self.weight_entries:
            self.e_steps[self.weight_entry_idx] += k
        cross_global = self.multi_stack and not self.striped_stacks and self.opt.prefix_scope == "global"
        pre = self.sl_prefix[on]
        pre_mask = pre >= 0
        if pre_mask.any():
            pre_valid = pre[pre_mask]
            if self.opt.prefix_reads == "per_request":
                np.add.at(self.e_steps, pre_valid, k)
            else:
                self.e_steps[np.unique(pre_valid)] += k
            if cross_global:
                seen_cs = set()
                for slot in on[pre_mask].tolist():
                    pe = int(self.sl_prefix[slot])
                    req_st = int(self.sl_part[slot]) // self.intra_parts
                    pre_st = int(self.e_part[pe]) // self.intra_parts
                    if req_st != pre_st:
                        if self.opt.prefix_reads == "per_request" or (pe, req_st) not in seen_cs:
                            seen_cs.add((pe, req_st))
                            self.n["cross_stack_read_pages"] += k * float(self.e_pages[pe])
        if self.opt.prefix_mode == "block":
            seen_blk = set()
            seen_cs = set()
            for slot in on.tolist():
                blks = self.sl_prefix_blocks[slot]
                if not blks:
                    continue
                req_st = int(self.sl_part[slot]) // self.intra_parts if cross_global else 0
                for be in blks:
                    if self.opt.prefix_reads == "per_request" or be not in seen_blk:
                        seen_blk.add(be)
                        self.e_steps[be] += k
                    if cross_global:
                        pre_st = int(self.e_part[be]) // self.intra_parts
                        if req_st != pre_st and (self.opt.prefix_reads == "per_request" or (be, req_st) not in seen_cs):
                            seen_cs.add((be, req_st))
                            self.n["cross_stack_read_pages"] += k * float(self.e_pages[be])
        self.pending_reads = True
        self.sl_ctx[on] = ctx1
        self.sl_gen[on] += k
        self.acc["batch_s"] += len(on) * dt
        self.acc["ctx_s"] += float(ctx0.sum() + ctx1.sum()) / 2 * dt
        self.acc["tokens"] += len(on) * k

    def _consume_prefill(self):
        """Advance clock by serial colocated-prefill time accumulated during admissions."""
        if self.prefill_dt > 0:
            dt = self.prefill_dt
            self.prefill_dt = 0.0
            self._update_stranded(dt)
            self.t += dt
            return dt
        return 0.0

    def _collect_m5_read_stacks(self, on, read_stacks):
        """Collect the stacks supplying KV to this set of decoding requests."""
        read_stacks.update((self.sl_part[on] // self.intra_parts).tolist())
        if self.opt.prefix_scope == "global":
            group = self.sl_prefix[on]
            read_stacks.update((self.e_part[group[group >= 0]] // self.intra_parts).tolist())
            for slot in on.tolist():
                read_stacks.update(int(self.e_part[entry]) // self.intra_parts
                                   for entry in self.sl_prefix_blocks[slot])

    def _quantum(self, n, T, stop=math.inf, *, read_stacks=None):
        """Run n decode steps of length T; requests complete and arrive at their exact step. Returns steps run."""
        t0, done, prefill_q = self.t, 0, 0.0
        while done < n:
            on = self._decode_slots()
            if not len(on):
                break
            if read_stacks is not None:
                self._collect_m5_read_stacks(on, read_stacks)
            k = max(1, min(n - done, int((self.sl_end[on] - self.sl_ctx[on]).min())))
            if self.free_slots and self.blocked != self.drops:
                arrival = self.stream.next_time()
                if arrival < t0 + n * T + prefill_q:
                    k = min(k, max(1, math.ceil((arrival - t0 - prefill_q) / T - 1e-9) - done))
            ready = self._next_prefill_ready()
            if ready < t0 + n * T:
                k = min(k, max(1, math.ceil((ready - t0) / T - 1e-9) - done))
            if self.hbm_observer is not None:
                self.hbm_observer.observe(self, on, k, T)
            self._advance(on, k, T)
            done += k
            self.t = t0 + done * T + prefill_q
            finished = on[self.sl_ctx[on] >= self.sl_end[on]]
            for slot in finished.tolist():
                self._complete(slot)
            if len(finished) or (self.free_slots and self.stream.next_time() <= self.t + 1e-12):
                self._admit_pending()
                prefill_q += self._consume_prefill()
                if self.t >= stop - 1e-9:
                    break
            if self.prefill_arrivals is not None and (len(finished) or ready <= self.t + 1e-12
                                                       or len(self._decode_slots()) != len(on)):
                break
        return done

    def _flush_decode(self):
        """Write staged decode pages in whole rows (per partition for packed, per request for dedicated)."""
        if not self.writes_decode:
            return
        on = np.flatnonzero(self.sl_on & (self.sl_staged > EPS))
        if not len(on):
            return
        row = self.row * self.n_stacks if self.striped_stacks else self.row
        if self.opt.policy == "dedicated":
            for slot in on.tolist():
                whole = math.floor(self.sl_staged[slot] / row + 1e-9) * row
                if whole:
                    self.sl_staged[slot] -= whole
                    e = int(self.sl_entry[slot])
                    self._write(e, whole, "decode")
                    if self.sl_dead[slot] > EPS:
                        self.sl_dead[slot] = self._retire_dead(e, float(self.sl_dead[slot]))
            return
        part_keys = (self.sl_part[on] % self.intra_parts) if self.striped_stacks else self.sl_part[on]
        for part in np.unique(part_keys).tolist():
            group = on[part_keys == part]
            total = float(self.sl_staged[group].sum())
            whole = math.floor(total / row + 1e-9) * row
            if whole <= 0:
                continue
            share = whole / total
            for slot in group.tolist():
                pages = float(self.sl_staged[slot]) * share
                self.sl_staged[slot] -= pages
                e = int(self.sl_entry[slot])
                self._write(e, pages, "decode")
                if self.sl_dead[slot] > EPS:
                    self.sl_dead[slot] = self._retire_dead(e, float(self.sl_dead[slot]))

    def _housekeeping(self):
        """Idle expiry, read-disturb refresh, retention refresh and background reclaim."""
        o = self.opt
        for e in np.flatnonzero((self.e_state == IDLE) & (self.e_ttl <= self.t + 1e-9)).tolist():
            if self.e_state[e] == IDLE:
                self._kill(e)
        self._flush_reads()
        for s in np.flatnonzero(self.reads >= o.x * (1 - 1e-9)).tolist():
            if self.reads[s] < o.x * (1 - 1e-9):
                continue
            if self.live[s] > EPS:
                self._refresh(s, "refresh_rd")
            elif self.state[s] == OPEN and self.owner[s] == -1:
                self._close(s)  # blocks past X take no new data
        if o.retention_s:
            n = self.c_count
            due = self.c_v[:n] & (self.c_t[:n] <= self.t - o.retention_s + 1e-6)
            for s in np.unique(self.c_s[:n][due]).tolist():
                if self.live[s] > EPS:
                    self._refresh(s, "refresh_ret")
        if self.evict_free_wm is not None:
            for part in range(self.parts):
                occ = self.part_live[part] / (self.part_segs * self.P)
                if self.free_count[part] < self.evict_free_wm or occ > o.evict_watermark + 1e-12:
                    self._evict_idle(part, target_free=self.evict_free_wm, target_occ=o.evict_watermark)
        need = [part for part in range(self.parts)
                if self.free_count[part] < self.compact_free_wm and self.reclaim_blocked[part] != self.part_ver[part]]
        if need:
            state = self._victim_state()
            for part in need:
                if self.free_count[part] < self.compact_free_wm:
                    if state is None:
                        state = self._victim_state()
                    if self._reclaim(part, state=state, target_free=self.compact_free_wm):
                        state = None

    def _m5(self, step, steps, read_stacks):
        programs, erases = float(self.programs.sum()), self.m5_erases
        if not self.multi_stack:
            dp = programs - self.m5_mark[0]
            de = erases - self.m5_mark[1]
            self.m5_any_write = dp > EPS or de > 0
            self.m5_affected_frac = 1.0 if self.m5_any_write else 0.0
            if self.opt.m5 != "off":
                o = self.opt
                load = {"programs": dp / steps, "erases": de / steps,
                        "wave_banks": self.row, **step.interference_gaps, "step_ns": step.tpot_ns}
                result = interference(load, o.m5, o.t_prog, o.t_bers, o.suspend_ns,
                                      dies=self.dev.effective_dies, banks_per_die=self.dev.effective_banks_per_die,
                                      block_unit=o.block_unit)
                self.m5_extra = result["extra_step_ns"]
                self.m5_extra_die = result.get("extra_step_die_ns", self.m5_extra)
                self.m5_extra_bank = result.get("extra_step_bank_ns", self.m5_extra)
                if self.warm is not None:
                    self.max_step_extra = max(self.max_step_extra, result["max_step_extra_ns"])
                    self.max_step_extra_die = max(self.max_step_extra_die,
                                                  result.get("max_step_extra_die_ns", result["max_step_extra_ns"]))
                    self.max_step_extra_bank = max(self.max_step_extra_bank,
                                                   result.get("max_step_extra_bank_ns", result["max_step_extra_ns"]))
            self.m5_mark = (programs, erases)
            self.stack_m5_mark = (self.stack_programs.copy(), self.stack_erases.copy())
            return

        # Multi-stack M5: evaluate write/erase interference independently per stack and track
        # what fraction of currently running requests reside on a stack experiencing write/erase activity.
        dp_s = self.stack_programs - self.stack_m5_mark[0]
        de_s = self.stack_erases - self.stack_m5_mark[1]
        active = (dp_s > EPS) | (de_s > 0)
        self.m5_any_write = bool(active.any())
        on = np.flatnonzero(self.sl_on)
        if not self.m5_any_write or not len(on):
            self.m5_affected_frac = 0.0
        elif self.striped_stacks:
            self.m5_affected_frac = 1.0
        else:
            req_st = self.sl_part[on] // self.intra_parts
            self.m5_affected_frac = float(np.count_nonzero(active[req_st])) / len(on)

        if self.opt.m5 != "off":
            o = self.opt
            ex = ex_die = ex_bank = 0.0
            mx = mx_die = mx_bank = 0.0
            for st in range(self.n_stacks) if read_stacks is None else sorted(read_stacks):
                if not active[st]:
                    continue
                load = {"programs": float(dp_s[st]) / steps, "erases": float(de_s[st]) / steps,
                        "wave_banks": self.row, **step.interference_gaps, "step_ns": step.tpot_ns}
                result = interference(load, o.m5, o.t_prog, o.t_bers, o.suspend_ns,
                                      dies=self.dev.effective_dies, banks_per_die=self.dev.effective_banks_per_die,
                                      block_unit=o.block_unit)
                ex = max(ex, result["extra_step_ns"])
                ex_die = max(ex_die, result.get("extra_step_die_ns", result["extra_step_ns"]))
                ex_bank = max(ex_bank, result.get("extra_step_bank_ns", result["extra_step_ns"]))
                mx = max(mx, result["max_step_extra_ns"])
                mx_die = max(mx_die, result.get("max_step_extra_die_ns", result["max_step_extra_ns"]))
                mx_bank = max(mx_bank, result.get("max_step_extra_bank_ns", result["max_step_extra_ns"]))
            self.m5_extra, self.m5_extra_die, self.m5_extra_bank = ex, ex_die, ex_bank
            if self.warm is not None:
                self.max_step_extra = max(self.max_step_extra, mx)
                self.max_step_extra_die = max(self.max_step_extra_die, mx_die)
                self.max_step_extra_bank = max(self.max_step_extra_bank, mx_bank)
        self.m5_mark = (programs, erases)
        self.stack_m5_mark = (self.stack_programs.copy(), self.stack_erases.copy())

    def _staging(self):
        on = np.flatnonzero(self.sl_on)
        pages = float(self.sl_staged[on].sum()) + len(on) * self.geo.partial_pages()
        held = float(self.sl_gen[on].sum()) * self.geo.hbf_token_bytes if self.hbm_out else 0.0
        self.staging_peak = max(self.staging_peak, pages * self.dev.page_bytes + held)
        self.peak_live_pages = max(self.peak_live_pages, float(self.live.sum()))

    def run(self):
        """Simulate ``hours``; returns the summary row (rates over the time after the warm-up)."""
        o = self.opt
        timed = self.prefill_arrivals
        wall = time.perf_counter()
        horizon, warm = o.hours * 3600, o.warmup_h * 3600
        next_report, step, stuck = 0.0, None, 0
        scheduled_tpot_ms = None
        track_read_stacks = (o.m5 != "off" and self.multi_stack and not self.striped_stacks
                             and not self.weight_entries)
        if warm <= 0:
            self.warm = self._snapshot()
        self._admit_pending()
        self._consume_prefill()
        while self.t < horizon - 1e-9:
            if self.warm is None and self.t >= warm - 1e-9:
                self.warm = self._snapshot()
            if self.t >= next_report - 1e-9:
                self._record(step, scheduled_tpot_ms)
                next_report = (math.floor(self.t / o.report_s + 1e-9) + 1) * o.report_s
            on_now = self._decode_slots()
            if not len(on_now):
                if not self.n_running and self.queue and self.blocked == self.drops and self._next_ttl() == math.inf:
                    raise CapacityError(f"The next request does not fit even after reclaim (t = {self.t:.1f} s, "
                                        f"{self.S} segments of {self.P} pages); raise --capacity-gib")
                events = [self.stream.next_time(), horizon, next_report, self._next_retention(), self._next_ttl()]
                if timed is not None:
                    events.append(self._next_prefill_ready())
                if self.warm is None:
                    events.append(warm)
                before = self.t
                self.t = max(min(events), self.t)
                self._update_stranded(self.t - before)
                self._housekeeping()
                self.m5_mark = (float(self.programs.sum()), self.m5_erases)
                self.stack_m5_mark = (self.stack_programs.copy(), self.stack_erases.copy())
                if timed is not None:
                    timed.mark = timed.written.copy()
                    self.m5_extra = self.m5_extra_die = self.m5_extra_bank = 0.0
                self._admit_pending()
                self._consume_prefill()
                stuck = stuck + 1 if self.t <= before and not self.n_running else 0
                if stuck > 1000:
                    raise RuntimeError(f"The simulation makes no progress at t = {self.t:.3f} s")
                continue
            placement = self._prefix_read_placement(on_now)
            imb_now = self._stack_imbalance(on_now, placement)
            step = self._clock_step(on_now, placement)
            T = (step.tpot_ns + self.m5_extra) / 1e9
            n = self._limit(max(1, int(o.quantum_s / T + 1e-9)), T, horizon, warm)
            stop = min(horizon, warm) if self.warm is None else horizon
            start = self.t
            reader_stacks = self.sl_part[on_now] // self.intra_parts if timed is not None else None
            read_stacks = set() if track_read_stacks else None
            steps = self._quantum(n, T, stop, read_stacks=read_stacks)
            self.n["quanta"] += 1
            self._staging()
            self._flush_reads()  # before the flush: staged pages were read from HBM, not HBF
            self._flush_decode()
            self._housekeeping()
            if steps:
                scheduled_tpot_ms = T * 1e3
                self.acc["steps"] += steps
                self.acc["decode_s"] += steps * T
                self.acc["tpot_s"] += steps * step.tpot_ns / 1e9
                if timed is not None:
                    timed.interference(self, step, start, steps, reader_stacks, read_stacks)
                    self.m5_mark = (float(self.programs.sum()), self.m5_erases)
                    self.stack_m5_mark = (self.stack_programs.copy(), self.stack_erases.copy())
                    self.acc["m5_average_s"] += steps * timed.mean_control / 1e9
                self.acc["m5_s"] += steps * self.m5_extra / 1e9
                self.acc["m5_die_s"] += steps * self.m5_extra_die / 1e9
                self.acc["m5_bank_s"] += steps * self.m5_extra_bank / 1e9
                if timed is None:
                    self._m5(step, steps, read_stacks)
                self.acc["m5_affected_s"] += steps * T * self.m5_affected_frac
                if self.m5_any_write:
                    self.acc["m5_active_s"] += steps * T * (1.0 if timed is None else timed.write_step_fraction)
                if self.warm is not None:
                    if timed is None:
                        self.tpot_samples.append(((step.tpot_ns + self.m5_extra) / 1e6, float(steps)))
                    else:
                        times, counts = np.unique(timed.samples, return_counts=True)
                        self.tpot_samples.extend(zip((step.tpot_ns + times) / 1e6, counts.astype(float)))
                    self.imb_samples.append((imb_now, float(steps)))
            self._admit_pending()
            self._consume_prefill()
        if self.warm is None:
            self.warm = self._snapshot()
        self._record(step, scheduled_tpot_ms)
        self.wall_s = time.perf_counter() - wall
        return self.summary()

    # ---- outputs -------------------------------------------------------------------------------
    def _snapshot(self):
        snap = {"t": self.t, "programs": self.programs.copy(), "seg_erases": self.seg_erases.copy(),
                "block_erases": self.block_erases, "pec": self.pec.copy(), "acc": dict(self.acc), "n": dict(self.n),
                "vllm": dict(self.vllm.counts) if self.vllm is not None else {}}
        if self.weight_split is not None:
            snap["weight"] = {
                "refresh_rd": self.weight_refresh_rd,
                "refresh_ret": self.weight_refresh_ret,
                "refresh_pages": self.weight_refresh_pages,
                "erases": self.weight_erases,
            }
        return snap

    def _record(self, step, scheduled_tpot_ms):
        page, on = self.dev.page_bytes, self._decode_slots()
        idle = float(self.e_pages[self.e_state == IDLE].sum())
        stranded_frac = 0.0
        stranded_pages = 0.0
        if self.vllm is not None:
            if self.vllm_dirty:
                self.vllm_stranded = self.vllm.stranded()
                self.vllm_dirty = False
            stranded_frac = self.vllm_stranded
            stranded_pages = stranded_frac * self.vllm.ids * self.vllm.pages_per_id * self.geo.layers
        row = {"t_s": self.t, "running": self.n_running, "queued": len(self.queue),
               "sum_context": int(self.sl_ctx[on].sum()),
               "tpot_ms": step.tpot_ns / 1e6 if step else None,
               "tpot_m5_ms": (step.tpot_ns + self.m5_extra) / 1e6 if step else None,
               "scheduled_tpot_ms": scheduled_tpot_ms}
        row |= {f"{cause}_gb": self.programs[i] * page / 1e9 for i, cause in enumerate(CAUSES)}
        row |= {f"erases_{cause}": int(self.seg_erases[i]) for i, cause in enumerate(CAUSES)}
        row |= {"block_erases": self.block_erases, "free_segments": int(self.free_count.sum()),
                "live_pages": float(self.live.sum()), "idle_pages": idle, "stranded_pages": stranded_pages,
                "stranded_frac": stranded_frac, "avg_pec": float(self.pec.mean()), "max_pec": int(self.pec.max()),
                "max_reads_over_x": float(self.reads.max() / self.opt.x)}
        self.timeseries.append(row)

    def summary(self):
        o, d, w0 = self.opt, self.dev, self.warm
        span = max(self.t - w0["t"], 1e-9)
        page, ppb = d.page_bytes, d.pages_per_block
        prog = self.programs - w0["programs"]
        host = prog[CAUSE["prefill"]] + prog[CAUSE["decode"]]
        total = float(prog.sum())
        erased = (self.block_erases - w0["block_erases"]) * ppb
        days = span / DAY
        dpec = self.pec - w0["pec"]
        avg_day = float(dpec.mean()) / days
        max_day = avg_day if o.wear == "ideal" else float(dpec.max()) / days
        acc = {key: self.acc[key] - w0["acc"][key] for key in self.acc}
        n = {key: self.n[key] - w0["n"][key] for key in self.n}
        steps, tokens = acc["steps"], acc["tokens"]
        mean_ctx = acc["ctx_s"] / acc["batch_s"] if acc["batch_s"] else 0.0
        tpot = acc["tpot_s"] / steps if steps else None
        refresh = prog[CAUSE["refresh_rd"]] + prog[CAUSE["refresh_ret"]] + prog[CAUSE["replay"]]
        vllm = ({key: self.vllm.counts[key] - w0["vllm"].get(key, 0) for key in self.vllm.counts}
                if self.vllm is not None else {})
        row = {"workload": self.workload.name, "policy": o.policy, "partition": d.partition, "pages_per_block": ppb,
               "x": o.x, "stacks": o.stacks, "mean_batch": acc["batch_s"] / span, "mean_context": mean_ctx,
               "mean_tpot_ms": tpot * 1e3 if steps else None,
               "mean_scheduled_tpot_ms": acc["decode_s"] / steps * 1e3 if steps else None,
               "tpot_m5_ms": (acc["tpot_s"] + acc["m5_s"]) / steps * 1e3 if steps else None,
               "max_step_extra_ms": self.max_step_extra / 1e6,
               "tpot_m5_die_ms": (acc["tpot_s"] + acc["m5_die_s"]) / steps * 1e3 if steps else None,
               "max_step_extra_die_ms": self.max_step_extra_die / 1e6,
               "tpot_m5_bank_ms": (acc["tpot_s"] + acc["m5_bank_s"]) / steps * 1e3 if steps else None,
               "max_step_extra_bank_ms": self.max_step_extra_bank / 1e6,
               "req_per_s": n["completed"] / span,
               "tokens_per_s": tokens / span, "pages_per_request": host / n["completed"] if n["completed"] else None,
               "dead_pages_per_request": n["dead_pages"] / n["completed"] if n["completed"] else None,
               "kv_bytes_per_token": self.geo.hbf_token_bytes,
               "hbm_bytes_per_request": float(self.geo.hbm_bytes(np.array([int(round(mean_ctx))]))[0]),
               "threshold_steps": threshold_steps(o.x, ppb, o.share, o.hot * self.read_mult),
               "refreshes_per_request": (prog[CAUSE["refresh_rd"]] + prog[CAUSE["replay"]]) / host if host else None,
               "kv_write_gb_s": host * page / span / 1e9}
        row |= {f"{cause}_gb_s": prog[i] * page / span / 1e9 for i, cause in enumerate(CAUSES)}
        row |= {"program_gb_s": total * page / span / 1e9,
                "program_bw_share": total * page / span / (d.banks * self.n_stacks * page / (o.t_prog / 1e9)),
                "wa": total / host if host else None, "erase_amp": erased / total if total else None,
                "erase_wa": erased / host if host else None, "refresh_to_kv": refresh / host if host else None,
                "erases_per_s": erased / ppb / span, "avg_pec_per_day": avg_day, "max_pec_per_day": max_day}
        for limit in o.pe_limits:
            row[f"days_to_limit_avg@{sci(limit)}"] = limit / avg_day if avg_day else math.inf
        for limit in o.pe_limits:
            row[f"days_to_limit_max@{sci(limit)}"] = limit / max_day if max_day else math.inf
        row["pe_per_mtok"] = avg_day / (tokens / span * DAY / 1e6) if tokens else None
        row["break_even_x"] = None
        row["staging_peak_mib"] = self.staging_peak / 2 ** 20
        row["pending_units_per_channel"] = row["mean_batch"] * self.geo.partial_pages() / (
            d.effective_host_channels * self.n_stacks
        )
        row["unit_open_s"] = max(self.geo.tpp) * tpot if steps else None
        row["replay_buffer_mib"] = self.P * page / 2 ** 20 if self.refresh == "replay" else 0.0
        row["legal"] = o.policy != "vllm_pool"
        row["stack_policy"] = o.stack_policy or "single"
        row["stack_assign"] = o.stack_assign
        row["prefix_mode"] = o.prefix_mode
        row["prefix_scope"] = o.prefix_scope
        row["retain_kv"] = o.retain_kv
        row["prefix_write_gb"] = n["prefix_write_pages"] * page / 1e9
        row["cross_stack_read_gb"] = n["cross_stack_read_pages"] * page / 1e9
        row["prefix_blocks_hit"] = int(n["prefix_blocks_hit"])
        row["prefix_blocks_miss"] = int(n["prefix_blocks_miss"])
        row["tpot_p50_ms"] = _weighted_pct(self.tpot_samples, 50)
        row["tpot_p90_ms"] = _weighted_pct(self.tpot_samples, 90)
        row["tpot_p99_ms"] = _weighted_pct(self.tpot_samples, 99)
        row["stack_imbalance_mean"] = _weighted_mean(self.imb_samples)
        row["stack_imbalance_p90"] = _weighted_pct(self.imb_samples, 90)
        row["m5_affected_req_frac"] = (acc["m5_affected_s"] / acc["decode_s"]) if acc["decode_s"] > 0 else 0.0
        row["m5_affected_when_writing"] = (acc["m5_affected_s"] / acc["m5_active_s"]) if acc["m5_active_s"] > 0 else 0.0
        if self.n_stacks > 1:
            per_stack_pec = [float(dpec[self.stack_of == st].mean()) / days for st in range(self.n_stacks)]
            row["stack_pec_max_over_min"] = (max(per_stack_pec) / min(per_stack_pec)
                                             if min(per_stack_pec) > 0 else (1.0 if max(per_stack_pec) == 0 else math.inf))
        else:
            row["stack_pec_max_over_min"] = 1.0
        row |= {"hours": o.hours, "warmup_h": o.warmup_h, "measured_h": span / 3600, "segments": self.S,
                "segment_pages": self.P, "low_watermark": self.low_wm, "decode_steps": int(steps),
                "completed": int(n["completed"]),
                "refresh_events_rd": int(n["refresh_rd"]), "refresh_events_ret": int(n["refresh_ret"]),
                "compaction_events": int(n["compaction"]), "waves": int(n["waves"]),
                "segment_erases": int((self.seg_erases - w0["seg_erases"]).sum()),
                "free_segments_min": self.free_min,
                "peak_resident_gib": self.peak_live_pages * page / GIB,
                "evicted_gb": n["evicted_pages"] * page / 1e9,
                "recompute_tokens": n["recompute_tokens"], "stalls": int(n["stalls"]),
                "stranded_frac": acc["stranded_s"] / span if self.vllm is not None else 0.0,
                "violations_skip": int(vllm.get("skip", 0)),
                "violations_overlap": int(vllm.get("overlap", 0)),
                "violations_live_erase": int(vllm.get("live_erase", 0)),
                "legalize_gb": vllm.get("legalize_pages", 0) * page * self.geo.layers / 1e9,
                "prefill_s": acc["prefill_s"], "quanta": int(self.n["quanta"]), "wall_s": self.wall_s}
        if self.prefill_arrivals is not None:
            row.update(prefill_write_model=o.prefill_write_model, prefill_transfer_gb_s=o.prefill_transfer_gb_s,
                       prefill_decode_pages=acc["prefill_decode_pages"],
                       m5_arrival_extra_ms=acc["m5_s"] / steps * 1e3 if steps else None,
                       m5_average_extra_ms=acc["m5_average_s"] / steps * 1e3 if steps else None,
                       max_step_extra_average_ms=self.prefill_arrivals.max_control / 1e6)
        if self.weight_split is not None:
            row.update(self._weight_summary(w0, page, span, days))
        row.update(self._hbm_fit(row["mean_batch"]))
        if self.hbm_observer is not None:
            row.update(self.hbm_observer.summary())
        return row

    def _weight_summary(self, w0, page, span, days):
        """Columns of the resident HBF weights since warmup: refresh events and rate, weight-segment wear."""
        o = self.opt
        w_mark = w0.get("weight", {})
        d_w_rd = self.weight_refresh_rd - w_mark.get("refresh_rd", 0)
        d_w_ret = self.weight_refresh_ret - w_mark.get("refresh_ret", 0)
        d_w_pages = self.weight_refresh_pages - w_mark.get("refresh_pages", 0.0)
        d_w_erases = self.weight_erases - w_mark.get("erases", 0)
        w_avg_day = (d_w_erases / self.weight_segs_count / days) if self.weight_segs_count > 0 else 0.0
        return {
            "weights": o.weights,
            "weight_hbf_gb": self.weight_split.total_hbf_bytes / 1e9,
            "weight_hbm_gb": self.weight_split.total_hbm_bytes / 1e9,
            "weight_segments": self.weight_segs_count,
            "weight_refresh_events_rd": int(d_w_rd),
            "weight_refresh_events_ret": int(d_w_ret),
            "weight_refresh_gb_s": d_w_pages * page / span / 1e9,
            "weight_avg_pec_per_day": w_avg_day,
        }

    def _hbm_fit(self, mean_batch):
        """HBM capacity check at the run's mean batch; only with HBF weights or non-default packaging."""
        o = self.opt
        sys_opts = getattr(self.clock, "options", None)
        non_default_pkg = sys_opts is not None and (
            getattr(sys_opts, "attach", "cascade") != "cascade"
            or getattr(sys_opts, "hbm_stacks", None) is not None
            or getattr(sys_opts, "strict_hbm_fit", False)
        )
        if self.gpu is not None and self.model is not None and (o.weights != "hbm" or non_default_pkg):
            from ...registry import REGISTRY
            ev = REGISTRY.get_evaluator("system")
            if ev is not None:
                if sys_opts is None:
                    sys_opts = ev.SystemOptions(
                        weights=o.weights,
                        weight_hbf_frac=o.weight_hbf_frac,
                        weight_hbf_layers=o.weight_hbf_layers,
                    )
                cap_batch = max(1, int(round(mean_batch or 1)))
                w_hbm_frac = self.weight_split.hbm_frac if self.weight_split is not None else 1.0
                cap = ev.check_hbm_capacity(
                    self.model, self.gpu, batch=cap_batch,
                    options=sys_opts, hbf_stacks=o.stacks,
                    staging_bytes=self.staging_peak,
                    weights_on_hbm_frac=w_hbm_frac,
                )
                return {"hbm_fits": cap.fits, "hbm_fit_message": cap.message}
        return {}

    def segment_rows(self):
        rows = []
        for s in range(self.S):
            row = {"segment": s, "partition": int(self.part_of[s]), "state": int(self.state[s]),
                   "pec": int(self.pec[s]), "live_pages": float(self.live[s]), "fill_pages": float(self.fill[s]),
                   "reads": float(self.reads[s])}
            row |= {f"erases_{cause}": int(self.erases[s, i]) for i, cause in enumerate(CAUSES)}
            rows.append(row)
        return rows


def _weighted_mean(samples):
    if not samples:
        return None
    w = sum(weight for _, weight in samples)
    return sum(val * weight for val, weight in samples) / w if w > 0 else None


def _weighted_pct(samples, pct):
    if not samples:
        return None
    ordered = sorted(samples, key=lambda x: x[0])
    total = sum(weight for _, weight in ordered)
    if total <= 0:
        return None
    target = (pct / 100.0) * total
    acc = 0.0
    for val, weight in ordered:
        acc += weight
        if acc >= target:
            return float(val)
    return float(ordered[-1][0])


def simulate(geometry, clock, workload, device=None, options=None, model=None, gpu=None):
    """Run the event simulation of one stack; returns the Simulator with ``result`` (the summary row),
    ``timeseries`` and ``segment_rows()``. ``workload`` is one stack's share (``workload.per_stack``)."""
    sim = Simulator(geometry, clock, workload, device, options, model, gpu)
    sim.result = sim.run()
    return sim
