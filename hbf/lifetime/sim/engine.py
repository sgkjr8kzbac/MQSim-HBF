"""Segment-level event simulation engine (M4b)."""
from collections import deque
import math
import time

import numpy as np

from ...frontend.trace.requests import Stream
from ...frontend.weights import resolve_weight_split
from ..clock import ConstantClock, ReadPlacement, stack_read_load
from ..geometry import CAUSES, DAY, GIB, Device, lifetime_geometry, sci, threshold_steps, validate_lifetime_policy
from ..interference import targeted_interference
from .hbm import HbmObserver
from .ops import _OpsMixin
from .options import (ACTIVE, CAUSE, EPS, FULL, IDLE, OPEN, WEIGHT,
                      CapacityError, SimOptions)
from .prefill import PrefillQueue
from .storage import _StorageMixin, add_edges, row_edges
from .vllm import VllmTracker


class Simulator(_StorageMixin, _OpsMixin):
    """Replay requests against segment storage and a shared decode clock.

    Segments span a partition's banks at one block index. Full-row read counts
    are shared across banks, with corrections for the physical partial rows.
    A decode quantum ends at a batch or clock change, write/refresh deadline,
    or observation boundary.
    """

    def __init__(self, geometry, clock, workload, device=None, options=None, model=None, gpu=None):
        self.geo, self.clock = lifetime_geometry(geometry, clock)
        self.workload = workload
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
        self.sliding = getattr(self.geo, "has_hbf_sliding_window", False)
        self.multi_stack = o.stack_policy is not None and o.stacks > 1
        self.n_stacks = o.stacks if o.stack_policy is not None else 1
        self.striped_stacks = self.multi_stack and o.stack_policy == "striped"
        self.intra_parts = d.parts
        self.parts, self.row, self.P = self.n_stacks * d.parts, d.segment_banks, d.segment_pages
        self.S = S = self.n_stacks * (d.capacity_pages // self.P)
        if S < 2 * self.parts:
            raise ValueError(f"The device holds {S} segments of {self.P} pages: need at least 2 per partition")
        self.read_mult = float(getattr(self.geo, "read_multiplier", 1.0))
        self.read_scale = o.share * o.hot * self.read_mult
        # segments
        self.fill, self.live, self.reads = np.zeros(S), np.zeros(S), np.zeros(S)
        self.read_base, self.read_edges = np.zeros(S), {}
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
        self.weight_read_scale = o.hot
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
        self.c_full = np.zeros(4096)
        self.c_runs, self.c_edges = {}, {}
        self.c_count = self.dead_rows = 0
        # running requests
        w = workload
        self.cap = cap = o.slots or (w.concurrency if w.arrival == "closed" else w.max_batch)
        self.sl_on = np.zeros(cap, dtype=bool)
        self.sl_ready = np.zeros(cap, dtype=bool)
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
        self.queue = deque()
        self.request_times = {} if w.arrival != "closed" else None
        self.stream = Stream(workload, stagger=o.stagger)
        self.prefill_queue = PrefillQueue()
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
        self.horizon = o.hours * 3600
        self.warmup = o.warmup_h * 3600
        self.page_cache = {}
        self.written_cache = {}
        self.programs = np.zeros(len(CAUSES))
        self.seg_erases = np.zeros(len(CAUSES), dtype=np.int64)
        self.block_erases = 0
        self.stack_programs = np.zeros(self.n_stacks)
        self.stack_kv_programs = np.zeros(self.n_stacks)
        self.stack_completed = np.zeros(self.n_stacks)
        self.stack_erases = np.zeros(self.n_stacks, dtype=np.int64)
        self.acc = dict.fromkeys(("steps", "tokens", "batch_s", "ctx_s", "prompt_s", "decode_s", "tpot_s", "m5_s",
                                  "m5_die_s", "m5_bank_s", "m5_affected_s", "m5_active_s",
                                  "stranded_s", "prefill_s", "prefill_busy_s"), 0.0)
        self.n = dict.fromkeys(("completed", "admitted", "refresh_rd", "refresh_ret", "compaction", "evicted_pages",
                                "recompute_tokens", "stalls", "reclaims", "waves", "quanta", "dead_pages",
                                "prefix_write_pages", "cross_stack_read_pages",
                                "prefix_blocks_hit", "prefix_blocks_miss", "hbm_stalls"), 0.0)
        self.acc.update(m5_average_s=0.0, prefill_decode_pages=0.0)
        self.max_average_extra = 0.0
        self.guard = False
        self.pending_reads = False
        self.pending_read_upper = 0.0
        self.drops = 0  # bumps whenever live data dies or moves (retry point of a stalled admission)
        self.blocked = None
        self.m5_extra = self.m5_extra_die = self.m5_extra_bank = 0.0
        self.m5_affected_frac = 0.0
        self.m5_any_write = False
        self.max_step_extra = self.max_step_extra_die = self.max_step_extra_bank = self.staging_peak = 0.0
        self.m5_pending = []
        self.m5_banks = np.zeros((self.n_stacks * d.banks, 2))
        self.m5_dies = np.zeros((self.n_stacks * d.effective_dies, 2))
        self.tpot_samples = {}
        self.imb_samples = {}
        self.free_min = int(self.free_count.sum())
        self.warm = None
        self.timeseries = []
        max_req_p = self._max_request_pages() / (self.n_stacks if self.striped_stacks else 1)
        part_segs = S // self.parts
        self.part_segs = part_segs
        if o.weights != "hbm":
            self._place_resident_weights(part_segs)
        sys_opts = getattr(self.clock, "options", None)
        self.strict_hbm = getattr(sys_opts, "strict_hbm_fit", False)
        self.hbm_blocked_request = None
        self.report_hbm_fit = self.model is not None and self.gpu is not None and (
            o.weights != "hbm" or getattr(sys_opts, "attach", "cascade") != "cascade"
            or getattr(sys_opts, "hbm_stacks", None) is not None
        )
        self.hbm_observer = HbmObserver(self) if o.observe_hbm or self.strict_hbm or self.report_hbm_fit else None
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
        return np.flatnonzero(self.sl_on & self.sl_ready)

    def _prefix_extents(self, on):
        """Reader index, shared entry and absolute token interval of each shared extent."""
        if self.opt.prefix_mode != "block" and not (self.sl_prefix[on] >= 0).any():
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
        return np.array(reads, dtype=np.int64).T

    def _prefix_read_placement(self, on, ctx=None):
        coalesced = self.opt.prefix_reads != "per_request"
        cross_stack = self.multi_stack and not self.striped_stacks and self.opt.prefix_scope == "global"
        if not (coalesced or cross_stack or self.intra_parts > 1):
            return None
        extents = self._prefix_extents(on)
        if extents is None:
            return None
        reader, entry, first, end = extents
        parts = self.sl_part[on]
        source = self.e_part[entry]
        if ctx is None:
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

    def _read_limit(self, n):
        """Find the earliest threshold at any bank with live reads."""
        if n <= 1:
            return n
        max_scale = max(self.read_scale, self.weight_read_scale if self.weight_entries else 0.0)
        mult = 2 if self.opt.prefix_mode != "none" else 1
        upper_rate = (self.n_running * mult + len(self.weight_entries)) * max_scale * self.dev.pages_per_block
        if float(self.reads.max()) + self.pending_read_upper + n * upper_rate < self.opt.x:
            return n
        self._flush_reads()
        rates, edges = self._rates()
        read = rates > 0
        if edges:
            read[list(edges)] = False
        first = float(((self.opt.x - self.reads[read]) / rates[read]).min(initial=math.inf))
        highest = float(rates.max(initial=0.0))
        for s, edge in edges.items():
            bank_rates = rates[s] + edge
            remaining = np.full(self.row, self.opt.x - self.read_base[s])
            if s in self.read_edges:
                remaining -= self.read_edges[s]
            active = bank_rates > 0
            if active.any():
                deadlines = remaining[active] / bank_rates[active]
                first = min(first, float(deadlines.min()))
                highest = max(highest, float(bank_rates.max()))
        if highest:
            floor = max(1, int(self.opt.rd_slack * self.opt.x / highest))
            n = min(n, max(floor, math.ceil(first - 1e-9)))
        return n

    def _context_limit(self, on, n, placement):
        """Find the first context that changes the HBF read rounds or link load."""
        if n <= 1:
            return n
        if self.sliding:
            return 1
        if type(self.clock) is ConstantClock:
            return n
        if not hasattr(self.clock, "geometry"):
            return 1
        if self.hbm_out:
            return min(n, min(self.geo.tpp)) if hasattr(self.clock, "options") else n
        clock = self.clock
        if not hasattr(clock, "banks"):
            return 1
        share = getattr(clock, "ratios", {}).get("pages", 1.0)
        limited_link = (getattr(clock, "ucie_grade", None) is not None
                        or getattr(clock, "shared_link_gb_s", None) is not None)
        ctx = self.sl_ctx[on]
        parts = self.sl_part[on] % self.intra_parts if self.intra_parts > 1 else None
        req_stacks = self.sl_part[on] // self.intra_parts if self.multi_stack and not self.striped_stacks else None
        stack_policy = self.opt.stack_policy if self.multi_stack else None
        row_pages = getattr(self.geo, "per_request_layer_row_pages", self.geo.per_request_row_pages)

        def load(offset):
            if placement is not None:
                placed = self._prefix_read_placement(on, ctx + offset) if offset else placement
                if limited_link:
                    return (tuple(placed.stack_burst_bytes.ravel()), tuple(placed.remote_burst_bytes))
                return tuple(rounds for rounds, _, _ in placed.rounds(clock.banks, clock.balance, share))
            pages = np.atleast_2d(row_pages(ctx + offset)) * share
            if limited_link:
                return tuple(self.geo.per_request_burst_bytes(ctx + offset).ravel())
            return tuple(stack_read_load(
                row, parts, self.row if parts is not None else None, req_stacks, stack_policy,
                banks=clock.banks, stacks=clock.stacks, balance=clock.balance,
            )[0] for row in pages)

        initial = load(0)
        if initial == load(n - 1):
            return n
        lo, hi = 1, n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if initial == load(mid):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _add_prefix_steps(self, on, k):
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

    def _advance(self, on, k, T, start):
        ctx0 = self.sl_ctx[on]
        ctx1 = ctx0 + k
        if self.request_times is not None:
            for slot in on[self.sl_gen[on] == 0].tolist():
                self.request_times[self.sl_req[slot].id]["first_token_s"] = self.t if k == 1 else start + T
        if self.writes_decode:
            if hasattr(self.geo, "written_pages"):
                self.sl_staged[on] += self.geo.written_pages(ctx0, ctx1)
            else:
                self.sl_staged[on] += self.geo.stored_pages(ctx1) - self.geo.stored_pages(ctx0)
        if self.vllm is not None:
            for idx, slot in enumerate(on.tolist()):
                self._vllm_write(int(self.sl_entry[slot]), int(ctx0[idx]), int(ctx1[idx]))
        np.add.at(self.e_steps, self.sl_entry[on], k)
        if self.weight_entries:
            self.e_steps[self.weight_entry_idx] += k
        dead = self.geo.dead_pages(ctx0, ctx1) if self.sliding else None
        if self.sliding:
            self._add_window_reads(on, self.read_base, self.read_edges, dead)
        else:
            self._add_prefix_steps(on, k)
        self.pending_reads = True
        max_scale = max(self.read_scale, self.weight_read_scale if self.weight_entries else 0.0)
        mult = 2 if self.opt.prefix_mode != "none" else 1
        self.pending_read_upper += k * (len(on) * mult + len(self.weight_entries)) * max_scale * self.dev.pages_per_block
        if dead is not None:
            # Retiring rows flushes the reads of the step that used them.
            for idx in np.flatnonzero(dead).tolist():
                slot = int(on[idx])
                rem = self._retire_dead(int(self.sl_entry[slot]), float(dead[idx]))
                if rem > EPS:
                    self.sl_dead[slot] += rem
        self.sl_ctx[on] = ctx1
        self.sl_gen[on] += k
        observed = max(0.0, self.t - max(self.warmup, start))
        self.acc["batch_s"] += len(on) * observed
        self.acc["ctx_s"] += (float(ctx1.sum()) - len(on) * observed / (2 * T)) * observed
        if self.hbm_out:
            self.acc["prompt_s"] += float((ctx1 - self.sl_gen[on]).sum()) * observed
        self.acc["tokens"] += len(on) * k

    def _flush_decode(self, *, partial=False):
        """Write staged decode pages in whole rows (per partition for packed, per request for dedicated)."""
        if not self.writes_decode:
            return
        on = np.flatnonzero(self.sl_on & (self.sl_staged > EPS))
        if not len(on):
            return
        row = self.row * self.n_stacks if self.striped_stacks else self.row
        if self.opt.policy == "dedicated":
            for slot in on.tolist():
                whole = self.sl_staged[slot] if partial else math.floor(self.sl_staged[slot] / row + 1e-9) * row
                if whole:
                    self.sl_staged[slot] -= whole
                    e = int(self.sl_entry[slot])
                    self._write(e, whole, "decode")
                    if self.sl_dead[slot] > EPS:
                        self.sl_dead[slot] = self._retire_dead(e, float(self.sl_dead[slot]))
            return
        part_keys = self.sl_part[on] % self.intra_parts if self.striped_stacks else self.sl_part[on]
        frontiers = part_keys * self.n_buckets + self.e_bucket[self.sl_entry[on]]
        for frontier in np.unique(frontiers).tolist():
            group = on[frontiers == frontier]
            total = float(self.sl_staged[group].sum())
            whole = total if partial else math.floor(total / row + 1e-9) * row
            if whole <= 0:
                continue
            for slot in group.tolist():
                pages = min(whole, float(self.sl_staged[slot]))
                if pages <= EPS:
                    break
                whole -= pages
                self.sl_staged[slot] -= pages
                e = int(self.sl_entry[slot])
                self._write(e, pages, "decode")
                if self.sl_dead[slot] > EPS:
                    self.sl_dead[slot] = self._retire_dead(e, float(self.sl_dead[slot]))

    def _housekeeping(self):
        """Idle expiry, read-disturb refresh, retention refresh and background reclaim."""
        o = self.opt
        for e in np.flatnonzero((self.e_state == IDLE) & (self.e_ttl <= self.t)).tolist():
            if self.e_state[e] == IDLE:
                self._kill(e)
        if float(self.reads.max()) + self.pending_read_upper >= o.x * (1 - 1e-9):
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
            due = self.c_v[:n] & (self.c_t[:n] + o.retention_s <= self.t)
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

    def _collect_writes(self, readers=None):
        """Convert append spans to per-bank and per-die operation counts."""
        if not self.m5_pending:
            return
        bpd = self.dev.effective_banks_per_die
        bank_ops = self.m5_banks if readers is None else np.zeros_like(self.m5_banks)
        die_ops = self.m5_dies if readers is None else np.zeros_like(self.m5_dies)
        for s, lo, hi, erase, _ in self.m5_pending:
            start = int(self.part_of[s]) * self.row
            kind = int(erase)
            banks = bank_ops[start:start + self.row, kind]
            banks += int(hi // self.row) - int(lo // self.row)
            edges = row_edges(lo, hi, self.row)
            if edges is not None:
                add_edges(banks, edges, 1.0)
            if self.row % bpd:
                for die in range(start // bpd, (start + self.row - 1) // bpd + 1):
                    first = max(0, die * bpd - start)
                    stop = min(self.row, (die + 1) * bpd - start)
                    die_ops[die, kind] += max(
                        0, math.ceil((hi - first) / self.row) - math.floor((lo - stop) / self.row) - 1)
            else:
                width = self.row // bpd
                dies = die_ops[start // bpd:start // bpd + width, kind]
                first, stop = int(lo // bpd), math.ceil(hi / bpd)
                dies += stop // width - first // width
                edges = row_edges(first, stop, width)
                if edges is not None:
                    add_edges(dies, edges, 1.0)
        self.m5_pending.clear()
        if readers is not None:
            self.m5_banks += bank_ops * readers[:, None]
            self.m5_dies += die_ops * readers.reshape(-1, bpd).any(axis=1)[:, None]

    def _m5(self, step, on, spread):
        self._collect_writes()
        self.m5_extra = self.m5_extra_die = self.m5_extra_bank = self.m5_affected_frac = 0.0
        self.m5_any_write = bool(self.m5_banks.any() or self.m5_dies.any())
        if not self.m5_any_write:
            return spread, 0.0
        o = self.opt
        steps = 1 if o.prefill_write_model == "arrival" else spread
        readers = self._m5_reader_banks(on)
        die_readers = readers.reshape(len(on), -1, self.dev.effective_banks_per_die).any(axis=2)
        load = {**step.interference_gaps, "step_ns": step.tpot_ns}
        profiles = ((self.m5_dies, die_readers), (self.m5_banks, readers))

        def delay(unit, count):
            ops, masks = profiles[unit]
            return targeted_interference(load, ops, masks.any(axis=0), o.m5, o.t_prog, o.t_bers,
                                         o.suspend_ns, count)

        selected = 0 if o.block_unit == "die" else 1
        ops, masks = profiles[selected]
        self.m5_affected_frac = float((masks & ops.any(axis=1)).any(axis=1).mean())
        self.m5_extra_die, self.m5_extra_bank = delay(0, steps), delay(1, steps)
        self.m5_extra = (self.m5_extra_die, self.m5_extra_bank)[selected]
        average = delay(selected, spread) if steps != spread else self.m5_extra
        return steps, average

    def _idle_writes(self, duration):
        """Use idle HBF service time to drain queued operations."""
        if self.opt.m5 == "off":
            return
        self._collect_writes()
        for counts in (self.m5_dies, self.m5_banks):
            busy_ns = counts @ (self.opt.t_prog, self.opt.t_bers)
            left = np.maximum(0, busy_ns - duration * 1e9)
            counts *= np.divide(left, busy_ns, out=np.zeros_like(left), where=busy_ns > 0)[:, None]

    def _staging(self):
        on = np.flatnonzero(self.sl_on)
        pages = float(self.sl_staged[on].sum()) + len(on) * self.geo.partial_pages()
        self.staging_peak = max(self.staging_peak, pages * self.dev.page_bytes)
        self.peak_live_pages = max(self.peak_live_pages, float(self.live.sum()))

    def _wall_to(self, when, *, idle=False):
        dt = when - self.t
        self._update_stranded(dt)
        if idle:
            if self.opt.prefill == "colocated" and self.prefill_queue.pending:
                self.acc["prefill_busy_s"] += dt
            self._idle_writes(dt)
        self.t = when
        if self.warm is None and self.t >= self.warmup:
            self.warm = self._snapshot()

    def _events(self):
        self._housekeeping()
        self._commit_prefill()
        self._admit_pending()
        self._staging()

    def _next_event(self):
        return min(self.horizon, self.warmup if self.warm is None else math.inf,
                   self.stream.next_time(), self.prefill_queue.next_ready(),
                   self._next_retention(), self._next_ttl())

    def _decode(self, step, on, placement):
        base = step.tpot_ns / 1e9
        if not math.isfinite(base) or base <= 0:
            raise ValueError("decode step time must be finite and positive")
        start, deadline = self.t, self._next_event()
        tol = max(1e-14, 4 * math.ulp(deadline))
        # A step finishing at warmup belongs to the new window. A step
        # finishing at horizon would be outside it.
        inclusive = deadline != self.horizon and (self.warm is not None or deadline != self.warmup)
        until_event = deadline - start + (tol if inclusive else -tol)
        remaining = int((self.sl_end[on] - self.sl_ctx[on]).min())
        budget = max(1, min(int(self.opt.quantum_s / base + 1e-9), remaining))
        spread = self._read_limit(self._context_limit(on, budget, placement))
        imbalance = self._stack_imbalance(on, placement)
        n = max(1, min(spread, math.floor(until_event / base)))
        if self.strict_hbm:
            n = self.hbm_observer.step_limit(self, on, n)
            if n == 0:
                # Flush a partly filled write row when necessary for strict capacity.
                self._flush_reads()
                self._flush_decode(partial=True)
                n = self.hbm_observer.step_limit(self, on, 1)
                if n == 0:
                    raise CapacityError("The admitted batch exceeds HBM capacity for one decode step")
        spread, mean_control = self._m5(step, on, spread)
        scheduled = base + self.m5_extra / 1e9
        n = max(1, min(n, spread, math.floor(until_event / scheduled),
                       int(self.opt.quantum_s / scheduled + 1e-9)))
        end = start + n * scheduled
        if abs(end - deadline) <= tol:
            end = deadline
        affected = self.m5_affected_frac
        extra = (self.m5_extra, self.m5_extra_die, self.m5_extra_bank)
        writing = self.m5_any_write
        if writing:
            served_ns = min(end, self.horizon) - start
            for counts in (self.m5_banks, self.m5_dies):
                busy_ns = counts @ (self.opt.t_prog, self.opt.t_bers)
                limit = np.divide(served_ns * 1e9, busy_ns, out=np.ones_like(busy_ns), where=busy_ns > 0)
                counts *= (1 - np.minimum(n / spread, limit))[:, None]
                counts[counts < EPS] = 0
        if self.hbm_observer is not None:
            self.hbm_observer.observe(self, on, n, scheduled)
        wall_end = min(end, self.horizon)
        while (event := self._next_event()) < wall_end:
            self._wall_to(event)
            self._housekeeping()
            self._commit_prefill()
            self._enqueue_arrivals()
        self._wall_to(wall_end)
        if self.t >= self.horizon:
            observed = max(0.0, wall_end - max(self.warmup, start))
            self.acc["batch_s"] += len(on) * observed
            self.acc["ctx_s"] += float(self.sl_ctx[on].sum()) * observed
            if self.hbm_out:
                self.acc["prompt_s"] += float((self.sl_ctx[on] - self.sl_gen[on]).sum()) * observed
            return None
        self._advance(on, n, scheduled, start)
        self._staging()
        for slot in on[self.sl_ctx[on] >= self.sl_end[on]].tolist():
            self._complete(slot)
        self._flush_decode()
        self.n["quanta"] += 1
        self.acc["steps"] += n
        self.acc["decode_s"] += n * scheduled
        self.acc["tpot_s"] += n * base
        for key, delay in zip(("m5_s", "m5_die_s", "m5_bank_s"), extra):
            self.acc[key] += n * delay / 1e9
        self.acc["m5_average_s"] += n * mean_control / 1e9
        self.acc["m5_affected_s"] += n * scheduled * affected
        if writing:
            self.acc["m5_active_s"] += n * scheduled
        if self.warm is not None:
            self.tpot_samples[scheduled * 1e3] = self.tpot_samples.get(scheduled * 1e3, 0) + n
            self.imb_samples[imbalance] = self.imb_samples.get(imbalance, 0) + n
            self.max_step_extra = max(self.max_step_extra, extra[0])
            self.max_step_extra_die = max(self.max_step_extra_die, extra[1])
            self.max_step_extra_bank = max(self.max_step_extra_bank, extra[2])
            self.max_average_extra = max(self.max_average_extra, mean_control)
        return scheduled * 1e3

    def run(self):
        """Replay events in the half-open window ending at the configured horizon."""
        o = self.opt
        wall = time.perf_counter()
        next_report, step, scheduled_tpot_ms = 0.0, None, None
        if self.warmup == 0:
            self.warm = self._snapshot()
        while self.t < self.horizon:
            self._events()
            if self.t >= next_report:
                self._record(step, scheduled_tpot_ms)
                next_report = (math.floor(self.t / o.report_s + 1e-9) + 1) * o.report_s
            on = self._decode_slots()
            gpu_busy = o.prefill == "colocated" and self.prefill_queue.busy_until > self.t
            if not len(on) or gpu_busy:
                if (not self.n_running and self.queue and self.blocked == self.drops and self.hbm_blocked_request is None
                        and self._next_ttl() == math.inf):
                    raise CapacityError(f"The next request does not fit even after reclaim (t = {self.t:.1f} s, "
                                        f"{self.S} segments of {self.P} pages); raise --capacity-gib")
                self._wall_to(min(next_report, self._next_event()), idle=True)
                continue
            placement = self._prefix_read_placement(on)
            step = self._clock_step(on, placement)
            scheduled = self._decode(step, on, placement)
            if scheduled is not None:
                scheduled_tpot_ms = scheduled
        self._record(step, scheduled_tpot_ms)
        self.wall_s = time.perf_counter() - wall
        return self.summary()

    # ---- outputs -------------------------------------------------------------------------------
    def _snapshot(self):
        snap = {"t": self.t, "programs": self.programs.copy(), "seg_erases": self.seg_erases.copy(),
                "block_erases": self.block_erases, "pec": self.pec.copy(), "acc": dict(self.acc), "n": dict(self.n),
                "stack_programs": self.stack_programs.copy(), "stack_kv_programs": self.stack_kv_programs.copy(),
                "stack_completed": self.stack_completed.copy(),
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
        self._flush_reads()
        row = {"t_s": self.t, "running": self.n_running, "queued": len(self.queue),
               "sum_context": int(self.sl_ctx[on].sum()),
               "tpot_ms": step.tpot_ns / 1e6 if step else None,
               "tpot_m5_ms": scheduled_tpot_ms,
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
        span = self.horizon - self.warmup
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
        if self.hbm_out and acc["batch_s"]:
            prompt = round(acc["prompt_s"] / acc["batch_s"])
            hbm_bytes = self.geo.hbm_bytes(prompt, hbm_tokens=round(mean_ctx) - prompt)
        else:
            hbm_bytes = self.geo.hbm_bytes(round(mean_ctx))
        tpot = acc["tpot_s"] / steps if steps else None
        refresh = prog[CAUSE["refresh_rd"]] + prog[CAUSE["refresh_ret"]] + prog[CAUSE["replay"]]
        vllm = ({key: self.vllm.counts[key] - w0["vllm"].get(key, 0) for key in self.vllm.counts}
                if self.vllm is not None else {})
        row = {"workload": self.workload.name, "policy": o.policy, "partition": d.partition, "pages_per_block": ppb,
               "x": o.x, "stacks": o.stacks, "mean_batch": acc["batch_s"] / span, "mean_context": mean_ctx,
               "mean_tpot_ms": tpot * 1e3 if steps else None,
               "mean_scheduled_tpot_ms": acc["decode_s"] / steps * 1e3 if steps else None,
               "tpot_m5_ms": acc["decode_s"] / steps * 1e3 if steps else None,
               "max_step_extra_ms": self.max_step_extra / 1e6,
               "tpot_m5_die_ms": (acc["tpot_s"] + acc["m5_die_s"]) / steps * 1e3 if steps else None,
               "max_step_extra_die_ms": self.max_step_extra_die / 1e6,
               "tpot_m5_bank_ms": (acc["tpot_s"] + acc["m5_bank_s"]) / steps * 1e3 if steps else None,
               "max_step_extra_bank_ms": self.max_step_extra_bank / 1e6,
               "req_per_s": n["completed"] / span,
               "tokens_per_s": tokens / span, "pages_per_request": host / n["completed"] if n["completed"] else None,
               "dead_pages_per_request": n["dead_pages"] / n["completed"] if n["completed"] else None,
               "kv_bytes_per_token": self.geo.hbf_token_bytes,
               "hbm_bytes_per_request": float(hbm_bytes),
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
        for pct in (50, 90, 99):
            row[f"tpot_p{pct}_ms"] = _weighted_pct(self.tpot_samples.items(), pct)
        for metric, end in (("queue_delay", "admission_s"), ("ttft", "first_token_s")):
            samples = [((req[end] - req["arrival_s"]) * 1e3, 1)
                       for req in (self.request_times or {}).values()
                       if req[end] is not None and self.warmup <= req[end] < self.horizon]
            for pct in (50, 90, 99):
                row[f"{metric}_p{pct}_ms"] = _weighted_pct(samples, pct)
        row["stack_imbalance_mean"] = _weighted_mean(self.imb_samples.items())
        row["stack_imbalance_p90"] = _weighted_pct(self.imb_samples.items(), 90)
        row["rate_scope"] = "fleet" if self.multi_stack else "per_stack"
        for st in range(self.n_stacks):
            row[f"stack_{st}_program_gb_s"] = (self.stack_programs[st] - w0["stack_programs"][st]) * page / span / 1e9
            row[f"stack_{st}_kv_write_gb_s"] = (
                (self.stack_kv_programs[st] - w0["stack_kv_programs"][st]) * page / span / 1e9)
            row[f"stack_{st}_req_per_s"] = (self.stack_completed[st] - w0["stack_completed"][st]) / span
            blocks = self.row * (self.pec[self.stack_of == st] - w0["pec"][self.stack_of == st]).sum()
            row[f"stack_{st}_block_erases_per_s"] = blocks / span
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
                "prefill_s": acc["prefill_s"], "prefill_busy_s": acc["prefill_busy_s"],
                "quanta": int(self.n["quanta"]), "wall_s": self.wall_s}
        if o.prefill_write_model == "arrival":
            row.update(prefill_write_model=o.prefill_write_model, prefill_transfer_gb_s=o.prefill_transfer_gb_s,
                       prefill_decode_pages=acc["prefill_decode_pages"],
                       m5_arrival_extra_ms=acc["m5_s"] / steps * 1e3 if steps else None,
                       m5_average_extra_ms=acc["m5_average_s"] / steps * 1e3 if steps else None,
                       max_step_extra_average_ms=self.max_average_extra / 1e6)
        if self.weight_split is not None:
            row.update(self._weight_summary(w0, page, span, days))
        if self.report_hbm_fit or self.strict_hbm:
            row.update(self.hbm_observer.fit_summary(self))
        if self.strict_hbm:
            row["hbm_admission_stalls"] = int(n["hbm_stalls"])
        if o.observe_hbm:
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

    def segment_rows(self):
        self._flush_reads()
        rows = []
        for s in range(self.S):
            row = {"segment": s, "partition": int(self.part_of[s]), "state": int(self.state[s]),
                   "pec": int(self.pec[s]), "live_pages": float(self.live[s]), "fill_pages": float(self.fill[s]),
                   "reads": float(self.reads[s])}
            row |= {f"erases_{cause}": int(self.erases[s, i]) for i, cause in enumerate(CAUSES)}
            rows.append(row)
        return rows

    @property
    def m5_erases(self):
        return int(self.stack_erases.sum())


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
