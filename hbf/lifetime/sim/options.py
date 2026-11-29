"""Options, constants, and exceptions for the segment-level lifetime event simulator."""
import math
from dataclasses import dataclass

from ..geometry import CAUSES
from ..interference import MODES as M5_MODES, WRITE_MODELS

SIM_POLICIES = ("packed", "dedicated", "hbm_decode", "layer_major", "vllm_pool")
WEAR = ("none", "dynamic", "ideal", "remap")
REFRESH = ("auto", "relocate", "replay")
VICTIMS = ("greedy", "cost_benefit")
STACK_POLICIES = (None, "per_request", "striped")
STACK_ASSIGNMENTS = ("least_loaded", "hash")
STACK_HASH_KEYS = ("session", "prefix", "request")
LIFETIME_BUCKETS = ("none", "start_time", "output_len")
PREFIX_CACHE_MODES = ("group", "block")
RETAIN_KV_MODES = ("none", "prompt", "all")
PREFIX_SCOPES = ("stack", "global")
CAUSE = {cause: index for index, cause in enumerate(CAUSES)}
EPS = 1e-6
OPEN, FULL = 1, 2  # segment states (0: never written)
ACTIVE, IDLE = 1, 2  # entry states (0: unused)
PRIVATE, PREFIX, SESSION = 0, 1, 2  # entry kinds


class CapacityError(RuntimeError):
    """No free segment for a write or an admission (raise --capacity-gib or lower the load)."""


@dataclass(frozen=True)
class SimOptions:
    """Settings of one event simulation (CLI names in ``build_parser``)."""
    policy: str = "packed"
    x: float = 1e6  # read-disturb threshold in block reads
    hot: float = 1.0  # persistent read skew (max over mean block reads)
    share: float = 1.0  # pages sensed per stored page per decode step
    retention_s: float = 86400.0  # 0: retention refresh off
    prefix_reads: str = "per_request"
    prefix_mode: str = "group"  # group (whole-group control) | block (hash-chain LRU block prefix cache)
    prefix_block_tokens: int = 512  # block prefix cache granularity in tokens (16..512, Mooncake default 512)
    retain_kv: str = "all"  # finished request KV retention: none | prompt | all (default all)
    prefix_scope: str = "stack"  # multi-stack shared prefix placement: stack (per-stack copy) | global (single copy, cross-stack read)
    hours: float = 24.0
    warmup_h: float = 1.0
    quantum_s: float = 1.0
    report_s: float = 60.0
    rd_slack: float = 0.01  # shortest quantum as a share of the fastest segment's threshold in steps
    wear: str = "dynamic"
    refresh: str = "auto"  # auto: replay for layer_major, relocate otherwise
    refresh_idle: str = "relocate"  # or evict: idle entries in a refreshed segment are dropped
    reclaim: str = "evict"  # or compact: idle entries in a reclaim victim are copied too
    victim: str = "greedy"  # greedy (fewest pages to copy) or cost_benefit ((1 - u) * age / (1 + u))
    prefill: str = "disaggregated"  # disaggregated or colocated (adds input / prefill_tok_s per admission)
    prefill_rate: float | None = None  # optional explicit prefill tok/s (core, no GPU required)
    prefill_write_model: str = "average"  # arrival uses actual write intervals for M5
    prefill_transfer_gb_s: float | None = None  # shared KV transfer resource in arrival mode
    pre_open: bool = False  # pre-open free segments in idle time (takes non-replay erases off M5)
    separate_prefix: bool = False  # keep shared prefixes on their own write frontier per partition
    lifetime_bucket: str = "none"  # none | start_time | output_len (HBFlex §5.4 bucketed frontiers)
    lifetime_bucket_count: int = 4  # start_time: active time-window frontier ring size
    lifetime_bucket_window_s: float = 10.0  # start_time: admission window per frontier epoch (seconds)
    lifetime_bucket_bounds: tuple = (64, 256, 1024)  # output_len: upper token boundaries between buckets
    low_watermark: int | None = None  # free segments per partition kept by reclaim (default 2 + one request)
    admission_cap: bool = False  # if True, queue admissions exceeding (capacity - low_wm reserve); forced reclaim never eats reserve
    evict_watermark: float | None = None  # optional occupancy fraction in (0, 1) to start evicting idle entries (e.g. 0.90)
    compact_watermark: float | None = None  # optional occupancy fraction in (0, 1) to start active-page compaction (e.g. 0.95)
    align: str = "row"  # packed: a new entry starts on a row
    slots: int | None = None  # running requests at most (layer_major: slots per wave)
    stagger: bool = True
    stacks: int = 1  # single-stack share count (stack_policy=None) or explicit N stacks simulated together
    stack_policy: str | None = None  # None (single-stack share) | per_request | striped
    stack_assign: str = "least_loaded"  # per_request: least_loaded | hash
    stack_hash_key: str = "session"  # per_request hash key: session (fallback request) | prefix | request
    m5: str = "gaps"
    t_prog: float = 100000.0
    t_bers: float = 1000000.0
    suspend_ns: float | None = None
    block_unit: str = "die"
    pe_limits: tuple = (1e4, 1e5, 1e6)
    block_tokens: int | None = None  # vllm_pool: tokens per vLLM block (default: lcm of HBF tpp)
    free_order: str = "fresh"  # vllm_pool: fresh (ascending ids) or shuffled:<seed>
    vllm_reuse: str = "fifo"  # vllm_pool: fifo (vLLM default) or lifo

    def __post_init__(self):
        if self.policy not in SIM_POLICIES:
            raise ValueError(f"The simulation supports the policies {', '.join(SIM_POLICIES)}")
        if self.wear not in WEAR or self.refresh not in REFRESH:
            raise ValueError(f"wear must be one of {', '.join(WEAR)} and refresh one of {', '.join(REFRESH)}")
        if self.refresh_idle not in ("relocate", "evict") or self.reclaim not in ("evict", "compact"):
            raise ValueError("refresh_idle is relocate or evict; reclaim is evict or compact")
        if self.victim not in VICTIMS:
            raise ValueError(f"victim must be one of {', '.join(VICTIMS)}")
        if self.prefill not in ("disaggregated", "colocated"):
            raise ValueError("prefill must be disaggregated or colocated")
        if self.prefill_write_model not in WRITE_MODELS:
            raise ValueError(f"prefill_write_model must be one of {WRITE_MODELS}")
        bw = self.prefill_transfer_gb_s
        if bw is not None and (not math.isfinite(bw) or bw <= 0):
            raise ValueError("prefill_transfer_gb_s must be finite and positive")
        if self.prefill_write_model == "arrival":
            if self.prefill == "disaggregated" and bw is None:
                raise ValueError("disaggregated arrival prefill needs prefill_transfer_gb_s")
            if self.policy == "layer_major":
                raise ValueError("arrival prefill needs a request-based lifetime allocator")
        if self.prefix_reads not in ("per_request", "once", "coalesced") or self.align not in ("row", "none"):
            raise ValueError("prefix_reads is per_request or coalesced (once); align is row or none")
        if self.prefix_mode not in PREFIX_CACHE_MODES:
            raise ValueError(f"prefix_mode must be one of {PREFIX_CACHE_MODES}")
        if type(self.prefix_block_tokens) is not int or not (16 <= self.prefix_block_tokens <= 512):
            raise ValueError("prefix_block_tokens must be an integer in [16, 512]")
        if self.retain_kv not in RETAIN_KV_MODES:
            raise ValueError(f"retain_kv must be one of {RETAIN_KV_MODES}")
        if self.prefix_scope not in PREFIX_SCOPES:
            raise ValueError(f"prefix_scope must be one of {PREFIX_SCOPES}")
        if self.m5 not in M5_MODES + ("off",):
            raise ValueError(f"m5 must be one of {', '.join(M5_MODES + ('off',))}")
        if self.m5 == "suspend" and self.suspend_ns is None:
            raise ValueError("m5 suspend needs suspend_ns")
        if min(self.x, self.hot, self.hours, self.quantum_s, self.report_s) <= 0 or not 0 < self.share <= 1:
            raise ValueError("x, hot, hours, quantum and report interval must be positive and share in (0, 1]")
        if self.warmup_h < 0 or self.warmup_h >= self.hours:
            raise ValueError("The warm-up must be non-negative and shorter than the simulated time")
        if self.retention_s < 0 or not 0 <= self.rd_slack < 1:
            raise ValueError("retention_s must be >= 0 and rd_slack in [0, 1)")
        if self.low_watermark is not None and self.low_watermark < 1:
            raise ValueError("low_watermark must be at least 1 segment")
        if self.evict_watermark is not None and not (0.0 < self.evict_watermark < 1.0):
            raise ValueError("evict_watermark must be in (0, 1)")
        if self.compact_watermark is not None and not (0.0 < self.compact_watermark < 1.0):
            raise ValueError("compact_watermark must be in (0, 1)")
        if (self.evict_watermark is not None and self.compact_watermark is not None
                and self.evict_watermark > self.compact_watermark):
            raise ValueError("evict_watermark must be <= compact_watermark")
        if self.slots is not None and self.slots < 1:
            raise ValueError("slots must be positive")
        if self.policy == "layer_major" and self.refresh == "relocate":
            raise ValueError("layer_major regions are refreshed in place (replay, spec section 5.7)")
        if self.block_tokens is not None and self.block_tokens < 1:
            raise ValueError("block_tokens must be positive")
        if self.free_order != "fresh" and not self.free_order.startswith("shuffled:"):
            raise ValueError("free_order must be fresh or shuffled:<seed>")
        if self.free_order.startswith("shuffled:"):
            try:
                int(self.free_order[9:])
            except ValueError:
                raise ValueError(f"Invalid free_order {self.free_order!r}: use fresh or shuffled:<int>") from None
        if self.vllm_reuse not in ("fifo", "lifo"):
            raise ValueError("vllm_reuse must be fifo or lifo")
        if type(self.stacks) is not int or self.stacks < 1:
            raise ValueError("stacks must be a positive integer")
        if self.stack_policy not in STACK_POLICIES:
            raise ValueError(f"stack_policy must be one of {STACK_POLICIES}")
        if self.stack_assign not in STACK_ASSIGNMENTS:
            raise ValueError(f"stack_assign must be one of {STACK_ASSIGNMENTS}")
        if self.stack_hash_key not in STACK_HASH_KEYS:
            raise ValueError(f"stack_hash_key must be one of {STACK_HASH_KEYS}")
        if self.lifetime_bucket not in LIFETIME_BUCKETS:
            raise ValueError(f"lifetime_bucket must be one of {LIFETIME_BUCKETS}")
        if type(self.lifetime_bucket_count) is not int or self.lifetime_bucket_count < 2:
            raise ValueError("lifetime_bucket_count must be an integer >= 2")
        if self.lifetime_bucket_window_s <= 0:
            raise ValueError("lifetime_bucket_window_s must be positive")
        if self.lifetime_bucket == "output_len":
            bounds = tuple(self.lifetime_bucket_bounds)
            if not bounds or any(type(b) is not int or b < 1 for b in bounds) or list(bounds) != sorted(set(bounds)):
                raise ValueError("lifetime_bucket_bounds must be strictly increasing positive integers")
        if self.stack_policy is not None and self.stacks > 1 and self.policy in ("layer_major", "vllm_pool"):
            raise ValueError(
                f"Multi-stack simulation (stacks={self.stacks}, stack_policy={self.stack_policy!r}) "
                f"does not support policy={self.policy!r}; use packed, dedicated, or hbm_decode"
            )
