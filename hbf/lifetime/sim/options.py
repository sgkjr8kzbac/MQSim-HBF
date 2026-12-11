"""Options, constants, and exceptions for the segment-level lifetime event simulator."""
import math
from dataclasses import dataclass

from ...config_options import cli_option, comma_ints, validate_choices
from ...frontend.kv.policy import LIFETIME_BUCKETS, PREFIX_SCOPES, STACK_ASSIGNMENTS, STACK_POLICIES
from ...frontend.weights import validate_weight_options
from ..geometry import CAUSES, POLICIES
from ..interference import MODES as M5_MODES, WRITE_MODELS

SIM_POLICIES = POLICIES
WEAR = ("none", "dynamic", "ideal", "remap")
REFRESH = ("auto", "relocate", "replay")
VICTIMS = ("greedy", "cost_benefit")
STACK_HASH_KEYS = ("session", "prefix", "request")
PREFIX_CACHE_MODES = ("group", "block")
RETAIN_KV_MODES = ("none", "prompt", "all")
CAUSE = {cause: index for index, cause in enumerate(CAUSES)}
EPS = 1e-6
OPEN, FULL = 1, 2  # segment states (0: never written)
ACTIVE, IDLE = 1, 2  # entry states (0: unused)
PRIVATE, PREFIX, SESSION, WEIGHT = 0, 1, 2, 3  # entry kinds


class CapacityError(RuntimeError):
    """No free segment for a write or an admission (raise --capacity-gib or lower the load)."""


@dataclass(frozen=True)
class SimOptions:
    """Settings of one event simulation (CLI names in ``build_parser``)."""
    policy: str = cli_option("packed", flag="alloc", section="placement", choices=SIM_POLICIES,
                             help="KV allocation policy")
    x: float = cli_option(1e6, flag="rd_threshold", group="wear",
                          help="read-disturb thresholds in block reads, comma separated")
    hot: float = cli_option(1.0, flag="rd_hot", group="wear", type=float, help="persistent read skew")
    share: float = cli_option(1.0, flag="read_share", group="wear", type=float, cli_default=None,
                              help="pages read per stored page per step (default: dense 1 or calibration)")
    retention_s: float = cli_option(86400.0, flag="retention_h", group="wear", type=float, cli_default=lambda seconds: seconds / 3600,
                                    parse=lambda hours: hours * 3600 if hours else 0.0,
                                    help="retention refresh interval in hours (0 disables it)")
    prefix_reads: str = cli_option("per_request", group="wear", choices=("per_request", "once", "coalesced"),
                                   help="reads per sharing request, or once per step")
    prefix_mode: str = cli_option("group", group="wear", choices=PREFIX_CACHE_MODES,
                                  help="whole-group or hash-chain block prefix cache")
    prefix_block_tokens: int = cli_option(512, group="wear", type=int, help="prefix block size (16–512 tokens)")
    retain_kv: str = cli_option("all", group="wear", choices=RETAIN_KV_MODES, help="KV retained after completion")
    prefix_scope: str = cli_option("stack", group="wear", choices=PREFIX_SCOPES,
                                   help="per-stack copy or a global shared prefix")
    hours: float = cli_option(24.0, group="sim", type=float, cli_default=None,
                              help="simulated hours (required without --analytic)")
    warmup_h: float = cli_option(1.0, group="sim", type=float, help="warm-up hours excluded from rates")
    quantum_s: float = cli_option(1.0, group="sim", type=float, help="longest quantum in seconds")
    report_s: float = cli_option(60.0, group="sim", type=float, help="timeseries interval in simulated seconds")
    observe_hbm: bool = cli_option(False, group="sim", action="store_true", omit_default=True,
                                   help="report HBM capacity observations at scheduled decode steps")
    rd_slack: float = cli_option(0.01, group="sim", type=float,
                                help="shortest quantum as a share of the fastest read-disturb threshold")
    wear: str = cli_option("dynamic", group="sim", choices=WEAR, help="free-segment wear allocation")
    refresh: str = cli_option("auto", group="sim", choices=REFRESH, help="relocate live pages or replay in place")
    refresh_idle: str = cli_option("relocate", group="sim", choices=("relocate", "evict"),
                                   help="action for idle entries in a refreshed segment")
    reclaim: str = cli_option("evict", group="sim", choices=("evict", "compact"),
                              help="reclaim copies active pages; compact also copies idle entries")
    victim: str = cli_option("greedy", group="sim", choices=VICTIMS, help="reclaim victim selection")
    prefill: str = cli_option("disaggregated", group="sim", choices=("disaggregated", "colocated"),
                              help="prefill resource")
    prefill_rate: float | None = cli_option(None, group="sim", type=float, omit_default=True,
                                           help="explicit colocated prefill rate in tokens/s")
    prefill_write_model: str = cli_option("average", group="sim", choices=WRITE_MODELS, omit_default=True,
                                          help="M5 average-rate or timed-arrival prefill writes")
    prefill_transfer_gb_s: float | None = cli_option(None, group="sim", type=float, omit_default=True,
                                                     help="KV transfer GB/s for disaggregated timed prefill")
    pre_open: bool = cli_option(False, group="sim", action="store_true",
                                help="idealized ablation: assume non-replay erases are hidden off the M5 "
                                     "critical path; idle-window scheduling is not verified")
    separate_prefix: bool = cli_option(False, group="sim", action="store_true",
                                       help="use a separate shared-prefix write frontier")
    lifetime_bucket: str = cli_option("none", group="sim", choices=LIFETIME_BUCKETS,
                                       help="how to group request lifetimes into write frontiers")
    lifetime_bucket_count: int = cli_option(4, group="sim", type=int, help="start-time frontier ring size")
    lifetime_bucket_window_s: float = cli_option(10.0, group="sim", type=float, help="start-time window size in seconds")
    lifetime_bucket_bounds: tuple = cli_option((64, 256, 1024), group="sim", parse=comma_ints,
                                               help="comma-separated output-token bucket thresholds")
    low_watermark: int | None = cli_option(None, group="sim", type=int, help="minimum free segments per partition")
    admission_cap: bool = cli_option(False, group="sim", action="store_true",
                                     help="queue admissions exceeding capacity minus the reserve")
    evict_watermark: float | None = cli_option(None, group="sim", type=float, help="idle-prefix eviction occupancy threshold")
    compact_watermark: float | None = cli_option(None, group="sim", type=float, help="live-page compaction occupancy threshold")
    align: str = cli_option("row", group="sim", section="placement", choices=("row", "none"),
                            help="write alignment for new packed entries")
    slots: int | None = cli_option(None, group="sim", type=int, help="maximum admitted requests")
    stagger: bool = cli_option(True, flag="no_stagger", group="sim", cli_default=False, action="store_true",
                               parse=lambda disabled: not disabled, help="start closed-loop requests together")
    stacks: int = cli_option(1, group="device", section="device", type=int, aliases=("placement.stacks",),
                             help="HBF stacks sharing the GPU's requests")
    stack_policy: str | None = cli_option(None, group="device", section="device", cli_default="none",
                                         choices=("none", *STACK_POLICIES),
                                         parse=lambda policy: None if policy == "none" else policy,
                                         help="legacy single-stack share, per-request, or striped")
    stack_assign: str = cli_option("least_loaded", group="device", section="device", choices=STACK_ASSIGNMENTS,
                                   help="per-request stack selection")
    stack_hash_key: str = cli_option("session", group="device", section="device", choices=STACK_HASH_KEYS,
                                     help="hash by session with request fallback, prefix, or request")
    m5: str = cli_option("gaps", group="system", choices=(*M5_MODES, "off"), help="write/erase interference model")
    t_prog: float = cli_option(100000.0, flag="program_ns", group="device", section="device", type=float,
                                cli_default=None, help="NAND page program time in ns")
    t_bers: float = cli_option(1000000.0, flag="erase_ns", group="device", section="device", type=float,
                                cli_default=None, help="NAND block erase time in ns")
    suspend_ns: float | None = cli_option(None, group="system", type=float, help="suspend latency in ns")
    block_unit: str = cli_option("die", group="system", choices=("die", "bank"), help="M5 blocking unit")
    pe_limits: tuple = cli_option((1e4, 1e5, 1e6), flag="pe_limit", group="wear", cli_default=lambda values: ",".join(map(str, values)),
                                  help="P/E limits, comma separated")
    block_tokens: int | None = cli_option(None, group="sim", section="placement", type=int,
                                          help="tokens per vLLM block")
    free_order: str = cli_option("fresh", group="sim", section="placement",
                                 help="initial vLLM free queue, fresh or shuffled:<seed>")
    vllm_reuse: str = cli_option("fifo", group="sim", choices=("fifo", "lifo"), help="freed vLLM block reuse order")
    # Weight CLI options are defined once on hbf.frontend.weights.WeightOptions.
    weights: str = "hbm"
    weight_hbf_frac: float | None = None
    weight_hbf_layers: int | None = None

    def __post_init__(self):
        validate_choices(self)
        validate_weight_options(
            self.weights,
            weight_hbf_frac=self.weight_hbf_frac,
            weight_hbf_layers=self.weight_hbf_layers,
        )
        bw = self.prefill_transfer_gb_s
        if bw is not None and (not math.isfinite(bw) or bw <= 0):
            raise ValueError("prefill_transfer_gb_s must be finite and positive")
        if self.prefill_write_model == "arrival" and self.prefill == "disaggregated" and bw is None:
            raise ValueError("disaggregated arrival prefill needs prefill_transfer_gb_s")
        if type(self.prefix_block_tokens) is not int or not (16 <= self.prefix_block_tokens <= 512):
            raise ValueError("prefix_block_tokens must be an integer in [16, 512]")
        if self.m5 == "suspend" and self.suspend_ns is None:
            raise ValueError("m5 suspend needs suspend_ns")
        bad = [f"{name} = {value}" for name, value in (
            ("x (--rd-threshold)", self.x), ("hot (--rd-hot)", self.hot), ("hours (--hours)", self.hours),
            ("quantum_s (--quantum-s)", self.quantum_s), ("report_s (--report-s)", self.report_s)) if value <= 0]
        if not 0 < self.share <= 1:
            bad.append(f"share (--read-share) = {self.share}")
        if bad:
            raise ValueError("x, hot, hours, quantum and report interval must be positive and share in (0, 1]: "
                             + ", ".join(bad))
        if self.warmup_h < 0 or self.warmup_h >= self.hours:
            raise ValueError("warmup_h (--warmup-h) must be non-negative and shorter than the simulated time")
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
        if self.block_tokens is not None and self.block_tokens < 1:
            raise ValueError("block_tokens (--block-tokens) must be positive")
        if self.free_order != "fresh" and not self.free_order.startswith("shuffled:"):
            raise ValueError("free_order (--free-order) must be fresh or shuffled:<seed>")
        if self.free_order.startswith("shuffled:"):
            try:
                int(self.free_order[9:])
            except ValueError:
                raise ValueError(f"Invalid --free-order {self.free_order!r}: use fresh or shuffled:<int>") from None
        if type(self.stacks) is not int or self.stacks < 1:
            raise ValueError("stacks must be a positive integer")
        if type(self.lifetime_bucket_count) is not int or self.lifetime_bucket_count < 2:
            raise ValueError("lifetime_bucket_count must be an integer >= 2")
        if self.lifetime_bucket_window_s <= 0:
            raise ValueError("lifetime_bucket_window_s must be positive")
        if self.lifetime_bucket == "output_len":
            bounds = tuple(self.lifetime_bucket_bounds)
            if not bounds or any(type(b) is not int or b < 1 for b in bounds) or list(bounds) != sorted(set(bounds)):
                raise ValueError("lifetime_bucket_bounds must be strictly increasing positive integers")
        if self.stack_policy is not None and self.stacks > 1 and self.policy == "vllm_pool":
            raise ValueError(
                f"Multi-stack simulation (stacks={self.stacks}, stack_policy={self.stack_policy!r}) "
                f"does not support policy={self.policy!r}; use packed, dedicated, or hbm_decode"
            )
