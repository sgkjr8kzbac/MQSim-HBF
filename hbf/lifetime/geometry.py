"""KV cache geometry, HBF device parameters, and endurance helper formulas."""
import math
from copy import copy
from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np

from ..frontend.pages import BURST_BYTES

GIB = 2 ** 30
DAY = 86400.0
CAUSES = ("prefill", "decode", "refresh_rd", "refresh_ret", "compaction", "replay", "wave", "padding")
POLICIES = ("packed", "dedicated", "hbm_decode", "vllm_pool")
PARTITIONS = {"none": 1024, "channel": 64, "die": 16}  # banks per partition (spec section 4.6 Figure 4)
F1 = {"layer_ns": 4000.0, "round_ns": 4406.0}  # design-B F1 fit: ocp, HBF command model, tR = 4,096 ns
HBF_FLAGS = ["--topology", "ocp", "--read-plane-ns", "0", "--coalesce-ns", "1", "--cache-read"]


def validate_lifetime_policy(geometry, policy):
    """Reject combinations whose read timing and page lifetimes are incompatible."""
    if policy == "hbm_decode" and getattr(geometry, "has_hbf_sliding_window", False):
        raise ValueError("hbm_decode does not support sliding windows on HBF: "
                         "its clock reads the original prompt while the window retires HBF pages. "
                         "Use a sliding window on HBM or select another allocation policy.")


@lru_cache(maxsize=128)
def _burst_profile(tpp, token_bytes, useful_token_bytes):
    """Cumulative union of burst chunks and overlap at each token boundary."""
    starts = np.arange(tpp) * token_bytes // BURST_BYTES
    ends = -(-(np.arange(tpp) * token_bytes + useful_token_bytes) // BURST_BYTES)
    previous = np.r_[0, ends[:-1]]
    counts = np.r_[0, np.cumsum(ends - np.maximum(starts, previous))]
    overlap = np.r_[np.maximum(0, previous - starts), 0]
    return counts, overlap


def _page_bursts(lo, hi, tpp, token_bytes, useful_token_bytes):
    counts, overlap = _burst_profile(tpp, token_bytes, useful_token_bytes)
    lo, hi = np.clip(lo, 0, tpp), np.clip(hi, 0, tpp)
    return np.where(hi > lo, counts[hi] - counts[lo] + overlap[lo], 0)


def row_burst_bytes(tokens, tpp, token_bytes, useful_token_bytes=None):
    """Host bursts per page, covering each token's payload within its row stride."""
    full, rem = np.divmod(tokens, tpp)
    if useful_token_bytes is not None and useful_token_bytes < token_bytes:
        counts, _ = _burst_profile(tpp, token_bytes, useful_token_bytes)
        return (full * counts[tpp] + counts[rem]) * BURST_BYTES
    bursts_per_page = -(-(tpp * token_bytes) // BURST_BYTES)
    return (full * bursts_per_page - (-(rem * token_bytes) // BURST_BYTES)) * BURST_BYTES


def oldest_full_page(lo, hi, tpp):
    """First of the full pages stored at the window's high edge.

    The full-page count is floor((hi - lo) / tpp), as at admission. Using
    floor(lo / tpp) can retire a partial page that was never written.
    """
    return hi // tpp - (hi - lo) // tpp


def live_shared_pages(ctx, first, end, bounds, tpp, sliding):
    """Full pages of a cached extent still needed at ctx, using the same cuts as written_pages."""
    first_lo, first_hi = bounds(first)
    end_lo, end_hi = bounds(end)
    admitted = (end_hi - end_lo) // tpp
    if not sliding:
        return admitted - (first_hi - first_lo) // tpp
    # A group writes its initial window. Later hash blocks append pages at the high edge.
    written = np.where(np.asarray(first) == 0, admitted, end_hi // tpp - first_hi // tpp)
    lo, hi = bounds(ctx)
    return np.maximum(0, np.minimum(written, end_hi // tpp - oldest_full_page(lo, hi, tpp)))


def shared_read_load(lo, hi, stored_lo, stored_hi, first, tpp, token_bytes, useful_token_bytes=None):
    """Media pages and host burst bytes read from the completed pages of a shared extent."""
    start_page = np.maximum(np.maximum(stored_lo // tpp, first // tpp), lo // tpp)
    stop_page = np.minimum(stored_hi // tpp, -(-hi // tpp))
    pages = np.where(hi > lo, np.maximum(0, stop_page - start_page), 0)
    # A window can begin or end inside a shared page. Match the host's burst
    # granularity at each edge while leaving the media count at whole pages.
    first_offset = np.maximum(0, lo - start_page * tpp)
    last_limit = np.minimum(tpp, hi - (stop_page - 1) * tpp)
    if useful_token_bytes is not None and useful_token_bytes < token_bytes:
        def chunks(start, stop):
            return _page_bursts(start, stop, tpp, token_bytes, useful_token_bytes)
        bursts = np.where(pages == 1, chunks(first_offset, last_limit),
                          chunks(first_offset, tpp) + (pages - 2) * chunks(0, tpp) + chunks(0, last_limit))
        return pages, np.where(pages > 0, bursts * BURST_BYTES, 0)
    first_skipped = first_offset * token_bytes // BURST_BYTES
    last_used = -(-(last_limit * token_bytes) // BURST_BYTES)
    bursts_per_page = -(-(tpp * token_bytes) // BURST_BYTES)
    bursts = (pages - 1) * bursts_per_page + last_used - first_skipped
    return pages, np.where(pages > 0, bursts * BURST_BYTES, 0)


def union_interval_lengths(intervals):
    """Total union length across a list of ``(lo, hi)`` int64 arrays (elementwise over requests)."""
    if not intervals:
        return None
    if len(intervals) == 1:
        return intervals[0][1] - intervals[0][0]
    if len(intervals) == 2:
        (lo0, hi0), (lo1, hi1) = intervals
        overlap = np.maximum(0, np.minimum(hi0, hi1) - np.maximum(lo0, lo1))
        return hi0 - lo0 + hi1 - lo1 - overlap
    # A gap exists only when the kth end precedes the (k + 1)th start.
    starts = np.sort([lo for lo, _ in intervals], axis=0)
    ends = np.sort([hi for _, hi in intervals], axis=0)
    gaps = np.maximum(0, starts[1:] - ends[:-1])
    return ends[-1] - starts[0] - gaps.sum(axis=0)


class Geometry:
    """Stored KV of one request: pages per context length, per-layer read demand.

    ``stored_pages`` counts full pages only (a partial last page stays in HBM staging);
    ``read_pages`` counts every page a dense step senses (ceil), as phase A does.
    """

    def __init__(self, layers, heads, tensors, page_bytes=4096):
        self.layers, self.heads, self.page_bytes = layers, heads, page_bytes
        self.tensors = tuple(tensors)
        self.hbf = tuple(spec for spec in self.tensors if spec.tier == "hbf")
        self.hbm = tuple(spec for spec in self.tensors if spec.tier == "hbm")
        self.has_hbf_sliding_window = any(self._slides(spec.window) for spec in self.hbf)
        if not self.hbf:
            raise ValueError("At least one tensor must be stored on HBF")
        self.tpp = tuple(page_bytes // spec.token_bytes for spec in self.hbf)
        if 0 in self.tpp:
            raise ValueError("A token row must fit in one page")
        self.data = tuple(spec for spec in self.tensors if spec.role == "data")

    @property
    def token_bytes(self):
        """KV bytes per token of all layers and heads (all tiers)."""
        return self.layers * self.heads * sum(spec.token_bytes for spec in self.tensors)

    @property
    def hbf_token_bytes(self):
        return self.layers * self.heads * sum(spec.token_bytes for spec in self.hbf)

    @staticmethod
    def _slides(window):
        return window is not None and window[0] is not None and window[0] < 0

    @staticmethod
    def window(spec, ctx):
        ctx = np.asarray(ctx, dtype=np.int64)
        if spec.window is None:
            hi = np.maximum(ctx, 0)
            return np.zeros_like(hi), hi
        lo, hi = spec.window
        lo = np.zeros_like(ctx) if lo is None else (ctx + lo if lo < 0 else np.full_like(ctx, lo))
        hi = ctx.copy() if hi is None else (ctx + hi if hi < 0 else np.full_like(ctx, hi))
        lo = np.clip(lo, 0, ctx)
        return lo, np.clip(hi, lo, ctx)

    def _tokens(self, spec, ctx):
        if spec.window is None:
            return np.maximum(ctx, 0)
        lo, hi = self.window(spec, ctx)
        return hi - lo

    def stored_pages(self, ctx):
        """Full HBF pages of a request with ``ctx`` tokens (all layers and heads)."""
        ctx = np.asarray(ctx, dtype=np.int64)
        total = np.zeros_like(ctx)
        for spec, tpp in zip(self.hbf, self.tpp):
            total += self._tokens(spec, ctx) // tpp
        return self.layers * self.heads * total

    @staticmethod
    def _raw_bounds(spec, ctx):
        return Geometry._window_bounds(spec.window, ctx)

    @staticmethod
    def _window_bounds(window, ctx):
        ctx = np.asarray(ctx, dtype=np.int64)
        upper = np.maximum(ctx, 0)
        if window is None:
            return np.zeros_like(upper), upper
        lo_s, hi_s = window
        lo = np.zeros_like(ctx) if lo_s is None else (ctx + lo_s if lo_s < 0 else np.full_like(ctx, lo_s))
        hi = ctx.copy() if hi_s is None else (ctx + hi_s if hi_s < 0 else np.full_like(ctx, hi_s))
        lo = np.clip(lo, 0, upper)
        hi = np.clip(hi, 0, upper)
        return np.minimum(lo, hi), hi

    def written_pages(self, c0, c1):
        """Full HBF pages written as context grows from ``c0`` to ``c1`` (``c1 >= c0``).

        For non-sliding windows (``lo is None`` or ``lo >= 0``) this equals
        ``stored_pages(c1) - stored_pages(c0)``. For sliding windows (``lo < 0``) admission
        (``c0 <= 0``) writes ``(hi(c1) - lo(c1)) // tpp`` while decode (``c0 > 0``) writes every
        page entering ``hi`` even though ``stored_pages`` stays constant.
        """
        c0 = np.asarray(c0, dtype=np.int64)
        c1 = np.asarray(c1, dtype=np.int64)
        total = np.zeros(np.broadcast_shapes(c0.shape, c1.shape), dtype=np.int64)
        for spec, tpp in zip(self.hbf, self.tpp):
            if self._slides(spec.window):
                _, hi0 = self._raw_bounds(spec, c0)
                lo1, hi1 = self._raw_bounds(spec, c1)
                admit = (hi1 - lo1) // tpp
                grow = np.maximum(0, hi1 // tpp - hi0 // tpp)
                total += np.where(c0 <= 0, admit, grow)
            else:
                total += np.maximum(0, self._tokens(spec, c1) // tpp - self._tokens(spec, c0) // tpp)
        return self.layers * self.heads * total

    def dead_pages(self, c0, c1):
        """Full HBF pages that die (slide out of window) as context grows from ``c0`` to ``c1``."""
        c0 = np.asarray(c0, dtype=np.int64)
        c1 = np.asarray(c1, dtype=np.int64)
        total = np.zeros(np.broadcast_shapes(c0.shape, c1.shape), dtype=np.int64)
        for spec, tpp in zip(self.hbf, self.tpp):
            if self._slides(spec.window):
                lo0, hi0 = self._raw_bounds(spec, c0)
                lo1, hi1 = self._raw_bounds(spec, c1)
                died = np.maximum(0, oldest_full_page(lo1, hi1, tpp) - oldest_full_page(lo0, hi0, tpp))
                total += np.where(c0 <= 0, 0, died)
        return self.layers * self.heads * total

    def live_prefix_pages(self, ctx, first, end):
        """Physical pages shared by this reader and a group or block prefix."""
        total = 0
        for spec, tpp in zip(self.hbf, self.tpp):
            bounds = partial(self._raw_bounds, spec)
            total = total + live_shared_pages(ctx, first, end, bounds, tpp, self._slides(spec.window))
        return self.layers * self.heads * total

    def per_request_row_pages(self, ctx, role_share=None):
        """Pages one layer senses per step (ceil) for each request in ``ctx``, scaled per role."""
        ctx = np.asarray(ctx, dtype=np.int64)
        total = np.zeros(len(ctx), dtype=float)
        for spec, tpp in zip(self.hbf, self.tpp):
            tokens = self._tokens(spec, ctx)
            share = 1.0 if role_share is None else role_share.get(spec.role, 1.0)
            total += (-(-tokens // tpp)) * share
        return self.heads * total

    def row_pages(self, ctx, role_share=None):
        """Pages one layer senses per step (ceil), summed over requests, scaled per role."""
        return float(self.per_request_row_pages(ctx, role_share).sum())

    def per_request_burst_bytes(self, ctx):
        """Host bytes by layer and request, with one representative row for uniform layers."""
        return (self.heads * sum(row_burst_bytes(self._tokens(spec, ctx), tpp, spec.token_bytes, spec.useful_token_bytes)
                                 for spec, tpp in zip(self.hbf, self.tpp)))[None, :]

    def shared_prefix_read_load(self, ctx, first, end):
        """Sensed pages and host burst bytes by shared extent, with one uniform layer row."""
        pages = np.zeros(len(ctx), dtype=float)
        bursts = np.zeros_like(pages)
        for spec, tpp in zip(self.hbf, self.tpp):
            lo, hi = self.window(spec, ctx)
            stored_lo, stored_hi = self.window(spec, end)
            start = first
            if self._slides(spec.window):
                live = live_shared_pages(ctx, first, end, partial(self._raw_bounds, spec), tpp, True)
                start = stored_hi - live * tpp
            sensed, wire = shared_read_load(lo, hi, stored_lo, stored_hi, start, tpp, spec.token_bytes,
                                            spec.useful_token_bytes)
            pages += self.heads * sensed
            bursts += self.heads * wire
        return pages[None, :], bursts[None, :]

    def hbm_bytes(self, ctx, *, hbm_tokens=None):
        """HBM KV per request. For hbm_decode, ctx is the prompt and hbm_tokens the generated tail."""
        ctx = np.asarray(ctx, dtype=np.int64)
        current = ctx if hbm_tokens is None else ctx + np.asarray(hbm_tokens, dtype=np.int64)
        total = np.zeros_like(current)
        for spec in self.hbm:
            total += self._tokens(spec, current) * spec.token_bytes
        if hbm_tokens is not None:
            for spec in self.hbf:
                total += (self._tokens(spec, current) - self._tokens(spec, ctx)) * spec.token_bytes
        return self.layers * self.heads * total

    def partial_pages(self):
        """Pages of HBM staging per running request: one partial page per (layer, head, HBF tensor)."""
        return self.layers * self.heads * len(self.hbf)

    def hbf_tail_bytes(self, ctx):
        """Unprogrammed KV at the end of each HBF tensor."""
        return self.layers * self.heads * sum(
            int(self._tokens(spec, ctx)) % tpp * spec.token_bytes
            for spec, tpp in zip(self.hbf, self.tpp)
        )

    def prefill_hbm_bytes(self, ctx):
        return self.hbf_tail_bytes(ctx) + int(self.hbm_bytes(ctx))

    def demand(self, ctx, hbm_tokens=None):
        """Per-layer demand of one dense step over requests with ``ctx`` tokens (phase A columns)."""
        ctx = np.asarray(ctx, dtype=np.int64)
        current = ctx if hbm_tokens is None else ctx + np.asarray(hbm_tokens, dtype=np.int64)
        burst = hbm = elements = hbf_elements = dequant = 0.0
        for spec in self.tensors:
            tokens = self._tokens(spec, current)
            logical = float(np.sum(tokens))
            if spec.tier == "hbf":
                # The original HBF rows stay on flash. Only growth within this tensor's
                # window contributes new HBM rows, even if other tensors keep growing.
                stored = tokens if hbm_tokens is None else self._tokens(spec, ctx)
                on_flash = float(np.sum(stored))
                tpp = self.page_bytes // spec.token_bytes
                burst += float(np.sum(row_burst_bytes(stored, tpp, spec.token_bytes, spec.useful_token_bytes)))
                hbm += (logical - on_flash) * spec.token_bytes
                if spec.role == "data":
                    hbf_elements += on_flash * spec.logical
            else:
                hbm += logical * spec.token_bytes
            if spec.attended_dims:
                elements += logical * spec.attended_dims
            if spec.dequant_ops:
                dequant += logical * spec.logical * spec.dequant_ops
        windows = [self.window(spec, current) for spec in self.data]
        attended = float(np.sum(union_interval_lengths(windows))) if windows else 0.0
        h = self.heads
        return {"burst_bytes": h * burst, "hbm_bytes": h * hbm, "attended_tokens": h * attended,
                "attended_elements": h * elements, "hbf_elements": h * hbf_elements, "dequant_ops": h * dequant}


class GroupedGeometry:
    """Lifetime demand for grouped KV with generated HBF-format rows resident in HBM."""

    def __init__(self, geometry):
        self._geometry = geometry

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_geometry"), name)

    @staticmethod
    def _entry_tokens(entry, ctx):
        lo, hi = Geometry._window_bounds(entry.spec.window, ctx)
        if entry.group_window is not None:
            group_lo, group_hi = Geometry._window_bounds(entry.group_window, ctx)
            lo, hi = max(lo, group_lo), min(hi, group_hi)
        return max(0, hi - lo)

    def hbf_tail_bytes(self, ctx):
        return sum(len(e.stored_layers) * e.heads * (self._entry_tokens(e, ctx) % e.tpp) * e.spec.token_bytes
                   for e in self._geometry._hbf_entries)

    def prefill_hbm_bytes(self, ctx):
        resident = sum(len(e.stored_layers) * e.heads * self._entry_tokens(e, ctx) * e.spec.token_bytes
                       for e in self._geometry._hbm_entries)
        return self.hbf_tail_bytes(ctx) + resident

    def demand(self, ctx, hbm_tokens=None):
        layers = self.layer_demand(ctx, hbm_tokens)
        keys = dict.fromkeys(key for row in layers for key in row)
        return {key: sum(row.get(key, 0.0) for row in layers) / self.layers for key in keys}


def lifetime_geometry(geometry, clock):
    """Adapt grouped geometries supplied directly to lifetime entry points."""
    if not isinstance(geometry, GroupedGeometry) and hasattr(geometry, "_hbf_entries"):
        grouped = GroupedGeometry(geometry)
        if getattr(clock, "geometry", None) is geometry:
            clock = copy(clock)
            clock.geometry = grouped
            if hasattr(clock, "cache"):
                clock.cache = {}
        return grouped, clock
    return geometry, clock


def geometry_for(model, kv_format=None, page_bytes=4096, *, kv_spec=None, context=32768, local_tier="hbm"):
    if kv_spec is None and not model.layer_pattern and model.attention == "gqa":
        from ..frontend.kv.formats import parse_format
        fmt = parse_format(kv_format or "bf16", model.head_dim, model.q_heads // model.kv_heads)
        return Geometry(model.layers, model.kv_heads, fmt.tensors, page_bytes), fmt
    from ..registry import REGISTRY
    hook = REGISTRY.get_hook("kvspec", required=True)
    grouped, fmt = hook.geometry_for(model, kv_format, page_bytes, kv_spec=kv_spec, context=context,
                                     local_tier=local_tier)
    return lifetime_geometry(grouped, None)[0], fmt



@dataclass(frozen=True)
class Device:
    """One HBF stack for the endurance model. Capacity is independent of pages per block.

    When ``banks`` is omitted, bank/die/channel geometry is resolved from ``topology``
    (default ``"ocp"``: 1,024 banks = 16 host channels x 4 dies x 16 banks/die).
    Passing an explicit ``banks`` with the default ``topology="ocp"`` is permitted for
    scaled-down unit tests; passing a non-default ``topology`` together with a
    conflicting ``banks`` raises ``ValueError``.
    """
    banks: int | None = None
    pages_per_block: int = 256
    page_bytes: int = 4096  # spec section 4.1
    capacity_gib: float = 512.0  # spec Table 3: 512 GiB per stack
    partition: str = "none"
    dies: int | None = None
    banks_per_die: int | None = None
    host_channels: int | None = None
    topology: str = "ocp"

    def __post_init__(self):
        if self.banks is None or self.topology != "ocp":
            from ..device.config import load
            preset = load(self.topology)
            if self.banks is None:
                object.__setattr__(self, "banks", preset.units)
            elif (self.banks != preset.units and self.dies is None
                  and self.banks_per_die is None and self.host_channels is None):
                raise ValueError(
                    f"banks={self.banks} conflicts with topology {self.topology!r} "
                    f"({preset.units} banks); omit banks or pass explicit dies/banks_per_die"
                )
            if self.banks == preset.units:
                if self.dies is None and self.banks_per_die is None:
                    object.__setattr__(self, "dies", preset.hbf_dies)
                    object.__setattr__(self, "banks_per_die", preset.banks_per_die)
                if self.host_channels is None:
                    object.__setattr__(self, "host_channels", preset.host_channels)
        if self.partition not in PARTITIONS:
            raise ValueError(f"partition must be one of {', '.join(PARTITIONS)}")
        if min(self.banks, self.pages_per_block, self.page_bytes) < 1 or self.capacity_gib <= 0:
            raise ValueError("banks, pages per block, page bytes and capacity must be positive")
        if self.dies is not None and (type(self.dies) is not int or self.dies < 1 or self.banks % self.dies):
            raise ValueError("dies must be a positive divisor of banks")
        if self.banks_per_die is not None and (type(self.banks_per_die) is not int or self.banks_per_die < 1
                                               or self.banks % self.banks_per_die):
            raise ValueError("banks_per_die must be a positive divisor of banks")
        if self.dies is not None and self.banks_per_die is not None and self.dies * self.banks_per_die != self.banks:
            raise ValueError("dies * banks_per_die must equal banks")
        if self.host_channels is not None and (type(self.host_channels) is not int or self.host_channels < 1
                                               or self.banks % self.host_channels):
            raise ValueError("host_channels must be a positive divisor of banks")
        if self.dies is None and self.banks_per_die is None and self.host_channels is None:
            if self.banks % PARTITIONS[self.partition] and self.partition != "none":
                raise ValueError("banks must be a multiple of the partition size")

    @classmethod
    def from_config(cls, cfg, *, pages_per_block=None, capacity_gib=512.0, partition="none", topology=None):
        """Construct a lifetime ``Device`` whose bank/die/channel geometry matches ``cfg``."""
        from ..device.config import topology_name
        return cls(
            banks=cfg.units,
            pages_per_block=cfg.pages_per_block if pages_per_block is None else pages_per_block,
            page_bytes=cfg.page_bytes,
            capacity_gib=capacity_gib,
            partition=partition,
            dies=cfg.hbf_dies,
            banks_per_die=cfg.banks_per_die,
            host_channels=cfg.host_channels,
            topology=topology or topology_name(cfg),
        )

    @property
    def effective_banks_per_die(self):
        if self.banks_per_die is not None:
            return self.banks_per_die
        if self.dies is not None:
            return self.banks // self.dies
        return 16 if self.banks % 16 == 0 else 1

    @property
    def effective_dies(self):
        if self.dies is not None:
            return self.dies
        return self.banks // self.effective_banks_per_die

    @property
    def effective_host_channels(self):
        if self.host_channels is not None:
            return self.host_channels
        cand = min(16, self.effective_dies)
        return cand if self.banks % cand == 0 else 1

    @property
    def capacity_pages(self):
        return int(self.capacity_gib * GIB // self.page_bytes)

    @property
    def segment_banks(self):
        if self.partition == "none":
            return self.banks
        if self.partition == "channel":
            return self.banks // self.effective_host_channels
        return self.effective_banks_per_die

    @property
    def parts(self):
        return self.banks // self.segment_banks

    @property
    def segment_pages(self):
        return self.segment_banks * self.pages_per_block


def resolve_prefill_tok_s(model, gpu, tokens, *, prefill_rate=None, timing="roofline",
                          aic_framework=None, aic_version=None, aic_tables_dir=None, kv_format="bf16"):
    """Prefill throughput (tok/s): explicit ``prefill_rate``, AIC lookup (``timing='aic'``), or roofline."""
    if prefill_rate is not None:
        rate = prefill_rate(tokens) if callable(prefill_rate) else prefill_rate
        if rate <= 0:
            raise ValueError("prefill_rate must be positive")
        return float(rate)
    from ..registry import REGISTRY
    if timing == "aic":
        fn = REGISTRY.get_prefill_rate("gpu_aic", required=True)
        return fn(
            model, gpu, tokens,
            framework=aic_framework, version=aic_version, tables_dir=aic_tables_dir, kv_format=kv_format,
        )
    fn = REGISTRY.get_prefill_rate("gpu_roofline", required=True)
    return fn(model, gpu, tokens)


def threshold_steps(x, ppb, share=1.0, hot=1.0):
    """Decode steps until a block of fully read KV reaches X reads: X / (ppb x share x hot)."""
    return x / (ppb * share * hot)


def erase_amp(pages, segment_pages):
    """Erase amplification of entries that own whole segments: ceil(P / P_seg) P_seg / P."""
    return math.ceil(pages / segment_pages - 1e-9) * segment_pages / pages if pages > 0 else 1.0


def sci(value):
    """Compact label of a limit or threshold: 1e5, 3e3, 1.5e6; plain below 1,000."""
    if value < 1000:
        return f"{value:g}"
    exponent = math.floor(math.log10(value) + 1e-12)
    return f"{value / 10 ** exponent:g}e{exponent}"

