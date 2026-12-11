"""Resident model weights on HBF: placement split and FLINT-style deterministic striping (R14)."""
from dataclasses import dataclass, replace
import math

import numpy as np

from ..config_options import cli_option
from ..device.address import join_stacks, split_stacks
from .addrtrace import AddressTrace, LayerChunk, page_chunk
from .pages import UNATTRIBUTED_REQUEST

WEIGHT_MODES = ("hbm", "hbf", "split")


@dataclass(frozen=True)
class WeightOptions:
    """Shared CLI and config option definitions for resident HBF model weights."""
    weights: str = cli_option(
        "hbm", section="ext.system", choices=WEIGHT_MODES,
        aliases=("kv.weights", "placement.weights"),
        help="model weight placement: hbm (default), hbf, or split",
    )
    weight_hbf_frac: float | None = cli_option(
        None, section="ext.system", type=float, omit_default=True,
        aliases=("kv.weight_hbf_frac", "placement.weight_hbf_frac"),
        help="fraction of weights placed on HBF when --weights split (0 < f < 1)",
    )
    weight_hbf_layers: int | None = cli_option(
        None, section="ext.system", type=int, omit_default=True,
        aliases=("kv.weight_hbf_layers", "placement.weight_hbf_layers"),
        help="number of layers placed on HBF when --weights split",
    )


@dataclass(frozen=True)
class WeightSplit:
    """Resolved per-layer and embedding/LM-head weight split between HBM and HBF."""

    mode: str
    layer_hbf_frac: tuple[float, ...]
    lm_head_hbf_frac: float
    embed_hbf_frac: float
    layer_hbf_pre_bytes: tuple[float, ...]
    layer_hbf_post_bytes: tuple[float, ...]
    layer_hbm_pre_bytes: tuple[float, ...]
    layer_hbm_post_bytes: tuple[float, ...]
    layer_hbf_bytes: tuple[float, ...]
    lm_head_hbf_bytes: float
    lm_head_hbm_bytes: float
    total_hbf_bytes: float
    total_hbm_bytes: float
    hbf_frac: float
    hbm_frac: float
    decode_hbf_bytes: float

    @property
    def has_hbf_weights(self) -> bool:
        return self.total_hbf_bytes > 0.0


def validate_weight_options(weights: str = "hbm", *, weight_hbf_frac: float | None = None,
                            weight_hbf_layers: int | None = None) -> None:
    """Validate ``weights`` mode and split parameters independently of a model."""
    if weights not in WEIGHT_MODES:
        raise ValueError(f"weights must be one of {', '.join(WEIGHT_MODES)}, got {weights!r}")
    if weight_hbf_frac is not None:
        if (type(weight_hbf_frac) not in (int, float)
                or not math.isfinite(weight_hbf_frac)
                or not (0.0 < float(weight_hbf_frac) < 1.0)):
            raise ValueError(f"weight_hbf_frac must be a finite number in (0, 1), got {weight_hbf_frac!r}")
    if weight_hbf_layers is not None:
        if type(weight_hbf_layers) is not int or weight_hbf_layers < 1:
            raise ValueError(f"weight_hbf_layers must be a positive integer, got {weight_hbf_layers!r}")
    if weights != "split":
        if weight_hbf_frac is not None or weight_hbf_layers is not None:
            raise ValueError(
                f"weight_hbf_frac / weight_hbf_layers require weights='split', got weights={weights!r}"
            )
    elif weight_hbf_frac is not None and weight_hbf_layers is not None:
        raise ValueError("Specify at most one of weight_hbf_frac or weight_hbf_layers for weights='split'")


def resolve_weight_split(model, weights: str = "hbm", *, weight_hbf_frac: float | None = None,
                         weight_hbf_layers: int | None = None) -> WeightSplit:
    """Resolve HBM vs HBF byte placement for every layer and embedding/LM head of ``model``."""
    validate_weight_options(weights, weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers)
    if weights != "hbm" and getattr(model, "experts", 0) > 0:
        raise ValueError(
            f"Weights on HBF (weights={weights!r}) currently support dense models only; "
            f"MoE model {model.name!r} requires routed-expert distribution (deferred per R14.7)"
        )
    layers = model.layers
    wb = model.weight_bytes
    total_model_bytes = float(model.weights_bytes)
    pre_all = tuple(float(model.layer_pre_params(l)) * wb for l in range(layers))
    post_all = tuple(float(model.layer_post_params(l)) * wb for l in range(layers))
    lm_head_all = float(model.vocab * model.hidden) * wb

    if weights == "hbm":
        layer_fracs = (0.0,) * layers
        lm_frac = 0.0
        emb_frac = 0.0
        total_hbf = 0.0
        total_hbm = total_model_bytes
    elif weights == "hbf":
        layer_fracs = (1.0,) * layers
        lm_frac = 1.0
        emb_frac = 1.0
        total_hbf = total_model_bytes
        total_hbm = 0.0
    else:  # split
        if weight_hbf_layers is not None:
            if weight_hbf_layers > layers:
                raise ValueError(
                    f"weight_hbf_layers ({weight_hbf_layers}) exceeds model {model.name} layers ({layers})"
                )
            layer_fracs = tuple(1.0 if l < weight_hbf_layers else 0.0 for l in range(layers))
            lm_frac = 0.0
            emb_frac = 0.0
            total_hbf = sum((pre_all[l] + post_all[l]) * layer_fracs[l] for l in range(layers))
            total_hbf = min(total_hbf, total_model_bytes)
            total_hbm = max(0.0, total_model_bytes - total_hbf)
        else:
            frac = 0.5 if weight_hbf_frac is None else float(weight_hbf_frac)
            layer_fracs = (frac,) * layers
            lm_frac = frac
            emb_frac = frac
            total_hbf = total_model_bytes * frac
            total_hbm = total_model_bytes * (1.0 - frac)

    hbf_pre = tuple(p * f for p, f in zip(pre_all, layer_fracs))
    hbf_post = tuple(q * f for q, f in zip(post_all, layer_fracs))
    hbm_pre = tuple(p * (1.0 - f) for p, f in zip(pre_all, layer_fracs))
    hbm_post = tuple(q * (1.0 - f) for q, f in zip(post_all, layer_fracs))
    layer_hbf = tuple(p + q for p, q in zip(hbf_pre, hbf_post))
    lm_hbf = lm_head_all * lm_frac
    lm_hbm = lm_head_all * (1.0 - lm_frac)
    hbf_frac = (total_hbf / total_model_bytes) if total_model_bytes > 0 else 0.0
    hbm_frac = (total_hbm / total_model_bytes) if total_model_bytes > 0 else 1.0
    return WeightSplit(
        mode=weights,
        layer_hbf_frac=layer_fracs,
        lm_head_hbf_frac=lm_frac,
        embed_hbf_frac=emb_frac,
        layer_hbf_pre_bytes=hbf_pre,
        layer_hbf_post_bytes=hbf_post,
        layer_hbm_pre_bytes=hbm_pre,
        layer_hbm_post_bytes=hbm_post,
        layer_hbf_bytes=layer_hbf,
        lm_head_hbf_bytes=lm_hbf,
        lm_head_hbm_bytes=lm_hbm,
        total_hbf_bytes=total_hbf,
        total_hbm_bytes=total_hbm,
        hbf_frac=hbf_frac,
        hbm_frac=hbm_frac,
        decode_hbf_bytes=sum(layer_hbf) + lm_hbf,
    )


def weight_pages_and_rounds(nbytes: float, *, stacks: int = 1, banks: int = 1,
                            page_bytes: int = 4096) -> tuple[int, int]:
    """Return ``(pages, rounds)`` for FLINT-striped resident weights across ``stacks * banks``."""
    if nbytes <= 0:
        return 0, 0
    pages = math.ceil(nbytes / page_bytes)
    rounds = math.ceil(pages / (stacks * banks))
    return pages, rounds


class WeightLayout:
    """FLINT-style deterministic striping of resident HBF weights across all stacks and banks.

    Every layer's HBF weight pages are laid out contiguously in stack-local LPA order starting at
    ``base_local`` (aligned to a full erase-segment boundary ``cfg.units * cfg.pages_per_block``
    by default), cycling evenly across all ``cfg.stacks`` stacks and all ``cfg.units`` banks.
    """

    def __init__(self, cfg, model, *, weights: str = "hbf", weight_hbf_frac: float | None = None,
                 weight_hbf_layers: int | None = None, base_local: int = 0, include_lm_head: bool = True):
        self.cfg = cfg
        self.model = model
        self.options = WeightOptions(weights, weight_hbf_frac, weight_hbf_layers)
        self.split = resolve_weight_split(
            model, weights, weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers,
        )
        self.include_lm_head = bool(include_lm_head)
        if type(base_local) is not int or base_local < 0:
            raise ValueError(f"base_local must be a non-negative integer, got {base_local!r}")
        if cfg.stacks > 1 and cfg.stack_interleave == "row" and base_local % cfg.units != 0:
            raise ValueError(
                f"base_local ({base_local}) must be a multiple of cfg.units ({cfg.units}) under row stack_interleave"
            )
        self.base_local = base_local
        layer_pr = [
            weight_pages_and_rounds(b, stacks=cfg.stacks, banks=cfg.units, page_bytes=cfg.page_bytes)
            for b in self.split.layer_hbf_bytes
        ]
        self.layer_page_counts = tuple(p for p, _ in layer_pr)
        self.layer_rounds = tuple(r for _, r in layer_pr)
        if self.include_lm_head and self.split.lm_head_hbf_bytes > 0:
            self.lm_head_page_count, self.lm_head_rounds = weight_pages_and_rounds(
                self.split.lm_head_hbf_bytes, stacks=cfg.stacks, banks=cfg.units, page_bytes=cfg.page_bytes,
            )
        else:
            self.lm_head_page_count, self.lm_head_rounds = 0, 0
        # The tied embedding shares the LM-head pages. An untied embedding is resident
        # after the LM head and does not add a decode weight phase.
        embed_bytes = (0 if model.tied_embeddings and self.include_lm_head else
                       model.vocab * model.hidden * model.weight_bytes * self.split.embed_hbf_frac)
        self.embed_page_count, _ = weight_pages_and_rounds(embed_bytes, page_bytes=cfg.page_bytes)
        # Assign contiguous cursor ranges [start, end) for each layer and LM head.
        offsets = []
        cursor = 0
        for cnt in self.layer_page_counts:
            offsets.append((cursor, cursor + cnt))
            cursor += cnt
        self._layer_ranges = tuple(offsets)
        self._lm_head_range = (cursor, cursor + self.lm_head_page_count)
        cursor += self.lm_head_page_count
        self.total_pages = cursor + self.embed_page_count
        self._embed_range = (cursor, self.total_pages)
        if cfg.stacks > 1 and cfg.stack_interleave == "row":
            rows, tail = divmod(self.total_pages, cfg.stacks * cfg.units)
            self.per_stack_pages = rows * cfg.units + min(tail, cfg.units)
        else:
            self.per_stack_pages = math.ceil(self.total_pages / cfg.stacks)
        if self.base_local + self.per_stack_pages > cfg.stack_capacity_pages:
            raise ValueError(
                f"Resident HBF weights ({self.total_pages} pages, {self.per_stack_pages} per stack "
                f"from base_local={self.base_local}) exceed HBF stack capacity ({cfg.stack_capacity_pages} pages)"
            )
        self.resident = self._compute_resident()

    def _range_lpas(self, start: int, end: int) -> np.ndarray:
        n = end - start
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        idx = np.arange(start, end, dtype=np.int64)
        cfg = self.cfg
        if cfg.stacks == 1:
            return self.base_local + idx
        if cfg.stack_interleave == "row":
            u = cfg.units
            row = idx // u
            in_row = idx % u
            st = row % cfg.stacks
            local = self.base_local + (row // cfg.stacks) * u + in_row
            return join_stacks(cfg, st, local)
        # "page" and "request": stripe page-by-page across all stacks, advancing local_lpa sequentially per stack.
        st = idx % cfg.stacks
        local = self.base_local + idx // cfg.stacks
        return join_stacks(cfg, st, local)

    def _compute_resident(self) -> tuple[tuple[int, int], ...]:
        if self.total_pages == 0:
            return ()
        cfg = self.cfg
        if cfg.stacks == 1:
            return ((self.base_local, self.base_local + self.total_pages),)
        if cfg.stack_interleave in ("page", "row"):
            lo = self.base_local * cfg.stacks
            return ((lo, lo + self.total_pages),)
        # "request": one contiguous interval per stack
        intervals = []
        cap = cfg.stack_capacity_pages
        for st in range(cfg.stacks):
            cnt = (self.total_pages - st + cfg.stacks - 1) // cfg.stacks if st < self.total_pages else 0
            if cnt > 0:
                lo = st * cap + self.base_local
                intervals.append((lo, lo + cnt))
        return tuple(intervals)

    def layer_lpas(self, layer: int) -> np.ndarray:
        lo, hi = self._layer_ranges[layer]
        return self._range_lpas(lo, hi)

    def lm_head_lpas(self) -> np.ndarray:
        lo, hi = self._lm_head_range
        return self._range_lpas(lo, hi)

    def embedding_lpas(self) -> np.ndarray:
        return self._range_lpas(*self._embed_range)

    def all_lpas(self) -> np.ndarray:
        return self._range_lpas(0, self.total_pages)

    def meta(self) -> dict:
        return {
            "mode": self.split.mode,
            "weight_hbf_frac": self.options.weight_hbf_frac,
            "weight_hbf_layers": self.options.weight_hbf_layers,
            "model": self.model.name,
            "base_local": self.base_local,
            "total_pages": self.total_pages,
            "per_stack_pages": self.per_stack_pages,
            "total_hbf_bytes": self.split.total_hbf_bytes,
            "decode_hbf_bytes": self.split.decode_hbf_bytes,
            "hbf_frac": self.split.hbf_frac,
            "hbm_frac": self.split.hbm_frac,
            "include_lm_head": self.include_lm_head,
            "embed_pages": self.embed_page_count,
            "resident": [[int(a), int(b)] for a, b in self.resident],
        }


def _weight_chunk(cfg, step: int, layer: int, lpas: np.ndarray) -> LayerChunk:
    if not len(lpas):
        return LayerChunk(step=step, layer=layer)
    return page_chunk(cfg, step, layer, lpas, "R", "weight", request=UNATTRIBUTED_REQUEST)


def weight_chunks(cfg, layout: WeightLayout, steps, *, include_lm_head: bool = True,
                  prefill_weights: bool = False) -> list[LayerChunk]:
    """Emit resident weight-read ``LayerChunk``s for each decode step or prefill iteration in ``steps``.

    Every step reads all HBF-resident layer weights (and LM head at ``layer = model.layers`` when
    ``include_lm_head`` is True and LM head resides on HBF). Set ``prefill_weights=True`` to emit
    an initial write chunk at ``(step=-2, layer=-1)`` for strict write-before-read MQSim runs.
    """
    chunks = []
    if prefill_weights and layout.total_pages > 0:
        chunks.append(page_chunk(cfg, -2, -1, layout.all_lpas(), "W", "weight", request=UNATTRIBUTED_REQUEST))
    for step in steps:
        for layer in range(layout.model.layers):
            lpas = layout.layer_lpas(layer)
            chunks.append(_weight_chunk(cfg, int(step), layer, lpas))
        if include_lm_head and layout.lm_head_page_count > 0:
            chunks.append(_weight_chunk(cfg, int(step), layout.model.layers, layout.lm_head_lpas()))
    return chunks


def _resident_local_bounds(cfg, intervals):
    """Stack-local extrema of intervals, including the edges of interior stack slices."""
    lower, upper = cfg.stack_capacity_pages, 0
    width = None
    if cfg.stacks > 1 and cfg.stack_interleave in ("request", "row"):
        width = cfg.stack_capacity_pages if cfg.stack_interleave == "request" else cfg.units
    for lo, hi in intervals:
        if hi <= lo:
            continue
        last = hi - 1
        candidates = [lo, last]
        if width and lo // width != last // width:
            # Slice boundaries repeat (request) or increase monotonically (row).
            candidates.extend(((lo // width + 1) * width, last // width * width - 1))
        _, local = split_stacks(cfg, np.asarray(candidates, dtype=np.int64))
        lower = min(lower, int(local.min()))
        upper = max(upper, int(local.max()) + 1)
    return lower, upper


def _max_local_lpa(cfg, trace: AddressTrace) -> int:
    """Exclusive upper bound on stack-local LPAs used by the resident intervals and chunks."""
    _, top = _resident_local_bounds(cfg, trace.meta.get("resident", ()))
    for ch in trace.chunks:
        if len(ch):
            _, local = split_stacks(cfg, ch.lpa)
            top = max(top, int(local.max()) + 1)
    return top


def _validate_weight_region(cfg, trace_resident, base_local, kv_top):
    if any(lo < 0 or hi > cfg.total_capacity_pages or lo >= hi for lo, hi in trace_resident):
        raise ValueError("Resident weight interval exceeds HBF capacity")
    lower, upper = _resident_local_bounds(cfg, trace_resident)
    if upper > cfg.stack_capacity_pages:
        raise ValueError("Resident weight interval exceeds HBF stack capacity")
    if trace_resident and (kv_top > base_local or lower < base_local or base_local % (cfg.units * cfg.pages_per_block)):
        raise ValueError("Resident weights and KV must occupy disjoint erase blocks")


def _merge_chunk(cfg, base: LayerChunk, weight_lpas: np.ndarray, *, weights_first=False) -> LayerChunk:
    if not len(weight_lpas):
        return base
    if not len(base):
        w = _weight_chunk(cfg, base.step, base.layer, weight_lpas)
        return LayerChunk(
            step=base.step, layer=base.layer,
            subbatch=w.subbatch, request=w.request, op=w.op, lpa=w.lpa,
            useful_bytes=w.useful_bytes, burst_bytes=w.burst_bytes,
            burst_runs=w.burst_runs, cls=w.cls,
            hbm_bytes=base.hbm_bytes, attended_tokens=base.attended_tokens,
            attended_elements=base.attended_elements, hbf_elements=base.hbf_elements,
            dequant_ops=base.dequant_ops, tensor_tokens=base.tensor_tokens,
        )
    w = _weight_chunk(cfg, base.step, base.layer, weight_lpas)
    first, second = (w, base) if weights_first else (base, w)
    sb_off = int(first.subbatch.max()) + 1
    burst_mask = None
    if base.burst_mask is not None:
        weight_mask = np.zeros(len(w), dtype=np.uint64)
        burst_mask = np.concatenate((weight_mask, base.burst_mask) if weights_first else (base.burst_mask, weight_mask))
    return LayerChunk(
        step=base.step,
        layer=base.layer,
        subbatch=np.concatenate([first.subbatch, second.subbatch + sb_off]),
        request=np.concatenate([first.request, second.request]),
        op=np.concatenate([first.op, second.op]),
        lpa=np.concatenate([first.lpa, second.lpa]),
        useful_bytes=np.concatenate([first.useful_bytes, second.useful_bytes]),
        burst_bytes=np.concatenate([first.burst_bytes, second.burst_bytes]),
        burst_runs=np.concatenate([first.burst_runs, second.burst_runs]),
        burst_mask=burst_mask,
        cls=np.concatenate([first.cls, second.cls]),
        hbm_bytes=base.hbm_bytes,
        attended_tokens=base.attended_tokens,
        attended_elements=base.attended_elements,
        hbf_elements=base.hbf_elements,
        dequant_ops=base.dequant_ops,
        tensor_tokens=base.tensor_tokens,
    )


def attach_weights(cfg, trace: AddressTrace, model, *, weights: str = "hbf",
                   weight_hbf_frac: float | None = None, weight_hbf_layers: int | None = None,
                   prefill_iters: int = 0, include_lm_head: bool = True,
                   prefill_weights: bool = False, stacks: int | None = None) -> tuple[AddressTrace, WeightLayout]:
    """Attach resident FLINT-striped HBF weight reads to an existing KV ``AddressTrace``.

    * Allocates a disjoint resident LPA region aligned to a full erase-segment boundary above any
      LPA used by ``trace`` so weights and KV never share erase blocks.
    * Appends ``op='R', cls='weight'`` records to every decode step's ``(step, layer)`` chunk
      (and an optional ``layer = model.layers`` chunk for LM head weights), plus ``prefill_iters``
      full-weight read passes emitted as additional steps when requested.
    * When ``stacks > 1`` and ``cfg.stacks == 1`` (single-stack-share ``hbf run`` mode), weights
      are striped across ``stacks`` stacks and stack 0's local share is attached to the trace.
    """
    if weights == "hbm":
        layout = WeightLayout(cfg, model, weights="hbm", include_lm_head=include_lm_head)
        return trace, layout
    seg_pages = cfg.units * cfg.pages_per_block
    kv_top = _max_local_lpa(cfg, trace)
    base_local = math.ceil(kv_top / seg_pages) * seg_pages if kv_top > 0 else 0
    slice_stack0 = stacks is not None and stacks > 1 and cfg.stacks == 1
    layout_cfg = replace(cfg, stacks=int(stacks)) if slice_stack0 else cfg
    layout = WeightLayout(
        layout_cfg, model, weights=weights, weight_hbf_frac=weight_hbf_frac,
        weight_hbf_layers=weight_hbf_layers, base_local=base_local,
        include_lm_head=include_lm_head,
    )

    def _trace_lpas(lpas: np.ndarray) -> np.ndarray:
        if not slice_stack0 or not len(lpas):
            return lpas
        st, local = split_stacks(layout_cfg, lpas)
        return local[st == 0]

    layer_cache = {}

    def _layer_trace_lpas(layer: int) -> np.ndarray:
        """Trace LPAs of one layer's resident weights; every step reads the same pages, so compute once."""
        if layer not in layer_cache:
            layer_cache[layer] = _trace_lpas(layout.layer_lpas(layer))
        return layer_cache[layer]

    all_trace_lpas = _trace_lpas(layout.all_lpas())
    if slice_stack0:
        trace_resident = ((base_local, base_local + len(all_trace_lpas)),) if len(all_trace_lpas) else ()
    else:
        trace_resident = layout.resident
    _validate_weight_region(cfg, trace_resident, base_local, kv_top)

    meta = dict(trace.meta)
    if not prefill_weights:
        existing_res = list(meta.get("resident", ()))
        meta["resident"] = existing_res + [[int(a), int(b)] for a, b in trace_resident]
    w_meta = layout.meta()
    if slice_stack0:
        w_meta["stacks"] = int(stacks)
        w_meta["trace_stack"] = 0
        w_meta["trace_pages"] = len(all_trace_lpas)
        w_meta["resident"] = [[int(a), int(b)] for a, b in trace_resident]
    meta["weights"] = w_meta

    out_chunks = []
    if prefill_weights and len(all_trace_lpas) > 0:
        out_chunks.append(page_chunk(cfg, -1, 0, all_trace_lpas.astype(np.int64, copy=False), "W", "weight",
                                     request=UNATTRIBUTED_REQUEST))

    decode_steps = sorted({ch.step for ch in trace.chunks if ch.step >= 0})
    step_last_layer = {}
    for ch in trace.chunks:
        if ch.step >= 0 and 0 <= ch.layer < model.layers:
            out_chunks.append(_merge_chunk(cfg, ch, _layer_trace_lpas(ch.layer)))
            step_last_layer[ch.step] = len(out_chunks)
        else:
            out_chunks.append(ch)
    if include_lm_head and layout.lm_head_page_count > 0:
        lm_lpas = _trace_lpas(layout.lm_head_lpas())
        if len(lm_lpas) > 0:
            # Insert LM head chunk immediately after the last layer of each decode step.
            inserted = 0
            for step in decode_steps:
                pos = step_last_layer.get(step)
                if pos is not None:
                    out_chunks.insert(pos + inserted, _weight_chunk(cfg, step, model.layers, lm_lpas))
                    inserted += 1
    if prefill_iters > 0:
        next_step = (max(decode_steps) + 1) if decode_steps else 0
        for step in range(next_step, next_step + prefill_iters):
            for layer in range(model.layers):
                lpas = _layer_trace_lpas(layer)
                if len(lpas):
                    out_chunks.append(_weight_chunk(cfg, step, layer, lpas))
            tail = _trace_lpas(np.concatenate((layout.lm_head_lpas(), layout.embedding_lpas())))
            if len(tail):
                out_chunks.append(_weight_chunk(cfg, step, model.layers, tail))
    return AddressTrace(meta=meta, chunks=out_chunks), layout


def attach_read_weights(cfg, meta, chunks, model, *, weights, weight_hbf_frac=None, weight_hbf_layers=None):
    """Prepend the layer-wide weight phase to each read-only device layer."""
    segment_pages = cfg.units * cfg.pages_per_block
    kv_top = _max_local_lpa(cfg, AddressTrace(meta, []))
    base_local = -(-kv_top // segment_pages) * segment_pages
    layout = WeightLayout(
        cfg, model, weights=weights, weight_hbf_frac=weight_hbf_frac,
        weight_hbf_layers=weight_hbf_layers, base_local=base_local,
    )
    _validate_weight_region(cfg, layout.resident, base_local, kv_top)
    resident = list(meta["resident"]) + [[int(lo), int(hi)] for lo, hi in layout.resident]

    def with_weights():
        for chunk in chunks:
            yield _merge_chunk(cfg, chunk, layout.layer_lpas(chunk.layer), weights_first=True)
            if chunk.layer == model.layers - 1 and layout.lm_head_page_count:
                yield _weight_chunk(cfg, chunk.step, model.layers, layout.lm_head_lpas())

    return meta | {"resident": resident, "weights": layout.meta()}, with_weights()
