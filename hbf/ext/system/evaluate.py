"""System-level decode model: GPU compute, HBF KV reads, overlap, TPOT and an HBM-resident baseline.

``evaluate`` turns the per-(step, layer) HBF analysis of one stack's share of the batch (group 1
rows) into per-layer and per-step times. ``python -m hbf system RUN_DIR`` re-evaluates a finished
analysis run with another model, GPU, batch, stack count or overlap mode.
"""
import argparse
import csv
import functools
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from ...config_options import add_options, cli_option, option_overrides
from ...frontend.weights import (WeightOptions, resolve_weight_split, validate_weight_options,
                                 weight_pages_and_rounds)
from ...lifetime.clock import stack_link_floor_ns
from ...lifetime.geometry import F1
from ...models import HbmCapacityError, load_model
from ...util import _plain, parse_overlap, write_table
from .aic import (DEFAULT_FRAMEWORK, DEFAULT_VERSION, clear_aic_cache, default_tables_dir, load_aic_tables,
                  model_hbm_decode_attn_ns, model_layer_post_ns, model_layer_pre_ns, model_lm_head_ns)
from .gpu import GpuSpec, load_gpu

NS = 1e9
MIB = 1024 * 1024
KV_CONSUME = ("stream", "staged")
KV_RELEASES = ("auto", "previous", "current", "query")
SELECTIONS = ("static", "dynamic")
TIMINGS = ("roofline", "aic")
ATTACHS = ("cascade", "replace", "hbf_only")
ROW_KEYS = ("step", "layer", "est_ns", "bound_ns", "burst_bytes", "hbm_bytes", "attended_tokens", "dequant_ops",
            "attended_elements", "kv_link_bytes", "kv_staging_bytes", "weight_burst_bytes",
            "weight_est_ns", "weight_bound_ns", "kv_est_ns", "kv_bound_ns", "page_bytes", "hbm_reuse_write_bytes")
REQUIRED_ROW_KEYS = ("step", "layer", "bound_ns", "burst_bytes", "attended_tokens")
AIC_SOURCE_FIELDS = ("aic_commit", "aic_gpu", "aic_framework", "aic_version", "aic_tables_sha256")


@dataclass(frozen=True)
class SystemOptions:
    overlap: str = cli_option(
        "serial", section="ext.system",
        help="serial, prefetch:<d> or ideal",
    )
    kv_consume: str = cli_option(
        "stream", section="ext.system", choices=KV_CONSUME,
        help="serial/ideal: attention consumes HBF pages as they arrive, or after staging in HBM",
    )
    weights: str = "hbm"  # CLI defined once on WeightOptions
    weight_hbf_frac: float | None = None
    weight_hbf_layers: int | None = None
    timing: str = cli_option(
        "roofline", section="ext.system", choices=TIMINGS,
        help="GPU timing model: roofline (default) or aic (AIConfigurator lookup tables)",
    )
    aic_framework: str | None = cli_option(
        None, section="ext.system", omit_default=True,
        help="AIConfigurator framework (default: manifest default, e.g. vllm)",
    )
    aic_version: str | None = cli_option(
        None, section="ext.system", omit_default=True,
        help="AIConfigurator framework version (default: manifest default)",
    )
    aic_tables_dir: str | Path | None = cli_option(
        None, section="ext.system", type=Path, omit_default=True,
        help="directory containing extracted AIConfigurator npz tables and manifest.json",
    )
    attach: str = cli_option(
        "cascade", section="ext.system", choices=ATTACHS,
        help="HBF attachment mode: cascade (default), replace, or hbf_only",
    )
    hbm_stacks: int | None = cli_option(
        None, section="ext.system", type=int, omit_default=True,
        help="override HBM stack count (validated against --attach)",
    )
    base_die_sram_mib: float = cli_option(
        64.0, section="ext.system", type=float,
        help="per-stack base-die SRAM capacity in MiB for hbf_only (default: 64.0)",
    )
    shared_link_gb_s: float | None = cli_option(
        None, section="ext.system", type=float, omit_default=True,
        help="aggregate shared link bandwidth cap in GB/s across HBF stacks",
    )
    strict_hbm_fit: bool = cli_option(
        False, section="ext.system", action="store_true",
        help="fail with an error when HBM (or hbf_only base-die SRAM) capacity is exceeded",
    )
    kv_release: str = cli_option(
        "auto", section="ext.system", choices=KV_RELEASES,
        help="prefetch: earliest KV target availability (auto requires static selection, previous/current "
             "layer start or after QKV projection). Explicit times assume exact targets at no selection cost.",
    )

    def __post_init__(self):
        parse_overlap(self.overlap)
        if self.kv_consume not in KV_CONSUME:
            raise ValueError(f"kv_consume must be one of {', '.join(KV_CONSUME)}")
        validate_weight_options(
            self.weights,
            weight_hbf_frac=self.weight_hbf_frac,
            weight_hbf_layers=self.weight_hbf_layers,
        )
        if self.timing not in TIMINGS:
            raise ValueError(f"timing must be one of {', '.join(TIMINGS)}")
        if self.attach not in ATTACHS:
            raise ValueError(f"attach must be one of {', '.join(ATTACHS)}")
        if self.hbm_stacks is not None:
            if type(self.hbm_stacks) is not int or self.hbm_stacks < 0:
                raise ValueError(f"hbm_stacks must be a non-negative integer, got {self.hbm_stacks!r}")
            if self.attach == "hbf_only" and self.hbm_stacks != 0:
                raise ValueError(f"attach='hbf_only' requires hbm_stacks=0 (or None), got {self.hbm_stacks}")
            if self.attach == "replace" and self.hbm_stacks < 1:
                raise ValueError("attach='replace' requires hbm_stacks >= 1; use attach='hbf_only' for 0 HBM stacks")
            if self.attach == "cascade" and self.hbm_stacks < 1:
                raise ValueError("attach='cascade' requires hbm_stacks >= 1")
        if (type(self.base_die_sram_mib) not in (int, float)
                or not math.isfinite(self.base_die_sram_mib) or self.base_die_sram_mib < 0):
            raise ValueError(f"base_die_sram_mib must be a finite non-negative number, got {self.base_die_sram_mib!r}")
        if self.shared_link_gb_s is not None and (
                type(self.shared_link_gb_s) not in (int, float)
                or not math.isfinite(self.shared_link_gb_s) or self.shared_link_gb_s <= 0):
            raise ValueError(f"shared_link_gb_s must be a positive finite number, got {self.shared_link_gb_s!r}")
        if type(self.strict_hbm_fit) is not bool:
            raise ValueError(f"strict_hbm_fit must be a bool, got {self.strict_hbm_fit!r}")
        if self.kv_release not in KV_RELEASES:
            raise ValueError(f"kv_release must be one of {', '.join(KV_RELEASES)}")
        if self.kv_release != "auto" and self.mode != "prefetch":
            raise ValueError("kv_release requires prefetch:<depth>")
        if self.kv_release == "previous" and self.depth < 1:
            raise ValueError("kv_release=previous requires at least one layer of prefetch")

    @property
    def mode(self):
        return parse_overlap(self.overlap)[0]

    @property
    def depth(self):
        return parse_overlap(self.overlap)[1]

    @property
    def staged(self):
        """Prefetched data always lands in HBM first."""
        return self.mode == "prefetch" or self.kv_consume == "staged"

    @property
    def staging_layers(self):
        return self.depth + 1 if self.mode == "prefetch" else int(self.staged)


@dataclass(frozen=True)
class PackagingSpec:
    """Resolved GPU + HBM + HBF packaging configuration for one evaluation."""
    attach: str
    hbm_stacks: int
    hbf_stacks: int
    gpu: GpuSpec  # effective GPU with scaled HBM capacity and bandwidth
    base_gpu: GpuSpec  # unscaled stock GPU specification
    base_die_sram_per_stack_mib: float
    base_die_sram_mib: float  # aggregate base-die SRAM across all HBF stacks (MiB)
    base_die_sram_bytes: int  # aggregate base-die SRAM in bytes
    shared_link_gb_s: float | None  # aggregate cascade link cap (None for replace/hbf_only)


@dataclass(frozen=True)
class HbmCapacityReport:
    """Detailed HBM (and base-die SRAM under hbf_only) capacity breakdown and fit check."""
    attach: str
    hbm_stacks: int
    hbf_stacks: int
    effective_hbm_bytes: int
    effective_hbm_gb: float
    effective_hbm_gb_s: float
    base_die_sram_per_stack_mib: float
    base_die_sram_mib: float
    base_die_sram_bytes: int
    weights_bytes: float
    activation_workspace_bytes: float
    decode_staging_bytes: float
    hbm_pinned_kv_bytes: float
    hbm_required_bytes: float
    sram_required_bytes: float
    hbm_fits: bool
    sram_fits: bool
    fits: bool
    message: str

    @property
    def hbm_weights_gb(self) -> float:
        return self.weights_bytes / 1e9

    @property
    def hbm_activations_gb(self) -> float:
        return self.activation_workspace_bytes / 1e9

    @property
    def hbm_staging_gb(self) -> float:
        return self.decode_staging_bytes / 1e9

    @property
    def hbm_pinned_kv_gb(self) -> float:
        return self.hbm_pinned_kv_bytes / 1e9

    @property
    def hbm_required_gb(self) -> float:
        return self.hbm_required_bytes / 1e9

    @property
    def sram_required_mib(self) -> float:
        return self.sram_required_bytes / MIB


@dataclass
class SystemResult:
    layers: list  # system_layers rows
    steps: list  # system_steps rows
    assumptions: list  # report lines (Chinese)
    context: dict  # model, gpu, options, normalized meta and per-step constants for the report

    @property
    def summary(self) -> dict:
        """Alias for ``context``, containing packaging, capacity, and per-step summary constants."""
        return self.context


def resolve_packaging(gpu: GpuSpec, options: SystemOptions | None = None, hbf_stacks: int = 1) -> PackagingSpec:
    """Resolve effective HBM stacks, GPU spec, base-die SRAM, and shared link cap."""
    opts = options or SystemOptions()
    if type(hbf_stacks) is not int or hbf_stacks < 1:
        raise ValueError(f"hbf_stacks must be a positive integer, got {hbf_stacks!r}")
    attach = opts.attach
    if attach == "cascade":
        eff_hbm_stacks = gpu.hbm_stacks if opts.hbm_stacks is None else opts.hbm_stacks
        if eff_hbm_stacks < 1:
            raise ValueError(f"cascade mode requires hbm_stacks >= 1, got {eff_hbm_stacks}")
        eff_gpu = gpu if eff_hbm_stacks == gpu.hbm_stacks else gpu.with_hbm_stacks(eff_hbm_stacks)
    elif attach == "replace":
        total_sites = gpu.hbm_stacks
        eff_hbm_stacks = (total_sites - hbf_stacks) if opts.hbm_stacks is None else opts.hbm_stacks
        if eff_hbm_stacks < 1:
            raise ValueError(
                f"replace mode on {gpu.name} ({total_sites} package stack sites) with hbf_stacks={hbf_stacks} "
                f"leaves {eff_hbm_stacks} HBM stacks (need >= 1; use attach='hbf_only' for 0 HBM stacks)"
            )
        if eff_hbm_stacks + hbf_stacks != total_sites:
            raise ValueError(
                f"replace mode requires hbm_stacks ({eff_hbm_stacks}) + hbf_stacks ({hbf_stacks}) == "
                f"{gpu.name}.hbm_stacks ({total_sites})"
            )
        eff_gpu = gpu.with_hbm_stacks(eff_hbm_stacks)
    else:  # hbf_only
        if opts.hbm_stacks not in (None, 0):
            raise ValueError(f"attach='hbf_only' requires hbm_stacks=0 (or None), got {opts.hbm_stacks}")
        eff_hbm_stacks = 0
        eff_gpu = gpu.with_hbm_stacks(0)
    sram_per_stack = float(opts.base_die_sram_mib)
    sram_total_mib = sram_per_stack * hbf_stacks
    sram_total_bytes = int(round(sram_total_mib * MIB))
    return PackagingSpec(
        attach=attach,
        hbm_stacks=eff_hbm_stacks,
        hbf_stacks=hbf_stacks,
        gpu=eff_gpu,
        base_gpu=gpu,
        base_die_sram_per_stack_mib=sram_per_stack,
        base_die_sram_mib=sram_total_mib,
        base_die_sram_bytes=sram_total_bytes,
        shared_link_gb_s=opts.shared_link_gb_s,
    )


def decode_activation_workspace_bytes(model, batch: int, *, act_bytes: int = 2) -> int:
    """Estimated decode-step activation and temporary GEMM/attention workspace (bytes).

    Models peak live tensors for one decode step at compute batch ``batch``:
    - residual + normalized hidden states: ``2 * B * hidden * act_bytes``
    - QKV projection outputs & FP32 attention output accumulator
    - MLP / active-MoE intermediate buffers
    - LM-head logits buffer: ``B * vocab * act_bytes``
    """
    b = _count(batch, "batch", positive=True)
    ab = _count(act_bytes, "act_bytes", positive=True)
    residual = 2 * b * model.hidden * ab
    if model.attention == "mla":
        qkv = b * (model.q_heads * (model.head_dim + model.rope_dim) + model.kv_lora_rank + model.rope_dim) * ab
    else:
        q_mult = 2 if model.gated_attention else 1
        qkv = b * (q_mult * model.q_heads + 2 * model.kv_heads) * model.head_dim * ab
    attn_accum = b * model.q_heads * model.head_dim * 4
    mlp_mult = 2 if model.gated_mlp else 1
    if model.experts:
        mlp_width = (model.top_k + model.shared_experts) * model.expert_intermediate
    else:
        mlp_width = model.intermediate
    mlp = b * mlp_mult * mlp_width * ab
    logits = b * model.vocab * ab
    return int(residual + qkv + attn_accum + mlp + logits)


def check_hbm_capacity(
    model,
    gpu: GpuSpec,
    *,
    batch: int,
    context: int | None = None,
    kv_format: str = "bf16",
    options: SystemOptions | None = None,
    hbf_stacks: int = 1,
    hbm_kv_bytes: float = 0.0,
    staging_bytes: float = 0.0,
    weights_on_hbm_frac: float | None = None,
    act_bytes: int = 2,
    include_activations: bool = True,
    strict: bool | None = None,
) -> HbmCapacityReport:
    """Check whether model weights, decode activations/workspace, staging, and HBM-pinned KV fit.

    Under ``attach='cascade'`` and ``attach='replace'``, all four components reside in HBM.
    Under ``attach='hbf_only'`` (0 HBM stacks), decode staging and activations/workspace target
    aggregate base-die SRAM (``base_die_sram_mib * hbf_stacks``), while any remaining HBM-resident
    weights or HBM-pinned KV require HBM (failing when ``> 0``).

    ``weights_on_hbm_frac`` (in ``[0, 1]``) overrides the fraction derived from ``options.weights``
    (defaulting to ``resolve_weight_split(model, options.weights, ...).hbm_frac``, which is ``1.0``
    for ``weights='hbm'``). Raises ``ValueError`` when ``options.strict_hbm_fit`` is ``True`` and
    capacity is exceeded.
    """
    opts = options or SystemOptions()
    pkg = resolve_packaging(gpu, opts, hbf_stacks)
    strict_check = opts.strict_hbm_fit if strict is None else bool(strict)
    b = _count(batch, "batch", positive=True)
    if context is not None:
        _count(context, "context", positive=False)
    if kv_format is not None and not isinstance(kv_format, str):
        raise ValueError(f"kv_format must be a string, got {kv_format!r}")
    hbm_kv = float(_number(hbm_kv_bytes, "hbm_kv_bytes"))
    staging = float(_number(staging_bytes, "staging_bytes"))
    if weights_on_hbm_frac is None:
        w_frac = resolve_weight_split(
            model, opts.weights,
            weight_hbf_frac=opts.weight_hbf_frac,
            weight_hbf_layers=opts.weight_hbf_layers,
        ).hbm_frac
    else:
        w_frac = float(_number(weights_on_hbm_frac, "weights_on_hbm_frac"))
        if w_frac > 1.0:
            raise ValueError(f"weights_on_hbm_frac must be in [0, 1], got {weights_on_hbm_frac!r}")

    weights_bytes = float(model.weights_bytes) * w_frac
    act_ws_bytes = (float(decode_activation_workspace_bytes(model, b, act_bytes=act_bytes))
                    if include_activations or strict_check else 0.0)

    if pkg.attach == "hbf_only":
        sram_req = act_ws_bytes + staging
        hbm_req = weights_bytes + hbm_kv
        sram_fits = sram_req <= pkg.base_die_sram_bytes
        hbm_fits = hbm_req <= pkg.gpu.hbm_capacity
        fits = hbm_fits and sram_fits
    else:
        sram_req = 0.0
        hbm_req = weights_bytes + act_ws_bytes + staging + hbm_kv
        sram_fits = True
        hbm_fits = hbm_req <= pkg.gpu.hbm_capacity
        fits = hbm_fits

    reasons = []
    if not hbm_fits:
        avail_gb = pkg.gpu.hbm_gb
        req_gb = hbm_req / 1e9
        breakdown = (
            f"weights={weights_bytes / 1e9:.2f} GB, "
            f"activations={act_ws_bytes / 1e9:.4f} GB, "
            f"staging={staging / 1e9:.4f} GB, "
            f"pinned_kv={hbm_kv / 1e9:.4f} GB"
        )
        msg = (
            f"HBM capacity exceeded on {pkg.base_gpu.name} (attach={pkg.attach}, "
            f"{pkg.hbm_stacks} HBM + {pkg.hbf_stacks} HBF stacks): "
            f"requires {req_gb:.2f} GB > {avail_gb:.2f} GB available ({breakdown})."
        )
        if weights_bytes > 0:
            msg += (
                " Recommendation: move model weights to HBF (weights='hbf' / R14) "
                "or allocate more HBM stacks."
            )
        reasons.append(msg)
    if pkg.attach == "hbf_only" and not sram_fits:
        reasons.append(
            f"Base-die SRAM capacity exceeded on {pkg.base_gpu.name} (attach=hbf_only, "
            f"{pkg.hbf_stacks} HBF stacks x {pkg.base_die_sram_per_stack_mib:g} MiB = "
            f"{pkg.base_die_sram_mib:g} MiB): requires {sram_req / MIB:.2f} MiB "
            f"(activations={act_ws_bytes / MIB:.2f} MiB, staging={staging / MIB:.2f} MiB)."
        )
    message = " ".join(reasons)
    report = HbmCapacityReport(
        attach=pkg.attach,
        hbm_stacks=pkg.hbm_stacks,
        hbf_stacks=pkg.hbf_stacks,
        effective_hbm_bytes=pkg.gpu.hbm_capacity,
        effective_hbm_gb=pkg.gpu.hbm_gb,
        effective_hbm_gb_s=pkg.gpu.hbm_gb_s,
        base_die_sram_per_stack_mib=pkg.base_die_sram_per_stack_mib,
        base_die_sram_mib=pkg.base_die_sram_mib,
        base_die_sram_bytes=pkg.base_die_sram_bytes,
        weights_bytes=weights_bytes,
        activation_workspace_bytes=act_ws_bytes,
        decode_staging_bytes=staging,
        hbm_pinned_kv_bytes=hbm_kv,
        hbm_required_bytes=hbm_req,
        sram_required_bytes=sram_req,
        hbm_fits=hbm_fits,
        sram_fits=sram_fits,
        fits=fits,
        message=message,
    )
    if strict_check and not report.fits:
        raise HbmCapacityError(report.message)
    return report


def _number(value, name, optional=False):
    value = _plain(value)
    if value is None and optional:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return value


def _count(value, name, optional=False, positive=False):
    value = _plain(value)
    if value is None and optional:
        return None
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"{name} must be a {'positive' if positive else 'non-negative'} integer, got {value!r}")
    return value


def system_meta(meta):
    """Validate the run metadata: batch B, stacks N, analysis batch b = ceil(B / N) (or B when all_stacks=True)."""
    batch = _count(meta.get("batch"), "batch", positive=True)
    stacks = _count(1 if meta.get("stacks") is None else meta["stacks"], "stacks", positive=True)
    all_stacks = bool(meta.get("all_stacks", False))
    expected = batch if all_stacks else -(-batch // stacks)
    analysis_batch = meta.get("analysis_batch")
    analysis_batch = _count(expected if analysis_batch is None else analysis_batch, "analysis_batch", positive=True)
    if analysis_batch != expected:
        raise ValueError(f"The HBF rows cover analysis_batch = {analysis_batch} requests per stack, but "
                         f"expected {expected} for batch={batch}, stacks={stacks}; choose batch and "
                         "stacks that match the analysis")
    selection = meta.get("selection")
    if selection not in (None,) + SELECTIONS:
        raise ValueError(f"selection must be one of {', '.join(SELECTIONS)}")
    kv_format = meta.get("kv_format")
    if kv_format is not None and not isinstance(kv_format, str):
        raise ValueError("kv_format must be a string")
    return {
        "batch": batch, "stacks": stacks, "analysis_batch": analysis_batch, "all_stacks": all_stacks,
        "selection": selection, "kv_format": kv_format,
        "kv_bytes_per_request": _count(meta.get("kv_bytes_per_request"), "kv_bytes_per_request", optional=True),
        "hbm_tier_bytes_per_request": _count(meta.get("hbm_tier_bytes_per_request") or 0,
                                             "hbm_tier_bytes_per_request"),
    }


def _steps(layer_rows, layers):
    """{step: [row of layer 0, ..., row of layer L-1]} with validated numbers; every layer is required."""
    steps = {}
    for raw in layer_rows:
        missing = [key for key in REQUIRED_ROW_KEYS if raw.get(key) is None]
        if missing:
            raise ValueError(f"Layer row {raw} lacks {', '.join(missing)}")
        step, layer = _count(raw["step"], "step"), _count(raw["layer"], "layer")
        if layer >= layers:
            raise ValueError(f"Step {step} has layer {layer}, but the model has {layers} layers")
        if layer in steps.setdefault(step, {}):
            raise ValueError(f"Duplicate row for step {step}, layer {layer}")
        steps[step][layer] = {
            "est_ns": _number(raw.get("est_ns"), "est_ns", optional=True),
            "bound_ns": _number(raw["bound_ns"], "bound_ns"),
            "burst_bytes": _number(raw["burst_bytes"], "burst_bytes"),
            "page_bytes": _number(raw.get("page_bytes"), "page_bytes", optional=True),
            "pages": _count(raw.get("pages"), "pages", optional=True),
            "weight_burst_bytes": _number(raw.get("weight_burst_bytes"), "weight_burst_bytes", optional=True),
            "kv_link_bytes": _number(raw.get("kv_link_bytes"), "kv_link_bytes", optional=True),
            "kv_staging_bytes": _number(raw.get("kv_staging_bytes"), "kv_staging_bytes", optional=True),
            "hbm_bytes": _number(raw.get("hbm_bytes") or 0, "hbm_bytes"),
            "hbm_reuse_write_bytes": _number(raw.get("hbm_reuse_write_bytes"), "hbm_reuse_write_bytes", optional=True),
            "attended_tokens": _number(raw["attended_tokens"], "attended_tokens"),
            "dequant_ops": _number(raw.get("dequant_ops") or 0, "dequant_ops"),
            "attn_dims": _count(raw.get("attn_dims"), "attn_dims", optional=True, positive=True),
            "attended_elements": _number(raw.get("attended_elements"), "attended_elements", optional=True),
            **{key: _number(raw.get(key), key, optional=True)
               for key in ("weight_est_ns", "weight_bound_ns", "kv_est_ns", "kv_bound_ns")},
        }
    if not steps:
        raise ValueError("No layer rows to evaluate")
    for step, rows in steps.items():
        missing = sorted(set(range(layers)) - set(rows))
        if missing:
            raise ValueError(f"Step {step} has no rows for layers {missing[:8]}{' ...' if len(missing) > 8 else ''}; "
                             "the analysis must emit a row (zeros) for every layer")
    return {step: [steps[step][layer] for layer in range(layers)] for step in sorted(steps)}


def linear_ns(params, batch, model, gpu, byte_params=None):
    """Roofline time of a weight-stationary matrix product over the batch: max(compute, weight bytes).

    For MoE layers ``params`` is the active parameter count (per-token FLOPs) and ``byte_params``
    is the expected parameter count touched across the batch (weight bytes read from HBM).
    When ``gpu.bandwidth == 0`` (e.g. ``attach='hbf_only'`` with weights still on HBM), weight reads
    return ``math.inf`` cleanly instead of raising ``ZeroDivisionError``.
    """
    bytes_ = params if byte_params is None else byte_params
    compute_s = 2 * batch * params / gpu.flops
    if bytes_ <= 0 or model.weight_bytes <= 0:
        mem_s = 0.0
    elif gpu.bandwidth <= 0:
        mem_s = math.inf
    else:
        mem_s = bytes_ * model.weight_bytes / gpu.bandwidth
    return max(compute_s, mem_s) * NS


def lm_head_ns(model, gpu, batch):
    return linear_ns(model.vocab * model.hidden, batch, model, gpu)


def _hbm_read_ns(nbytes, bandwidth):
    if nbytes <= 0:
        return 0.0
    if bandwidth <= 0:
        return math.inf
    return nbytes / bandwidth * NS


def _finite_ratio(num, den):
    if num is None or den is None or not (math.isfinite(num) and math.isfinite(den)) or den <= 0:
        return None
    return num / den


def _apply_shared_link_floor(est_ns, bound_ns, nbytes, shared_link_gb_s):
    """Apply the aggregate cascade shared-link floor to an ``(est_ns, bound_ns)`` pair."""
    if shared_link_gb_s is None or nbytes <= 0.0:
        return est_ns, bound_ns
    floor = stack_link_floor_ns(0.0, nbytes, shared_link_gb_s=shared_link_gb_s)
    return (None if est_ns is None else max(est_ns, floor)), max(bound_ns, floor)


def _weight_hbf_time_ns(nbytes, *, stacks, banks, read_ns, round_ns, layer_ns, page_bytes,
                        ucie_grade=None, host_channels=16, shared_link_gb_s=None,
                        include_layer_overhead=False):
    """HBF read time ``(est_ns, bound_ns, rounds)`` of FLINT-striped resident weights."""
    if nbytes <= 0:
        return 0.0, 0.0, 0
    _, rounds = weight_pages_and_rounds(nbytes, stacks=stacks, banks=banks, page_bytes=page_bytes)
    bound = rounds * read_ns
    est = max(bound, (layer_ns if include_layer_overhead else 0.0) + round_ns * rounds)
    if ucie_grade is not None or shared_link_gb_s is not None:
        pages, tail = divmod(nbytes, page_bytes)
        pages_per_stack, extra_pages = divmod(int(pages), stacks)
        max_stack_bytes = pages_per_stack * page_bytes + (page_bytes if extra_pages else tail)
        link_floor = stack_link_floor_ns(
            max_stack_bytes, nbytes,
            ucie_grade=ucie_grade, host_channels=host_channels,
            shared_link_gb_s=shared_link_gb_s,
        )
        bound = max(bound, link_floor)
        est = max(est, link_floor)
    return est, bound, rounds


def timeline(h, pre, attn, post, overlap="serial", staged=False):
    """Layer time T and HBF wait of one step from per-layer lists (ns).

    ``attn`` is the attention term the mode uses (a_l when streaming, a_l_staged when staged or
    prefetched). Returns (T, wait, per-layer waits or None for ideal); T = sum(pre + attn + post) + wait.
    """
    mode, depth = parse_overlap(overlap)
    layers = range(len(h))
    if mode == "serial" and not staged:
        waits = [max(0, h[l] - attn[l]) for l in layers]
        return sum(pre[l] + max(h[l], attn[l]) + post[l] for l in layers), sum(waits), waits
    if mode == "serial":
        return sum(pre[l] + h[l] + attn[l] + post[l] for l in layers), sum(h), list(h)
    if mode == "ideal":
        work = sum(pre[l] + attn[l] + post[l] for l in layers)
        return max(sum(h), work), max(0, sum(h) - work), None
    # prefetch:d: r_start(l) = max(r_end(l-1), c_end(l-1-d)); r_end(l) = r_start(l) + h_l;
    # c_end(l) = max(c_end(l-1) + pre_l, r_end(l)) + attn_l + post_l. Indexes below 0 read 0.
    r_end, c_end, waits = 0, [], []
    for l in layers:
        before = c_end[l - 1] if l else 0
        r_end = max(r_end, c_end[l - 1 - depth] if l - 1 - depth >= 0 else 0) + h[l]
        waits.append(max(0, r_end - (before + pre[l])))
        c_end.append(max(before + pre[l], r_end) + attn[l] + post[l])
    return (c_end[-1] if c_end else 0), sum(waits), waits


def _prefetch_timeline(read, write, gpu_work, gpu_hbm, depth, kv_release="auto"):
    """Schedule pre/KV/post in order on a producer and a GPU sharing HBM.

    Each producer phase reads HBF, then performs its staging write. The GPU
    reserves its average HBM rate over each active phase. Writes use the spare
    bandwidth during that phase and the full bandwidth while the GPU waits.
    All HBM work is expressed in nanoseconds of service at full bandwidth.
    """
    if any(math.isinf(ns) for ns in gpu_work):
        return math.inf, math.inf, None, None
    count = len(read)
    waits = [0.0] * (count // 3)
    windows = []
    last_read = None
    idle = 0.0
    producer = consumer = 0
    # GPU phases are [QKV, attention, post]. For a KV producer at phase 3*l+1,
    # consumer must reach 3*(l-1), 3*l or 3*l+1 before the target is known.
    kv_lead = {"auto": None, "previous": 4, "current": 1, "query": 0}[kv_release]
    read_left, write_left, gpu_left = read[0], write[0], gpu_work[0]
    total = 0.0
    while consumer < count:
        can_read = producer < count and producer // 3 <= consumer // 3 + depth
        if can_read and kv_lead is not None and producer % 3 == 1 and (read_left or write_left):
            can_read = producer - consumer <= kv_lead
        can_compute = consumer < producer
        gpu_end = gpu_left if can_compute else math.inf
        spare = 1.0
        if can_compute and gpu_work[consumer]:
            spare = max(0.0, 1.0 - gpu_hbm[consumer] / gpu_work[consumer])
        if not can_read:
            producer_event = math.inf
        elif read_left or not write_left:
            producer_event = read_left
        else:
            producer_event = write_left / spare if spare else math.inf
        elapsed = min(gpu_end, producer_event)
        total += elapsed
        if can_read and read_left and elapsed > 0:
            if producer != last_read:
                windows.append((producer, idle))
                last_read, idle = producer, 0.0
        else:
            idle += elapsed
        if can_compute:
            gpu_left -= elapsed
        else:
            waits[consumer // 3] += elapsed
        if can_read:
            if read_left:
                read_left -= elapsed
            else:
                write_left = 0.0 if elapsed == producer_event else write_left - elapsed * spare
            if not read_left and not write_left:
                producer += 1
                if producer < count:
                    read_left, write_left = read[producer], write[producer]
        if can_compute and not gpu_left:
            consumer += 1
            if consumer < count:
                gpu_left = gpu_work[consumer]
    return total, sum(waits), waits, windows + [(count, idle)]


def _scheduled_layers(read, write, gpu_work, gpu_hbm, options):
    if options.mode == "prefetch":
        return _prefetch_timeline(read, write, gpu_work, gpu_hbm, options.depth, options.kv_release)
    waits = [0.0] * (len(read) // 3)
    windows, idle = [], 0.0
    for i, (sense, stage, compute) in enumerate(zip(read, write, gpu_work)):
        if sense:
            windows.append((i, idle))
            idle = 0.0
        covered = min(sense, compute) if i % 3 == 1 and not options.staged else 0.0
        waits[i // 3] += sense + stage - covered
        idle += stage + compute - covered
    wait = sum(waits)
    return sum(gpu_work) + wait, wait, waits, windows + [(len(read), idle)]


def _finish_idle_windows(windows, head_read, tail_ns):
    """Wrap the trailing idle interval to the next step's first read."""
    reads = windows[:-1]
    head_phase, trailing = windows[-1]
    if head_read:
        reads.append((head_phase, trailing))
        trailing = 0.0
    if not reads:
        return [(0, trailing + tail_ns)]
    first, idle = reads[0]
    reads[0] = (first, idle + trailing + tail_ns)
    return reads


def _hbm_linear_ns(model, eff_gpu, batch, aic_tables, bw_scale, record_fallback):
    """Return HBM linear times (ns) and which terms came from AIC.

    Uses the AIConfigurator GEMM tables when they are loaded (roofline for any point they lack), else roofline.
    """
    hits = None
    if aic_tables is not None:
        hbm_pre, hbm_post = [], []
        pre_hits, post_hits = [], []
        for layer in range(model.layers):
            p_val, p_err = model_layer_pre_ns(aic_tables, model, layer, batch, hbm_bw_scale=bw_scale)
            pre_hits.append(p_val is not None)
            if p_val is None:
                record_fallback(p_err)
                p_val = linear_ns(model.layer_pre_params(layer), batch, model, eff_gpu)
            hbm_pre.append(p_val)

            q_val, q_err = model_layer_post_ns(aic_tables, model, layer, batch, hbm_bw_scale=bw_scale)
            post_hits.append(q_val is not None)
            if q_val is None:
                record_fallback(q_err)
                q_val = linear_ns(model.layer_post_active_params(layer), batch, model, eff_gpu,
                                  model.layer_post_touched_params(layer, batch))
            hbm_post.append(q_val)

        hbm_head, h_err = model_lm_head_ns(aic_tables, model, batch, hbm_bw_scale=bw_scale)
        hits = (pre_hits, post_hits, (hbm_head is not None,))
        if hbm_head is None:
            record_fallback(h_err)
            hbm_head = lm_head_ns(model, eff_gpu, batch)
    else:
        hbm_pre = [linear_ns(model.layer_pre_params(layer), batch, model, eff_gpu) for layer in range(model.layers)]
        hbm_post = [linear_ns(model.layer_post_active_params(layer), batch, model, eff_gpu,
                              model.layer_post_touched_params(layer, batch)) for layer in range(model.layers)]
        hbm_head = lm_head_ns(model, eff_gpu, batch)
    bandwidth = eff_gpu.bandwidth
    if bandwidth > 0:
        wb = model.weight_bytes
        hbm_pre = [max(ns, _hbm_read_ns(model.layer_pre_params(l) * wb, bandwidth))
                   for l, ns in enumerate(hbm_pre)]
        hbm_post = [max(ns, _hbm_read_ns(model.layer_post_touched_params(l, batch) * wb, bandwidth))
                    for l, ns in enumerate(hbm_post)]
        hbm_head = max(hbm_head, _hbm_read_ns(model.vocab * model.hidden * wb, bandwidth))
    return hbm_pre, hbm_post, hbm_head, hits


def _linear_timing_by_source(pre, post, head, table_hits, weight_split=None):
    """Split chosen linear times between table-derived and analytical work."""
    if table_hits is None:
        return 0.0, sum(pre) + sum(post) + head
    layer_fractions = weight_split.layer_hbf_frac if weight_split is not None else (0.0,) * len(pre)
    head_fraction = weight_split.lm_head_hbf_frac if weight_split is not None else 0.0
    table_ns = analytic_ns = 0.0
    for times, hits, fractions in zip((pre, post, (head,)), table_hits,
                                      (layer_fractions, layer_fractions, (head_fraction,)), strict=True):
        for ns, hit, fraction in zip(times, hits, fractions, strict=True):
            if hit and fraction == 0.0:
                table_ns += ns
            else:
                analytic_ns += ns
    return table_ns, analytic_ns


def _hbf_split_linear_ns(model, eff_gpu, batch, weight_split, hbm_pre, hbm_post, hbm_head, *, use_aic,
                         weights_mode, record_fallback):
    """Linear times when part of the weights sit on HBF: roofline over the HBM-resident bytes only (ns).

    The AIC GEMM tables assume every weight is in HBM, so layers with HBF weights fall back to roofline.
    """
    pre, post = [], []
    used_hbf_w_fallback = False
    for layer in range(model.layers):
        f = weight_split.layer_hbf_frac[layer]
        if f <= 0.0:
            pre.append(hbm_pre[layer])
            post.append(hbm_post[layer])
        else:
            if use_aic:
                used_hbf_w_fallback = True
            hbm_frac_l = 1.0 - f
            pre.append(linear_ns(
                model.layer_pre_params(layer), batch, model, eff_gpu,
                byte_params=model.layer_pre_params(layer) * hbm_frac_l,
            ))
            post.append(linear_ns(
                model.layer_post_active_params(layer), batch, model, eff_gpu,
                byte_params=model.layer_post_touched_params(layer, batch) * hbm_frac_l,
            ))
    if weight_split.lm_head_hbf_frac <= 0.0:
        head = hbm_head
    else:
        if use_aic:
            used_hbf_w_fallback = True
        head = linear_ns(
            model.vocab * model.hidden, batch, model, eff_gpu,
            byte_params=model.vocab * model.hidden * (1.0 - weight_split.lm_head_hbf_frac),
        )
    if used_hbf_w_fallback:
        record_fallback(
            f"weights={weights_mode}: HBF-resident linear layers use roofline compute/HBM split "
            "(AIC GEMM tables assume all weights reside in HBM)"
        )
    return pre, post, head


@dataclass(frozen=True)
class EventLayerTime:
    """Device time for a layer and its fenced weight-read phase, in nanoseconds."""

    total_ns: float
    weight_ns: float


def _validate_event_layer_times(event_layer_times, steps, weight_split, kv_burst):
    """Validate HBFSim decode durations against every layer which reads HBF."""
    if not isinstance(event_layer_times, Mapping):
        raise ValueError("HBFSim layer times must map (step, layer) to nanoseconds")
    requires_reads = {
        (step, layer): row["burst_bytes"] > 0 or weight_split.layer_hbf_bytes[layer] > 0
        for step, rows in steps.items() for layer, row in enumerate(rows)
    }
    if weight_split.lm_head_hbf_bytes > 0:
        requires_reads.update({(step, len(rows)): True for step, rows in steps.items()})
    validated = {}
    for key, value in event_layer_times.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Expected an HBFSim (step, layer) key, got {key!r}")
        step, layer = _count(key[0], "HBFSim step"), _count(key[1], "HBFSim layer")
        if (step, layer) not in requires_reads:
            raise ValueError(f"Unexpected HBFSim timing for step {step}, layer {layer}")
        name = f"HBFSim timing for step {step}, layer {layer}"
        ns = _number(value.total_ns if isinstance(value, EventLayerTime) else value, name)
        if ns == 0 and requires_reads[step, layer]:
            raise ValueError(f"HBFSim timing for step {step}, layer {layer} must be positive for HBF reads")
        if isinstance(value, EventLayerTime):
            weight_ns = _number(value.weight_ns, f"{name} weights")
            if weight_ns > ns:
                raise ValueError(f"{name} weights exceed the layer total")
            if layer < len(steps[step]):
                row = steps[step][layer]
                has_weights = weight_split.layer_hbf_bytes[layer] > 0 and row["weight_burst_bytes"] != 0
                has_kv = kv_burst(row, layer) > 0 or bool(row["kv_bound_ns"])
            else:
                has_weights, has_kv = True, False  # HBF-resident LM head
            if has_weights and weight_ns == 0:
                raise ValueError(f"{name} weight phase must be positive for HBF weight reads")
            if not has_weights and weight_ns > 0:
                raise ValueError(f"{name} weight phase must be zero without HBF weight reads")
            if has_kv and weight_ns == ns:
                raise ValueError(f"{name} KV phase must be positive for HBF KV reads")
            if not has_kv and weight_ns < ns:
                raise ValueError(f"{name} KV phase must be zero without HBF KV reads")
            validated[step, layer] = EventLayerTime(ns, weight_ns)
        else:
            validated[step, layer] = ns
    for (step, layer), required in requires_reads.items():
        if (step, layer) not in validated:
            if required:
                raise ValueError(f"Missing HBFSim timing for step {step}, layer {layer}")
            validated[step, layer] = 0
    return validated


def _traced_layer_phases(row, total_est, event, has_kv, weight_lower, read_ns, selection):
    """Weight and KV (estimate, bound) pairs in readiness order."""
    weight_bound, kv_bound = row["weight_bound_ns"], row["kv_bound_ns"]
    split_bounds = weight_bound is not None and kv_bound is not None
    if isinstance(event, EventLayerTime) and event.weight_ns > 0:
        kv_est = total_est - event.weight_ns
        if not split_bounds:
            # Old combined bounds cannot be assigned to either timed phase.
            weight_bound = weight_lower
            kv_bound = read_ns if kv_est else 0.0
        return (event.weight_ns, weight_bound), (kv_est, kv_bound), False
    if event is None and split_bounds:
        return (row["weight_est_ns"], weight_bound), (row["kv_est_ns"], kv_bound), False
    if kv_bound == 0 or (has_kv is False and kv_bound is None):
        return (total_est, weight_bound if split_bounds else row["bound_ns"]), (0.0, 0.0), False
    if selection != "static":
        raise ValueError("Traced weight and KV timings must be split for query-dependent selection "
                         "(combined timings require selection=static)")
    combined_bound = weight_bound + kv_bound if split_bounds else row["bound_ns"]
    return (total_est, combined_bound), (0.0, 0.0), True


def evaluate(layer_rows, model, gpu, options, meta, *, event_layer_times=None):
    """Per-layer and per-step decode times for compute batch B (see SystemResult).

    ``layer_rows`` are group 1 analysis rows of one stack (analysis batch b = ceil(B / N)) or of the
    full batch (b = B when meta.all_stacks is true). Demand terms scale by B / b; HBF times use
    parallel stack time. ``meta`` also holds selection, kv_format, kv_bytes_per_request and
    hbm_tier_bytes_per_request.
    If supplied, ``event_layer_times`` maps (step, layer) to HBFSim durations in nanoseconds
    or ``EventLayerTime`` values with a measured layer weight phase,
    including layer=model.layers for an HBF-resident LM head. The trace must include HBF weight reads.
    These times replace the analytical estimate, while bound_ns stays analytical.
    """
    raw_meta = dict(meta)
    meta = system_meta(meta)
    if options.mode == "prefetch" and options.kv_release == "auto" and meta["selection"] != "static":
        raise ValueError("Prefetching the next layer's KV needs a static (query-independent) selection "
                         "or an explicit kv_release assumption; "
                         f"selection is {meta['selection'] or 'not given'}")
    weight_split = resolve_weight_split(
        model, options.weights,
        weight_hbf_frac=options.weight_hbf_frac,
        weight_hbf_layers=options.weight_hbf_layers,
    )
    has_hbf_weights = weight_split.has_hbf_weights
    weights_in_trace = bool(raw_meta.get("weights_in_trace", False))
    if weights_in_trace and (not has_hbf_weights or (
        raw_meta.get("weights") is not None and weight_split != resolve_weight_split(
            load_model(raw_meta.get("model_spec") or model),
            raw_meta["weights"], weight_hbf_frac=raw_meta.get("weight_hbf_frac"),
            weight_hbf_layers=raw_meta.get("weight_hbf_layers"),
        )
    )):
        raise ValueError("Weight placement must match the recorded trace when weights_in_trace=True")
    if event_layer_times is not None and has_hbf_weights and not weights_in_trace:
        raise ValueError("HBFSim timing requires HBF weight reads in the trace")
    lm_head_rows = {}
    if weights_in_trace:
        filtered = []
        for r in layer_rows:
            if r.get("layer") == model.layers:
                lm_head_rows[_count(r["step"], "step")] = r
            else:
                filtered.append(r)
        layer_rows = filtered

    pkg = resolve_packaging(gpu, options, meta["stacks"])
    eff_gpu = pkg.gpu
    batch, scale = meta["batch"], meta["batch"] / meta["analysis_batch"]
    steps_dict = _steps(layer_rows, model.layers)

    # Capacity check (R13.5 + R14.5).
    page = int(raw_meta.get("hbf_page_bytes") or 4096)
    read_unit = raw_meta.get("read_unit") or "wanted"
    if read_unit not in ("page", "wanted"):
        raise ValueError(f"Unknown HBF read unit {read_unit!r}")
    dense_attention = bool(raw_meta.get("attention_dense")) and meta["selection"] != "dynamic"
    weight_traffic_approximate = False

    def _row_weight_bytes(nbytes, row):
        nonlocal weight_traffic_approximate
        if not weights_in_trace or row is None:
            return 0.0
        w_bytes = row.get("weight_burst_bytes")
        if not nbytes:
            if w_bytes:
                raise ValueError("The recorded trace contains weight reads for a layer placed in HBM")
            return 0.0
        if w_bytes is None:
            weight_traffic_approximate = True
            stacks = 1 if meta["all_stacks"] else pkg.hbf_stacks
            w_bytes = -(-math.ceil(nbytes / page) // stacks) * page
            return min(row["burst_bytes"], w_bytes)
        if w_bytes > row["burst_bytes"]:
            raise ValueError("weight_burst_bytes exceeds the combined burst_bytes")
        return w_bytes

    def _layer_kv_burst(row, layer_idx):
        return row["burst_bytes"] - _row_weight_bytes(weight_split.layer_hbf_bytes[layer_idx], row)

    def _layer_kv_transfer(row, layer_idx):
        if read_unit == "page":
            full_pages = row["page_bytes"]
            if full_pages is None and row["pages"] is not None:
                full_pages = row["pages"] * page
            if full_pages is not None:
                return full_pages - _row_weight_bytes(weight_split.layer_hbf_bytes[layer_idx], row)
        return _layer_kv_burst(row, layer_idx)

    if event_layer_times is not None:
        event_layer_times = _validate_event_layer_times(event_layer_times, steps_dict, weight_split, _layer_kv_burst)

    def _kv_stage_bytes(row, layer_idx):
        physical = row["kv_staging_bytes"]
        return (physical if physical is not None else _layer_kv_transfer(row, layer_idx)) * scale

    def _weight_transfer(nbytes, row):
        if not weights_in_trace or row is None or not nbytes:
            return nbytes
        if meta["all_stacks"]:
            return _row_weight_bytes(nbytes, row)
        return math.ceil(nbytes / page) * page

    weight_transfers = {
        step: [_weight_transfer(nbytes, row) for nbytes, row in zip(weight_split.layer_hbf_bytes, rows)]
        for step, rows in steps_dict.items()
    }
    head_transfers = {step: _weight_transfer(weight_split.lm_head_hbf_bytes, lm_head_rows.get(step))
                      for step in steps_dict}
    staging_layers = options.staging_layers
    staging_by_step = {
        step: max(staging_layers * (max(_kv_stage_bytes(row, lyr) for lyr, row in enumerate(rows))
                                    + max(weight_transfers[step])), head_transfers[step]) if staging_layers else 0.0
        for step, rows in steps_dict.items()
    }
    peak_staging = max(staging_by_step.values())
    # Resident KV and workspace stay allocated across steps; only the staging demand varies.
    hbm_kv_from_meta = batch * meta["hbm_tier_bytes_per_request"]
    resident_bytes = _number(raw_meta.get("hbm_resident_bytes"), "hbm_resident_bytes", optional=True)
    if resident_bytes is None:
        hbm_kv_from_rows = max(sum(row["hbm_bytes"] for row in rows) * scale for rows in steps_dict.values())
        resident_bytes = max(hbm_kv_from_meta, hbm_kv_from_rows) / scale
    copy_writes = raw_meta.get("hbm_reuse_write_bytes_by_layer", [0] * model.layers)
    if len(copy_writes) != model.layers:
        raise ValueError("hbm_reuse_write_bytes_by_layer must cover every model layer")
    copy_writes = [_number(value, "hbm_reuse_write_bytes_by_layer") for value in copy_writes]
    hybrid_capacity = functools.partial(
        check_hbm_capacity,
        model,
        gpu,
        batch=batch,
        context=raw_meta.get("context"),
        kv_format=meta["kv_format"] or "bf16",
        options=options,
        hbf_stacks=pkg.hbf_stacks,
        hbm_kv_bytes=resident_bytes * scale,
        weights_on_hbm_frac=weight_split.hbm_frac,
    )
    cap = hybrid_capacity(staging_bytes=peak_staging)

    flops, vector, bandwidth = eff_gpu.flops, eff_gpu.vector, eff_gpu.bandwidth
    bw_scale = (eff_gpu.hbm_bytes_s / gpu.hbm_bytes_s) if gpu.hbm_bytes_s > 0 else 0.0
    use_aic = options.timing == "aic"
    aic_tables = None
    aic_tables_dir = None
    aic_fallbacks = []

    def _record_fallback(reason):
        if reason and reason not in aic_fallbacks:
            aic_fallbacks.append(reason)

    if use_aic:
        if eff_gpu.bandwidth <= 0:
            _record_fallback(
                f"attach={pkg.attach} has 0 HBM stacks (0 GB/s HBM BW); "
                "AIC tables require HBM stacks, fell back to roofline"
            )
        aic_tables_dir = Path(options.aic_tables_dir or default_tables_dir()).resolve()
        aic_tables = load_aic_tables(
            gpu.name, framework=options.aic_framework, version=options.aic_version, tables_dir=aic_tables_dir,
        )
        if aic_tables is None:
            fw = options.aic_framework or DEFAULT_FRAMEWORK
            ver = options.aic_version or DEFAULT_VERSION
            _record_fallback(f"tables unavailable for ({gpu.name}, {fw}, {ver}); fell back to roofline")

    hbm_pre, hbm_post, hbm_head, baseline_hits = _hbm_linear_ns(model, gpu, batch, aic_tables, 1.0, _record_fallback)
    hybrid_tables = aic_tables if bandwidth > 0 else None
    if eff_gpu == gpu:
        eff_pre, eff_post, eff_head, table_hits = hbm_pre, hbm_post, hbm_head, baseline_hits
    else:
        eff_pre, eff_post, eff_head, table_hits = _hbm_linear_ns(
            model, eff_gpu, batch, hybrid_tables, bw_scale, _record_fallback,
        )

    if not has_hbf_weights:
        pre, post, head = eff_pre, eff_post, eff_head
    else:
        pre, post, head = _hbf_split_linear_ns(model, eff_gpu, batch, weight_split, eff_pre, eff_post, eff_head,
                                               use_aic=use_aic, weights_mode=options.weights,
                                               record_fallback=_record_fallback)
    # Hybrid reads include a second HBM access to each staged tensor. SRAM
    # staging in hbf_only has no modeled service rate.
    stage_in_hbm = options.staged and pkg.hbm_stacks > 0
    pre_hbm = [resident + (staged if stage_in_hbm else 0.0) for resident, staged in
               zip(weight_split.layer_hbm_pre_bytes, weight_split.layer_hbf_pre_bytes)]
    post_hbm = [model.layer_post_touched_params(layer, batch) * model.weight_bytes
                * (1.0 - weight_split.layer_hbf_frac[layer])
                + (weight_split.layer_hbf_post_bytes[layer] if stage_in_hbm else 0.0)
                for layer in range(model.layers)]
    head_hbm = weight_split.lm_head_hbm_bytes + (weight_split.lm_head_hbf_bytes if stage_in_hbm else 0.0)
    pre = [max(ns, _hbm_read_ns(nbytes, bandwidth)) for ns, nbytes in zip(pre, pre_hbm)]
    post = [max(ns, _hbm_read_ns(nbytes, bandwidth)) for ns, nbytes in zip(post, post_hbm)]
    head = max(head, _hbm_read_ns(head_hbm, bandwidth))
    timing_sources = []
    if use_aic:
        hybrid_table, hybrid_analytic = _linear_timing_by_source(pre, post, head, table_hits, weight_split)
        hbm_table, hbm_analytic = _linear_timing_by_source(hbm_pre, hbm_post, hbm_head, baseline_hits)

    # Analytical HBF read time of resident weights that are not in the trace (has_hbf_weights only).
    read_ns = float(raw_meta.get("hbf_read_ns") or 4096)
    weight_hbf_time_ns = functools.partial(
        _weight_hbf_time_ns,
        stacks=pkg.hbf_stacks, banks=int(raw_meta.get("hbf_banks") or 1024),
        read_ns=read_ns,
        round_ns=float(raw_meta.get("hbf_round_ns") or F1["round_ns"]),
        layer_ns=float(raw_meta.get("hbf_layer_ns") if raw_meta.get("hbf_layer_ns") is not None else F1["layer_ns"]),
        page_bytes=page,
        ucie_grade=raw_meta.get("ucie_grade"), host_channels=int(raw_meta.get("host_channels") or 16),
        shared_link_gb_s=pkg.shared_link_gb_s,
    )

    layer_overhead_total = model.layers * eff_gpu.layer_overhead_ns
    extra = head + layer_overhead_total
    hbm_extra = hbm_head + model.layers * gpu.layer_overhead_ns
    group = model.q_heads // model.kv_heads
    weights = model.weights_bytes
    kv = meta["kv_bytes_per_request"]
    hbm_all_kv_cap = (  # all-HBM baseline: every request's KV in HBM (the same for every step)
        None if kv is None else check_hbm_capacity(
            model, gpu, batch=batch, hbm_kv_bytes=batch * kv, weights_on_hbm_frac=1.0, strict=False,
        )
    )
    layer_out, step_out = [], []
    last_weight_hbf_est = 0.0
    any_merged_timing = False
    bound_capped = False
    weight_stack_proxy = not meta["all_stacks"] and pkg.hbf_stacks > 1

    def attention_time(tables, row, layer, compute_ns, read_time_ns, bandwidth_scale):
        roofline = max(compute_ns, read_time_ns)
        if tables is None:
            return roofline, False
        seq_len = row["attended_tokens"] * scale / (batch * model.kv_heads)
        ns, reason = model_hbm_decode_attn_ns(
            tables, model, layer, batch, seq_len, meta["kv_format"],
            hbm_bw_scale=bandwidth_scale, dense=dense_attention,
        )
        if ns is None:
            _record_fallback(reason)
            return roofline, False
        return max(ns, read_time_ns), True

    def comparable_bound(est, bound):
        nonlocal bound_capped
        if est is not None and bound > est:
            bound_capped = True
            return est
        return bound

    for step, rows in steps_dict.items():
        terms = []
        h_by_kind = {"est": [], "bound": []}
        h_w_pre_by_kind = {"est": [], "bound": []}
        h_w_post_by_kind = {"est": [], "bound": []}
        gpu_hbm_bytes, write_bytes = [], []
        hbf_kv_transfer_bytes = 0.0
        hybrid_attn_table = hbm_attn_table = hbm_attn_analytic = 0.0
        hbm_attn = []
        merged_weight_timing = False
        for layer, row in enumerate(rows):
            elements = row["attended_elements"]
            if elements is None:
                elements = (row["attn_dims"] or model.default_attn_dims) * row["attended_tokens"]
            attn_flops = 2 * group * elements * scale
            dequant = row["dequant_ops"] * scale / vector * NS
            compute = attn_flops / flops * NS + dequant
            kv_burst_l = _layer_kv_burst(row, layer)
            kv_transfer = _layer_kv_transfer(row, layer)
            kv_hbm_read = kv_transfer * scale if pkg.hbm_stacks else 0.0
            kv_staged_read = kv_hbm_read if stage_in_hbm else 0.0
            reuse_write = row["hbm_reuse_write_bytes"]
            if reuse_write is None:
                reuse_write = copy_writes[layer]
            kv_staged_write = max(_kv_stage_bytes(row, layer) if stage_in_hbm else 0.0, reuse_write * scale)
            kv_resident = row["hbm_bytes"] * scale
            gpu_hbm_bytes.extend((pre_hbm[layer], kv_resident + kv_staged_read, post_hbm[layer]))
            w_transfer = weight_transfers[step][layer]
            w_total = weight_split.layer_hbf_bytes[layer]
            w_pre = weight_split.layer_hbf_pre_bytes[layer]
            w_post = weight_split.layer_hbf_post_bytes[layer]
            # Traced weights form one layer-wide phase. Analytical weights have pre/post phases.
            pre_write = (w_transfer if weights_in_trace else w_pre) if stage_in_hbm else 0.0
            post_write = w_post if stage_in_hbm and not weights_in_trace else 0.0
            write_bytes.extend((pre_write, kv_staged_write, post_write))
            baseline_attn, baseline_hit = attention_time(
                aic_tables, row, layer, compute, _hbm_read_ns(kv_resident + kv_burst_l * scale, gpu.bandwidth), 1.0,
            )
            hbm_attn.append(baseline_attn)
            if baseline_hit:
                hbm_attn_table += baseline_attn
            else:
                hbm_attn_analytic += baseline_attn
            resident_time = _hbm_read_ns(kv_resident, bandwidth)
            attn_ns = max(compute, resident_time)
            if not kv_transfer:
                attn_ns, hybrid_hit = attention_time(hybrid_tables, row, layer, compute, resident_time, bw_scale)
                if hybrid_hit:
                    hybrid_attn_table += attn_ns
            terms.append({
                "attn_compute_ns": compute, "dequant_ns": dequant,
                "attn_ns": attn_ns,
                "attn_staged_ns": max(attn_ns, _hbm_read_ns(kv_resident + kv_hbm_read, bandwidth))
                if kv_transfer else attn_ns,
                "attn_flops": attn_flops,
                "hbm_staging_read_bytes": kv_staged_read + (w_total if stage_in_hbm else 0.0),
            })
            # Shared link: KV of the whole batch, plus the layer's resident weights when the trace holds them.
            # A lifetime clock can supply physical KV traffic per analyzed batch,
            # including reuse and forwarding, separately from logical attention demand.
            kv_link_bytes = row["kv_link_bytes"]
            link_bytes_l = (kv_transfer if kv_link_bytes is None else kv_link_bytes) * scale
            hbf_kv_transfer_bytes += link_bytes_l
            event = None if event_layer_times is None else event_layer_times[step, layer]
            est = (row["est_ns"] if event_layer_times is None else
                   event.total_ns if isinstance(event, EventLayerTime) else event)
            kv_est, kv_bound = est, row["bound_ns"]
            w_pre_est = w_post_est = w_pre_bound = w_post_bound = 0.0
            if w_total and weights_in_trace:
                weight_est, weight_lower, _ = weight_hbf_time_ns(w_total)
                if event is None and weight_stack_proxy and row["weight_burst_bytes"] == 0:
                    # All pages of this layer's weights are on other stacks.
                    # The local trace supplies KV timing, and the weight round
                    # model supplies the readiness of the remote pages.
                    w_pre_est, w_pre_bound, merged = weight_est, weight_lower, False
                else:
                    has_kv = None if row["weight_burst_bytes"] is None else kv_burst_l > 0
                    (w_pre_est, w_pre_bound), (kv_est, kv_bound), merged = _traced_layer_phases(
                        row, est, event, has_kv, weight_lower, read_ns, meta["selection"],
                    )
                    if merged and options.kv_release != "auto":
                        raise ValueError("Explicit kv_release needs separate weight and KV timings")
                    if event is None and weight_stack_proxy:
                        # A single-stack proxy only observes stack 0, which may hold one
                        # fewer page than the busiest stack across a round boundary.
                        w_pre_bound = max(w_pre_bound, weight_lower)
                        if w_pre_est is not None:
                            w_pre_est = max(w_pre_est, weight_est)
                w_pre_est, w_pre_bound = _apply_shared_link_floor(
                    w_pre_est, w_pre_bound, w_transfer + (link_bytes_l if merged else 0.0), pkg.shared_link_gb_s,
                )
                merged_weight_timing |= merged
                if merged:
                    link_bytes_l = 0.0
            elif w_total:
                w_pre_est, w_pre_bound, _ = weight_hbf_time_ns(w_pre, include_layer_overhead=True)
                w_post_est, w_post_bound, _ = weight_hbf_time_ns(w_post, include_layer_overhead=True)
            kv_est, kv_bound = _apply_shared_link_floor(kv_est, kv_bound, link_bytes_l, pkg.shared_link_gb_s)
            comparable_pre = comparable_bound(w_pre_est, w_pre_bound)
            comparable_kv = comparable_bound(kv_est, kv_bound)
            capped = (comparable_pre, comparable_kv) != (w_pre_bound, kv_bound)
            terms[-1].update(
                hbf_pre_read_cold_bound_ns=w_pre_bound,
                hbf_kv_read_cold_bound_ns=kv_bound,
                hbf_bound_cap_source=("event" if event is not None else "estimate") if capped else None,
            )
            h_w_pre_by_kind["est"].append(w_pre_est)
            h_w_post_by_kind["est"].append(w_post_est)
            h_w_pre_by_kind["bound"].append(comparable_pre)
            h_w_post_by_kind["bound"].append(w_post_bound)

            h_by_kind["est"].append(kv_est)
            h_by_kind["bound"].append(comparable_kv)

        # LM head HBF weight read time (0 when weights == 'hbm' or LM head is on HBM).
        w_lm_by_kind = {"est": 0.0, "bound": 0.0}
        if has_hbf_weights and weight_split.lm_head_hbf_bytes > 0.0:
            lm_row = lm_head_rows.get(step)
            lm_analytic_est, lm_analytic_bound, _ = weight_hbf_time_ns(
                weight_split.lm_head_hbf_bytes, include_layer_overhead=True,
            )
            if lm_row is None:
                lm_est, lm_bound = lm_analytic_est, lm_analytic_bound
            else:
                lm_est = _number(lm_row.get("est_ns"), "est_ns", optional=True)
                lm_bound = _number(lm_row["bound_ns"], "bound_ns")
                if event_layer_times is None and weight_stack_proxy:
                    lm_bound = max(lm_bound, lm_analytic_bound)
                    if lm_est is not None:
                        lm_est = max(lm_est, lm_analytic_est)
            if event_layer_times is not None:
                lm_est = event_layer_times[step, model.layers]
                if isinstance(lm_est, EventLayerTime):
                    lm_est = lm_est.total_ns
            lm_est, lm_bound = _apply_shared_link_floor(
                lm_est, lm_bound, head_transfers[step], pkg.shared_link_gb_s,
            )
            w_lm_by_kind = {"est": lm_est, "bound": comparable_bound(lm_est, lm_bound)}

        attn = [term["attn_staged_ns" if options.staged else "attn_ns"] for term in terms]
        gpu_work = [ns for layer in zip(pre, attn, post) for ns in layer]
        work = sum(gpu_work)
        gpu_hbm = [_hbm_read_ns(nbytes, bandwidth) for nbytes in gpu_hbm_bytes]
        write = [_hbm_read_ns(nbytes, bandwidth) for nbytes in write_bytes]
        head_write_bytes = head_transfers[step] if stage_in_hbm else 0.0
        head_write = _hbm_read_ns(head_write_bytes, bandwidth)
        total_hbm_reads = sum(gpu_hbm_bytes) + head_hbm
        total_hbm_writes = sum(write_bytes) + head_write_bytes
        hbm_floor = _hbm_read_ns(total_hbm_reads + total_hbm_writes, bandwidth)
        tpot, waits, wait_share, gaps, idle_windows = {}, {}, {}, {}, {}
        for kind in ("est", "bound"):
            h = h_by_kind[kind]
            w_lm = w_lm_by_kind[kind]
            layer_reads = [ns for phase in zip(h_w_pre_by_kind[kind], h, h_w_post_by_kind[kind]) for ns in phase]
            if any(value is None for value in layer_reads) or w_lm is None:
                tpot[kind], waits[kind], wait_share[kind] = None, [None] * len(rows), None
                gaps[kind] = [None] * len(rows)
                idle_windows[kind] = None
                continue
            if options.mode == "ideal":
                total = max(sum(layer_reads), work, sum(gpu_hbm) + sum(write))
                wait, per_layer = max(0.0, total - work) if math.isfinite(total) else math.inf, None
                # Preserve the ideal overlap convention for a head resident on HBM.
                step_time = (max(sum(layer_reads) + w_lm, work + head, hbm_floor)
                             if w_lm else max(total + head, hbm_floor))
                idle = max(0.0, step_time + layer_overhead_total - sum(layer_reads) - w_lm)
                # Ideal overlap supplies a time bound with synthetic, evenly distributed idle time.
                windows = [(3 * layer, idle / len(rows)) for layer in range(len(rows))]
            else:
                total, wait, per_layer, windows = _scheduled_layers(layer_reads, write, gpu_work, gpu_hbm, options)
                step_time = total + w_lm + head_write + head
                if math.isfinite(step_time):
                    tail = head_write + head + layer_overhead_total + max(0.0, hbm_floor - step_time)
                    windows = _finish_idle_windows(windows, w_lm, tail)
            tpot[kind] = max(step_time, hbm_floor) + layer_overhead_total
            idle_windows[kind] = windows if math.isfinite(tpot[kind]) else None
            idle_by_layer = [0.0] * len(rows) if idle_windows[kind] is not None else [math.inf] * len(rows)
            for phase, duration in idle_windows[kind] or ():
                idle_by_layer[min(phase // 3, len(rows) - 1)] += duration
            gaps[kind] = idle_by_layer
            waits[kind] = per_layer or [None] * len(rows)
            # Layer-only wait share: total excludes step-level overhead and the
            # HBM bandwidth floor included in TPOT.
            if total and math.isfinite(total):
                wait_share[kind] = wait / total
            elif wait == 0:
                wait_share[kind] = 0.0
            else:
                wait_share[kind] = None
        hbm_tpot = sum(p + a + q for p, a, q in zip(hbm_pre, hbm_attn, hbm_post)) + hbm_extra
        if use_aic:
            timing_sources.append({
                "step": step,
                "hybrid": {"aic_ns": hybrid_table + hybrid_attn_table,
                           "analytic_ns": hybrid_analytic + sum(attn) - hybrid_attn_table,
                           "fixed_ns": layer_overhead_total},
                "hbm": {"aic_ns": hbm_table + hbm_attn_table, "analytic_ns": hbm_analytic + hbm_attn_analytic,
                        "fixed_ns": layer_overhead_total},
            })
        for layer, (_, term, ha) in enumerate(zip(rows, terms, hbm_attn)):
            w_pre_est = h_w_pre_by_kind["est"][layer]
            kv_est = h_by_kind["est"][layer]
            w_post_est = h_w_post_by_kind["est"][layer]
            est_parts = (w_pre_est, kv_est, w_post_est)
            h_est_l = None if None in est_parts else sum(est_parts)
            h_bnd_l = h_by_kind["bound"][layer] + h_w_pre_by_kind["bound"][layer] + h_w_post_by_kind["bound"][layer]
            i = layer * 3
            layer_out.append({
                "step": step, "layer": layer,
                "hbf_est_ns": h_est_l, "hbf_bound_ns": h_bnd_l,
                "hbf_pre_read_est_ns": w_pre_est, "hbf_kv_read_est_ns": kv_est, "hbf_post_read_est_ns": w_post_est,
                "hbf_pre_read_bound_ns": h_w_pre_by_kind["bound"][layer],
                "hbf_kv_read_bound_ns": h_by_kind["bound"][layer],
                "hbf_post_read_bound_ns": h_w_post_by_kind["bound"][layer],
                "hbf_pre_read_cold_bound_ns": term["hbf_pre_read_cold_bound_ns"],
                "hbf_kv_read_cold_bound_ns": term["hbf_kv_read_cold_bound_ns"],
                "hbf_bound_cap_source": term["hbf_bound_cap_source"],
                "hbm_read_bytes": sum(gpu_hbm_bytes[i:i + 3]),
                "hbm_staging_read_bytes": term["hbm_staging_read_bytes"],
                "hbm_staging_write_kv_bytes": write_bytes[i + 1],
                "hbm_staging_write_weight_bytes": write_bytes[i] + write_bytes[i + 2],
                "pre_ns": pre[layer], "attn_compute_ns": term["attn_compute_ns"], "dequant_ns": term["dequant_ns"],
                "attn_ns": term["attn_ns"], "attn_staged_ns": term["attn_staged_ns"], "post_ns": post[layer],
                "hbm_layer_ns": hbm_pre[layer] + ha + hbm_post[layer], "attn_flops": term["attn_flops"],
                "wait_est_ns": waits["est"][layer], "wait_bound_ns": waits["bound"][layer],
                "hbf_gap_est_ns": gaps["est"][layer], "hbf_gap_bound_ns": gaps["bound"][layer],
            })
        buffer = staging_by_step[step]
        hbm_hbf_cap = cap if buffer == peak_staging else hybrid_capacity(staging_bytes=buffer)
        w_est_parts = h_w_pre_by_kind["est"] + h_w_post_by_kind["est"] + [w_lm_by_kind["est"]]
        w_est_tot = None if None in w_est_parts else sum(w_est_parts)
        w_bnd_tot = (sum(h_w_pre_by_kind["bound"]) + sum(h_w_post_by_kind["bound"])
                     + (w_lm_by_kind["bound"] or 0.0))
        last_weight_hbf_est = None if merged_weight_timing else w_est_tot
        any_merged_timing |= merged_weight_timing
        baseline_fits = None if hbm_all_kv_cap is None else hbm_all_kv_cap.hbm_fits
        compare = not (options.strict_hbm_fit and baseline_fits is False)
        step_out.append({
            "step": step, "tpot_hbf_est_ns": tpot["est"], "tpot_hbf_bound_ns": tpot["bound"],
            "tpot_hbm_ns": hbm_tpot,
            "tokens_per_s_hbf": None if tpot["est"] is None else batch / tpot["est"] * NS,
            "tokens_per_s_hbf_bound": batch / tpot["bound"] * NS,
            "tokens_per_s_hbm": batch / hbm_tpot * NS if compare else None,
            "hbf_over_hbm": _finite_ratio(tpot["est"], hbm_tpot) if compare else None,
            "hbf_over_hbm_bound": _finite_ratio(tpot["bound"], hbm_tpot) if compare else None,
            "gpu_ns": work + extra,
            "hbf_kv_transfer_bytes": hbf_kv_transfer_bytes,
            "hbf_weight_transfer_bytes": sum(weight_transfers[step]) + head_transfers[step],
            "hbm_read_bytes": total_hbm_reads, "hbm_staging_write_bytes": total_hbm_writes,
            "hbm_staging_read_bytes": (sum(term["hbm_staging_read_bytes"] for term in terms)
                                       + (weight_split.lm_head_hbf_bytes if stage_in_hbm else 0.0)),
            "hbm_staging_write_lm_head_bytes": head_write_bytes, "hbm_bandwidth_floor_ns": hbm_floor,
            "hbf_read_est_ns": None if tpot["est"] is None else sum(h_by_kind["est"]) + w_est_tot,
            "hbf_read_bound_ns": sum(h_by_kind["bound"]) + w_bnd_tot,
            "hbf_idle_windows_est": None if idle_windows["est"] is None else json.dumps(idle_windows["est"]),
            "hbf_idle_windows_bound": None if idle_windows["bound"] is None else json.dumps(idle_windows["bound"]),
            "hbf_wait_share": wait_share["est"], "hbf_wait_share_bound": wait_share["bound"],
            "hbm_fits": baseline_fits,
            "hbm_fits_hbf": hbm_hbf_cap.fits,
        })
    pre_avg = pre[0] if len(set(pre)) == 1 else sum(pre) / len(pre)
    post_avg = post[0] if len(set(post)) == 1 else sum(post) / len(post)
    context = {
        "model": model, "gpu": eff_gpu, "base_gpu": gpu, "options": options, "meta": meta, "scale": scale,
        "pre_ns": pre_avg, "post_ns": post_avg, "pre_layer_ns": pre, "post_layer_ns": post,
        "lm_head_ns": head, "weights_bytes": weights,
        "ridge_batch": (model.weight_bytes * flops / (2 * bandwidth)) if bandwidth > 0 else math.inf,
        # Packaging & capacity fields (R13.5)
        "attach": pkg.attach,
        "hbm_stacks": pkg.hbm_stacks,
        "hbf_stacks": pkg.hbf_stacks,
        "effective_hbm_gb": eff_gpu.hbm_gb,
        "effective_hbm_gb_s": eff_gpu.hbm_gb_s,
        "baseline_hbm_stacks": gpu.hbm_stacks,
        "baseline_hbm_gb": gpu.hbm_gb,
        "baseline_hbm_gb_s": gpu.hbm_gb_s,
        "read_unit": read_unit,
        "base_die_sram_per_stack_mib": pkg.base_die_sram_per_stack_mib,
        "base_die_sram_mib": pkg.base_die_sram_mib,
        "shared_link_gb_s": pkg.shared_link_gb_s,
        "hbm_weights_gb": cap.hbm_weights_gb,
        "hbm_activations_gb": cap.hbm_activations_gb,
        "hbm_staging_gb": cap.hbm_staging_gb,
        "hbm_pinned_kv_gb": cap.hbm_pinned_kv_gb,
        "hbm_required_gb": cap.hbm_required_gb,
        "sram_required_mib": cap.sram_required_mib,
        "sram_fits": cap.sram_fits,
        "hbf_fits_hbm": cap.fits,
        "hbm_fit_message": cap.message,
    }
    if event_layer_times is not None:
        context["hbf_timing"] = "hbfsim"
    if has_hbf_weights:
        context.update({
            "weights": options.weights,
            "weight_hbf_gb": weight_split.total_hbf_bytes / 1e9,
            "weight_hbm_gb": weight_split.total_hbm_bytes / 1e9,
            "weight_hbf_frac": weight_split.hbf_frac,
            "weight_hbf_decode_gb": weight_split.decode_hbf_bytes / 1e9,
            "weight_hbf_est_ns": last_weight_hbf_est,
        })
    context.update(weight_traffic_approximate=weight_traffic_approximate,
                   hbf_timing_merged=any_merged_timing, hbf_bound_capped=bound_capped)
    if use_aic:
        context["timing"] = "aic"
        context["aic_commit"] = aic_tables.commit if aic_tables is not None else None
        context["aic_tables_dir"] = str(aic_tables_dir)
        context["aic_tables_sha256"] = aic_tables.tables_sha256 if aic_tables is not None else None
        context["aic_framework"] = (aic_tables.framework if aic_tables is not None
                                    else (options.aic_framework or DEFAULT_FRAMEWORK))
        context["aic_version"] = (aic_tables.version if aic_tables is not None
                                  else (options.aic_version or DEFAULT_VERSION))
        context["aic_gpu"] = aic_tables.gpu if aic_tables is not None else None
        context["aic_hbm_bw_scale"] = bw_scale
        context["aic_fallbacks"] = list(aic_fallbacks)
        context["gpu_timing_sources"] = timing_sources
    return SystemResult(layer_out, step_out, assumptions(context), context)


def assumptions(context):
    """Every modelling assumption behind the result, as Chinese report lines."""
    model, gpu, options, meta = context["model"], context["gpu"], context["options"], context["meta"]
    batch, stacks, b = meta["batch"], meta["stacks"], meta["analysis_batch"]
    event_timing = context.get("hbf_timing") == "hbfsim"
    hbf_scope = (
        f"HBFSim 在 {stacks} 个 stack 上并行执行完整批次，耗时按层汇总。"
        if event_timing and meta["all_stacks"] else
        f"HBF 时间 h 是一个 stack 上 b = {b} 个请求的分析结果；{stacks} 个 stack 并行读，由同一块 GPU 驱动。"
        f"计算项和 HBM 项（attended_tokens、dequant_ops、hbm_bytes、burst_bytes）按 B/b = {context['scale']:g} 放大，"
        "h 不放大。"
    )
    hbf_time_source = (
        "est TPOT 使用 HBFSim 的逐层设备耗时（hbfsim_ns），bound TPOT 使用解析下界（bound_ns）。"
        if event_timing else
        "est TPOT 用 est_ns（整层设备视角，命令模型随配置），bound TPOT 用 bound_ns（下界）。"
        "某一步任一层 est_ns 为空时该步 est TPOT 为空，不回退到 bound。"
    )
    hbf_efficiency = (
        f"HBM 按 memory_eff = {gpu.memory_eff:g} 折算。HBFSim 计入本次配置的器件与主机接口时序。"
        if event_timing else
        f"效率不对称：HBM 按 memory_eff = {gpu.memory_eff:g} 折算；HBF 的 est 已含命令、R/B 和传输开销（按 MQSim 的命令"
        "模型校准），bound 是不含任何开销的下界。公平的对比是 est 对 HBM；bound 对 HBM 偏向 HBF。"
        "未给 --ucie-grade 时不计主机链路。"
    )
    ridge_str = f"{context['ridge_batch']:.0f}" if math.isfinite(context["ridge_batch"]) else "∞"
    if options.weights == "hbm":
        weight_line = (
            "权重全部放在 HBM（weights = hbm）。norm、bias、RoPE、残差加法、embedding 查表和采样不计时间；"
            "norm 与 bias 权重不计容量。"
        )
    else:
        weight_line = (
            f"权重放置为 `{options.weights}`（HBF 侧 {context['weight_hbf_gb']:.2f} GB、"
            f"HBM 侧 {context['weight_hbm_gb']:.2f} GB，占总权重 {context['weight_hbf_frac']:.1%}）："
            "HBF 侧权重按固定条带均匀分布到所有 HBF stack 与 bank，对应读时间从 HBM 移到 HBF；"
            "norm、bias、RoPE、残差加法、embedding 查表和采样不计时间；norm 与 bias 权重不计容量。"
        )
    lines = [
        "线性层（QKV 投影、输出投影、MLP）和 lm_head 按 roofline 计时：max(2·B·P / F, P·w / BW)，"
        "F = tensor_flops × compute_eff，BW = hbm_bytes_s × memory_eff，w = weight_bits / 8。"
        "每个序列每步只有一个 query token（不考虑投机解码）；lm_head 每步一次。",
        f"compute_eff = {gpu.compute_eff:g} 是 prefill 的 MFU 数字（假设），用于 decode；"
        f"按此值线性层在 B < {ridge_str} 时受 HBM 带宽限制（B* = w·F / (2·BW)）。",
        f"memory_eff = {gpu.memory_eff:g} 是 decode 能达到的 HBM 带宽比例（假设）。",
        f"tensor_flops 取 BF16 稠密峰值；weight_bits = {model.weight_bits} 只决定权重字节，不改变算力。",
        weight_line,
        "注意力 FLOPs = 2 × (q_heads / kv_heads) × E。E 按每组一个查询头的选中 token 数与 K、V 维数计算，"
        "并对请求与 KV head 求和。独立选块的 KV 读和反量化按选块并集计费。缺少 attended_elements 时用 "
        "attn_dims × attended_tokens。softmax、exp、缩放和选择打分的运算量省略。",
        f"反量化时间 = dequant_ops / (vector_ops × compute_eff)，vector_ops = {gpu.vector_ops / 1e12:g} TFLOP/s "
        "取该 GPU 非 tensor FP32 峰值（假设），与注意力矩阵乘串行相加。",
        hbf_scope,
        hbf_time_source,
        f"层内 pre、注意力、post 依次执行；每层另加 layer_overhead_ns = {gpu.layer_overhead_ns:g} ns（kernel 启动等，假设）。",
        f"全 HBM 基线采用原装 GPU（{context['baseline_hbm_stacks']} 栈 HBM，"
        f"{context['baseline_hbm_gb_s']:g} GB/s），KV 保持同一存储格式。"
        f"混合方案 HBF 读取单位为 `{context['read_unit']}`。",
        "容量：hbm_fits 计入全 HBM 方案的权重、全部驻留 KV、解码激活与工作区。"
        "hbm_fits_hbf 计入 HBM 权重、驻留 KV、解码激活与工作区，以及当前步暂存缓冲；"
        "仅 HBF 封装的激活、工作区和暂存缓冲计入基底裸片 SRAM。"
        "HBM 容量使用十进制 GB，CUDA 上下文和内存碎片省略。",
        hbf_efficiency,
        "decode 追加写（新 token 的 KV 写入 HBF）以及 HBF 编程、擦除对读的干扰不计。",
    ]
    if model.attention == "mla":
        lines.append(f"MLA 吸收式解码：kv_lora_rank = {model.kv_lora_rank}、rope_dim = {model.rope_dim}，"
                     f"每 token 每查询头注意 {model.default_attn_dims} 个元素；W_UK 计入 pre，W_UV 计入 post。")
    if model.experts:
        touched = model.experts_touched(batch)
        lines.append(f"MoE（{model.experts} 路由专家 + {model.shared_experts} 共享专家，每 token 激活 {model.top_k} 个）："
                     f"计算按每 token 激活专家计，权重读取按批内期望触达专家数 E(1−(1−k/E)^B) = {touched:.2f} "
                     "加共享专家计；采用 DP-attention 设定（单卡持有所属请求的 KV，不计专家并行通信）。")
    if batch % stacks and not (event_timing and meta["all_stacks"]):
        lines.append(f"B mod N = {batch % stacks} ≠ 0：B/b 是平均近似，而 h 是最忙的 stack（b 个请求）的时间。")
    if options.mode == "serial" and not options.staged:
        lines.append("serial + stream：HBF KV 到达即供注意力消费，注意力与 KV 读取重叠。"
                     "HBF 权重直接供 GPU 消费，线性算子等待对应权重就绪。")
    elif options.mode == "serial":
        lines.append("serial + staged：权重和 KV 各阶段依次完成 HBF 读取、暂存写入及对应 GPU 消费。")
    elif options.mode == "prefetch":
        d = options.depth
        lines.append(f"prefetch:{d}：第 l 层的 HBF 读最早在第 l−{d + 1} 层计算结束后开始（缓冲 {d + 1} 层），"
                     "也不早于上一层完成暂存。每个 GPU 阶段以平均速率占用 HBM，预取写入使用同一带宽的余量。")
        if options.kv_release == "auto":
            lines.append("默认预取要求查询无关的稀疏选择。")
        else:
            release = {"previous": "上一层开始时（首层从当前步开始）", "current": "当前层开始时",
                       "query": "当前层 QKV 投影完成后"}[options.kv_release]
            lines.append(f"假设{release}已知确切的 KV 访问目标，忽略筛选成本和预测误差。")
    else:
        lines.append(f"ideal：按 kv_consume = {options.kv_consume} 汇总独立的 HBF、GPU 和 HBM 服务时间，"
                     "取其最大值作为各层耗时的乐观下界。")
    if options.weights != "hbm" and options.mode != "ideal":
        lines.append("QKV、注意力及后置线性层依次等待所需权重或 KV。轨迹含独立权重阶段时，整层权重在 QKV 前就绪。"
                     "只有合并读耗时的含权重轨迹将整个读取阶段放在 QKV 前。")
    if options.staged:
        d = options.depth + 1 if options.mode == "prefetch" else 1
        lines.append(f"暂存缓冲按 {d} 层计，每层预算取该步最大的 KV 传输字节数（按 B/b 折算）"
                     "与最大的 HBF 层权重字节数之和，并可由 LM head 复用，计入 hbm_fits_hbf。")
        if context["hbm_stacks"]:
            lines.append("暂存数据在 HBM 计一次写入和一次消费读取，与 HBM 常驻数据共享有效带宽。"
                         "逐层和逐步 CSV 记录流量，逐步 CSV 提供按有效带宽计算的服务下界。")
    lines.append("等待占比的分母 T 是各层时间之和，不含 lm_head 与 layer_overhead。")
    if (options.attach != "cascade" or options.hbm_stacks is not None
            or context.get("shared_link_gb_s") is not None):
        pkg_line = (
            f"封装配置：attach = `{context['attach']}`，有效 HBM {context['hbm_stacks']} stack"
            f"（{context['effective_hbm_gb']:g} GB、{context['effective_hbm_gb_s'] / 1e3:g} TB/s），"
            f"HBF {context['hbf_stacks']} stack。"
        )
        if context["attach"] == "hbf_only":
            pkg_line += (
                f"decode 暂存与激活工作空间放入 base-die SRAM"
                f"（{context['base_die_sram_per_stack_mib']:g} MiB × {context['hbf_stacks']} = "
                f"{context['base_die_sram_mib']:g} MiB）。"
            )
        if context.get("shared_link_gb_s") is not None:
            pkg_line += f"HBF 共享链路上限 = {context['shared_link_gb_s']:g} GB/s。"
        lines.append(pkg_line)
    if not context.get("hbf_fits_hbm", True):
        lines.append(f"容量警告：{context['hbm_fit_message']}")
    if context["weight_traffic_approximate"]:
        lines.append("旧分析表只有合并流量，按页对齐的常驻权重大小近似恢复权重与 KV 字节数。")
    if context["hbf_timing_merged"]:
        lines.append("旧计时只有合并读时长，静态选择按整段读完成后启动 QKV 投影估计。")
    if context["hbf_bound_capped"]:
        lines.append("设备解析下界高于对应的估计或实测阶段耗时时，排程下界采用该阶段的较短时长。")
    if options.timing == "aic":
        lines.append("HBM 预取争用按显式权重与 KV 字节计费，查表阶段的激活访问尚未转换为带宽预留。")
        commit_short = (context.get("aic_commit") or "none")[:12]
        lines.append(
            f"GPU 计时模式为 `aic`（AIConfigurator 实测查表，`{context.get('aic_framework')} "
            f"{context.get('aic_version')}`，提交 `{commit_short}`）："
            "decode 线性层（QKV、O、MLP、lm_head）查 GEMM 表，KV 全驻 HBM 的稠密注意力查 generation_attention 表。"
            "稀疏注意力、HBF 注意力和超出表覆盖范围的阶段使用解析估算。"
        )
        bw_sc = context.get("aic_hbm_bw_scale", 1.0)
        if 0 < bw_sc != 1.0:
            lines.append(
                f"AIC 查表带宽缩放：表数据在满配 {context['base_gpu'].hbm_stacks} HBM stack 下实测，"
                f"当前 {context['hbm_stacks']} HBM stack 按 HBM 带宽比 {bw_sc:g} 缩放内存受限 SOL。"
            )
        for fb in context.get("aic_fallbacks") or ():
            lines.append(f"AIC 查表回退：{fb}")
    return lines


def _ms(value):
    if value is None:
        return "—"
    if not math.isfinite(value):
        return "∞"
    return f"{value / 1e6:.3f}"


def _fits(value):
    return "—" if value is None else ("是" if value else "否")


def report_lines(result):
    """Chinese markdown section for system_report.md (or the run's report.md)."""
    context = result.context
    model, gpu, options, meta = context["model"], context["gpu"], context["options"], context["meta"]
    consume = "`staged`（prefetch 固定）" if options.mode == "prefetch" else f"`{options.kv_consume}`"
    event_timing = context.get("hbf_timing") == "hbfsim"
    batch_scope = "完整批次" if event_timing and meta["all_stacks"] else "每个 stack 的分析批 b"
    lines = [
        "# 系统级评估", "",
        f"模型 `{model.name}`：{model.layers} 层，hidden {model.hidden}，Q/KV head {model.q_heads}/{model.kv_heads}，"
        f"head_dim {model.head_dim}，权重 {context['weights_bytes'] / 1e9:.2f} GB。"
        f"GPU `{gpu.name}`：BF16 {gpu.tensor_flops / 1e12:g} TFLOP/s × {gpu.compute_eff:g}，"
        f"HBM {gpu.hbm_bytes_s / 1e12:g} TB/s × {gpu.memory_eff:g}，容量 {gpu.hbm_capacity / 1e9:g} GB"
        f"（{context['hbm_stacks']} HBM stack，装法 `{context['attach']}`）。", "",
        f"计算批 B = {meta['batch']}，HBF stack {meta['stacks']} 个，{batch_scope} = {meta['analysis_batch']}；"
        f"重叠方式 `{options.overlap}`，KV 消费 {consume}，选择 `{meta['selection'] or '未给出'}`，"
        f"KV 格式 `{meta['kv_format'] or '未给出'}`。"
        f"每层 pre {context['pre_ns'] / 1e3:.1f} µs、post {context['post_ns'] / 1e3:.1f} µs，"
        f"lm_head {context['lm_head_ns'] / 1e3:.1f} µs。", "",
    ]
    if not context.get("hbf_fits_hbm", True):
        lines += [f"> 容量警告：{context['hbm_fit_message']}", ""]
    if event_timing:
        lines += ["HBF 设备读时间取自 HBFSim 的逐层事件仿真。", ""]
    if options.timing == "aic":
        commit_short = (context.get("aic_commit") or "none")[:12]
        lines += [
            f"GPU 计时：`aic`（`{context.get('aic_framework')} {context.get('aic_version')}`，提交 `{commit_short}`）。",
            "",
        ]
    lines += [
        "## 每步结果", "",
        "TPOT 单位 ms。tok/s 与 HBF/HBM 用 est（为空时见 bound 列）；等待占比是计算等待 HBF 的时间占各层时间之和的比例。", "",
        "| Step | TPOT HBF est | TPOT HBF bound | TPOT HBM | HBF tok/s | HBM tok/s | HBF/HBM | HBF/HBM（bound） "
        "| GPU 计算 | 等待占比 | KV 全放 HBM 放得下 | HBF 方案 HBM 放得下 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in result.steps:
        lines.append(
            f"| {row['step']} | {_ms(row['tpot_hbf_est_ns'])} | {_ms(row['tpot_hbf_bound_ns'])} | "
            f"{_ms(row['tpot_hbm_ns'])} | "
            f"{'—' if row['tokens_per_s_hbf'] is None else format(row['tokens_per_s_hbf'], '.0f')} | "
            f"{'—' if row['tokens_per_s_hbm'] is None else format(row['tokens_per_s_hbm'], '.0f')} | "
            f"{'—' if row['hbf_over_hbm'] is None else format(row['hbf_over_hbm'], '.2f')} | "
            f"{'—' if row['hbf_over_hbm_bound'] is None else format(row['hbf_over_hbm_bound'], '.2f')} | "
            f"{_ms(row['gpu_ns'])} | "
            f"{'—' if row['hbf_wait_share'] is None else format(row['hbf_wait_share'], '.3f')} | "
            f"{_fits(row['hbm_fits'])} | {_fits(row['hbm_fits_hbf'])} |")
    if context.get("gpu_timing_sources"):
        lines += [
            "", "## GPU 计时来源", "",
            "以下时间单位为 ms。查表时间包含插值或带宽缩放，解析时间包含 roofline 和混合方案的注意力阶段。"
            "查表占比以各项重叠前的 GPU/HBM 工作时间之和为分母。", "",
            "| Step | 方案 | AIC 查表 | 解析估算 | 固定开销 | 查表占比 |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for step in context["gpu_timing_sources"]:
            for key, label in (("hybrid", "HBF 混合方案"), ("hbm", "全 HBM")):
                source = step[key]
                fraction = _finite_ratio(source["aic_ns"], sum(source.values()))
                share = "—" if fraction is None else f"{fraction:.1%}"
                lines.append(f"| {step['step']} | {label} | {_ms(source['aic_ns'])} | "
                             f"{_ms(source['analytic_ns'])} | {_ms(source['fixed_ns'])} | {share} |")
    lines += ["", "## 假设", ""] + [f"- {line}" for line in result.assumptions]
    return lines


def write_outputs(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_table(directory / "system_layers.csv", result.layers)
    write_table(directory / "system_steps.csv", result.steps)
    (directory / "system_report.md").write_text("\n".join(report_lines(result)) + "\n")


def _parse_field(text):
    if text is None or text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return float(text)


def read_layers(path):
    """Group 1 rows of analysis_layers.csv as evaluate() input; empty fields parse as None."""
    with open(path, newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("group") == "1"]
    if not rows:
        raise ValueError(f"{path} has no group 1 rows")
    keys = ROW_KEYS + ("attn_dims", "pages")
    return [{key: _parse_field(row[key]) for key in keys if key in row} for row in rows]


def reconcile_event_layer_times(event_rows, analysis_rows=()):
    """Match decode event timings to group-1 analysis, checking host read counts when available."""
    expected = {
        (_count(row.get("step"), "analysis step"), _count(row.get("layer"), "analysis layer")):
            _count(row["pages"], "analysis read pages")
        for row in analysis_rows if row.get("pages") is not None
    }
    times = {}
    for row in event_rows:
        step = row["step"]
        if type(step) is int and step < 0:
            continue
        key = (_count(step, "HBFSim step"), _count(row["layer"], "HBFSim layer"))
        if key in times:
            raise ValueError(f"Duplicate HBFSim timing for step {key[0]}, layer {key[1]}")
        writes = _count(row.get("write_pages"), "HBFSim write pages", optional=True)
        if writes:
            raise ValueError(f"HBFSim decode timing for step {key[0]}, layer {key[1]} contains writes")
        duration = row["hbfsim_ns"]
        if row.get("read_pages") is not None:
            reads = _count(row["read_pages"], "HBFSim read pages")
            expected_reads = expected.get(key)
            if expected_reads is not None and reads != expected_reads:
                raise ValueError(f"HBFSim read page count mismatch for step {key[0]}, layer {key[1]}: "
                                 f"analysis has {expected_reads}, device has {reads}")
            if expected_reads == reads == writes == 0:
                ns = _number(duration, f"HBFSim timing for step {key[0]}, layer {key[1]}")
                if ns > 0:
                    raise ValueError(f"HBFSim timing for step {key[0]}, layer {key[1]} must be zero with no reads or writes")
        weight_ns = row.get("hbfsim_weight_ns")
        times[key] = duration if weight_ns is None else EventLayerTime(duration, weight_ns)
    for (step, layer), reads in expected.items():
        if reads and (step, layer) not in times:
            raise ValueError(f"Missing HBFSim timing for step {step}, layer {layer} ({reads} read pages)")
    return times


def read_event_layer_times(path, analysis_rows=()):
    """Read decode durations from HBFSim layers.csv and reconcile optional page counts."""
    if not path.exists():
        # HBFSim omits layers.csv when no pages were sent.
        return reconcile_event_layer_times((), analysis_rows)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ("step", "layer", "hbfsim_ns")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain {', '.join(fields)}")

        def decode_rows():
            for row in reader:
                step = _parse_field(row["step"])
                if type(step) is int and step < 0:
                    continue
                yield {"step": step} | {key: _parse_field(row.get(key))
                                        for key in ("layer", "hbfsim_ns", "hbfsim_weight_ns", "read_pages", "write_pages")}

        return reconcile_event_layer_times(decode_rows(), analysis_rows)


def _check_event_submit_settings(config, meta):
    """Validate the saved submission settings when both artifacts carry them."""
    backend = config.get("backend") or {}
    for field in ("submit", "inflight_pages", "refill_pages"):
        configured = backend.get("hbfsim_" + field)
        replayed = meta.get(field)
        if configured is not None and replayed is not None and configured != replayed:
            raise ValueError(f"HBFSim {field} mismatch: config.json has {configured!r}, meta.json has {replayed!r}")


def event_replay_fingerprints(directory):
    """Fingerprint the two input tables of a saved HBFSim system replay."""
    from ...backends.hbfsim.build import sha256

    paths = (directory / name for name in ("analysis_layers.csv", "layers.csv"))
    return {path.name: sha256(path) if path.is_file() else None for path in paths}


def _check_event_replay_fingerprints(directory, recorded):
    if recorded is None:
        return  # Artifacts from earlier runs carry only structural checks.
    for name, digest in event_replay_fingerprints(directory).items():
        if not isinstance(recorded, Mapping) or name not in recorded or recorded[name] != digest:
            raise ValueError(f"HBFSim replay fingerprint mismatch for {name}")


def check_shape(shape, model, analysis_batch):
    """The analysed storage shape must be the model's, with kv_heads = model KV heads x analysis batch."""
    if not shape:
        return
    if (shape.get("layers") != model.layers or shape.get("head_dim") != model.head_dim
            or shape.get("kv_heads") != model.kv_heads * analysis_batch):
        raise ValueError(f"meta.json shape {shape} does not match model {model.name} "
                         f"({model.layers} layers, {model.kv_heads} KV heads, head_dim {model.head_dim}) "
                         f"with analysis batch {analysis_batch}")


def aic_source_metadata(result):
    """Resolved AIC provenance for an initial run or a system re-evaluation."""
    if result.context.get("timing") != "aic":
        return {}
    return {key: result.context[key]
            for key in ("timing", *AIC_SOURCE_FIELDS, "aic_tables_dir", "aic_fallbacks")}


def _evaluated_system_metadata(system, result):
    context = result.context
    options = context["options"]
    model, gpu = context["model"], context["base_gpu"]
    saved = system | context["meta"] | asdict(options) | {
        "model": model.name,
        "gpu": gpu.name,
        "model_spec": asdict(model),
        "gpu_spec": asdict(gpu),
        "hbf_stacks": context["hbf_stacks"],
        "effective_hbm_stacks": context["hbm_stacks"],
        "effective_hbm_gb": context["effective_hbm_gb"],
        "effective_hbm_gb_s": context["effective_hbm_gb_s"],
        "baseline_hbm_stacks": context["baseline_hbm_stacks"],
        "baseline_hbm_gb": context["baseline_hbm_gb"],
        "baseline_hbm_gb_s": context["baseline_hbm_gb_s"],
        "base_die_sram_total_mib": context["base_die_sram_mib"],
        "hbf_fits_hbm": context["hbf_fits_hbm"],
    }
    for field in ("aic_commit", "aic_gpu", "aic_tables_sha256", "aic_fallbacks",
                  "weight_hbf_gb", "weight_hbm_gb", "weight_hbf_share"):
        saved.pop(field, None)
    if "weight_hbf_gb" in context:
        saved.update(weight_hbf_gb=context["weight_hbf_gb"], weight_hbm_gb=context["weight_hbm_gb"],
                     weight_hbf_share=context["weight_hbf_frac"])
    if options.aic_tables_dir is not None:
        saved["aic_tables_dir"] = str(Path(options.aic_tables_dir).resolve())
    saved.update(aic_source_metadata(result))
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hbf system",
                                     description="Re-evaluate the system model of a finished analysis run.")
    parser.add_argument("run_dir", type=Path, help="run directory with analysis_layers.csv and meta.json")
    parser.add_argument("--model", help="model preset, JSON text or JSON file (default: meta.json)")
    parser.add_argument("--gpu", help="GPU preset, JSON text or JSON file (default: meta.json)")
    parser.add_argument("--batch", type=int, help="compute batch B (default: meta.json)")
    parser.add_argument("--stacks", type=int, help="HBF stacks N (default: meta.json)")
    parser.add_argument("--selection", choices=SELECTIONS,
                        help="static or dynamic page selection (default: meta.json); dynamic prefetch needs --kv-release")
    add_options(parser, SystemOptions, defaults_to_none=True)
    add_options(parser, WeightOptions, defaults_to_none=True)
    parser.add_argument("--output", type=Path, help="output directory (default: RUN_DIR)")
    args = parser.parse_args(argv)
    try:
        meta = json.loads((args.run_dir / "meta.json").read_text())
    except OSError as error:
        parser.error(f"{args.run_dir} is not a finished run directory ({error})")
    system = dict(meta.get("system") or {})
    if meta.get("weights") and "weights_in_trace" not in system:
        weights = meta["weights"]
        system["weights_in_trace"] = True
        system.setdefault("weights", weights.get("mode", "hbf"))
        for key in ("weight_hbf_frac", "weight_hbf_layers"):
            if key in weights:
                system.setdefault(key, weights[key])
    # Keep the original device-run constraints separate from the last system evaluation.
    replay_system = meta.get("hbf_replay_system", system)
    event_timing = replay_system.get("hbf_timing") == "hbfsim"
    model_input = args.model if args.model is not None else system.get("model_spec", system.get("model"))
    gpu_input = args.gpu if args.gpu is not None else system.get("gpu_spec", system.get("gpu"))
    option_meta = system
    if event_timing:
        recorded = {"weights": "hbm"} | replay_system
        weight_fields = ("weights", "weight_hbf_frac", "weight_hbf_layers")
        for key in ("batch", "stacks", "selection", *weight_fields):
            requested = getattr(args, key)
            if requested is not None and requested != recorded.get(key):
                parser.error(f"--{key.replace('_', '-')} must match the recorded HBFSim run")
        option_meta = system | {key: recorded.get(key) for key in weight_fields}
        system = replay_system.copy()
    else:
        system = system.copy()
    if "attention_dense" not in system:
        system["attention_dense"] = ((meta.get("generator") or {}).get("mode") == "dense"
                                     and not meta.get("kv_spec")
                                     and all(t.get("density", 1) == 1 for t in meta.get("tensors", ())))
    if "read_unit" not in system and not event_timing:
        system["read_unit"] = (meta.get("protocol") or {}).get("read_unit") or "page"
    for key in ("batch", "stacks", "selection"):
        if getattr(args, key) is not None:
            system[key] = getattr(args, key)
    for key, value in (("model", model_input), ("gpu", gpu_input)):
        if value is None:
            parser.error(f"--{key} is required: meta.json has no system.{key}")
    if system.get("batch") is None:
        parser.error("--batch is required: meta.json has no system.batch")
    try:
        model, gpu = load_model(model_input), load_gpu(gpu_input)
        if event_timing:
            recorded_model = replay_system.get("model_spec", replay_system.get("model"))
            if model_input != recorded_model:
                try:
                    matches = model == load_model(recorded_model)
                except ValueError:
                    # Older runs can record an unknown custom name without its settings.
                    matches = model.name == recorded_model
                if not matches:
                    field = "--model" if args.model is not None else "meta.json system model"
                    raise ValueError(f"{field} must match the recorded HBFSim run")
        shape = meta.get("shape")
        if system.get("analysis_batch") is None and shape:
            # A run without system metadata analysed shape.kv_heads / model KV heads requests per stack.
            if shape.get("kv_heads", 0) % model.kv_heads:
                raise ValueError(f"meta.json shape has {shape.get('kv_heads')} KV heads, not a multiple of "
                                 f"{model.name}'s {model.kv_heads}")
            system["analysis_batch"] = shape["kv_heads"] // model.kv_heads
        opt_values = (option_overrides(args, SystemOptions, option_meta)
                      | option_overrides(args, WeightOptions, option_meta))
        options = SystemOptions(**opt_values)
        check_shape(meta.get("shape"), model, system_meta(system)["analysis_batch"])
        event_times = None
        if event_timing:
            _check_event_replay_fingerprints(args.run_dir, meta.get("hbf_event_artifact_sha256"))
            config_path = args.run_dir / "config.json"
            if config_path.is_file():
                _check_event_submit_settings(json.loads(config_path.read_text()), meta)
        layer_rows = read_layers(args.run_dir / "analysis_layers.csv")
        address_path = args.run_dir / "addr.npz"
        if (system.get("weights_in_trace") and address_path.is_file()
                and any(row.get("weight_burst_bytes") is None for row in layer_rows)):
            from ...frontend.addrtrace import read_weight_burst_bytes
            weight_traffic = read_weight_burst_bytes(address_path)
            for row in layer_rows:
                if row.get("weight_burst_bytes") is None:
                    row["weight_burst_bytes"] = weight_traffic.get((row["step"], row["layer"]), 0)
        if event_timing:
            event_times = read_event_layer_times(args.run_dir / "layers.csv", layer_rows)
        if options.timing == "aic":
            # A separate command must see any changes to the dataset made since the last evaluation.
            clear_aic_cache()
        result = evaluate(layer_rows, model, gpu, options, system, event_layer_times=event_times)
        source_override = any(getattr(args, key) is not None
                              for key in ("gpu", "timing", "aic_framework", "aic_version", "aic_tables_dir"))
        if options.timing == "aic" and not source_override and "aic_commit" in option_meta:
            if any(option_meta[key] != result.context[key] for key in AIC_SOURCE_FIELDS if key in option_meta):
                raise ValueError("AIConfigurator timing source changed since the saved run. "
                                 "Pass --timing aic to accept the current source, --aic-tables-dir to select "
                                 "another dataset, or --timing roofline to use analytical timing.")
        explicit = any(value is not None and value is not False
                       for key, value in vars(args).items() if key not in ("run_dir", "output"))
        # A plain roofline evaluation of legacy input still writes only the system reports.
        updated = None
        if event_timing or explicit or options != SystemOptions() or "timing" in system:
            updated = meta | {"system": _evaluated_system_metadata(system, result)}
            if event_timing:
                updated.setdefault("hbf_replay_system", replay_system)
    except (OSError, ValueError, NotImplementedError) as error:
        parser.error(str(error))
    out_dir = args.output or args.run_dir
    write_outputs(result, out_dir)
    if updated is not None:
        (Path(out_dir) / "meta.json").write_text(json.dumps(updated, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
