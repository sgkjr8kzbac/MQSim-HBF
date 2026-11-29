"""GPU roofline specifications, preset loader, and GPU prefill rate (hbf.ext.system)."""
import math
from dataclasses import dataclass
from pathlib import Path

from ...models import _load, presets

GPUS = Path(__file__).resolve().parent / "gpus.json"


def _positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _nonneg_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@dataclass(frozen=True)
class GpuSpec:
    """Roofline parameters of one GPU. Rates are peak values; the efficiencies derate them.

    HBM is modeled as ``hbm_stacks`` identical stacks of ``hbm_stack_gb`` GB and
    ``hbm_stack_bw_gb_s`` GB/s each. Aggregate ``hbm_bytes_s`` and ``hbm_capacity`` (and the
    ``hbm_gb`` / ``hbm_gb_s`` properties) are derived automatically from the per-stack fields,
    and may also be passed directly for backward compatibility.
    """
    name: str
    tensor_flops: float  # dense BF16 tensor-core FLOP/s
    vector_ops: float  # non-tensor op/s used for dequantization
    hbm_bytes_s: float | None = None
    hbm_capacity: int | None = None  # bytes
    compute_eff: float = .5
    memory_eff: float = .8
    layer_overhead_ns: float = 0
    source: str = ""
    hbm_stacks: int = 1
    hbm_stack_gb: float | None = None
    hbm_stack_bw_gb_s: float | None = None

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name
                or not _positive_number(self.tensor_flops) or not _positive_number(self.vector_ops)
                or not all(_positive_number(e) and e <= 1 for e in (self.compute_eff, self.memory_eff))
                or type(self.layer_overhead_ns) not in (int, float) or not math.isfinite(self.layer_overhead_ns)
                or self.layer_overhead_ns < 0 or not isinstance(self.source, str)
                or type(self.hbm_stacks) is not int or self.hbm_stacks < 0):
            raise ValueError(f"Invalid GPU spec {self}: need a name, positive finite rates and capacity, "
                             "non-negative integer hbm_stacks, efficiencies in (0, 1] and a non-negative "
                             "layer overhead")

        # Resolve HBM bandwidth: aggregate hbm_bytes_s <-> hbm_stacks * hbm_stack_bw_gb_s * 1e9.
        if self.hbm_bytes_s is not None:
            if not _nonneg_number(self.hbm_bytes_s):
                raise ValueError(f"Invalid GPU spec {self}: hbm_bytes_s must be finite and non-negative")
            if self.hbm_stacks > 0 and self.hbm_bytes_s <= 0:
                raise ValueError(f"Invalid GPU spec {self}: hbm_bytes_s must be positive when hbm_stacks > 0")
            if self.hbm_stacks == 0 and self.hbm_bytes_s != 0:
                raise ValueError(f"Invalid GPU spec {self}: hbm_bytes_s must be 0 when hbm_stacks == 0")
            if self.hbm_stacks > 0:
                object.__setattr__(self, "hbm_stack_bw_gb_s", float(self.hbm_bytes_s) / (self.hbm_stacks * 1e9))
            elif self.hbm_stack_bw_gb_s is None:
                object.__setattr__(self, "hbm_stack_bw_gb_s", 0.0)
            elif not _nonneg_number(self.hbm_stack_bw_gb_s):
                raise ValueError(f"Invalid GPU spec {self}: hbm_stack_bw_gb_s must be finite and non-negative")
        else:
            if self.hbm_stack_bw_gb_s is None:
                if self.hbm_stacks == 0:
                    object.__setattr__(self, "hbm_stack_bw_gb_s", 0.0)
                else:
                    raise ValueError(f"Invalid GPU spec {self}: need hbm_bytes_s or hbm_stack_bw_gb_s")
            elif not (_nonneg_number(self.hbm_stack_bw_gb_s) if self.hbm_stacks == 0
                      else _positive_number(self.hbm_stack_bw_gb_s)):
                raise ValueError(f"Invalid GPU spec {self}: invalid hbm_stack_bw_gb_s")
            object.__setattr__(self, "hbm_bytes_s", float(self.hbm_stacks * self.hbm_stack_bw_gb_s * 1e9))

        # Resolve HBM capacity: aggregate hbm_capacity <-> hbm_stacks * hbm_stack_gb * 1e9.
        if self.hbm_capacity is not None:
            if not _nonneg_number(self.hbm_capacity):
                raise ValueError(f"Invalid GPU spec {self}: hbm_capacity must be finite and non-negative")
            if self.hbm_stacks > 0 and self.hbm_capacity <= 0:
                raise ValueError(f"Invalid GPU spec {self}: hbm_capacity must be positive when hbm_stacks > 0")
            if self.hbm_stacks == 0 and self.hbm_capacity != 0:
                raise ValueError(f"Invalid GPU spec {self}: hbm_capacity must be 0 when hbm_stacks == 0")
            if self.hbm_stacks > 0:
                object.__setattr__(self, "hbm_stack_gb", float(self.hbm_capacity) / (self.hbm_stacks * 1e9))
            elif self.hbm_stack_gb is None:
                object.__setattr__(self, "hbm_stack_gb", 0.0)
            elif not _nonneg_number(self.hbm_stack_gb):
                raise ValueError(f"Invalid GPU spec {self}: hbm_stack_gb must be finite and non-negative")
        else:
            if self.hbm_stack_gb is None:
                if self.hbm_stacks == 0:
                    object.__setattr__(self, "hbm_stack_gb", 0.0)
                else:
                    raise ValueError(f"Invalid GPU spec {self}: need hbm_capacity or hbm_stack_gb")
            elif not (_nonneg_number(self.hbm_stack_gb) if self.hbm_stacks == 0
                      else _positive_number(self.hbm_stack_gb)):
                raise ValueError(f"Invalid GPU spec {self}: invalid hbm_stack_gb")
            object.__setattr__(self, "hbm_capacity", int(round(self.hbm_stacks * self.hbm_stack_gb * 1e9)))

    def with_hbm_stacks(self, n: int) -> "GpuSpec":
        """Return a copy scaled linearly to ``n`` HBM stacks (``n >= 0``), keeping compute FLOP/s unchanged."""
        if type(n) is not int or n < 0:
            raise ValueError(f"hbm_stacks must be a non-negative integer, got {n!r}")
        return GpuSpec(
            name=self.name,
            tensor_flops=self.tensor_flops,
            vector_ops=self.vector_ops,
            compute_eff=self.compute_eff,
            memory_eff=self.memory_eff,
            layer_overhead_ns=self.layer_overhead_ns,
            source=self.source,
            hbm_stacks=n,
            hbm_stack_gb=self.hbm_stack_gb,
            hbm_stack_bw_gb_s=self.hbm_stack_bw_gb_s,
        )

    @property
    def hbm_gb(self) -> float:
        """Total HBM capacity in decimal GB (``hbm_stacks * hbm_stack_gb``)."""
        return self.hbm_capacity / 1e9

    @property
    def hbm_gb_s(self) -> float:
        """Total peak HBM bandwidth in GB/s (``hbm_stacks * hbm_stack_bw_gb_s``)."""
        return self.hbm_bytes_s / 1e9

    @property
    def flops(self):
        """Effective tensor FLOP/s."""
        return self.tensor_flops * self.compute_eff

    @property
    def vector(self):
        """Effective vector op/s (dequantization)."""
        return self.vector_ops * self.compute_eff

    @property
    def bandwidth(self):
        """Effective HBM bytes/s."""
        return self.hbm_bytes_s * self.memory_eff


def load_gpu(name_or_json):
    return _load(GpuSpec, name_or_json, GPUS)


def prefill_tok_s(model, gpu, tokens):
    """Analytic prefill rate: FLOP/token = 2P + attn_flops(S) at the GPU's compute_eff (params.md section 6)."""
    s = max(tokens, 1)
    if not model.experts and not model.layer_pattern and model.attention == "gqa":
        params = model.layers * model.layer_params + model.embedding_params
        return gpu.flops / (2 * params + 2 * model.layers * model.q_heads * model.head_dim * s)
    params = model.active_params if model.experts else model.total_params
    attn_per_tok = 0
    for layer in range(model.layers):
        kind = model.layer_kind(layer)
        if kind == "S":
            continue
        span = min(s, model.window) if kind == "L" else s
        attn_per_tok += model.q_heads * model.default_attn_dims * span
    return gpu.flops / (2 * params + attn_per_tok)


def aic_prefill_tok_s(model, gpu, tokens, *, batch=1, framework=None, version=None, tables_dir=None, kv_format="bf16"):
    """Prefill rate (tok/s) via AIConfigurator GEMM + context_attention tables, falling back to roofline."""
    from .aic import aic_prefill_time_ns, load_aic_tables

    tables = load_aic_tables(gpu.name, framework=framework, version=version, tables_dir=tables_dir)
    if tables is None:
        return prefill_tok_s(model, gpu, tokens)
    total_ns, _ = aic_prefill_time_ns(tables, model, tokens, batch=batch, kv_format=kv_format)
    if total_ns is None or total_ns <= 0 or not math.isfinite(total_ns):
        return prefill_tok_s(model, gpu, tokens)
    s = max(int(tokens), 1)
    return (batch * s) / (total_ns / 1e9)
