"""AIConfigurator lookup-table GPU timing and interpolation (``hbf.ext.system``).

Reads compact ``.npz`` + ``manifest.json`` tables extracted by ``scripts/aic_fetch.sh``
under ``.build/aiconfigurator/tables/`` using ONLY ``numpy`` and the Python stdlib
(zero ``pyarrow`` or ``aiconfigurator`` runtime dependencies).

Interpolation strategy (matching ``aiconfigurator-core``'s ``perf_interp`` engine):
- **GEMM**: exact ``(n, k)`` site evaluates its 1-D ``m``-curve (linear blend in-range,
  ``k_tail=3`` boundary utilization hold out-of-range); unknown ``(n, k)`` sites transfer
  utilization ``SOL / latency`` from up to 4 nearest covering sites in ``(log2(n), log2(k))``
  space using inverse-distance-squared weights (2.0-octave distance gate with single-axis
  scale-up frontier waiver for large-vocab LM heads).
- **Context attention**: nested grid over ``(num_heads, isl, batch_size)`` with
  ``sqrt``-space blending along ``isl`` (matching quadratic causal FLOPs), SOL-ratio
  correction on ragged single-survivor brackets, and log2-space modified-Shepard
  utilization hold past the collected staircase frontier.
- **Generation attention**: nested grid over ``(num_heads, batch_size, seq_len)``
  (``seq_len = step + 1``) with linear interior blending, ragged single-survivor
  SOL-ratio correction, and log2-space modified-Shepard utilization hold past the frontier.
- **Comm**: 1-D log-space interpolation over ``message_size`` for custom all-reduce / NCCL.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

NS_PER_MS = 1e6
DEFAULT_FRAMEWORK = "vllm"
DEFAULT_VERSION = "0.24.0"

_GEMM_DTYPE_BYTES = {
    "bfloat16": 2.0,
    "float16": 2.0,
    "fp8": 1.0,
    "fp8_static": 1.0,
    "int8": 1.0,
}

_KV_DTYPE_BYTES = {
    "bfloat16": 2.0,
    "float16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
}


def default_tables_dir() -> Path:
    """Default directory for extracted AIConfigurator ``.npz`` tables."""
    env_dir = os.environ.get("HBF_AIC_TABLES_DIR")
    if env_dir:
        return Path(env_dir)
    # hbf/ext/system/aic.py -> repo root is 4 levels up
    return Path(__file__).resolve().parents[3] / ".build" / "aiconfigurator" / "tables"


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _gemm_hardware(dtype: str, hw: dict) -> tuple[float, float]:
    flops_key = "fp8_tc_flops" if dtype in ("fp8", "fp8_static") else "bfloat16_tc_flops"
    tc_flops = float(hw.get(flops_key) or hw.get("bfloat16_tc_flops") or 0.0)
    mem_bw = float(hw.get("mem_bw") or 0.0)
    return tc_flops, mem_bw


def _gemm_sol_ms(m: float, n: float, k: float, dtype: str, limits: tuple[float, float]) -> float:
    tc_flops, mem_bw = limits
    if tc_flops <= 0 or mem_bw <= 0:
        return 0.0
    bpe = _GEMM_DTYPE_BYTES.get(dtype, 2.0)
    sol_math = 2.0 * m * n * k / tc_flops * 1000.0
    sol_mem = bpe * (m * n + m * k + n * k) / mem_bw * 1000.0
    return max(sol_math, sol_mem)


def _context_attn_sol_ms(
    n_heads: float,
    n_kv_lookup: int,
    head_dim: int,
    window_size: int,
    kv_dtype: str,
    fmha_dtype: str,
    s: float,
    b: float,
    hw: dict,
) -> float:
    n_kv = n_heads if n_kv_lookup == 0 else float(n_kv_lookup)
    h = float(head_dim)
    kv_bpe = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    flops_key = "fp8_tc_flops" if fmha_dtype == "fp8" else "bfloat16_tc_flops"
    attn_flops = float(hw.get(flops_key) or hw.get("bfloat16_tc_flops") or 0.0)
    mem_bw = float(hw.get("mem_bw") or 0.0)
    if attn_flops <= 0 or mem_bw <= 0:
        return 0.0
    if window_size > 0 and s > window_size:
        ops = 4.0 * b * s * float(window_size) * n_heads * h
    else:
        ops = 2.0 * b * (s * s) * n_heads * h
    mem_bytes = 2.0 * b * (2.0 * n_heads * s * h) + kv_bpe * b * (2.0 * n_kv * s * h)
    return max(ops / attn_flops, mem_bytes / mem_bw) * 1000.0


def _generation_attn_sol_ms(
    n_heads: float,
    n_kv_lookup: int,
    head_dim: int,
    window_size: int,
    kv_dtype: str,
    b: float,
    s: float,
    hw: dict,
) -> float:
    n_kv = n_heads if n_kv_lookup == 0 else float(n_kv_lookup)
    h = float(head_dim)
    kv_bpe = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    sm = int(hw.get("sm_version") or 0)
    flops_key = "fp8_tc_flops" if (kv_dtype == "fp8" and sm >= 89) else "bfloat16_tc_flops"
    attn_flops = float(hw.get(flops_key) or hw.get("bfloat16_tc_flops") or 0.0)
    mem_bw = float(hw.get("mem_bw") or 0.0)
    if attn_flops <= 0 or mem_bw <= 0:
        return 0.0
    kv_len = min(max(s - 1.0, 1.0), float(window_size)) if window_size > 0 else max(s - 1.0, 1.0)
    ops = 4.0 * b * n_heads * h * kv_len
    mem_bytes = b * (4.0 * n_heads * h + 2.0 * n_kv * kv_len * h * kv_bpe)
    return max(ops / attn_flops, mem_bytes / mem_bw) * 1000.0


# ---------------------------------------------------------------------------
# Generic 3-axis Grid resolver (context & generation attention)
# ---------------------------------------------------------------------------

def _first_lane_grid(lanes, grids, key):
    """The grid for ``key`` in the first lane (kernel source) that has one, or None."""
    for lane in lanes:
        grid = grids.get(lane, {}).get(key)
        if grid is not None:
            return grid
    return None


class _GridMiss(Exception):
    pass


class _GridOutOfRange(Exception):
    pass


class _NestedGrid3:
    """Nested 3-axis lookup tree ``a0 -> a1 -> a2 -> latency_ms`` with flat leaf cache."""

    def __init__(self, tree: dict[int, dict[int, dict[int, float]]]):
        self.tree = tree
        self.keys0 = sorted(tree)
        self.keys1 = {k0: sorted(m1) for k0, m1 in tree.items()}
        self.keys2 = {
            (k0, k1): sorted(m2)
            for k0, m1 in tree.items()
            for k1, m2 in m1.items()
        }
        # Pre-flatten leaves for fast modified-Shepard frontier hold in log2 space.
        pts = []
        lats = []
        for k0 in self.keys0:
            m1 = tree[k0]
            for k1 in self.keys1[k0]:
                m2 = m1[k1]
                for k2 in self.keys2[(k0, k1)]:
                    pts.append((float(k0), float(k1), float(k2)))
                    lats.append(float(m2[k2]))
        self.leaf_coords = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
        self.leaf_logs = np.log2(np.maximum(self.leaf_coords, 1e-12)) if pts else np.zeros((0, 3), dtype=np.float64)
        self.leaf_lats = np.array(lats, dtype=np.float64) if lats else np.zeros((0,), dtype=np.float64)

    def query(
        self,
        coords: tuple[float, float, float],
        sol_fn,
        *,
        sqrt_axis: int | None = None,
        nn_leaves: int = 4,
    ) -> float | None:
        if len(self.leaf_lats) == 0:
            return None
        try:
            return self._interior(self.tree, coords, 0, sol_fn, sqrt_axis)
        except _GridOutOfRange:
            return self._hold(coords, sol_fn, nn_leaves=nn_leaves)
        except _GridMiss:
            return None

    def _interior(self, node, coords, depth, sol_fn, sqrt_axis) -> float:
        if depth == 3:
            return float(node)
        if not node:
            raise _GridMiss()
        c = coords[depth]
        # Exact integer match collapses this level.
        c_int = int(round(c))
        if abs(c - c_int) <= 1e-9 and c_int in node:
            return self._interior(node[c_int], coords, depth + 1, sol_fn, sqrt_axis)

        keys = sorted(node)
        if c < keys[0] or c > keys[-1]:
            raise _GridOutOfRange()
        idx = bisect.bisect_left(keys, c)
        k_lo, k_hi = keys[idx - 1], keys[idx]

        results = []
        saw_oor = False
        for k in (k_lo, k_hi):
            try:
                val = self._interior(node[k], coords, depth + 1, sol_fn, sqrt_axis)
                results.append((k, val))
            except _GridOutOfRange:
                saw_oor = True
            except _GridMiss:
                pass

        if not results:
            if saw_oor:
                raise _GridOutOfRange()
            raise _GridMiss()
        if len(results) == 1:
            k_surv, lat = results[0]
            snapped = list(coords)
            snapped[depth] = float(k_surv)
            sol_q = sol_fn(*coords)
            sol_s = sol_fn(*snapped)
            if sol_q > 0 and sol_s > 0:
                return lat * (sol_q / sol_s)
            return lat

        lat_lo, lat_hi = results[0][1], results[1][1]
        w = (c - k_lo) / (k_hi - k_lo)
        if sqrt_axis == depth:
            v = math.sqrt(max(lat_lo, 0.0)) + (math.sqrt(max(lat_hi, 0.0)) - math.sqrt(max(lat_lo, 0.0))) * w
            return v * v
        return lat_lo + (lat_hi - lat_lo) * w

    def _hold(self, coords: tuple[float, float, float], sol_fn, *, nn_leaves: int = 4) -> float | None:
        q_log = np.log2(np.maximum(np.array(coords, dtype=np.float64), 1e-12))
        diffs = self.leaf_logs - q_log
        dists = np.sqrt(np.sum(diffs * diffs, axis=1))
        order = np.argsort(dists, kind="mergesort")

        picked = []
        support_r = math.inf
        for idx in order:
            lat = float(self.leaf_lats[idx])
            if not (math.isfinite(lat) and lat > 0):
                continue
            pt = self.leaf_coords[idx]
            sol = sol_fn(float(pt[0]), float(pt[1]), float(pt[2]))
            if not (math.isfinite(sol) and sol > 0):
                continue
            d = float(dists[idx])
            if len(picked) < nn_leaves:
                picked.append((d, sol / lat))
            else:
                support_r = d
                break

        if not picked:
            return None
        sol_q = sol_fn(*coords)
        if not (math.isfinite(sol_q) and sol_q > 0):
            return None

        wsum = 0.0
        u_acc = 0.0
        for d, util in picked:
            if d <= 1e-12:
                return sol_q / util
            if math.isfinite(support_r):
                t = max(support_r - d, 0.0) / (support_r * d + 1e-12)
                w = t * t
            else:
                w = 1.0 / (d * d + 1e-12)
            wsum += w
            u_acc += w * util
        if wsum <= 0:
            # All picked points tie at support_r: uniform average (mirrors finish_hold_anchors).
            for _, util in picked:
                wsum += 1.0
                u_acc += util
        return sol_q / (u_acc / wsum)


# ---------------------------------------------------------------------------
# GEMM ScatteredSites resolver
# ---------------------------------------------------------------------------

class _GemmSiteIndex:
    """Scattered ``(n, k)`` site index with per-site sorted ``m``-curves."""

    def __init__(self, dtype: str, hw: dict, m_arr, n_arr, k_arr, lat_arr):
        self.dtype = dtype
        self.hw = hw
        # Preserve first-seen (n, k) site order from the extracted parquet table
        # (matches aiconfigurator-core's site tie-break order).
        sites_raw: dict[tuple[int, int], dict[int, float]] = {}
        limits = _gemm_hardware(dtype, hw)
        for m, n, k, lat in zip(m_arr.tolist(), n_arr.tolist(), k_arr.tolist(), lat_arr.tolist()):
            sol = _gemm_sol_ms(float(m), float(n), float(k), dtype, limits)
            clamped = max(float(lat), sol) if sol > 0 else float(lat)
            site = sites_raw.setdefault((int(n), int(k)), {})
            if int(m) not in site:
                site[int(m)] = clamped

        self.site_keys: list[tuple[int, int]] = list(sites_raw.keys())
        self.curves: dict[tuple[int, int], tuple[list[int], list[float]]] = {}
        self.site_m_min = np.empty(len(self.site_keys), dtype=np.float64)
        self.site_m_max = np.empty(len(self.site_keys), dtype=np.float64)
        self.site_n = np.empty(len(self.site_keys), dtype=np.float64)
        self.site_k = np.empty(len(self.site_keys), dtype=np.float64)
        for idx, (n, k) in enumerate(self.site_keys):
            curve_map = sites_raw[(n, k)]
            ms = sorted(curve_map)
            lats = [curve_map[m] for m in ms]
            self.curves[(n, k)] = (ms, lats)
            self.site_m_min[idx] = float(ms[0])
            self.site_m_max[idx] = float(ms[-1])
            self.site_n[idx] = float(n)
            self.site_k[idx] = float(k)

        self.site_log_n = np.log2(np.maximum(self.site_n, 1e-12))
        self.site_log_k = np.log2(np.maximum(self.site_k, 1e-12))

    @cached_property
    def _cached_query(self):
        return lru_cache(maxsize=512)(self._query)

    def __getstate__(self):
        # A copied or serialized index can rebuild its derived cache on first use.
        state = self.__dict__.copy()
        state.pop("_cached_query", None)
        return state

    def _eval_curve(self, n: int, k: int, q_m: float, limits: tuple[float, float], k_tail: int = 3) -> float | None:
        ms, lats = self.curves[(n, k)]
        idx = bisect.bisect_left(ms, q_m)
        if idx < len(ms) and abs(ms[idx] - q_m) <= 1e-9:
            return lats[idx]
        if q_m < ms[0] or q_m > ms[-1] or len(ms) < 2:
            tail_indices = range(0, min(k_tail, len(ms))) if q_m < ms[0] else range(max(0, len(ms) - k_tail), len(ms))
            utils = []
            for ti in tail_indices:
                sol = _gemm_sol_ms(float(ms[ti]), float(n), float(k), self.dtype, limits)
                lat = lats[ti]
                if lat > 0 and sol > 0:
                    utils.append(sol / lat)
            if not utils:
                return None
            sol_q = _gemm_sol_ms(q_m, float(n), float(k), self.dtype, limits)
            return sol_q / _median(utils) if sol_q > 0 else None

        m_lo, m_hi = ms[idx - 1], ms[idx]
        lat_lo, lat_hi = lats[idx - 1], lats[idx]
        w = (q_m - m_lo) / (m_hi - m_lo)
        return lat_lo + (lat_hi - lat_lo) * w

    def query(
        self,
        m: float,
        n: float,
        k: float,
        *,
        nn_sites: int = 4,
        max_site_distance: float = 2.0,
    ) -> float | None:
        if not self.site_keys or m <= 0 or n <= 0 or k <= 0:
            return None
        # Off-grid interpolation depends on the hardware limits shared with the table.
        limits = _gemm_hardware(self.dtype, self.hw)
        return self._cached_query(m, n, k, nn_sites, max_site_distance, limits)

    def _query(self, m, n, k, nn_sites, max_site_distance, limits):
        n_int, k_int = int(round(n)), int(round(k))
        if abs(n - n_int) <= 1e-9 and abs(k - k_int) <= 1e-9 and (n_int, k_int) in self.curves:
            return self._eval_curve(n_int, k_int, float(m), limits)

        q_log_n = math.log2(n)
        q_log_k = math.log2(k)
        dn = self.site_log_n - q_log_n
        dk = self.site_log_k - q_log_k
        dists = np.sqrt(dn * dn + dk * dk)

        # Prefer sites whose m-curve covers m; fall back to all sites if m is past all sweeps.
        covers = (self.site_m_min <= m) & (m <= self.site_m_max)
        cand_indices = np.flatnonzero(covers) if np.any(covers) else np.arange(len(self.site_keys))
        cand_dists = dists[cand_indices]

        within_gate = cand_dists <= max_site_distance
        if np.any(within_gate):
            sel_indices = cand_indices[within_gate]
            sel_dists = cand_dists[within_gate]
        else:
            # Single-axis scale-up frontier waiver (e.g. large vocab LM head n=128256 > 65536).
            cand_n = self.site_n[cand_indices]
            cand_k = self.site_k[cand_indices]
            over_n = n > float(cand_n.max())
            over_k = k > float(cand_k.max())
            under_n = n < float(cand_n.min())
            under_k = k < float(cand_k.min())
            if under_n or under_k or (over_n == over_k):
                return None
            # Check distance gate on the non-overflow axis only.
            resid = np.abs(dk[cand_indices]) if over_n else np.abs(dn[cand_indices])
            ok = resid <= max_site_distance
            if not np.any(ok):
                return None
            sel_indices = cand_indices[ok]
            sel_dists = cand_dists[ok]

        # Stable sort by (distance, original site index).
        order = np.lexsort((sel_indices, sel_dists))[:nn_sites]
        sol_q = _gemm_sol_ms(float(m), float(n), float(k), self.dtype, limits)
        if not (math.isfinite(sol_q) and sol_q > 0):
            return None

        wsum = 0.0
        u_acc = 0.0
        for pos in order:
            idx = int(sel_indices[pos])
            d = float(sel_dists[pos])
            sn, sk = self.site_keys[idx]
            lat_i = self._eval_curve(sn, sk, float(m), limits)
            if lat_i is None or not (math.isfinite(lat_i) and lat_i > 0):
                continue
            sol_i = _gemm_sol_ms(float(m), float(sn), float(sk), self.dtype, limits)
            if not (math.isfinite(sol_i) and sol_i > 0):
                continue
            w = 1.0 / (d * d + 1e-12)
            u_acc += w * (sol_i / lat_i)
            wsum += w
        if wsum <= 0:
            return None
        return sol_q / (u_acc / wsum)


# ---------------------------------------------------------------------------
# AicTableSet: loaded per-(gpu, framework, version) lookup tables
# ---------------------------------------------------------------------------

class AicTableSet:
    """Loaded AIConfigurator lookup tables for one ``(gpu, framework, version)``."""

    def __init__(self, tables_dir: Path, manifest: dict, entry_key: str):
        self.tables_dir = Path(tables_dir)
        self.manifest = manifest
        self.entry_key = entry_key
        entry = manifest["entries"][entry_key]
        self.commit: str = manifest["commit"]
        self.short_commit: str = manifest.get("short_commit") or self.commit[:12]
        self.gpu: str = entry["gpu"]
        self.framework: str = entry["framework"]
        self.version: str = entry["version"]
        self.hardware: dict = dict(entry.get("hardware") or {})
        self.table_meta: dict = dict(entry.get("tables") or {})

        self._gemm_indices: dict[str, _GemmSiteIndex] | None = None
        self._ctx_lanes: list[str] | None = None
        self._ctx_grids: dict[str, dict[tuple, _NestedGrid3]] | None = None
        self._gen_lanes: list[str] | None = None
        self._gen_grids: dict[str, dict[tuple, _NestedGrid3]] | None = None
        self._comm_data: dict | None = None

    @cached_property
    def tables_sha256(self) -> str:
        """Fingerprint the selected manifest entry and the table contents it references."""
        files = {}
        for name, info in self.table_meta.items():
            path = self.tables_dir / info["path"]
            if path.is_file():
                with path.open("rb") as stream:
                    files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                files[name] = None
        content = self.commit, self.manifest["entries"][self.entry_key], files
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    def _load_gemm(self) -> dict[str, _GemmSiteIndex]:
        if self._gemm_indices is not None:
            return self._gemm_indices
        info = self.table_meta.get("gemm")
        if not info:
            self._gemm_indices = {}
            return self._gemm_indices
        path = self.tables_dir / info["path"]
        with np.load(path, allow_pickle=False) as data:
            dtype_names = [str(x) for x in data["dtype_names"].tolist()]
            dtype_id = data["dtype_id"]
            ms = data["m"]
            ns = data["n"]
            ks = data["k"]
            lats = data["latency_ms"]
            indices = {}
            for idx, name in enumerate(dtype_names):
                mask = dtype_id == idx
                if np.any(mask):
                    indices[name] = _GemmSiteIndex(
                        name, self.hardware, ms[mask], ns[mask], ks[mask], lats[mask]
                    )
        self._gemm_indices = indices
        return self._gemm_indices

    def _load_context_attention(self) -> tuple[list[str], dict[str, dict[tuple, _NestedGrid3]]]:
        if self._ctx_grids is not None and self._ctx_lanes is not None:
            return self._ctx_lanes, self._ctx_grids
        info = self.table_meta.get("context_attention")
        if not info:
            self._ctx_lanes, self._ctx_grids = [], {}
            return self._ctx_lanes, self._ctx_grids
        path = self.tables_dir / info["path"]
        with np.load(path, allow_pickle=False) as data:
            lane_names = [str(x) for x in data["lane_names"].tolist()]
            kv_names = [str(x) for x in data["kv_dtype_names"].tolist()]
            fmha_names = [str(x) for x in data["fmha_dtype_names"].tolist()]
            lane_ids = data["lane_id"].tolist()
            kv_ids = data["kv_dtype_id"].tolist()
            fmha_ids = data["fmha_dtype_id"].tolist()
            heads = data["num_heads"].tolist()
            kv_heads = data["num_kv_heads"].tolist()
            hdims = data["head_dim"].tolist()
            wins = data["window_size"].tolist()
            isls = data["isl"].tolist()
            batches = data["batch_size"].tolist()
            lats = data["latency_ms"].tolist()

        raw: dict[str, dict[tuple, dict[int, dict[int, dict[int, float]]]]] = {}
        for lid, kid, fid, nh, nkv, hd, win, isl, b, lat in zip(
            lane_ids, kv_ids, fmha_ids, heads, kv_heads, hdims, wins, isls, batches, lats
        ):
            lane = lane_names[lid]
            nkv_lookup = 0 if nh == nkv else nkv
            slice_key = (kv_names[kid], fmha_names[fid], nkv_lookup, hd, win)
            tree = raw.setdefault(lane, {}).setdefault(slice_key, {})
            lvl1 = tree.setdefault(nh, {})
            lvl2 = lvl1.setdefault(isl, {})
            if b not in lvl2:
                lvl2[b] = float(lat)

        grids = {
            lane: {skey: _NestedGrid3(tree) for skey, tree in slices.items()}
            for lane, slices in raw.items()
        }
        self._ctx_lanes = lane_names
        self._ctx_grids = grids
        return self._ctx_lanes, self._ctx_grids

    def _load_generation_attention(self) -> tuple[list[str], dict[str, dict[tuple, _NestedGrid3]]]:
        if self._gen_grids is not None and self._gen_lanes is not None:
            return self._gen_lanes, self._gen_grids
        info = self.table_meta.get("generation_attention")
        if not info:
            self._gen_lanes, self._gen_grids = [], {}
            return self._gen_lanes, self._gen_grids
        path = self.tables_dir / info["path"]
        with np.load(path, allow_pickle=False) as data:
            lane_names = [str(x) for x in data["lane_names"].tolist()]
            kv_names = [str(x) for x in data["kv_dtype_names"].tolist()]
            lane_ids = data["lane_id"].tolist()
            kv_ids = data["kv_dtype_id"].tolist()
            heads = data["num_heads"].tolist()
            kv_heads = data["num_kv_heads"].tolist()
            hdims = data["head_dim"].tolist()
            wins = data["window_size"].tolist()
            steps = data["step"].tolist()
            batches = data["batch_size"].tolist()
            lats = data["latency_ms"].tolist()

        raw: dict[str, dict[tuple, dict[int, dict[int, dict[int, float]]]]] = {}
        for lid, kid, nh, nkv, hd, win, step, b, lat in zip(
            lane_ids, kv_ids, heads, kv_heads, hdims, wins, steps, batches, lats
        ):
            lane = lane_names[lid]
            kv_dtype = kv_names[kid]
            nkv_lookup = 0 if nh == nkv else nkv
            seq_tokens = int(step) + 1  # isl == 1 in vllm generation attention tables
            sol = _generation_attn_sol_ms(
                float(nh), nkv_lookup, hd, win, kv_dtype, float(b), float(seq_tokens), self.hardware
            )
            clamped = max(float(lat), sol) if sol > 0 else float(lat)
            slice_key = (kv_dtype, nkv_lookup, hd, win)
            tree = raw.setdefault(lane, {}).setdefault(slice_key, {})
            lvl1 = tree.setdefault(nh, {})
            lvl2 = lvl1.setdefault(b, {})
            if seq_tokens not in lvl2:
                lvl2[seq_tokens] = clamped

        grids = {
            lane: {skey: _NestedGrid3(tree) for skey, tree in slices.items()}
            for lane, slices in raw.items()
        }
        self._gen_lanes = lane_names
        self._gen_grids = grids
        return self._gen_lanes, self._gen_grids

    def _load_comm(self) -> dict:
        if self._comm_data is not None:
            return self._comm_data
        info = self.table_meta.get("comm")
        if not info:
            self._comm_data = {}
            return self._comm_data
        path = self.tables_dir / info["path"]
        out: dict = {"custom": {}, "nccl": {}}
        with np.load(path, allow_pickle=False) as data:
            if "custom_backend_names" in data.files:
                bnames = [str(x) for x in data["custom_backend_names"].tolist()]
                for bid, ng, sz, lat in zip(
                    data["custom_backend_id"].tolist(),
                    data["custom_num_gpus"].tolist(),
                    data["custom_message_size"].tolist(),
                    data["custom_latency_ms"].tolist(),
                ):
                    out["custom"].setdefault((bnames[bid], int(ng)), {})[int(sz)] = float(lat)
            if "nccl_op_names" in data.files:
                onames = [str(x) for x in data["nccl_op_names"].tolist()]
                dnames = [str(x) for x in data["nccl_dtype_names"].tolist()]
                for oid, did, ng, sz, lat in zip(
                    data["nccl_op_id"].tolist(),
                    data["nccl_dtype_id"].tolist(),
                    data["nccl_num_gpus"].tolist(),
                    data["nccl_message_size"].tolist(),
                    data["nccl_latency_ms"].tolist(),
                ):
                    out["nccl"].setdefault((onames[oid], dnames[did], int(ng)), {})[int(sz)] = float(lat)
        self._comm_data = out
        return self._comm_data

    # ---- public query API ----

    def query_gemm_ms(
        self,
        m: float,
        n: float,
        k: float,
        *,
        dtype: str = "bfloat16",
        hbm_bw_scale: float = 1.0,
    ) -> float | None:
        if dtype == "fp8_static":
            dtype = "fp8"
        idx = self._load_gemm().get(dtype)
        if idx is None:
            return None
        lat = idx.query(float(m), float(n), float(k))
        if lat is None or hbm_bw_scale == 1.0:
            return lat
        if hbm_bw_scale <= 0:
            return None
        # AIC GEMM tables were measured at full stock GPU HBM bandwidth. When packaging reduces
        # HBM stacks (e.g. attach='replace'), preserve the empirical kernel utilization (SOL / lat)
        # against the scaled SOL where mem_bw is multiplied by hbm_bw_scale and tc_flops is unchanged.
        tc_flops, mem_bw = _gemm_hardware(dtype, self.hardware)
        sol_base = _gemm_sol_ms(float(m), float(n), float(k), dtype, (tc_flops, mem_bw))
        sol_scaled = _gemm_sol_ms(float(m), float(n), float(k), dtype, (tc_flops, mem_bw * float(hbm_bw_scale)))
        if sol_base > 0 and sol_scaled > 0:
            return lat * (sol_scaled / sol_base)
        return lat

    def _context_fused_ops_ms(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        fmha_dtype: str,
    ) -> float:
        """Analytic fused RoPE + KV-cache write overhead (matches ``aiconfigurator-core`` ContextAttention)."""
        mem_bw = float(self.hardware.get("mem_bw") or 0.0)
        if mem_bw <= 0:
            return 0.0
        eff_bw = mem_bw * 0.8
        const_ms = 0.003  # 3 us empirical kernel launch overhead from AIC system YAML

        def mem_op(nbytes: float) -> float:
            return nbytes / eff_bw * 1000.0 + const_ms

        q_num = float(num_heads * head_dim)
        k_num = float(num_kv_heads * head_dim)
        fmha_bpe = _KV_DTYPE_BYTES.get(fmha_dtype, 2.0)
        apply_rope = 2.0 * mem_op(2.0 * (q_num + k_num))
        kv_write = 2.0 * mem_op(k_num * fmha_bpe)
        return (apply_rope + kv_write) * 1.1

    def query_context_attention_ms(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        isl: float,
        batch_size: float,
        *,
        kv_dtype: str = "bfloat16",
        fmha_dtype: str = "bfloat16",
        window_size: int = 0,
        include_fused_ops: bool = True,
    ) -> float | None:
        if isl <= 0 or batch_size <= 0:
            return 0.0
        lanes, grids = self._load_context_attention()
        nkv_lookup = 0 if num_heads == num_kv_heads else int(num_kv_heads)
        skey = (kv_dtype, fmha_dtype, nkv_lookup, int(head_dim), int(window_size))
        grid = _first_lane_grid(lanes, grids, skey)
        if grid is None:
            return None

        def sol_fn(nh, s, b):
            return _context_attn_sol_ms(nh, nkv_lookup, head_dim, window_size, kv_dtype, fmha_dtype, s, b, self.hardware)

        lat = grid.query((float(num_heads), float(isl), float(batch_size)), sol_fn, sqrt_axis=1)
        if lat is None:
            return None
        if include_fused_ops:
            lat += self._context_fused_ops_ms(num_heads, num_kv_heads, head_dim, fmha_dtype)
        return lat

    def query_generation_attention_ms(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        seq_len: float,
        batch_size: float,
        *,
        kv_dtype: str = "bfloat16",
        window_size: int = 0,
        avg_samples: int = 1,
        hbm_bw_scale: float = 1.0,
    ) -> float | None:
        if seq_len <= 0 or batch_size <= 0:
            return 0.0
        if hbm_bw_scale <= 0:
            return None
        lanes, grids = self._load_generation_attention()
        nkv_lookup = 0 if num_heads == num_kv_heads else int(num_kv_heads)
        skey = (kv_dtype, nkv_lookup, int(head_dim), int(window_size))
        grid = _first_lane_grid(lanes, grids, skey)
        if grid is None:
            return None

        def sol_fn(nh, b, s):
            return _generation_attn_sol_ms(nh, nkv_lookup, head_dim, window_size, kv_dtype, b, s, self.hardware)

        def _scale_bw(lat: float | None, q_seq: float) -> float | None:
            if lat is None or hbm_bw_scale == 1.0:
                return lat
            sol_base = sol_fn(float(num_heads), float(batch_size), q_seq)
            base_bw = float(self.hardware.get("mem_bw") or 0.0)
            scaled_hw = dict(self.hardware, mem_bw=base_bw * float(hbm_bw_scale))
            sol_scaled = _generation_attn_sol_ms(
                float(num_heads), nkv_lookup, head_dim, window_size, kv_dtype, float(batch_size), q_seq, scaled_hw
            )
            if sol_base > 0 and sol_scaled > 0:
                return lat * (sol_scaled / sol_base)
            return lat

        if avg_samples <= 1:
            q_seq = max(float(seq_len), 2.0)
            lat = grid.query((float(num_heads), float(batch_size), q_seq), sol_fn, sqrt_axis=None)
            return _scale_bw(lat, q_seq)

        s_int = max(int(round(seq_len)), 1)
        s_min = max(int(s_int * 0.9), 1)
        s_max = max(int(s_int * 1.1), s_min)
        total = 0.0
        for i in range(avg_samples):
            s_i = s_min + ((s_max - s_min) * i) // (avg_samples - 1)
            q_s = max(float(s_i), 2.0)
            val = _scale_bw(grid.query((float(num_heads), float(batch_size), q_s), sol_fn, sqrt_axis=None), q_s)
            if val is None:
                return None
            total += val
        return total / avg_samples

    def query_comm_ms(
        self,
        op: str,
        num_gpus: int,
        message_size: float,
        *,
        dtype: str = "half",
        backend: str = "nccl",
    ) -> float | None:
        if num_gpus <= 1 or message_size <= 0:
            return 0.0
        comm = self._load_comm()
        curve_map = None
        if backend == "custom" and op == "all_reduce":
            for bname, ng in sorted(comm.get("custom", {})):
                if ng == num_gpus:
                    curve_map = comm["custom"][(bname, ng)]
                    break
        if curve_map is None:
            curve_map = comm.get("nccl", {}).get((op, dtype, int(num_gpus)))
        if not curve_map:
            return None
        sizes = sorted(curve_map)
        lats = [curve_map[s] for s in sizes]
        q = float(message_size)
        idx = bisect.bisect_left(sizes, q)
        if idx < len(sizes) and abs(sizes[idx] - q) <= 1e-9:
            return lats[idx]
        if q <= sizes[0]:
            return lats[0]
        if q >= sizes[-1]:
            return lats[-1] * (q / sizes[-1])
        s_lo, s_hi = sizes[idx - 1], sizes[idx]
        l_lo, l_hi = lats[idx - 1], lats[idx]
        # Log-space interpolation over message size
        t = (math.log2(q) - math.log2(s_lo)) / (math.log2(s_hi) - math.log2(s_lo))
        return math.exp(math.log(l_lo) + (math.log(l_hi) - math.log(l_lo)) * t)


@lru_cache(maxsize=32)
def _load_cached(tables_dir_str: str, gpu_key: str, framework: str | None, version: str | None) -> AicTableSet | None:
    tables_dir = Path(tables_dir_str)
    manifest_path = tables_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    aliases = manifest.get("gpu_aliases") or {}
    norm = gpu_key.strip().lower()
    aic_gpu = aliases.get(norm, norm)
    fw = framework or manifest.get("default_framework") or DEFAULT_FRAMEWORK
    ver = version or manifest.get("default_version") or DEFAULT_VERSION
    entry_key = f"{aic_gpu}/{fw}/{ver}"
    if entry_key not in (manifest.get("entries") or {}):
        return None
    return AicTableSet(tables_dir, manifest, entry_key)


def load_aic_tables(
    gpu_name: str,
    *,
    framework: str | None = None,
    version: str | None = None,
    tables_dir: str | Path | None = None,
) -> AicTableSet | None:
    """Load and cache ``AicTableSet`` for ``(gpu_name, framework, version)``; returns ``None`` if unavailable."""
    root = Path(tables_dir) if tables_dir is not None else default_tables_dir()
    return _load_cached(str(root.resolve()), str(gpu_name), framework, version)


def clear_aic_cache() -> None:
    """Clear the cached ``AicTableSet`` instances (useful in tests)."""
    _load_cached.cache_clear()


# ---------------------------------------------------------------------------
# Model-level helpers for evaluate.py and gpu.py
# ---------------------------------------------------------------------------

def gemm_dtype_for_model(model) -> str | None:
    """Map ``ModelSpec.weight_bits`` to an AIC GEMM dtype name, or ``None`` if unsupported."""
    if model.weight_bits == 16:
        return "bfloat16"
    if model.weight_bits == 8:
        return "fp8"
    return None


def kv_dtype_for_format(kv_format: str | None) -> str | None:
    """Map an HBF ``kv_format`` string to an AIC KV-cache dtype name, or ``None`` if unsupported."""
    if kv_format is None:
        return "bfloat16"
    low = kv_format.strip().lower()
    if low in ("bf16", "bfloat16", "fp16", "float16"):
        return "bfloat16"
    if low == "fp8" or low.startswith("fp8_") or low.startswith("fp8:"):
        return "fp8"
    return None


def model_layer_pre_ns(
    tables: AicTableSet,
    model,
    layer: int,
    batch: int,
    *,
    hbm_bw_scale: float = 1.0,
) -> tuple[float | None, str | None]:
    """AIC lookup time (ns) for layer ``layer`` pre-attention linear projection (fused QKV)."""
    if model.layer_kind(layer) == "S":
        return None, "pre_linear: SSM layer unsupported in AIC table, fallback to roofline"
    if model.attention != "gqa":
        return None, f"pre_linear: attention={model.attention} unsupported in AIC table, fallback to roofline"
    dtype = gemm_dtype_for_model(model)
    if dtype is None:
        return None, f"pre_linear: weight_bits={model.weight_bits} unsupported in AIC table, fallback to roofline"
    q_mult = 2 if model.gated_attention else 1
    n = (q_mult * model.q_heads + 2 * model.kv_heads) * model.head_dim
    k = model.hidden
    ms = tables.query_gemm_ms(batch, n, k, dtype=dtype, hbm_bw_scale=hbm_bw_scale)
    if ms is None:
        return None, f"pre_linear: GEMM ({batch}, {n}, {k}, {dtype}) out of AIC coverage, fallback to roofline"
    return ms * NS_PER_MS, None


def model_layer_post_ns(
    tables: AicTableSet,
    model,
    layer: int,
    batch: int,
    *,
    hbm_bw_scale: float = 1.0,
) -> tuple[float | None, str | None]:
    """AIC lookup time (ns) for layer ``layer`` post-attention projections (O + MLP)."""
    if model.layer_kind(layer) == "S":
        return None, "post_linear: SSM layer unsupported in AIC table, fallback to roofline"
    if model.attention != "gqa":
        return None, f"post_linear: attention={model.attention} unsupported in AIC table, fallback to roofline"
    if model.is_moe_layer(layer):
        return None, "post_linear: MoE layer unsupported in AIC GEMM table, fallback to roofline"
    dtype = gemm_dtype_for_model(model)
    if dtype is None:
        return None, f"post_linear: weight_bits={model.weight_bits} unsupported in AIC table, fallback to roofline"
    o_ms = tables.query_gemm_ms(batch, model.hidden, model.q_heads * model.head_dim, dtype=dtype,
                                hbm_bw_scale=hbm_bw_scale)
    if o_ms is None:
        return None, f"post_linear: O GEMM ({batch}, {model.hidden}, {model.q_heads * model.head_dim}) out of AIC coverage"
    if model.gated_mlp:
        up_ms = tables.query_gemm_ms(batch, 2 * model.intermediate, model.hidden, dtype=dtype,
                                     hbm_bw_scale=hbm_bw_scale)
    else:
        up_ms = tables.query_gemm_ms(batch, model.intermediate, model.hidden, dtype=dtype,
                                     hbm_bw_scale=hbm_bw_scale)
    down_ms = tables.query_gemm_ms(batch, model.hidden, model.intermediate, dtype=dtype,
                                   hbm_bw_scale=hbm_bw_scale)
    if up_ms is None or down_ms is None:
        return None, f"post_linear: MLP GEMM out of AIC coverage (intermediate={model.intermediate}, hidden={model.hidden})"
    return (o_ms + up_ms + down_ms) * NS_PER_MS, None


def model_lm_head_ns(
    tables: AicTableSet,
    model,
    batch: int,
    *,
    hbm_bw_scale: float = 1.0,
) -> tuple[float | None, str | None]:
    """AIC lookup time (ns) for ``lm_head`` projection."""
    dtype = gemm_dtype_for_model(model)
    if dtype is None:
        return None, f"lm_head: weight_bits={model.weight_bits} unsupported in AIC table, fallback to roofline"
    ms = tables.query_gemm_ms(batch, model.vocab, model.hidden, dtype=dtype, hbm_bw_scale=hbm_bw_scale)
    if ms is None:
        return None, f"lm_head: GEMM ({batch}, {model.vocab}, {model.hidden}, {dtype}) out of AIC coverage"
    return ms * NS_PER_MS, None


def model_hbm_decode_attn_ns(
    tables: AicTableSet,
    model,
    layer: int,
    batch: int,
    seq_len: float,
    kv_format: str | None,
    *,
    hbm_bw_scale: float = 1.0,
    dense: bool = True,
) -> tuple[float | None, str | None]:
    """AIC generation-attention lookup (ns) for a dense HBM-resident decode kernel."""
    if not dense:
        return None, "generation_attention: sparse or unknown selection, fallback to roofline"
    if seq_len <= 0:
        return 0.0, None
    kind = model.layer_kind(layer)
    if kind == "S":
        return None, "generation_attention: SSM layer unsupported in AIC table, fallback to roofline"
    if model.attention != "gqa":
        return None, f"generation_attention: attention={model.attention} unsupported in AIC table, fallback to roofline"
    kv_dtype = kv_dtype_for_format(kv_format)
    if kv_dtype is None:
        return None, f"generation_attention: kv_format={kv_format!r} unsupported in AIC table, fallback to roofline"
    window = model.window if kind == "L" else 0
    ms = tables.query_generation_attention_ms(
        model.q_heads,
        model.kv_heads,
        model.head_dim,
        seq_len,
        batch,
        kv_dtype=kv_dtype,
        window_size=window,
        hbm_bw_scale=hbm_bw_scale,
    )
    if ms is None:
        return None, (
            f"generation_attention: slice (q={model.q_heads}, kv={model.kv_heads}, d={model.head_dim}, "
            f"kv_dtype={kv_dtype}, window={window}) out of AIC coverage, fallback to roofline"
        )
    return ms * NS_PER_MS, None


def aic_prefill_time_ns(
    tables: AicTableSet,
    model,
    tokens: int,
    *,
    batch: int = 1,
    kv_format: str | None = "bf16",
) -> tuple[float | None, list[str]]:
    """Total AIC prefill time (ns) for ``batch`` sequences of length ``tokens``, or ``(None, reasons)``."""
    s = max(int(tokens), 1)
    m = batch * s
    kv_dtype = kv_dtype_for_format(kv_format)
    if kv_dtype is None:
        return None, [f"prefill: kv_format={kv_format!r} unsupported in AIC table, fallback to roofline"]
    total_ns = 0.0
    for layer in range(model.layers):
        pre_ns, pre_err = model_layer_pre_ns(tables, model, layer, m)
        post_ns, post_err = model_layer_post_ns(tables, model, layer, m)
        if pre_ns is None or post_ns is None:
            return None, [e for e in (pre_err, post_err) if e]
        kind = model.layer_kind(layer)
        window = model.window if kind == "L" else 0
        attn_ms = tables.query_context_attention_ms(
            model.q_heads,
            model.kv_heads,
            model.head_dim,
            s,
            batch,
            kv_dtype=kv_dtype,
            fmha_dtype="bfloat16",
            window_size=window,
        )
        if attn_ms is None:
            return None, [
                f"prefill context_attention: slice (q={model.q_heads}, kv={model.kv_heads}, "
                f"d={model.head_dim}, kv_dtype={kv_dtype}, window={window}) out of AIC coverage"
            ]
        total_ns += pre_ns + attn_ms * NS_PER_MS + post_ns
    head_ns, head_err = model_lm_head_ns(tables, model, batch)
    if head_ns is None:
        return None, [head_err] if head_err else ["prefill lm_head out of AIC coverage"]
    total_ns += head_ns
    return total_ns, []
