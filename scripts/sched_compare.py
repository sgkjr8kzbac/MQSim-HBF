#!/usr/bin/env python3
"""Compare our simplified request scheduler (hbf/lifetime/sim) against ServeLoop (vLLM 0.26 FCFS).

Zero modifications to core hbf/ behavior: all observation hooks, ServeLoop adapters, and
HBF wear replay (directly reusing unmodified Simulator storage logic) live in this script.

Methodology (revised per review):
1. Causal chunked prefill cost: each prefill slice [s, e] uses
   ``resolve_prefill_tok_s(model, gpu, s + e)``, guaranteeing chunked sum == whole-prompt time.
2. Prefill write rate spreading: ``ObservedSimulator`` spreads each prefill write uniformly over
   its own execution interval ``[start, end]`` where ``start = max(t, last_prefill_end)``.
3. Unified per-request TPOT: ``(completion_s - first_token_s) / (output_tokens - 1)`` on both
   sides, plus separate per-step decode latency columns with explicit definitions.
4. Calibrated wear replay: ``HbfWearReplayer(Simulator)`` directly calls unmodified
   ``hbf/lifetime/sim`` storage primitives (row align, staged whole-row decode flush,
   ``reclaim="evict"``, ``refresh_idle="relocate"``, ``low_wm = 2 + ceil(max_req/P)``) and
   tracks exact per-512-token prefix blocks (zero pool-wide read smearing). Validated against
   direct ``Simulator`` runs within <= 3% on 512 GiB & 120 GiB at X=1e5 & X=1e6.
5. Comparable capacity: ServeLoop's KV pool is set to our usable capacity
   ``cap_gib - low_wm`` (496 GiB for 512 GiB stack; 104 GiB for 120 GiB stack), with both sides
   reporting ``peak_resident_gib``. Default-timing runs are relegated to the appendix.
6. Same-window lifetime metrics: ``avg_pec_total`` and ``pec_per_tb_kv`` over the exact same
   1,200-request workload window (no dividing by differing drain spans).
7. Load sensitivity: 0.5x, 0.75x, 1.0x arrival rates under matched timing (no-prefix & prefix).
8. Equivalence proof: 200-request bit-for-bit schedule comparison between unmodified upstream
   ``PrefixCache`` and ``FastExpirePrefixCache + _fast_pub``, plus minimal reproducer for
   upstream ServeLoop 7d5d7a4's double-preemption bug.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import hashlib
import heapq
import json
import math
from pathlib import Path
import subprocess
import tempfile
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mooncake_to_serveloop import (
    build_serveloop_trace_dict,
    select_mooncake_slice,
)

from hbf.frontend.trace.requests import RequestRecord, scripted, workload_from_requests
from hbf.lifetime.geometry import CAUSES, GIB, Device, geometry_for, resolve_prefill_tok_s
from hbf.lifetime.sim.engine import Simulator
from hbf.lifetime.sim.options import ACTIVE, CAUSE, EPS, IDLE, PREFIX, PRIVATE, SimOptions
from hbf.models import load_model
from hbf.registry import REGISTRY, load_extensions

OUT_CSV = ROOT / "evidence" / "sched-compare.csv"
AUX_JSON = ROOT / ".build" / "serveloop" / "sched_compare_summary.json"
CACHE_DIR = ROOT / ".build" / "serveloop" / "cache_v2"
MOONCAKE_JSONL = ROOT / ".build" / "traces" / "mooncake" / "conversation_trace.jsonl"

# Experiment parameters (documented verbatim in docs/design/sched-compare.md).
SHARD_STACKS = 3
MAX_REQUESTS = 1200
MAX_BATCH_SLOTS = 64
SL_MAX_BATCH_TOKENS = 8192
SL_PREFILL_CHUNK = 2048
PREFIX_TTL_S = 300.0
AMPLE_CAP_GIB = 512.0
TIGHT_CAP_GIB = 120.0
TIGHT_SL_MATCHED_GIB = 64.0
TIGHT_SL_DEFAULT_GIB = 24.0
KV_BYTES_PER_TOKEN = 131072  # Llama-3.1-8B BF16: 32 * 2 * 8 * 128 * 2
PAGE_BYTES = 4096
PAGES_PER_TOKEN = KV_BYTES_PER_TOKEN / PAGE_BYTES  # 32.0
PPB = 256
BANKS = 1024
SEG_PAGES = BANKS * PPB  # 262,144 pages = 1.0 GiB
# HBM4 effective bandwidth in ServeLoop configs/systems/4hbm-4hbf.cfg:
HBM4_EFF_BW_B_PER_NS = 4 * 32 * 2 * 4 * 8 * 0.94


def ensure_external_tools() -> tuple[Path, Path]:
    """Ensure pinned ServeLoop checkout and HBFSim binary exist via their setup scripts."""
    sl_dir = Path(
        subprocess.check_output(["bash", str(ROOT / "scripts/serveloop_build.sh")], text=True).strip()
    )
    hbf_build = Path(
        subprocess.check_output(["bash", str(ROOT / "scripts/hbfsim_build.sh")], text=True).strip()
    )
    sim_bin = hbf_build / "hbfsim"
    if str(sl_dir) not in sys.path:
        sys.path.insert(0, str(sl_dir))
    return sl_dir, sim_bin


def _cache_path(name, sl_dir, inputs, binary=None):
    """Bind cached results to the actual slice, settings, and executable sources."""
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode())
    paths = [Path(__file__), ROOT / "scripts/mooncake_to_serveloop.py",
             ROOT / "hbf/serveloop.commit", ROOT / "hbf/hbfsim.commit"]
    for directory in (ROOT / "hbf", sl_dir / "serveloop", sl_dir / "models", sl_dir / "configs"):
        paths.extend(sorted(p for p in directory.rglob("*") if p.suffix in (".py", ".json", ".cfg")))
    if binary is not None:
        paths.append(binary)
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{name}-{digest.hexdigest()}.json"


def _save_cache(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
    Path(stream.name).replace(path)


def _pct(values: list[float] | np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _weighted_pct(values: list[float], weights: list[int], q: float) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(arr)
    arr, w = arr[order], w[order]
    cdf = np.cumsum(w) / w.sum()
    idx = int(np.searchsorted(cdf, q / 100.0))
    return float(arr[min(idx, len(arr) - 1)])


def _weighted_mean(values: list[float], weights: list[int]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    return float(np.dot(arr, w) / w.sum())


def _write_rate_stats_intervals(
    write_events: list[tuple[float, float, float]], span_s: float, bin_s: float
) -> tuple[float, float, float]:
    """Bin interval writes ``(t_start_s, t_end_s, n_bytes)`` uniformly into ``bin_s``-second bins."""
    if not write_events or span_s <= 0:
        return 0.0, 0.0, 0.0
    if not math.isfinite(bin_s) or bin_s <= 0:
        raise ValueError("bin_s must be positive and finite")
    n_bins = max(1, math.ceil(span_s / bin_s - 1e-12))
    bins = np.zeros(n_bins, dtype=np.float64)
    for t0, t1, n_bytes in write_events:
        if n_bytes <= 0 or t1 < 0 or t0 > span_s:
            continue
        if t1 <= t0 + 1e-12:
            idx = min(n_bins - 1, max(0, math.floor(t0 / bin_s)))
            bins[idx] += n_bytes
            continue
        dur = t1 - t0
        b0 = max(0, math.floor(t0 / bin_s))
        b1 = min(n_bins - 1, math.floor(t1 / bin_s))
        for b in range(b0, b1 + 1):
            lo = max(t0, b * bin_s)
            hi = min(t1, span_s, (b + 1) * bin_s)
            if hi > lo:
                bins[b] += n_bytes * ((hi - lo) / dur)
    durations = np.full(n_bins, bin_s, dtype=float)
    durations[-1] = span_s - (n_bins - 1) * bin_s
    rates_gb_s = bins / (durations * 1e9)
    mean_r = float(bins.sum() / (span_s * 1e9))
    peak_r = float(rates_gb_s.max())
    p2m = peak_r / mean_r if mean_r > 0 else 0.0
    return mean_r, peak_r, p2m


def scale_slice_arrivals(
    sel_raw: list[dict[str, Any]], sel_recs: list[RequestRecord], load_scale: float
) -> tuple[list[dict[str, Any]], list[RequestRecord]]:
    """Scale arrival rate by ``load_scale`` (dividing all arrival timestamps by ``load_scale``)."""
    if abs(load_scale - 1.0) < 1e-12:
        return sel_raw, sel_recs
    inv = 1.0 / load_scale
    raw_out = [{**r, "arrival_s": round(float(r["arrival_s"]) * inv, 6)} for r in sel_raw]
    recs_out = [replace(r, arrival_s=round(r.arrival_s * inv, 6)) for r in sel_recs]
    return raw_out, recs_out


def compute_low_watermark(geo, sel_recs: list[RequestRecord], cap_gib: float) -> int:
    """Mirror ``Simulator.__init__`` low_watermark calculation exactly."""
    max_toks = max(r.prompt_tokens + r.output_tokens for r in sel_recs)
    max_pages = float(geo.stored_pages(np.array([max_toks]))[0])
    s_segs = int(round(cap_gib))
    return min(2 + math.ceil(max_pages / SEG_PAGES - 1e-9), max(1, s_segs // 2))


# ---------------------------------------------------------------------------
# 1. Verification checks (Fix 1 prefill invariance, Fix 8 equiv & bug repro)
# ---------------------------------------------------------------------------

def verify_prefill_chunk_invariance(model, gpu) -> dict[str, Any]:
    """Assert that chunked causal prefill time equals whole-prompt time to < 1e-12 rel err."""
    max_rel_err = 0.0
    cases = []
    for prompt_len in (2048, 6758, 13659, 65536, 113700):
        whole_s = prompt_len / resolve_prefill_tok_s(model, gpu, prompt_len)
        for chunk in (512, 2048, 8192):
            tot_s = 0.0
            s0 = 0
            while s0 < prompt_len:
                e0 = min(prompt_len, s0 + chunk)
                tot_s += (e0 - s0) / resolve_prefill_tok_s(model, gpu, s0 + e0)
                s0 = e0
            rel_err = abs(tot_s - whole_s) / whole_s
            max_rel_err = max(max_rel_err, rel_err)
            assert rel_err < 1e-12, f"Prefill chunk invariance failed: S={prompt_len}, chunk={chunk}, err={rel_err}"
            cases.append({"S": prompt_len, "chunk": chunk, "whole_ms": round(whole_s * 1e3, 4), "rel_err": rel_err})
    return {"passed": True, "max_rel_err": max_rel_err, "num_cases": len(cases)}


def reproduce_upstream_double_preempt_bug(sl_dir: Path) -> dict[str, Any]:
    """Minimal 2-request reproducer for upstream ServeLoop 7d5d7a4 double-preemption bug."""
    from serveloop.catalog import load_model_any
    from serveloop.compiler import ServeLoopCompiler
    from serveloop.contracts import (
        RequestSpec,
        RequestTrace,
        RooflineTimingProvider,
        SchedulerPolicy,
        ServeLoopError,
        TraceProvenance,
    )
    from serveloop.engine import ServeLoopEngine
    from serveloop.placement import KvPlacement, PlacementSpec, ServeLoopPlacement

    model = load_model_any(sl_dir / "models/llama31-8b-w8-kv-bf16.json")
    # 2 requests competing for a 192 MiB KV pool (1,536 tokens total) with chunk=512:
    # - r0 (prompt=496, output=1000) and r1 (prompt=1024, output=50) both finish initial prefill
    #   (496 + 1024 = 1520 <= 1536) and enter decode.
    # - After ~8 decode steps, pool fills (1536 tokens) and youngest request r1 is preempted #1
    #   with emitted >= 1 (processed reset to 0, prefill_target = 1024 + emitted).
    # - r1 resumes chunk 1 (512 tokens; 512 + 512 <= 1536); on the next iteration, reserving
    #   chunk 2 pushes total past 1536 so r1 is preempted #2 while processed_before = 512 < 1024.
    # - Upstream engine.py:258-262 resets prefill_target = 1024 (losing r1.emitted >= 1) and
    #   crashes on entering decode: ServeLoopError("request r1 decode frontier is inconsistent").
    reqs = (
        RequestSpec("r0", 0.0, model.model_id, 496, 1000, None),
        RequestSpec("r1", 1e3, model.model_id, 1024, 50, None),
    )
    trace = RequestTrace(TraceProvenance("production_trace", "double_preempt_repro", "0" * 64), reqs)

    def _run(use_fix: bool) -> tuple[bool, str, int]:
        wb = model.weight_footprint_bytes
        kvb = 192 * (1 << 20)
        hbm_total = ((wb + kvb + 1 * GIB) // 4096) * 4096
        reserve = ((hbm_total - wb - kvb) // 4096) * 4096
        pspec = PlacementSpec(
            hbm_capacity_bytes=hbm_total, hbf_capacity_bytes=0, external_capacity_bytes=0,
            hbm_runtime_reserve_bytes=reserve, hbm_model_cache_bytes=0,
            model_weight_tiers={model.model_id: "hbm"}, object_tier_overrides={},
            kv_block_tokens=16, kv_placement=KvPlacement(hot="hbm", cold=None),
            prefix_cache_bytes=0, prefix_cache_ttl_ns=None,
        )
        pl = ServeLoopPlacement(models={model.model_id: model}, spec=pspec, hbf_geometry=None, router=None)

        class _Ex:
            def __init__(self): self._f = 0.0
            @property
            def frontier_ns(self): return self._f
            @property
            def execution_identity(self): return {"kind": "repro"}
            def admit_request(self, r): return pl.admit_request(r, now_ns=max(self._f, r.arrival_ns))
            def can_reserve(self, sl): return pl.can_reserve(sl)
            def reserve(self, bid, sl): return pl.reserve(bid, sl)
            def preempt_request(self, rid): return pl.preempt_request(rid)
            def release_request(self, rid): pl.release_request(rid)

        class _Fixed(ServeLoopEngine):
            def _preempt(self, batch_id: int, state) -> None:
                super()._preempt(batch_id, state)
                if self._preemptions and self._preemptions[-1]["mode"] == "recompute":
                    state.prefill_target = state.request.prompt_tokens + state.emitted

        ex = _Ex()
        comp = ServeLoopCompiler(models={model.model_id: model}, request_trace=trace, router=None,
                                 timing=RooflineTimingProvider(989.0, 0.6), prefetch_depth=1)
        cls = _Fixed if use_fix else ServeLoopEngine
        eng = cls(models={model.model_id: model}, request_trace=trace, compiler=comp, executor=ex,
                  policy=SchedulerPolicy(max_batch_requests=4, max_batch_tokens=2048, prefill_chunk_tokens=512))
        try:
            while eng.unfinished_requests > 0:
                sched, _ = eng.next_schedule()
                fin = max(ex._f, sched.not_before_ns) + 1e6
                pl.discard_unmapped(sched.batch_id)
                pl.complete_batch(sched, fin)
                ex._f = fin
                eng.complete(sched, fin)
            return True, "ok", len(eng._preemptions)
        except ServeLoopError as exc:
            return False, str(exc), len(eng._preemptions)

    up_ok, up_msg, up_pre = _run(False)
    fix_ok, fix_msg, fix_pre = _run(True)
    return {
        "upstream_ok": up_ok,
        "upstream_error": up_msg,
        "upstream_preemptions_before_crash": up_pre,
        "fixed_ok": fix_ok,
        "fixed_error": fix_msg,
        "fixed_preemptions": fix_pre,
    }


def _make_fast_prefix_cache_cls():
    from serveloop.prefix import PrefixCache, PrefixEntry

    class FastExpirePrefixCache(PrefixCache):
        """O(1) min-heap TTL expiry + optional read-only insert/evict observer callbacks."""

        def __init__(self, pool, capacity_bytes, ttl_ns, *, on_insert=None, on_evict=None):
            super().__init__(pool, capacity_bytes, ttl_ns)
            self._exp_heap: list[tuple[float, str]] = []
            self._on_insert = on_insert
            self._on_evict = on_evict

        def evict(self, key, *, expired=False):
            super().evict(key, expired=expired)
            if self._on_evict is not None:
                self._on_evict(key, expired)

        def expire(self, now_ns):
            if self.ttl_ns is None:
                return
            while self._exp_heap and self._exp_heap[0][0] <= now_ns:
                exp_ns, key = heapq.heappop(self._exp_heap)
                entry = self.entries.get(key)
                if entry is not None and entry.expires_ns is not None and entry.expires_ns <= now_ns:
                    self.evict(key, expired=True)

        def publish(self, keys, blocks, complete_blocks, now_ns, *, pending=False):
            self.expire(now_ns)
            for ordinal in range(complete_blocks):
                key = keys[ordinal]
                if key in self.entries:
                    entry = self.entries[key]
                    if entry.pending and not pending:
                        exp = None if self.ttl_ns is None else now_ns + self.ttl_ns
                        self.entries[key] = PrefixEntry(entry.blocks, exp, False)
                        if exp is not None:
                            heapq.heappush(self._exp_heap, (exp, key))
                    self.entries.move_to_end(key)
                    continue
                selected = tuple(layer[ordinal] for layer in blocks)
                required = len(selected) * self.pool.block_bytes
                if required > self.capacity_bytes:
                    continue
                while self.bytes + required > self.capacity_bytes:
                    self.evict(next(iter(self.entries)))
                self.pool.retain(selected)
                exp = None if pending or self.ttl_ns is None else now_ns + self.ttl_ns
                self.entries[key] = PrefixEntry(selected, exp, pending)
                if exp is not None:
                    heapq.heappush(self._exp_heap, (exp, key))
                self.bytes += required
                self.stats["inserted_blocks"] += 1
                if self._on_insert is not None:
                    self._on_insert(key, ordinal, keys)

        def install(self, key, blocks, expires_ns):
            super().install(key, blocks, expires_ns)
            if expires_ns is not None:
                heapq.heappush(self._exp_heap, (expires_ns, key))

    return FastExpirePrefixCache


def _install_fast_pub(pl, ttl_ns: float | None):
    """Skip redundant decode-step re-publication of pinned, unexpired prompt blocks."""
    _orig_pc = pl._publish_complete
    _orig_pp = pl._publish_pending
    _fin_exp: dict[str, float] = {}  # rid -> earliest expiry_ns of its prompt blocks

    def _fpc(state, token_end: int, finish_ns: float) -> None:
        rid = state.request.request_id
        exp_ns = _fin_exp.get(rid)
        if token_end > state.request.prompt_tokens and exp_ns is not None and finish_ns < exp_ns:
            pl._prefix.expire(finish_ns)
            return
        _orig_pc(state, token_end, finish_ns)
        if token_end >= state.request.prompt_tokens and rid not in _fin_exp:
            _fin_exp[rid] = math.inf if ttl_ns is None else (finish_ns + ttl_ns)

    def _fpp(state, token_end: int) -> None:
        rid = state.request.request_id
        exp_ns = _fin_exp.get(rid)
        if token_end > state.request.prompt_tokens and exp_ns is not None:
            return
        _orig_pp(state, token_end)

    pl._publish_complete = _fpc
    pl._publish_pending = _fpp
    return _fin_exp


def verify_serveloop_prefix_equivalence(
    sl_dir: Path, sel_raw_200: list[dict[str, Any]], mc_sha: str, ours_clock, ours_model, ours_gpu, usable_cap_gib: float
) -> dict[str, Any]:
    """Verify bit-for-bit identical per-iteration schedule on 200 prefix requests: upstream vs patched."""
    cache_path = _cache_path("equiv_200", sl_dir, (mc_sha, sel_raw_200, usable_cap_gib,
                                                  ours_clock.describe(), ours_model, ours_gpu))
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from serveloop.catalog import load_model_any
    from serveloop.compiler import ServeLoopCompiler
    from serveloop.contracts import (
        RequestSpec,
        RequestTrace,
        RooflineTimingProvider,
        SchedulerPolicy,
        TraceProvenance,
    )
    from serveloop.engine import ServeLoopEngine
    from serveloop.placement import KvPlacement, PlacementSpec, ServeLoopPlacement

    model = load_model_any(sl_dir / "models/llama31-8b-w8-kv-bf16.json")
    doc = build_serveloop_trace_dict(
        sel_raw_200, source_sha256=mc_sha, source_label="equiv_200",
        model_id=model.model_id, with_prefix=True, vocab_size=model.vocab_size,
    )
    reqs = tuple(
        RequestSpec(r["request_id"], r["arrival_ns"], r["model_id"], r["prompt_tokens"],
                    r["output_tokens"], tuple(r["token_ids"]), "")
        for r in doc["requests"]
    )
    trace = RequestTrace(TraceProvenance("production_trace", "equiv_200", mc_sha), reqs)

    def _run(patched: bool):
        wb = model.weight_footprint_bytes
        kvb = int(usable_cap_gib * GIB)
        hbm_total = ((wb + kvb + 2 * GIB) // 4096) * 4096
        reserve = ((hbm_total - wb - kvb) // 4096) * 4096
        pspec = PlacementSpec(
            hbm_capacity_bytes=hbm_total, hbf_capacity_bytes=0, external_capacity_bytes=0,
            hbm_runtime_reserve_bytes=reserve, hbm_model_cache_bytes=0,
            model_weight_tiers={model.model_id: "hbm"}, object_tier_overrides={},
            kv_block_tokens=16, kv_placement=KvPlacement(hot="hbm", cold=None),
            prefix_cache_bytes=kvb, prefix_cache_ttl_ns=PREFIX_TTL_S * 1e9,
        )
        pl = ServeLoopPlacement(models={model.model_id: model}, spec=pspec, hbf_geometry=None, router=None)
        if patched:
            FastCls = _make_fast_prefix_cache_cls()
            pl._prefix = FastCls(pl._hot, pspec.prefix_cache_bytes, pspec.prefix_cache_ttl_ns)
            _install_fast_pub(pl, pspec.prefix_cache_ttl_ns)

        class _Ex:
            def __init__(self): self._f = 0.0
            @property
            def frontier_ns(self): return self._f
            @property
            def execution_identity(self): return {"kind": "equiv"}
            def admit_request(self, r): return pl.admit_request(r, now_ns=max(self._f, r.arrival_ns))
            def can_reserve(self, sl): return pl.can_reserve(sl)
            def reserve(self, bid, sl): return pl.reserve(bid, sl)
            def preempt_request(self, rid): return pl.preempt_request(rid)
            def release_request(self, rid): pl.release_request(rid)

            def step(self, sched):
                st = max(self._f, sched.not_before_ns)
                dec = [s.context_tokens_before + s.token_count for s in sched.slices if s.phase == "decode"]
                d_ns = float(ours_clock.step(np.array(dec, dtype=np.int64)).tpot_ns) if dec else 0.0
                p_ns = sum(
                    (s.token_count / resolve_prefill_tok_s(ours_model, ours_gpu, 2 * s.context_tokens_before + s.token_count)) * 1e9
                    for s in sched.slices if s.phase == "prefill"
                )
                fin = st + max(1.0, d_ns + p_ns)
                pl.discard_unmapped(sched.batch_id)
                pl.complete_batch(sched, fin)
                self._f = fin
                return st, fin

        t0 = time.perf_counter()
        ex = _Ex()
        comp = ServeLoopCompiler(models={model.model_id: model}, request_trace=trace, router=None,
                                 timing=RooflineTimingProvider(989.0, 0.6), prefetch_depth=1)
        eng = ServeLoopEngine(models={model.model_id: model}, request_trace=trace, compiler=comp, executor=ex,
                              policy=SchedulerPolicy(MAX_BATCH_SLOTS, SL_MAX_BATCH_TOKENS, SL_PREFILL_CHUNK))
        log = []
        while eng.unfinished_requests > 0:
            sched, _ = eng.next_schedule()
            st, fin = ex.step(sched)
            eng.complete(sched, fin)
            log.append((
                sched.batch_id,
                round(st, 3),
                round(fin, 3),
                tuple((s.request_id, s.token_begin, s.token_count, s.context_tokens_before, s.emits_output, s.phase)
                      for s in sched.slices),
            ))
        return log, pl.prefix_receipt(), len(eng._preemptions), time.perf_counter() - t0

    l_up, r_up, p_up, t_up = _run(False)
    l_pa, r_pa, p_pa, t_pa = _run(True)
    sched_equal = (l_up == l_pa)
    rcpt_equal = (r_up == r_pa)
    assert p_up == 0 and p_pa == 0, f"Expected 0 preemptions in 200-req equiv check, got {p_up}/{p_pa}"
    assert sched_equal, "Patched ServeLoop schedule diverged from upstream!"
    assert rcpt_equal, f"Patched prefix receipt diverged: {r_pa} vs {r_up}"
    res = {
        "num_requests": len(reqs),
        "usable_cap_gib": usable_cap_gib,
        "iterations": len(l_up),
        "preemptions": p_up,
        "schedule_identical": sched_equal,
        "receipt_identical": rcpt_equal,
        "upstream_wall_s": round(t_up, 2),
        "patched_wall_s": round(t_pa, 2),
        "speedup_x": round(t_up / max(t_pa, 1e-6), 2),
        "prefix_receipt": r_up,
    }
    _save_cache(cache_path, res)
    return res


# ---------------------------------------------------------------------------
# 2. HBFSim calibration check for ServeLoop's default timing (appendix)
# ---------------------------------------------------------------------------

def calibrate_serveloop_hbfsim(sl_dir: Path, sim_bin: Path, sel_raw: list[dict], mc_sha: str) -> dict[str, Any]:
    cache_path = _cache_path("hbfsim_calib", sl_dir, (mc_sha, sel_raw[:6]), sim_bin)
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from hbfsim_client.simulation_session import ResolvedSystemConfig
    from serveloop.catalog import load_model_any
    from serveloop.contracts import BatchSlice, RequestSpec, RequestTrace, ScheduledBatch, TraceProvenance
    from serveloop.io import run_config_from_dict
    from serveloop.run import _artifact, default_run_config, derive_placement, run_experiment

    model = load_model_any(sl_dir / "models/llama31-8b-w8-kv-bf16.json")
    sys_cfg_path = sl_dir / "configs/systems/4hbm-4hbf.cfg"
    reqs6 = [
        RequestSpec(f"p_{i:02d}", float(i * 5e6), model.model_id, int(sel_raw[i]["input_length"]), 20, None)
        for i in range(6)
    ]
    trace6 = RequestTrace(TraceProvenance("production_trace", "mooncake_calib_6", mc_sha), tuple(reqs6))
    sys_cfg = ResolvedSystemConfig.load([sys_cfg_path]).resolve(sim_bin, enable_hbf=False)
    placement = derive_placement(system=sys_cfg, models={model.model_id: model}, preset="all-hbm")
    policy, timing, prefetch = run_config_from_dict(
        default_run_config(timing="roofline", peak_tflops=989.0, efficiency=0.6, prefetch_depth=1)
    )
    arts = {"simulator": _artifact(sim_bin), "system_configs": [_artifact(sys_cfg_path)]}
    t0 = time.perf_counter()
    exp = run_experiment(
        models={model.model_id: model}, request_trace=trace6, router=None,
        system_config_paths=[sys_cfg_path], placement_spec=placement, policy=policy,
        timing=timing, prefetch_depth=prefetch, simulator=sim_bin, input_artifacts=arts,
    )
    wall_s = time.perf_counter() - t0
    by_kind: dict[str, list[tuple[float, float]]] = defaultdict(list)
    w_per_layer = model.weight_footprint_bytes / model.num_layers
    kv_per_tok_layer = model.kv_bytes_per_token / model.num_layers
    for b in exp["serveloop"]["batches"]:
        actual_ns = float(b["finish_ns"] - b["batch_origin_ns"])
        sb = ScheduledBatch(
            batch_id=b["batch_id"], model_id=model.model_id,
            slices=tuple(
                BatchSlice(s["request_id"], s["token_begin"], s["token_count"],
                           s["context_tokens_before"], s["emits_output"], s["phase"])
                for s in b["schedule"]["slices"]
            ),
            not_before_ns=b["batch_origin_ns"],
        )
        bt = timing.timing_for(model=model, batch=sb)
        kv_r = sum(s.context_tokens_before + s.token_count for s in sb.slices) * kv_per_tok_layer
        kv_w = sum(s.token_count for s in sb.slices) * kv_per_tok_layer
        mem_ns = (w_per_layer + kv_r + kv_w) / HBM4_EFF_BW_B_PER_NS
        est_ns = sum(max(c_ns, mem_ns) for c_ns in bt.layer_ns) + bt.tail_ns
        by_kind[b["kind"]].append((actual_ns, est_ns))
    summary = {"wall_s": round(wall_s, 2), "iterations": exp["serveloop"]["summary"]["iterations"], "kinds": {}}
    for kind, pairs in by_kind.items():
        ma = sum(a for a, _ in pairs) / len(pairs)
        me = sum(e for _, e in pairs) / len(pairs)
        summary["kinds"][kind] = {
            "count": len(pairs),
            "hbfsim_mean_ms": round(ma / 1e6, 3),
            "analytic_mean_ms": round(me / 1e6, 3),
            "rel_err_pct": round(100.0 * (me - ma) / ma, 2),
        }
    _save_cache(cache_path, summary)
    return summary


# ---------------------------------------------------------------------------
# 3. Calibrated HBF wear replayer directly reusing Simulator storage logic
# ---------------------------------------------------------------------------

class HbfWearReplayer(Simulator):
    """Replays external schedule ``iter_events`` directly on unmodified ``Simulator`` storage.

    Inherits ``_StorageMixin`` and ``_OpsMixin`` verbatim (row alignment, staged whole-row decode
    writes, ``reclaim="evict"``, ``refresh_idle="relocate"``, ``low_wm``, greedy+oldest victim
    selection, and per-entry read-disturb relocation). No ``hbf/`` files are modified.
    """

    def __init__(self, geo, clock, *, cap_gib: float, x_threshold: float, low_wm: int, model=None, gpu=None):
        dummy_wl = scripted([{"arrival": 0.0, "input": 1, "output": 1}], name="replay_dummy", retain_s=0.0, max_batch=1)
        dev = Device(pages_per_block=PPB, capacity_gib=cap_gib)
        opt = SimOptions(
            policy="packed", x=x_threshold, hours=24.0, warmup_h=0.0,
            prefill="disaggregated", m5="off", low_watermark=low_wm,
            reclaim="evict", refresh_idle="relocate", align="row", wear="dynamic", victim="greedy",
            prefix_reads="per_request",
        )
        super().__init__(geo, clock, dummy_wl, dev, opt, model=model, gpu=gpu)
        self.req_entries: dict[Any, int] = {}
        self.req_staged: dict[Any, float] = {}
        self.pf_entries: dict[Any, int] = {}
        self._entry_to_pfkey: dict[int, Any] = {}
        self.peak_live_pages: float = 0.0

    def _kill(self, e, evicted=False):
        pk = self._entry_to_pfkey.pop(int(e), None)
        if pk is not None and self.pf_entries.get(pk) == e:
            del self.pf_entries[pk]
        return super()._kill(e, evicted=evicted)

    def _track_peak(self):
        cur = float(self.live.sum())
        if cur > self.peak_live_pages:
            self.peak_live_pages = cur

    def _flush_staged_decode(self):
        if not self.req_staged:
            return
        total = sum(v for v in self.req_staged.values() if v > EPS)
        if total <= EPS:
            return
        whole = math.floor(total / self.row + 1e-9) * self.row
        if whole <= 0:
            return
        for rid in self.req_staged:
            if whole <= EPS:
                break
            st = self.req_staged[rid]
            if st <= EPS:
                continue
            pages = min(st, whole)
            whole -= pages
            self.req_staged[rid] = st - pages
            e = self.req_entries.get(rid)
            if e is not None:
                self._write(e, pages, "decode")

    def replay(self, events: list[tuple]) -> dict[str, Any]:
        """Execute ``iter_events`` tuple stream and return wear metrics."""
        for ev in events:
            kind = ev[0]
            if kind == "t":
                self.t = float(ev[1])
            elif kind == "admit_space":
                # (kind, pending and planned writes, decode pages, protected prefix keys)
                _, writes, decode, prot_pks = ev
                prot_es = [self.pf_entries[pk] for pk in prot_pks if pk in self.pf_entries]
                self.protected.update(prot_es)
                try:
                    self._space(0, writes, decode)
                finally:
                    self.protected.difference_update(prot_es)
            elif kind == "pf_create":
                # (kind, pk, pages, align)
                _, pk, pages, align = ev
                e = self.pf_entries.get(pk)
                if e is None:
                    e = self._new_entry(PREFIX, 0, 0)
                    self.pf_entries[pk] = e
                    self._entry_to_pfkey[e] = pk
                self.e_state[e] = ACTIVE
                self.e_ttl[e] = math.inf
                if pages > EPS:
                    self._write(e, float(pages), "prefill", align=bool(align))
                self._track_peak()
            elif kind == "pf_hit":
                # (kind, pk)
                pk = ev[1]
                e = self.pf_entries.get(pk)
                if e is not None:
                    self._read_once(e)
                    self.e_state[e] = ACTIVE
                    self.e_ttl[e] = math.inf
            elif kind == "pf_idle":
                # (kind, pk, ttl_s)
                _, pk, ttl_s = ev
                e = self.pf_entries.get(pk)
                if e is not None:
                    self._idle(e, float(ttl_s))
            elif kind == "pf_kill":
                # (kind, pk, evicted)
                _, pk, evicted = ev
                e = self.pf_entries.get(pk)
                if e is not None:
                    self._kill(e, evicted=bool(evicted))
            elif kind == "pf_retire":
                # (kind, pk, pages) -> partial block eviction from a 512-token prefix group
                _, pk, pages = ev
                e = self.pf_entries.get(pk)
                if e is not None:
                    if pages >= self.e_pages[e] - EPS:
                        self._kill(e, evicted=True)
                    else:
                        self._retire_dead(e, float(pages))
            elif kind == "req_write":
                # (kind, rid, pages, cause, align)
                _, rid, pages, cause, align = ev
                e = self.req_entries.get(rid)
                if e is None:
                    e = self._new_entry(PRIVATE, 0, 0)
                    self.req_entries[rid] = e
                    self.e_readers[e] = 1.0
                if pages > EPS:
                    self._write(e, float(pages), cause, align=bool(align))
                self._track_peak()
            elif kind == "req_read_once":
                # (kind, rid)
                e = self.req_entries.get(ev[1])
                if e is not None:
                    self._read_once(e)
            elif kind == "stage_decode":
                # (kind, rid, pages)
                _, rid, pages = ev
                if pages > EPS and rid in self.req_entries:
                    self.req_staged[rid] = self.req_staged.get(rid, 0.0) + float(pages)
            elif kind == "step_reads":
                # (kind, steps_k, rids, pf_counts_dict)
                _, k, rids, pf_counts = ev
                if k > 0:
                    for rid in rids:
                        e = self.req_entries.get(rid)
                        if e is not None:
                            self.e_steps[e] += k
                    for pk, cnt in pf_counts.items():
                        e = self.pf_entries.get(pk)
                        if e is not None:
                            self.e_steps[e] += cnt
                    self.pending_reads = True
            elif kind == "req_complete":
                # (kind, rid[, retain_s])
                rid = ev[1]
                retain_s = float(ev[2]) if len(ev) > 2 else 0.0
                e = self.req_entries.pop(rid, None)
                st = self.req_staged.pop(rid, 0.0)
                if e is not None:
                    self._entry_reads(e)
                    if st > EPS:
                        self._write(e, st, "decode")
                    if retain_s > 0.0:
                        self._idle(e, self.t + retain_s)
                    else:
                        self._kill(e)
            elif kind == "req_preempt":
                # (kind, rid)
                rid = ev[1]
                e = self.req_entries.pop(rid, None)
                self.req_staged.pop(rid, None)
                if e is not None:
                    self._entry_reads(e)
                    self._kill(e)
            elif kind == "storage_tick":
                # Native observer already exports each actual decode flush.
                self.t = float(ev[1])
                self._flush_reads()
                self._housekeeping()
                self._track_peak()
            elif kind == "housekeeping":
                # (kind, t_s)
                self.t = float(ev[1])
                self._flush_reads()
                self._flush_staged_decode()
                self._housekeeping()
                self._track_peak()

        # Final flush of any remaining staged reads
        self._flush_reads()
        self._track_peak()

        page = self.dev.page_bytes
        host_pages = float(self.programs[CAUSE["prefill"]] + self.programs[CAUSE["decode"]])
        ref_pages = float(
            self.programs[CAUSE["refresh_rd"]]
            + self.programs[CAUSE["refresh_ret"]]
            + self.programs[CAUSE["replay"]]
        )
        comp_pages = float(self.programs[CAUSE["compaction"]])
        kv_host_gb = host_pages * page / 1e9
        avg_pec = float(self.pec.mean())
        return {
            "avg_pec_total": avg_pec,
            "pec_per_tb_kv": avg_pec / (kv_host_gb / 1000.0) if kv_host_gb > 0 else 0.0,
            "kv_host_gb": kv_host_gb,
            "refresh_gb": ref_pages * page / 1e9,
            "compaction_gb": comp_pages * page / 1e9,
            "refresh_to_kv": ref_pages / host_pages if host_pages > 0 else 0.0,
            "compaction_to_kv": comp_pages / host_pages if host_pages > 0 else 0.0,
            "peak_resident_gib": self.peak_live_pages * page / GIB,
            "wear_status": "ok",
        }


# ---------------------------------------------------------------------------
# 4. Observer subclass of our Simulator (Fixes 2, 3, 4, 5, 6; core untouched)
# ---------------------------------------------------------------------------

class ObservedSimulator(Simulator):
    """Read-only observer subclassing unmodified Simulator to record metrics & export replay events."""

    def __init__(self, *args, record_events: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.record_events = record_events
        self.exported_events: list[tuple] = []
        self.obs_batch_sizes: list[int] = []
        self.obs_batch_weights: list[int] = []
        self.obs_batch_time_sizes: list[int] = []
        self.obs_batch_time_weights: list[float] = []
        self.obs_prefill_toks: list[int] = []
        self.obs_prefill_iters: int = 0
        self.obs_decode_iters: int = 0
        self.obs_write_events: list[tuple[float, float, float]] = []  # (t_start, t_end, bytes)
        self.obs_alloc_events: int = 0
        self.obs_release_events: int = 0
        self.obs_e2e_s: list[float] = []
        self.obs_req_tpot_ms: list[float] = []
        self.obs_step_decode_ms: list[float] = []
        self.obs_step_decode_weights: list[int] = []
        self.obs_prefix_hit_tokens: int = 0
        self.obs_total_prompt_tokens: int = 0
        self.obs_span_end_s: float = 0.0
        self.obs_peak_live_pages: float = 0.0
        self._prefill_spans = {}
        self._entry_rid = {}
        self._entry_pid = {}

    def _track_peak(self):
        self.obs_peak_live_pages = max(self.obs_peak_live_pages, float(self.live.sum()))

    def _reserve(self, part, writes, decode, end, keep):
        if self.record_events:
            # This calibration uses one packed frontier. Include all queued appends
            # and future decode pages, even for an attempt that triggers reclaim.
            pending = tuple(w for job in self.prefill_queue.pending for w in job.writes)
            remaining = sum(n for _, n in self._outstanding(part))
            protected = [self._entry_pid[e] for e in keep if e in self._entry_pid]
            self.exported_events.append(("t", self.t))
            self.exported_events.append(("admit_space", pending + tuple(writes), decode + remaining, protected))
        return super()._reserve(part, writes, decode, end, keep)

    def _time_prefill(self, slot, uncached, context, writes, cached, retire):
        start = max(self.t, self.prefill_queue.busy_until)
        super()._time_prefill(slot, uncached, context, writes, cached, retire)
        job = self.prefill_queue.pending[-1]
        req = self.sl_req[slot]
        pre = int(self.sl_prefix[slot])
        prompt = int(self.sl_ctx[slot])
        self.obs_total_prompt_tokens += prompt
        self.obs_prefix_hit_tokens += prompt - uncached
        self.obs_prefill_iters += 1
        self.obs_prefill_toks.append(uncached)
        self.obs_batch_sizes.append(self.n_running + 1)
        self.obs_batch_weights.append(1)
        if job.ready > start and self.opt.prefill == "colocated":
            self.obs_batch_time_sizes.append(self.n_running + 1)
            self.obs_batch_time_weights.append(job.ready - start)
        for write in job.writes:
            self._prefill_spans[write.entry] = (start, job.ready)
        if self.record_events:
            # Allocate identities now. Data and cached reads become visible
            # only when the FIFO actually commits the corresponding job.
            if pre >= 0:
                self._entry_pid[pre] = req.prefix
                self.exported_events.append(("pf_create", req.prefix, 0, False))
            self._entry_rid[int(self.sl_entry[slot])] = req.id
            self.exported_events.append(("req_write", req.id, 0, "prefill", False))

    def _read_once(self, e):
        if self.record_events and e in self._entry_pid:
            self.exported_events.append(("t", self.t))
            self.exported_events.append(("pf_hit", self._entry_pid[e]))
        return super()._read_once(e)

    def _write(self, e, pages, cause, align=False, *, target_part=None):
        span = self._prefill_spans.pop(e) if cause == "prefill" else (self.t, self.t)
        if pages > EPS and cause in ("prefill", "decode"):
            self.obs_write_events.append((*span, float(pages) * self.dev.page_bytes))
            self.obs_alloc_events += 1
            if self.record_events:
                self.exported_events.append(("t", self.t))
                if e in self._entry_pid:
                    self.exported_events.append(("pf_create", self._entry_pid[e], pages, align))
                else:
                    self.exported_events.append(("req_write", self._entry_rid[e], pages, cause, align))
        res = super()._write(e, pages, cause, align=align, target_part=target_part)
        self._track_peak()
        return res

    def _kill(self, e, evicted=False):
        self._entry_pid.pop(e, None)
        self._entry_rid.pop(e, None)
        self.obs_release_events += 1
        return super()._kill(e, evicted=evicted)

    def _complete(self, slot):
        req = self.sl_req[slot]
        self.obs_e2e_s.append(self.t - req.arrival)
        if req.output > 1:
            ft = self.request_times[req.id]["first_token_s"]
            self.obs_req_tpot_ms.append((self.t - ft) / (req.output - 1) * 1000.0)
        self.obs_span_end_s = max(self.obs_span_end_s, self.t)
        pre_e = int(self.sl_prefix[slot])
        pre_pid = req.prefix if pre_e >= 0 else -1
        pre_will_idle = (pre_e >= 0 and self.e_readers[pre_e] <= 1.0 + EPS)
        rid = req.id
        res = super()._complete(slot)
        if self.record_events:
            ev = self.exported_events
            ev.append(("t", self.t))
            ev.append(("req_complete", rid, float(req.retain_s)))
            if pre_will_idle and pre_pid >= 0:
                if self.workload.retain_s > 0:
                    ev.append(("pf_idle", pre_pid, self.t + self.workload.retain_s))
                else:
                    ev.append(("pf_kill", pre_pid, False))
        return res

    def _advance(self, on, k, T, start):
        if k > 0 and len(on) > 0:
            self.obs_decode_iters += int(k)
            self.obs_batch_sizes.append(int(len(on)))
            self.obs_batch_weights.append(int(k))
            self.obs_batch_time_sizes.append(int(len(on)))
            self.obs_batch_time_weights.append(float(k * T))
            self.obs_step_decode_ms.append(float(T) * 1000.0)
            self.obs_step_decode_weights.append(int(k))
            if self.record_events:
                rids = [self.sl_req[sl].id for sl in on.tolist()]
                pf_counts: dict[int, int] = defaultdict(int)
                for sl in on.tolist():
                    if self.sl_prefix[sl] >= 0:
                        pid = self.sl_req[sl].prefix
                        pf_counts[pid] += int(k)
                ev = self.exported_events
                ev.append(("step_reads", int(k), rids, dict(pf_counts)))
        return super()._advance(on, k, T, start)

    def _housekeeping(self):
        res = super()._housekeeping()
        self._track_peak()
        if self.record_events:
            self.exported_events.append(("storage_tick", self.t))
        return res


def run_ours(
    sel_recs: list[RequestRecord],
    *,
    with_prefix: bool,
    cap_gib: float,
    model,
    geo,
    clock,
    gpu,
    record_events: bool = False,
) -> tuple[dict[str, Any], list[tuple], list[tuple]]:
    """Run our unmodified Simulator logic via ObservedSimulator at X=1e5 and X=1e6."""
    records = sel_recs if with_prefix else [
        replace(r, prefix_id=None, prefix_tokens=None, prefix_hashes=()) for r in sel_recs
    ]
    wl = workload_from_requests(records, name="mc_prefix" if with_prefix else "mc_noprefix",
                                retain_s=PREFIX_TTL_S if with_prefix else 0.0,
                                loop=False, max_batch=MAX_BATCH_SLOTS)

    dur_s = sel_recs[-1].arrival_s
    horizon_h = (dur_s + 1200.0) / 3600.0
    dev = Device(pages_per_block=PPB, capacity_gib=cap_gib)

    opt_1e5 = SimOptions(
        policy="packed", x=1e5, hours=horizon_h, warmup_h=0.0,
        prefill="colocated", m5="gaps", slots=MAX_BATCH_SLOTS,
    )
    sim_1e5 = ObservedSimulator(geo, clock, wl, dev, opt_1e5, model=model, gpu=gpu, record_events=record_events)
    res_1e5 = sim_1e5.run()

    opt_1e6 = SimOptions(
        policy="packed", x=1e6, hours=horizon_h, warmup_h=0.0,
        prefill="colocated", m5="gaps", slots=MAX_BATCH_SLOTS,
    )
    sim_1e6 = ObservedSimulator(geo, clock, wl, dev, opt_1e6, model=model, gpu=gpu, record_events=record_events)
    res_1e6 = sim_1e6.run()

    for result in (res_1e5, res_1e6):
        if result["completed"] != len(sel_recs):
            raise RuntimeError(f"Incomplete replay: {result['completed']} of {len(sel_recs)}")
    span_s = sim_1e5.obs_span_end_s if sim_1e5.obs_span_end_s > 0 else sim_1e5.t
    page = dev.page_bytes
    host_1e5 = float(sim_1e5.programs[CAUSE["prefill"]] + sim_1e5.programs[CAUSE["decode"]])
    host_1e6 = float(sim_1e6.programs[CAUSE["prefill"]] + sim_1e6.programs[CAUSE["decode"]])
    comp_1e5 = float(sim_1e5.programs[CAUSE["compaction"]])
    comp_1e6 = float(sim_1e6.programs[CAUSE["compaction"]])
    ref_1e5 = float(sim_1e5.programs[CAUSE["refresh_rd"]] + sim_1e5.programs[CAUSE["refresh_ret"]] + sim_1e5.programs[CAUSE["replay"]])
    ref_1e6 = float(sim_1e6.programs[CAUSE["refresh_rd"]] + sim_1e6.programs[CAUSE["refresh_ret"]] + sim_1e6.programs[CAUSE["replay"]])
    kv_write_gb = host_1e5 * page / 1e9
    kv_write_gb_1e6 = host_1e6 * page / 1e9
    avg_pec_1e5 = float(sim_1e5.pec.mean())
    avg_pec_1e6 = float(sim_1e6.pec.mean())

    total_iters = sim_1e5.obs_prefill_iters + sim_1e5.obs_decode_iters
    mr10, pr10, p2m10 = _write_rate_stats_intervals(sim_1e5.obs_write_events, span_s, 10.0)
    _, _, p2m1 = _write_rate_stats_intervals(sim_1e5.obs_write_events, span_s, 1.0)
    pf_mean_all = sum(sim_1e5.obs_prefill_toks) / total_iters if total_iters > 0 else 0.0
    pf_frac = sim_1e5.obs_prefill_iters / total_iters if total_iters > 0 else 0.0

    row = {
        "completed": int(sim_1e5.n["completed"]),
        "total_requests": len(sel_recs),
        "usable_cap_gib": cap_gib - sim_1e5.low_wm,
        "low_wm_segs": int(sim_1e5.low_wm),
        "peak_resident_gib": sim_1e5.obs_peak_live_pages * page / GIB,
        "span_s": span_s,
        "iterations": total_iters,
        "batch_median": _weighted_pct(sim_1e5.obs_batch_sizes, sim_1e5.obs_batch_weights, 50),
        "batch_p90": _weighted_pct(sim_1e5.obs_batch_sizes, sim_1e5.obs_batch_weights, 90),
        "batch_max": float(max(sim_1e5.obs_batch_sizes)) if sim_1e5.obs_batch_sizes else 0.0,
        "batch_mean": _weighted_mean(sim_1e5.obs_batch_sizes, sim_1e5.obs_batch_weights),
        "batch_tw_median": _weighted_pct(sim_1e5.obs_batch_time_sizes, sim_1e5.obs_batch_time_weights, 50),
        "batch_tw_p90": _weighted_pct(sim_1e5.obs_batch_time_sizes, sim_1e5.obs_batch_time_weights, 90),
        "batch_tw_mean": _weighted_mean(sim_1e5.obs_batch_time_sizes, sim_1e5.obs_batch_time_weights),
        "prefill_tok_median_pos": _pct(sim_1e5.obs_prefill_toks, 50),
        "prefill_tok_p90_pos": _pct(sim_1e5.obs_prefill_toks, 90),
        "prefill_tok_max": float(max(sim_1e5.obs_prefill_toks)) if sim_1e5.obs_prefill_toks else 0.0,
        "prefill_tok_mean_all": pf_mean_all,
        "prefill_iter_frac": pf_frac,
        "preemptions": 0,
        "stalls": int(sim_1e5.n["stalls"]),
        "recompute_tokens": 0.0,
        "recompute_write_frac": 0.0,
        "prefix_hit_tokens": sim_1e5.obs_prefix_hit_tokens,
        "prefix_hit_frac": sim_1e5.obs_prefix_hit_tokens / max(1, sim_1e5.obs_total_prompt_tokens),
        "kv_write_gb": kv_write_gb,
        "write_rate_mean_gb_s": mr10,
        "write_rate_peak10_gb_s": pr10,
        "write_peak_to_mean_10s": p2m10,
        "write_peak_to_mean_1s": p2m1,
        "kv_alloc_events": sim_1e5.obs_alloc_events,
        "kv_release_events": sim_1e5.obs_release_events,
        "e2e_p50_s": _pct(sim_1e5.obs_e2e_s, 50),
        "e2e_p90_s": _pct(sim_1e5.obs_e2e_s, 90),
        "e2e_max_s": float(max(sim_1e5.obs_e2e_s)) if sim_1e5.obs_e2e_s else 0.0,
        "e2e_mean_s": float(np.mean(sim_1e5.obs_e2e_s)) if sim_1e5.obs_e2e_s else 0.0,
        # Fix 3: unified per-request TPOT + separate per-step decode latency
        "req_tpot_p50_ms": _pct(sim_1e5.obs_req_tpot_ms, 50),
        "req_tpot_p90_ms": _pct(sim_1e5.obs_req_tpot_ms, 90),
        "req_tpot_p95_ms": _pct(sim_1e5.obs_req_tpot_ms, 95),
        "req_tpot_mean_ms": float(np.mean(sim_1e5.obs_req_tpot_ms)) if sim_1e5.obs_req_tpot_ms else 0.0,
        "step_decode_p50_ms": _weighted_pct(sim_1e5.obs_step_decode_ms, sim_1e5.obs_step_decode_weights, 50),
        "step_decode_p90_ms": _weighted_pct(sim_1e5.obs_step_decode_ms, sim_1e5.obs_step_decode_weights, 90),
        "step_decode_mean_ms": _weighted_mean(sim_1e5.obs_step_decode_ms, sim_1e5.obs_step_decode_weights),
        # Fix 6: same-window total avg P/E and P/E per TB KV written (no dividing by span_s)
        "avg_pec_total_x1e5": avg_pec_1e5,
        "pec_per_tb_kv_x1e5": avg_pec_1e5 / (kv_write_gb / 1000.0) if kv_write_gb > 0 else 0.0,
        "refresh_gb_x1e5": ref_1e5 * page / 1e9,
        "refresh_to_kv_x1e5": ref_1e5 / host_1e5 if host_1e5 > 0 else 0.0,
        "compaction_to_kv_x1e5": comp_1e5 / host_1e5 if host_1e5 > 0 else 0.0,
        "kv_write_gb_x1e6": kv_write_gb_1e6,
        "avg_pec_total_x1e6": avg_pec_1e6,
        "pec_per_tb_kv_x1e6": avg_pec_1e6 / (kv_write_gb_1e6 / 1000.0) if kv_write_gb_1e6 > 0 else 0.0,
        "refresh_gb_x1e6": ref_1e6 * page / 1e9,
        "refresh_to_kv_x1e6": ref_1e6 / host_1e6 if host_1e6 > 0 else 0.0,
        "compaction_to_kv_x1e6": comp_1e6 / host_1e6 if host_1e6 > 0 else 0.0,
        "wear_status": "ok",
        "evicted_gb": float(res_1e5["evicted_gb"]),
        "swap_out_blocks": 0,
        "swap_out_gb": 0.0,
        "wall_s": sim_1e5.wall_s + sim_1e6.wall_s,
    }
    return row, sim_1e5.exported_events, sim_1e6.exported_events


def _calibrate_case(task):
    sel_recs, model, geo, clock, gpu, cap_gib, wp = task
    low_wm = compute_low_watermark(geo, sel_recs, cap_gib)
    wp_label = "prefix_300s" if wp else "no_prefix"
    rows = []
    ours_row, ev_1e5, ev_1e6 = run_ours(
        sel_recs, with_prefix=wp, cap_gib=cap_gib, model=model, geo=geo, clock=clock, gpu=gpu,
        record_events=True,
    )
    for x_label, x_val, evs in (("1e5", 1e5, ev_1e5), ("1e6", 1e6, ev_1e6)):
        rep = HbfWearReplayer(geo, clock, cap_gib=cap_gib, x_threshold=x_val, low_wm=low_wm, model=model, gpu=gpu)
        r = rep.replay(evs)
        sim_pec = ours_row[f"avg_pec_total_x{x_label}"]
        sim_ref = ours_row[f"refresh_gb_x{x_label}"]
        pec_err_pct = 100.0 * (r["avg_pec_total"] - sim_pec) / sim_pec if sim_pec > 0 else (0.0 if not r["avg_pec_total"] else 100.0)
        ref_err_pct = (
            100.0 * (r["refresh_gb"] - sim_ref) / sim_ref
            if sim_ref > 1e-6 else (0.0 if r["refresh_gb"] <= 1e-6 else 100.0)
        )
        assert abs(pec_err_pct) <= 3.0, f"Calibration PEC err {pec_err_pct:.2f}% > 3% ({cap_gib}G {wp_label} X={x_label})"
        assert abs(ref_err_pct) <= 3.0, f"Calibration refresh err {ref_err_pct:.2f}% > 3% ({cap_gib}G {wp_label} X={x_label})"
        rows.append({
            "cap_gib": cap_gib,
            "prefix": wp_label,
            "x": x_label,
            "sim_pec": round(sim_pec, 4),
            "replay_pec": round(r["avg_pec_total"], 4),
            "pec_err_pct": round(pec_err_pct, 3),
            "sim_refresh_gb": round(sim_ref, 3),
            "replay_refresh_gb": round(r["refresh_gb"], 3),
            "refresh_err_pct": round(ref_err_pct, 3),
        })
    return rows, ours_row


def calibrate_wear_replayer(sel_recs, model, geo, clock, gpu, *, ours_cache=None):
    """Verify each actual schedule and reuse only its in-memory observations."""
    tasks = [(sel_recs, model, geo, clock, gpu, cap, wp)
             for cap in (AMPLE_CAP_GIB, TIGHT_CAP_GIB) for wp in (False, True)]
    rows = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        for task, (checks, observed) in zip(tasks, pool.map(_calibrate_case, tasks)):
            rows.extend(checks)
            if ours_cache is not None:
                ours_cache[task[-2], task[-1], 1.0] = observed
    return rows


# ---------------------------------------------------------------------------
# 5. ServeLoop runner (Fixes 1-6, exact per-512-token prefix block accounting)
# ---------------------------------------------------------------------------

def run_serveloop_scenario(
    sl_dir: Path,
    sel_raw: list[dict[str, Any]],
    mc_sha: str,
    *,
    with_prefix: bool,
    kv_pool_gib: float,      # ServeLoop KV pool size (= usable_cap_gib = hbf_cap_gib - low_wm)
    hbf_cap_gib: float,      # Physical HBF stack capacity for HbfWearReplayer
    low_wm: int,
    timing_mode: str,        # "matched" or "default"
    ours_geo,
    ours_clock,
    ours_model,
    ours_gpu,
    cold_hbf_gib: float = 0.0,
    sim_bin: Path | None = None,
) -> dict[str, Any]:
    from serveloop.catalog import load_model_any
    from serveloop.compiler import ServeLoopCompiler
    from serveloop.contracts import (
        RequestSpec,
        RequestTrace,
        RooflineTimingProvider,
        ScheduledBatch,
        SchedulerPolicy,
        TraceProvenance,
    )
    from serveloop.engine import ServeLoopEngine
    from serveloop.placement import KvPlacement, PlacementSpec, ServeLoopPlacement

    t_wall0 = time.perf_counter()
    model = load_model_any(sl_dir / "models/llama31-8b-w8-kv-bf16.json")
    trace_doc = build_serveloop_trace_dict(
        sel_raw, source_sha256=mc_sha, source_label=f"mooncake_s{SHARD_STACKS}_n{len(sel_raw)}",
        model_id=model.model_id, with_prefix=with_prefix, vocab_size=model.vocab_size,
    )
    reqs = tuple(
        RequestSpec(
            request_id=r["request_id"], arrival_ns=r["arrival_ns"], model_id=r["model_id"],
            prompt_tokens=r["prompt_tokens"], output_tokens=r["output_tokens"],
            token_ids=None if r["token_ids"] is None else tuple(r["token_ids"]),
            cache_salt=r["cache_salt"],
        )
        for r in trace_doc["requests"]
    )
    trace = RequestTrace(
        provenance=TraceProvenance("production_trace", trace_doc["provenance"]["source"], mc_sha),
        requests=reqs,
    )

    weight_bytes = model.weight_footprint_bytes
    kv_bytes = int(kv_pool_gib * GIB)
    hbm_total = ((weight_bytes + kv_bytes + 2 * GIB) // 4096) * 4096
    reserve = ((hbm_total - weight_bytes - kv_bytes) // 4096) * 4096
    hbf_cap = int(cold_hbf_gib * GIB) if cold_hbf_gib > 0 else 0
    pspec = PlacementSpec(
        hbm_capacity_bytes=hbm_total, hbf_capacity_bytes=hbf_cap, external_capacity_bytes=0,
        hbm_runtime_reserve_bytes=reserve, hbm_model_cache_bytes=0,
        model_weight_tiers={model.model_id: "hbm"}, object_tier_overrides={},
        kv_block_tokens=16,
        kv_placement=KvPlacement(hot="hbm", cold="hbf" if cold_hbf_gib > 0 else None),
        prefix_cache_bytes=kv_bytes if with_prefix else 0,
        prefix_cache_ttl_ns=PREFIX_TTL_S * 1e9 if with_prefix else None,
    )
    hbf_geom = None
    if cold_hbf_gib > 0:
        from hbfsim_client.simulation_session import ResolvedSystemConfig
        assert sim_bin is not None
        sys_cfg_hbf = ResolvedSystemConfig.load([sl_dir / "configs/systems/4hbm-4hbf.cfg"]).resolve(
            sim_bin, enable_hbf=True
        )
        hbf_geom = sys_cfg_hbf.hbf_geometry
    pl = ServeLoopPlacement(models={model.model_id: model}, spec=pspec, hbf_geometry=hbf_geom, router=None)

    # Per-512-token prefix block group tracking (32 consecutive 16-token ServeLoop blocks = 1 group)
    key_to_group: dict[str, str] = {}
    iter_inserted_groups: dict[str, int] = defaultdict(int)   # group_key -> count of 16-tok blocks inserted
    iter_evicted_groups: dict[str, int] = defaultdict(int)    # group_key -> count of 16-tok blocks evicted/expired

    def _on_pf_insert(key: str, ordinal: int, all_keys: tuple[str, ...]):
        gkey = all_keys[(ordinal // 32) * 32]
        key_to_group[key] = gkey
        iter_inserted_groups[gkey] += 1

    def _on_pf_evict(key: str, expired: bool):
        gkey = key_to_group.pop(key, None)
        if gkey is not None:
            iter_evicted_groups[gkey] += 1

    fin_exp_map: dict[str, float] | None = None
    if with_prefix:
        FastCls = _make_fast_prefix_cache_cls()
        pl._prefix = FastCls(
            pl._hot, pspec.prefix_cache_bytes, pspec.prefix_cache_ttl_ns,
            on_insert=_on_pf_insert, on_evict=_on_pf_evict,
        )
        fin_exp_map = _install_fast_pub(pl, pspec.prefix_cache_ttl_ns)

    roofline = RooflineTimingProvider(peak_tflops=989.0, efficiency=0.6)
    w_per_layer = model.weight_footprint_bytes / model.num_layers
    kv_per_tok_layer = model.kv_bytes_per_token / model.num_layers

    # Track per-request active prefix groups & reference counts for exact HBF wear replay
    req_pf_groups: dict[str, list[str]] = {}
    pf_group_readers: dict[str, int] = defaultdict(int)
    newly_admitted_hits: list[tuple[str, list[str]]] = []

    class DynamicExecutor:
        def __init__(self):
            self._frontier = 0.0
            self.alloc_events = 0
            self.release_events = 0
            self.swap_out_blocks = 0
            self.swap_out_bytes = 0
            self.peak_resident_bytes = 0

        def _update_peak(self):
            cur = len(pl._hot.references) * pl._hot.block_bytes
            if pl._cold is not None:
                cur += len(pl._cold.references) * pl._cold.block_bytes
            if cur > self.peak_resident_bytes:
                self.peak_resident_bytes = cur

        @property
        def frontier_ns(self) -> float:
            return self._frontier

        @property
        def execution_identity(self):
            return {"kind": f"serveloop_dynamic_{timing_mode}"}

        def admit_request(self, request: RequestSpec) -> int:
            hit_toks = pl.admit_request(request, now_ns=max(self._frontier, request.arrival_ns))
            if with_prefix and hit_toks > 0:
                kv_st = pl._kv[request.request_id]
                hit_blks = hit_toks // 16
                groups = [kv_st.prefix_keys[j] for j in range(0, hit_blks, 32)]
                req_pf_groups[request.request_id] = groups
                for g in groups:
                    pf_group_readers[g] += 1
                newly_admitted_hits.append((request.request_id, groups))
            self._update_peak()
            return hit_toks

        def can_reserve(self, slices) -> bool:
            return pl.can_reserve(slices)

        def reserve(self, batch_id: int, slices):
            rec = pl.reserve(batch_id, slices)
            if rec.get("allocated_blocks", 0) > 0:
                self.alloc_events += 1
            self._update_peak()
            return rec

        def preempt_request(self, request_id: str):
            rec = pl.preempt_request(request_id)
            if rec.get("mode") == "recompute":
                self.release_events += 1
                if fin_exp_map is not None:
                    fin_exp_map.pop(request_id, None)
            elif rec.get("mode") == "swap_out":
                self.swap_out_blocks += int(rec.get("blocks", 0))
                self.swap_out_bytes += int(rec.get("bytes", 0))
            self._update_peak()
            return rec

        def release_request(self, request_id: str) -> None:
            pl.release_request(request_id)
            self.release_events += 1
            if fin_exp_map is not None:
                fin_exp_map.pop(request_id, None)
            self._update_peak()

        def step_duration_ns(self, sched: ScheduledBatch) -> float:
            if timing_mode == "default":
                bt = roofline.timing_for(model=model, batch=sched)
                kv_r = sum(s.context_tokens_before + s.token_count for s in sched.slices) * kv_per_tok_layer
                kv_w = sum(s.token_count for s in sched.slices) * kv_per_tok_layer
                mem_ns = (w_per_layer + kv_r + kv_w) / HBM4_EFF_BW_B_PER_NS
                return sum(max(c_ns, mem_ns) for c_ns in bt.layer_ns) + bt.tail_ns
            # Fix 1: exact causal prefill time for each chunk [s0, e0] via resolve_prefill_tok_s(..., s0 + e0)
            dec_ctxs = [s.context_tokens_before + s.token_count for s in sched.slices if s.phase == "decode"]
            decode_ns = float(ours_clock.step(np.array(dec_ctxs, dtype=np.int64)).tpot_ns) if dec_ctxs else 0.0
            pf_ns = 0.0
            for s in sched.slices:
                if s.phase == "prefill":
                    s0 = s.context_tokens_before
                    e0 = s0 + s.token_count
                    pf_rate = resolve_prefill_tok_s(ours_model, ours_gpu, s0 + e0)
                    pf_ns += (s.token_count / pf_rate) * 1e9
            return max(1.0, decode_ns + pf_ns)

        def complete_iteration(self, sched: ScheduledBatch) -> tuple[float, float]:
            start_ns = max(self._frontier, sched.not_before_ns)
            dur_ns = self.step_duration_ns(sched)
            finish_ns = start_ns + dur_ns
            pl.discard_unmapped(sched.batch_id)
            pl.complete_batch(sched, finish_ns)
            self._frontier = finish_ns
            self._update_peak()
            return start_ns, finish_ns

    # Subclass ONLY to fix upstream 7d5d7a4 double-preemption bug (engine.py:258-262)
    class FixedPreemptEngine(ServeLoopEngine):
        def _preempt(self, batch_id: int, state) -> None:
            super()._preempt(batch_id, state)
            if self._preemptions and self._preemptions[-1]["mode"] == "recompute":
                state.prefill_target = state.request.prompt_tokens + state.emitted

    ex = DynamicExecutor()
    comp = ServeLoopCompiler(models={model.model_id: model}, request_trace=trace, router=None,
                             timing=roofline, prefetch_depth=1)
    policy = SchedulerPolicy(
        max_batch_requests=MAX_BATCH_SLOTS,
        max_batch_tokens=SL_MAX_BATCH_TOKENS,
        prefill_chunk_tokens=SL_PREFILL_CHUNK,
    )
    eng = FixedPreemptEngine(models={model.model_id: model}, request_trace=trace,
                             compiler=comp, executor=ex, policy=policy)

    batch_sizes: list[int] = []
    batch_dur_ms: list[float] = []
    prefill_toks_pos: list[int] = []
    prefill_toks_sum = 0
    prefill_iters = 0
    write_events: list[tuple[float, float, float]] = []
    step_decode_ms_all: list[float] = []
    wear_events: list[tuple] = []

    prev_preempt_idx = 0
    total_written_tokens = 0
    last_hk_s = 0.0
    # Track which requests already published their prefix groups so we also attach readers for own-published groups
    req_owned_pf_groups: dict[str, set[str]] = defaultdict(set)

    while eng.unfinished_requests > 0:
        iter_inserted_groups.clear()
        iter_evicted_groups.clear()
        newly_admitted_hits.clear()

        sched, _ = eng.next_schedule()
        start_ns, finish_ns = ex.complete_iteration(sched)
        start_s = start_ns / 1e9
        finish_s = finish_ns / 1e9
        dur_ms = (finish_ns - start_ns) / 1e6

        wear_events.append(("t", start_s))

        # 1. Preemptions (recompute mode) release private KV and decrement prefix readers
        new_preempts = eng._preemptions[prev_preempt_idx:]
        prev_preempt_idx = len(eng._preemptions)
        for p in new_preempts:
            if p["mode"] == "recompute":
                rid = p["request_id"]
                wear_events.append(("req_preempt", rid))
                for g in req_pf_groups.pop(rid, ()):
                    pf_group_readers[g] = max(0, pf_group_readers[g] - 1)
                    if pf_group_readers[g] == 0:
                        wear_events.append(("pf_idle", g, math.inf))
                for g in req_owned_pf_groups.pop(rid, ()):
                    pf_group_readers[g] = max(0, pf_group_readers[g] - 1)
                    if pf_group_readers[g] == 0:
                        wear_events.append(("pf_idle", g, math.inf))

        # 2. Prefix cache evictions/expirations from this iteration
        for gkey, n_blks in iter_evicted_groups.items():
            wear_events.append(("pf_retire", gkey, float(n_blks) * 16.0 * PAGES_PER_TOKEN))

        # 3. Newly admitted prefix hits -> _read_once on exact hit prefix groups
        for rid_hit, hit_gs in newly_admitted_hits:
            for g in hit_gs:
                wear_events.append(("pf_hit", g))

        # 4. Newly inserted prefix blocks -> write to exact 512-token PREFIX entries
        total_pf_new_toks = 0
        if iter_inserted_groups:
            for gkey, n_blks in iter_inserted_groups.items():
                toks = n_blks * 16
                total_pf_new_toks += toks
                wear_events.append(("pf_create", gkey, float(toks) * PAGES_PER_TOKEN, False))
            # Credit ownership of newly published groups to the prefill request(s) in this batch
            pf_rids_in_batch = [s.request_id for s in sched.slices if s.phase == "prefill"]
            if pf_rids_in_batch:
                r0 = pf_rids_in_batch[0]
                for gkey in iter_inserted_groups:
                    if gkey not in req_owned_pf_groups[r0]:
                        req_owned_pf_groups[r0].add(gkey)
                        pf_group_readers[gkey] += 1

        # 5. Process slices: writes (prefill vs decode) & exact reads (private + exact hit prefix groups)
        b_size = len(sched.slices)
        batch_sizes.append(b_size)
        batch_dur_ms.append(dur_ms)
        pf_toks = 0
        has_decode = False
        iter_written_toks = 0
        pf_new_rem = total_pf_new_toks
        decode_rids: list[str] = []
        decode_pf_reads: dict[str, int] = defaultdict(int)

        for sl in sched.slices:
            iter_written_toks += sl.token_count
            rid = sl.request_id
            if sl.phase == "prefill":
                pf_toks += sl.token_count
                # Tokens published to prefix cache are already written via pf_create; remainder is private
                deduct = min(sl.token_count, pf_new_rem)
                pf_new_rem -= deduct
                priv_toks = sl.token_count - deduct
                if priv_toks > 0:
                    wear_events.append(("req_write", rid, float(priv_toks) * PAGES_PER_TOKEN, "prefill", sl.token_begin == 0))
                # Continuation prefill chunks also attend over already-written private KV
                if sl.context_tokens_before > 0:
                    wear_events.append(("req_read_once", rid))
            else:
                has_decode = True
                decode_rids.append(rid)
                wear_events.append(("stage_decode", rid, float(sl.token_count) * PAGES_PER_TOKEN))
                for g in req_pf_groups.get(rid, ()):
                    decode_pf_reads[g] += 1
                for g in req_owned_pf_groups.get(rid, ()):
                    decode_pf_reads[g] += 1

        if decode_rids:
            wear_events.append(("step_reads", 1, decode_rids, dict(decode_pf_reads)))
        if pf_toks > 0:
            prefill_iters += 1
            prefill_toks_pos.append(pf_toks)
            prefill_toks_sum += pf_toks
        if has_decode:
            step_decode_ms_all.append(dur_ms)

        total_written_tokens += iter_written_toks
        write_events.append((start_s, finish_s, float(iter_written_toks) * KV_BYTES_PER_TOKEN))

        # 6. Completions
        before_done = eng.unfinished_requests
        eng.complete(sched, finish_ns)
        if eng.unfinished_requests < before_done:
            wear_events.append(("t", finish_s))
            for sl in sched.slices:
                if eng._by_id[sl.request_id].complete:
                    rid = sl.request_id
                    wear_events.append(("req_complete", rid))
                    for g in req_pf_groups.pop(rid, ()):
                        pf_group_readers[g] = max(0, pf_group_readers[g] - 1)
                        if pf_group_readers[g] == 0:
                            wear_events.append(("pf_idle", g, math.inf))
                    for g in req_owned_pf_groups.pop(rid, ()):
                        pf_group_readers[g] = max(0, pf_group_readers[g] - 1)
                        if pf_group_readers[g] == 0:
                            wear_events.append(("pf_idle", g, math.inf))

        # 7. Quantum-cadence housekeeping (1.0 s, matching Simulator.opt.quantum_s = 1.0)
        if finish_s - last_hk_s >= 1.0:
            wear_events.append(("housekeeping", finish_s))
            last_hk_s = finish_s

    wear_events.append(("housekeeping", ex.frontier_ns / 1e9))

    # Per-request E2E & unified per-request TPOT (Fix 3)
    e2e_s = []
    req_tpot_ms = []
    prefix_hit_tokens = 0
    total_prompt_tokens = 0
    for st in eng._states:
        total_prompt_tokens += st.request.prompt_tokens
        prefix_hit_tokens += st.prefix_hit_tokens
        if st.completion_ns is not None:
            e2e_s.append((st.completion_ns - st.request.arrival_ns) / 1e9)
            if st.request.output_tokens > 1 and st.first_token_ns is not None:
                req_tpot_ms.append((st.completion_ns - st.first_token_ns) / (st.request.output_tokens - 1) / 1e6)

    span_s = ex.frontier_ns / 1e9
    recomp_toks = float(sum(p["processed_tokens_before"] for p in eng._preemptions if p["mode"] == "recompute"))
    recomp_frac = recomp_toks / total_written_tokens if total_written_tokens > 0 else 0.0
    kv_write_gb = float(total_written_tokens) * KV_BYTES_PER_TOKEN / 1e9
    mr10, pr10, p2m10 = _write_rate_stats_intervals(write_events, span_s, 10.0)
    _, _, p2m1 = _write_rate_stats_intervals(write_events, span_s, 1.0)

    # Replay ServeLoop's exact schedule through calibrated HbfWearReplayer (X=1e5 and X=1e6)
    rep_1e5 = HbfWearReplayer(
        ours_geo, ours_clock, cap_gib=hbf_cap_gib, x_threshold=1e5, low_wm=low_wm,
        model=ours_model, gpu=ours_gpu,
    )
    w_1e5 = rep_1e5.replay(wear_events)
    rep_1e6 = HbfWearReplayer(
        ours_geo, ours_clock, cap_gib=hbf_cap_gib, x_threshold=1e6, low_wm=low_wm,
        model=ours_model, gpu=ours_gpu,
    )
    w_1e6 = rep_1e6.replay(wear_events)

    pf_rcpt = pl.prefix_receipt()
    wall_s = time.perf_counter() - t_wall0
    return {
        "completed": len(e2e_s),
        "total_requests": len(reqs),
        "usable_cap_gib": kv_pool_gib,
        "low_wm_segs": low_wm,
        "peak_resident_gib": ex.peak_resident_bytes / GIB,
        "span_s": span_s,
        "iterations": eng.iterations,
        "batch_median": _pct(batch_sizes, 50),
        "batch_p90": _pct(batch_sizes, 90),
        "batch_max": float(max(batch_sizes)) if batch_sizes else 0.0,
        "batch_mean": float(np.mean(batch_sizes)) if batch_sizes else 0.0,
        "batch_tw_median": _weighted_pct(batch_sizes, batch_dur_ms, 50),
        "batch_tw_p90": _weighted_pct(batch_sizes, batch_dur_ms, 90),
        "batch_tw_mean": _weighted_mean(batch_sizes, batch_dur_ms),
        "prefill_tok_median_pos": _pct(prefill_toks_pos, 50),
        "prefill_tok_p90_pos": _pct(prefill_toks_pos, 90),
        "prefill_tok_max": float(max(prefill_toks_pos)) if prefill_toks_pos else 0.0,
        "prefill_tok_mean_all": prefill_toks_sum / eng.iterations if eng.iterations else 0.0,
        "prefill_iter_frac": prefill_iters / eng.iterations if eng.iterations else 0.0,
        "preemptions": len(eng._preemptions),
        "stalls": 0,
        "recompute_tokens": recomp_toks,
        "recompute_write_frac": recomp_frac,
        "prefix_hit_tokens": prefix_hit_tokens,
        "prefix_hit_frac": prefix_hit_tokens / max(1, total_prompt_tokens),
        "kv_write_gb": kv_write_gb,
        "write_rate_mean_gb_s": mr10,
        "write_rate_peak10_gb_s": pr10,
        "write_peak_to_mean_10s": p2m10,
        "write_peak_to_mean_1s": p2m1,
        "kv_alloc_events": ex.alloc_events,
        "kv_release_events": ex.release_events,
        "e2e_p50_s": _pct(e2e_s, 50),
        "e2e_p90_s": _pct(e2e_s, 90),
        "e2e_max_s": float(max(e2e_s)) if e2e_s else 0.0,
        "e2e_mean_s": float(np.mean(e2e_s)) if e2e_s else 0.0,
        "req_tpot_p50_ms": _pct(req_tpot_ms, 50),
        "req_tpot_p90_ms": _pct(req_tpot_ms, 90),
        "req_tpot_p95_ms": _pct(req_tpot_ms, 95),
        "req_tpot_mean_ms": float(np.mean(req_tpot_ms)) if req_tpot_ms else 0.0,
        "step_decode_p50_ms": _pct(step_decode_ms_all, 50),
        "step_decode_p90_ms": _pct(step_decode_ms_all, 90),
        "step_decode_mean_ms": float(np.mean(step_decode_ms_all)) if step_decode_ms_all else 0.0,
        "avg_pec_total_x1e5": w_1e5["avg_pec_total"],
        "pec_per_tb_kv_x1e5": w_1e5["pec_per_tb_kv"],
        "refresh_gb_x1e5": w_1e5["refresh_gb"],
        "refresh_to_kv_x1e5": w_1e5["refresh_to_kv"],
        "compaction_to_kv_x1e5": w_1e5["compaction_to_kv"],
        "kv_write_gb_x1e6": w_1e6["kv_host_gb"],
        "avg_pec_total_x1e6": w_1e6["avg_pec_total"],
        "pec_per_tb_kv_x1e6": w_1e6["pec_per_tb_kv"],
        "refresh_gb_x1e6": w_1e6["refresh_gb"],
        "refresh_to_kv_x1e6": w_1e6["refresh_to_kv"],
        "compaction_to_kv_x1e6": w_1e6["compaction_to_kv"],
        "wear_status": w_1e5["wear_status"],
        "evicted_gb": (pf_rcpt["evicted_blocks"] + pf_rcpt["expired_blocks"]) * 16 * KV_BYTES_PER_TOKEN / 1e9,
        "swap_out_blocks": ex.swap_out_blocks,
        "swap_out_gb": ex.swap_out_bytes / 1e9,
        "wall_s": wall_s,
    }


def _worker_serveloop(task_args):
    (sl_dir_str, sim_bin_str, sel_raw_base, mc_sha, section, scen_id,
     cap_label, hbf_cap_gib, kv_pool_gib, low_wm, pref_label, wp, tmode, load_scale, cold_hbf) = task_args
    cache_file = _cache_path(scen_id, Path(sl_dir_str), task_args[2:], Path(sim_bin_str))
    if cache_file.is_file():
        return (scen_id, json.loads(cache_file.read_text(encoding="utf-8")))
    sl_dir = Path(sl_dir_str)
    if str(sl_dir) not in sys.path:
        sys.path.insert(0, str(sl_dir))
    load_extensions()
    ours_model = load_model("llama-3.1-8b")
    ours_geo, _ = geometry_for(ours_model, "bf16", context=16384)
    sys_ev = REGISTRY.get_evaluator("system")
    ours_gpu = sys_ev.load_gpu("b200")
    ours_clock = REGISTRY.get_clock("tpot")(
        ours_model, ours_gpu, ours_geo, read_ns=4096, stacks=1, kv_format="bf16",
        options=sys_ev.SystemOptions(overlap="serial", kv_consume="stream"),
    )
    sel_raw_scaled, _ = scale_slice_arrivals(sel_raw_base, [], load_scale)
    sl_res = run_serveloop_scenario(
        sl_dir, sel_raw_scaled, mc_sha,
        with_prefix=wp, kv_pool_gib=kv_pool_gib, hbf_cap_gib=hbf_cap_gib, low_wm=low_wm,
        timing_mode=tmode, ours_geo=ours_geo, ours_clock=ours_clock, ours_model=ours_model, ours_gpu=ours_gpu,
        cold_hbf_gib=cold_hbf, sim_bin=Path(sim_bin_str),
    )
    _save_cache(cache_file, sl_res)
    return (scen_id, sl_res)


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ServeLoop vs simplified scheduler comparison")
    parser.add_argument("--verify-only", action="store_true", help="Run only the 4 verification checks and exit")
    parser.add_argument("--skip-equiv", action="store_true", help="Skip 200-req upstream equiv check if running separately")
    args = parser.parse_args(argv)

    if not __debug__:
        parser.error("verification requires Python assertions enabled")
    load_extensions()
    sl_dir, sim_bin = ensure_external_tools()
    if not MOONCAKE_JSONL.is_file():
        subprocess.check_call(["bash", str(ROOT / "scripts/download_mooncake.sh")])

    sel_raw, sel_recs, slice_summary = select_mooncake_slice(
        MOONCAKE_JSONL, stacks=SHARD_STACKS, max_requests=MAX_REQUESTS, retain_s=PREFIX_TTL_S
    )
    print(
        f"Mooncake slice: {slice_summary['count']} reqs over {slice_summary['duration_s']:.1f}s "
        f"({slice_summary['rate_req_s']:.2f} req/s), mean_in={slice_summary['mean_prompt']:.0f}, "
        f"max_in={slice_summary['max_prompt']}, mean_out={slice_summary['mean_output']:.0f}",
        flush=True,
    )

    model = load_model("llama-3.1-8b")
    geo, _ = geometry_for(model, "bf16", context=16384)
    sys_ev = REGISTRY.get_evaluator("system")
    gpu = sys_ev.load_gpu("b200")
    ours_clock = REGISTRY.get_clock("tpot")(
        model, gpu, geo, read_ns=4096, stacks=1, kv_format="bf16",
        options=sys_ev.SystemOptions(overlap="serial", kv_consume="stream"),
    )

    low_wm_512 = compute_low_watermark(geo, sel_recs, AMPLE_CAP_GIB)
    low_wm_120 = compute_low_watermark(geo, sel_recs, TIGHT_CAP_GIB)
    usable_512 = AMPLE_CAP_GIB - low_wm_512
    usable_120 = TIGHT_CAP_GIB - low_wm_120
    print(f"Usable capacity alignment: low_wm={low_wm_512} segs -> 512G usable={usable_512:.0f}G, 120G usable={usable_120:.0f}G", flush=True)

    # --- Verification 1: Prefill chunk invariance (Fix 1) ---
    print("\n--- Verify 1: Prefill chunk invariance ---", flush=True)
    pf_inv = verify_prefill_chunk_invariance(model, gpu)
    print("Prefill invariance:", json.dumps(pf_inv), flush=True)

    # --- Verification 2: Upstream double-preemption bug reproducer (Fix 8b) ---
    print("\n--- Verify 2: Upstream ServeLoop 7d5d7a4 double-preemption bug reproducer ---", flush=True)
    bug_repro = reproduce_upstream_double_preempt_bug(sl_dir)
    print("Double-preemption repro:", json.dumps(bug_repro), flush=True)

    # --- Verification 3: Wear replayer calibration vs Simulator <= 3% (Fix 4) ---
    print("\n--- Verify 3: HbfWearReplayer calibration vs direct Simulator (<= 3%) ---", flush=True)
    ours_cache = {}
    calib_wear = calibrate_wear_replayer(sel_recs, model, geo, ours_clock, gpu, ours_cache=ours_cache)
    for r in calib_wear:
        print(
            f"  Calib [{r['cap_gib']:5.0f}G | {r['prefix']:11s} | X={r['x']}]: "
            f"PEC sim={r['sim_pec']:.4f} vs rep={r['replay_pec']:.4f} ({r['pec_err_pct']:+.2f}%), "
            f"RefGB sim={r['sim_refresh_gb']:.2f} vs rep={r['replay_refresh_gb']:.2f} ({r['refresh_err_pct']:+.2f}%)",
            flush=True,
        )

    # --- Verification 4: 200-req ServeLoop prefix patch equivalence (Fix 8a) ---
    if args.skip_equiv:
        equiv_200 = {"skipped": True}
    else:
        print("\n--- Verify 4: 200-req upstream vs FastExpirePrefixCache+_fast_pub equivalence ---", flush=True)
        equiv_200 = verify_serveloop_prefix_equivalence(sl_dir, sel_raw[:200], slice_summary["sha256"], ours_clock, model, gpu, usable_512)
        print("200-req equivalence:", json.dumps(equiv_200), flush=True)

    if args.verify_only:
        print("3 checks passed, equivalence skipped" if args.skip_equiv else "4 checks passed", flush=True)
        return 0

    # Save converted ServeLoop request files under .build/serveloop/
    for tag, wp in (("noprefix", False), ("prefix", True)):
        p = ROOT / ".build/serveloop" / f"mooncake_s{SHARD_STACKS}_n{MAX_REQUESTS}_{tag}.json"
        doc = build_serveloop_trace_dict(
            sel_raw, source_sha256=slice_summary["sha256"],
            source_label=f"mooncake_s{SHARD_STACKS}_n{MAX_REQUESTS}_{tag}",
            with_prefix=wp,
        )
        p.write_text(json.dumps(doc), encoding="utf-8")

    # HBFSim default-timing calibration (appendix)
    print("\n--- Step A: Calibrating ServeLoop default timing against real HbfSimExecutor ---", flush=True)
    hbfsim_calib = calibrate_serveloop_hbfsim(sl_dir, sim_bin, sel_raw, slice_summary["sha256"])
    print("HBFSim calibration:", json.dumps(hbfsim_calib), flush=True)

    # Run our simplified scheduler for all unique (cap_gib, with_prefix, load_scale) configs
    print("\n--- Step B: Running our simplified scheduler (8 unique configs: 4 core + 4 load sweep) ---", flush=True)
    ours_keys = [
        ("ample_512g", AMPLE_CAP_GIB, "no_prefix", False, 1.0),
        ("ample_512g", AMPLE_CAP_GIB, "prefix_300s", True, 1.0),
        ("tight_120g", TIGHT_CAP_GIB, "no_prefix", False, 1.0),
        ("tight_120g", TIGHT_CAP_GIB, "prefix_300s", True, 1.0),
        ("ample_512g", AMPLE_CAP_GIB, "no_prefix", False, 0.5),
        ("ample_512g", AMPLE_CAP_GIB, "prefix_300s", True, 0.5),
        ("ample_512g", AMPLE_CAP_GIB, "no_prefix", False, 0.75),
        ("ample_512g", AMPLE_CAP_GIB, "prefix_300s", True, 0.75),
    ]
    for cap_label, cap_gib, pref_label, wp, lscale in ours_keys:
        if (cap_gib, wp, lscale) in ours_cache:
            continue
        _, recs_s = scale_slice_arrivals(sel_raw, sel_recs, lscale)
        res, _, _ = run_ours(recs_s, with_prefix=wp, cap_gib=cap_gib, model=model, geo=geo, clock=ours_clock, gpu=gpu)
        ours_cache[(cap_gib, wp, lscale)] = res
        print(
            f"  Ours [{cap_label:10s} | {pref_label:11s} | {lscale:4.2f}x]: stalls={res['stalls']:3d}, "
            f"peak={res['peak_resident_gib']:5.1f}G, B_med={res['batch_median']:4.1f}, "
            f"E2E_p50={res['e2e_p50_s']:5.1f}s, reqTPOT={res['req_tpot_p50_ms']:5.1f}ms, "
            f"p2m1={res['write_peak_to_mean_1s']:4.2f}, PEC(1e5)={res['avg_pec_total_x1e5']:6.2f}",
            flush=True,
        )

    # ServeLoop scenario matrix:
    # (section, scen_id, cap_label, hbf_cap_gib, kv_pool_gib, low_wm, pref_label, wp, tmode, load_scale, cold_hbf)
    scenarios = [
        # Main comparison (matched timing, usable capacity aligned)
        ("main", "ample_512g__no_prefix__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "no_prefix", False, "matched", 1.0, 0.0),
        ("main", "ample_512g__prefix_300s__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "prefix_300s", True, "matched", 1.0, 0.0),
        ("main", "tight_120g__no_prefix__matched", "tight_120g", TIGHT_CAP_GIB, usable_120, low_wm_120, "no_prefix", False, "matched", 1.0, 0.0),
        ("main", "tight_120g__prefix_300s__matched", "tight_120g", TIGHT_CAP_GIB, usable_120, low_wm_120, "prefix_300s", True, "matched", 1.0, 0.0),
        # Load sensitivity (Fix 7, matched timing, ample capacity)
        ("load_sensitivity", "load_0.50x__no_prefix__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "no_prefix", False, "matched", 0.5, 0.0),
        ("load_sensitivity", "load_0.50x__prefix_300s__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "prefix_300s", True, "matched", 0.5, 0.0),
        ("load_sensitivity", "load_0.75x__no_prefix__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "no_prefix", False, "matched", 0.75, 0.0),
        ("load_sensitivity", "load_0.75x__prefix_300s__matched", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "prefix_300s", True, "matched", 0.75, 0.0),
        # Appendix: default timing reference (Fix 5)
        ("appendix_default", "ample_512g__no_prefix__default", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "no_prefix", False, "default", 1.0, 0.0),
        ("appendix_default", "ample_512g__prefix_300s__default", "ample_512g", AMPLE_CAP_GIB, usable_512, low_wm_512, "prefix_300s", True, "default", 1.0, 0.0),
        ("appendix_default", "tight_120g__no_prefix__default", "tight_120g", TIGHT_CAP_GIB, usable_120, low_wm_120, "no_prefix", False, "default", 1.0, 0.0),
        ("appendix_default", "tight_120g__prefix_300s__default", "tight_120g", TIGHT_CAP_GIB, usable_120, low_wm_120, "prefix_300s", True, "default", 1.0, 0.0),
        # Appendix: severe preemption & HBF cold-swap diagnostics
        ("appendix_diag", "tight_64g_sl_matched__no_prefix__matched", "tight_64g_sl_matched", TIGHT_SL_MATCHED_GIB + low_wm_120, TIGHT_SL_MATCHED_GIB, low_wm_120, "no_prefix", False, "matched", 1.0, 0.0),
        ("appendix_diag", "tight_24g_sl_default__no_prefix__default", "tight_24g_sl_default", TIGHT_SL_DEFAULT_GIB + low_wm_120, TIGHT_SL_DEFAULT_GIB, low_wm_120, "no_prefix", False, "default", 1.0, 0.0),
        ("appendix_diag", "tight_64g_hbf_cold__no_prefix__matched", "tight_64g_hbf_cold", AMPLE_CAP_GIB, TIGHT_SL_MATCHED_GIB, low_wm_512, "no_prefix", False, "matched", 1.0, usable_512),
    ]

    print(f"\n--- Step C: Running ServeLoop ({len(scenarios)} scenarios, 5 parallel workers) ---", flush=True)
    # Schedule tight_120g__prefix_300s__matched first (slowest due to prefix LRU planning)
    run_order = sorted(
        range(len(scenarios)),
        key=lambda i: 0 if scenarios[i][1] == "tight_120g__prefix_300s__matched" else i + 1,
    )
    task_map = {
        i: (str(sl_dir), str(sim_bin), sel_raw, slice_summary["sha256"], *scenarios[i])
        for i in range(len(scenarios))
    }
    sl_results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_worker_serveloop, task_map[i]): scenarios[i] for i in run_order}
        for fut in as_completed(futs):
            sc = futs[fut]
            scen_id, sl_res = fut.result()
            sl_results[scen_id] = sl_res
            print(
                f"  SL   [{scen_id:40s}]: pre={sl_res['preemptions']:5d}, recomp={sl_res['recompute_write_frac']*100:4.1f}%, "
                f"peak={sl_res['peak_resident_gib']:5.1f}G, B_med={sl_res['batch_median']:4.1f}, "
                f"E2E_p50={sl_res['e2e_p50_s']:5.1f}s, reqTPOT={sl_res['req_tpot_p50_ms']:5.1f}ms, "
                f"p2m1={sl_res['write_peak_to_mean_1s']:4.2f}, PEC(1e5)={sl_res['avg_pec_total_x1e5']:6.2f}, "
                f"wall={sl_res['wall_s']:.1f}s",
                flush=True,
            )

    # Assemble CSV rows & comparison summaries
    csv_rows: list[dict[str, Any]] = []
    pair_summaries: list[dict[str, Any]] = []
    for section, scen_id, cap_label, hbf_cap_gib, kv_pool_gib, low_wm, pref_label, wp, tmode, lscale, cold_hbf in scenarios:
        sl_res = sl_results[scen_id]
        csv_rows.append({
            "section": section,
            "scenario": scen_id,
            "capacity_regime": cap_label,
            "hbf_cap_gib": hbf_cap_gib,
            "load_scale": lscale,
            "prefix_mode": pref_label,
            "timing_mode": tmode,
            "prefix_policy": "block" if wp else "none",
            "scheduler": "serveloop" if cold_hbf == 0 else "serveloop_hbf_cold",
            **sl_res,
        })
        if (hbf_cap_gib, wp, lscale) in ours_cache and cold_hbf == 0:
            o_res = ours_cache[(hbf_cap_gib, wp, lscale)]
            csv_rows.append({
                "section": section,
                "scenario": scen_id,
                "capacity_regime": cap_label,
                "hbf_cap_gib": hbf_cap_gib,
                "load_scale": lscale,
                "prefix_mode": pref_label,
                "timing_mode": tmode,
                "prefix_policy": "group" if wp else "none",
                "scheduler": "ours",
                **o_res,
            })
            b_diff = 100.0 * (o_res["batch_median"] - sl_res["batch_median"]) / sl_res["batch_median"] if sl_res["batch_median"] > 0 else 0.0
            e2e_diff = 100.0 * (o_res["e2e_p50_s"] - sl_res["e2e_p50_s"]) / sl_res["e2e_p50_s"] if sl_res["e2e_p50_s"] > 0 else 0.0
            pec_diff_1e5 = 100.0 * (o_res["avg_pec_total_x1e5"] - sl_res["avg_pec_total_x1e5"]) / sl_res["avg_pec_total_x1e5"] if sl_res["avg_pec_total_x1e5"] > 0 else 0.0
            pec_diff_1e6 = 100.0 * (o_res["avg_pec_total_x1e6"] - sl_res["avg_pec_total_x1e6"]) / sl_res["avg_pec_total_x1e6"] if sl_res["avg_pec_total_x1e6"] > 0 else 0.0
            pair_summaries.append({
                "section": section,
                "scenario": scen_id,
                "load_scale": lscale,
                "batch_median_sl": sl_res["batch_median"],
                "batch_median_ours": o_res["batch_median"],
                "batch_median_diff_pct": round(b_diff, 2),
                "e2e_p50_sl_s": round(sl_res["e2e_p50_s"], 2),
                "e2e_p50_ours_s": round(o_res["e2e_p50_s"], 2),
                "e2e_p50_diff_pct": round(e2e_diff, 2),
                "recompute_write_pct": round(100.0 * sl_res["recompute_write_frac"], 2),
                "pec_diff_x1e5_pct": round(pec_diff_1e5, 2),
                "pec_diff_x1e6_pct": round(pec_diff_1e6, 2),
                "pass_batch_10pct": abs(b_diff) <= 10.0,
                "pass_recomp_5pct": 100.0 * sl_res["recompute_write_frac"] <= 5.0,
                "pass_pec_5pct_x1e5": abs(pec_diff_1e5) <= 5.0,
                "pass_pec_5pct_x1e6": abs(pec_diff_1e6) <= 5.0,
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in csv_rows for key in row))
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in csv_rows:
            w.writerow({k: _fmt(row.get(k)) for k in fieldnames})

    AUX_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUX_JSON.write_text(json.dumps({
        "slice_summary": slice_summary,
        "prefill_invariance": pf_inv,
        "double_preempt_repro": bug_repro,
        "wear_replay_calibration": calib_wear,
        "serveloop_200req_equivalence": equiv_200,
        "hbfsim_calibration": hbfsim_calib,
        "pair_summaries": pair_summaries,
    }, indent=2), encoding="utf-8")

    print(f"\nWrote {OUT_CSV} ({len(csv_rows)} rows) and {AUX_JSON}", flush=True)
    print("\n--- Main Criterion Check (Matched Timing Only) ---", flush=True)
    for ps in pair_summaries:
        if ps["section"] == "main":
            print(
                f"  {ps['scenario']:34s}: B_med={ps['batch_median_ours']:.0f} vs {ps['batch_median_sl']:.0f} "
                f"({ps['batch_median_diff_pct']:+6.1f}% {'PASS' if ps['pass_batch_10pct'] else 'FAIL'}), "
                f"recomp={ps['recompute_write_pct']:4.1f}% ({'PASS' if ps['pass_recomp_5pct'] else 'FAIL'}), "
                f"PEC(1e5)={ps['pec_diff_x1e5_pct']:+6.1f}% ({'PASS' if ps['pass_pec_5pct_x1e5'] else 'FAIL'}), "
                f"PEC(1e6)={ps['pec_diff_x1e6_pct']:+6.1f}% ({'PASS' if ps['pass_pec_5pct_x1e6'] else 'FAIL'})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
