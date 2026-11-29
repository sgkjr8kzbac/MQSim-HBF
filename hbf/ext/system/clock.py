"""GPU TPOT step clock registered by ``hbf.ext.system`` into ``registry.clocks['tpot']``."""
import math

import numpy as np

from ...lifetime.clock import StepClock, StepTime, stack_link_floor_ns
from ...lifetime.geometry import F1
from ...lifetime.interference import hbf_gaps
from .evaluate import SystemOptions, evaluate


class Clock(StepClock):
    """Simulated decode step time of a running set, combining HBF reads with GPU TPOT.

    Supports two modes:
    * Single-stack-share mode (default, ``stack_policy=None``): ``contexts`` holds one stack's share
      of ``b`` requests; compute batch is ``b * stacks``.
    * Explicit multi-stack mode (``stack_policy='per_request' | 'striped'``): ``contexts`` holds
      all ``B`` requests across all ``stacks`` stacks; each stack's actual read load determines the
      slowest stack's rounds and per-stack/shared link floors, while GPU compute runs at exact batch
      ``B`` with ``all_stacks=True`` (no equal-load assumption).
    """

    def __init__(self, model, gpu, geometry, options=None, *, read_ns=4096, banks=1024, stacks=1,
                 layer_ns=F1["layer_ns"], round_ns=F1["round_ns"], balance=1.0, ratios=None, selection="static",
                 kv_format="bf16", rounds_fn=None, ucie_grade=None, host_channels=16, shared_link_gb_s=None):
        self.model, self.gpu, self.geometry = model, gpu, geometry
        self.options = options or SystemOptions()
        self.read_ns, self.banks, self.stacks = read_ns, banks, stacks
        self.layer_ns, self.round_ns, self.balance = layer_ns, round_ns, balance
        self.ratios = dict(ratios or {})
        self.selection, self.kv_format, self.rounds_fn = selection, kv_format, rounds_fn
        self.ucie_grade = ucie_grade
        self.host_channels = int(host_channels)
        self.shared_link_gb_s = shared_link_gb_s
        self.cache = {}

    def describe(self):
        return {"layer_ns": self.layer_ns, "round_ns": self.round_ns, "balance": self.balance,
                "ratios": self.ratios, "read_ns": self.read_ns, "banks": self.banks, "stacks": self.stacks,
                "selection": self.selection, "kv_format": self.kv_format, "overlap": self.options.overlap,
                "ucie_grade": self.ucie_grade, "shared_link_gb_s": self.shared_link_gb_s}

    def _per_stack_rounds(self, per_req, partitions, partition_banks, req_stacks, stack_policy):
        """Return ``(rounds, max_stack_share, total_pages)`` for one layer's per-request page array."""
        total = float(per_req.sum())
        if total <= 0:
            return 0, 0.0, 0.0
        if stack_policy == "striped" and self.stacks > 1:
            per_stack = total / self.stacks
            if partitions is not None and partition_banks:
                parts = np.asarray(partitions, dtype=np.int64)
                max_part = float(np.bincount(parts, weights=per_req).max()) / self.stacks
                rounds = math.ceil(self.balance * max_part / partition_banks - 1e-9)
            else:
                rounds = math.ceil(self.balance * per_stack / self.banks - 1e-9)
            return rounds, 1.0 / self.stacks, total
        if req_stacks is not None and self.stacks > 1:
            st = np.asarray(req_stacks, dtype=np.int64)
            stack_totals = np.bincount(st, weights=per_req, minlength=self.stacks)
            max_stack = float(stack_totals.max())
            if partitions is not None and partition_banks:
                parts = np.asarray(partitions, dtype=np.int64)
                n_intra = max(1, self.banks // partition_banks)
                g_parts = st * n_intra + parts
                max_part = float(np.bincount(g_parts, weights=per_req).max())
                rounds = math.ceil(self.balance * max_part / partition_banks - 1e-9)
            else:
                rounds = math.ceil(self.balance * max_stack / self.banks - 1e-9)
            return rounds, max_stack / total, total
        if partitions is not None and partition_banks:
            parts = np.asarray(partitions, dtype=np.int64)
            max_load = float(np.bincount(parts, weights=per_req).max())
            rounds = math.ceil(self.balance * max_load / partition_banks - 1e-9)
            return rounds, 1.0, total
        rounds = math.ceil(self.balance * total / self.banks - 1e-9)
        return rounds, 1.0, total

    def step(self, contexts, partitions=None, partition_banks=None, hbm_tokens=None,
             *, req_stacks=None, stack_policy=None, read_placement=None):
        """StepTime of one decode step, or None when nothing runs."""
        ctx = np.asarray(contexts, dtype=np.int64)
        b = len(ctx)
        if not b:
            return None
        geo, r = self.geometry, self.ratios
        hbf_ctx = ctx if hbm_tokens is None else ctx - np.asarray(hbm_tokens, dtype=np.int64)
        share = r.get("pages", 1.0)
        all_stacks = stack_policy is not None or req_stacks is not None
        has_link = self.ucie_grade is not None or self.shared_link_gb_s is not None
        scale = {"burst_bytes": "burst", "hbm_bytes": "hbm", "attended_tokens": "attended",
                 "attended_elements": "elements", "hbf_elements": "elements", "dequant_ops": "dequant"}
        placed_loads = (None if read_placement is None else
                        read_placement.rounds(self.banks, self.stacks, self.balance, share))
        page_bytes = geo.page_bytes if read_placement is not None else 0
        burst_scale = r.get("burst", 1.0)
        bytes_per_scaled_page = page_bytes * burst_scale / share if share else 0.0
        if hasattr(geo, "layer_row_pages"):
            per_req_layers = geo.per_request_layer_row_pages(hbf_ctx) * share
            res = [self._per_stack_rounds(per_req_layers[l], partitions, partition_banks, req_stacks, stack_policy)
                   for l in range(self.model.layers)]
            layer_rounds = tuple(item[0] for item in res)
            max_share_l = tuple(item[1] for item in res)
            layer_pages = np.array([item[2] for item in res], dtype=float)
            layer_demands = [
                {key: value * r.get(scale[key], 1.0) for key, value in ld.items()}
                for ld in geo.layer_demand(hbf_ctx, None if hbm_tokens is None else hbm_tokens)
            ]
            d_sig = tuple(
                int(round(math.log1p(val) * 200))
                for k in sorted(scale)
                for val in (sum(ld[k] for ld in layer_demands), max(ld[k] for ld in layer_demands))
            )
            link_sig = tuple(round(s, 3) for s in max_share_l) if has_link else ()
            if placed_loads is not None:
                layer_rounds, maxima, totals = map(tuple, zip(*placed_loads))
                max_share_l = tuple(ms / total if total else 0.0 for ms, total in zip(maxima, totals))
                layer_pages = np.array(totals, dtype=float)
                base_bytes = np.array([d["burst_bytes"] for d in layer_demands])
                removed = (per_req_layers.sum(axis=1) - layer_pages) * bytes_per_scaled_page
                physical = np.maximum(0.0, base_bytes - removed)
                shared = physical + read_placement.remote_pages * (page_bytes * burst_scale)
                link_sig = tuple(zip(max_share_l, totals, physical.tolist(), shared.tolist()))
            key = ("L", all_stacks, b, layer_rounds, d_sig, link_sig)
            hit = self.cache.get(key)
            if hit is not None:
                return hit
            h = []
            for l, r_l in enumerate(layer_rounds):
                if not r_l:
                    h.append(0.0)
                    continue
                est = self.layer_ns + self.round_ns * r_l
                if has_link:
                    wire_bytes = layer_demands[l]["burst_bytes"] if placed_loads is None else physical[l]
                    tot_b = wire_bytes * (1 if all_stacks else self.stacks) if placed_loads is None else shared[l]
                    st_b = wire_bytes * max_share_l[l]
                    est = max(est, stack_link_floor_ns(
                        st_b, tot_b, ucie_grade=self.ucie_grade, host_channels=self.host_channels,
                        shared_link_gb_s=self.shared_link_gb_s,
                    ))
                h.append(est)
            rows = [{"step": 0, "layer": l, "est_ns": h[l], "bound_ns": layer_rounds[l] * self.read_ns}
                    | layer_demands[l] for l in range(self.model.layers)]
            meta = ({"batch": b, "stacks": self.stacks, "analysis_batch": b, "all_stacks": True,
                     "selection": self.selection, "kv_format": self.kv_format}
                    if all_stacks else
                    {"batch": b * self.stacks, "stacks": self.stacks, "analysis_batch": b,
                     "selection": self.selection, "kv_format": self.kv_format})
            result = evaluate(rows, self.model, self.gpu, self.options, meta)
            row, layers = result.steps[0], result.layers
            attn = [x["attn_staged_ns" if self.options.staged else "attn_ns"] for x in layers]
            gaps = hbf_gaps(h, [x["pre_ns"] for x in layers], attn, [x["post_ns"] for x in layers],
                            self.options.overlap, self.options.staged)
            gaps[0] += max(0.0, row["tpot_hbf_est_ns"] - sum(h) - sum(gaps))
            out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"],
                           sum(h) / len(h), tuple(gaps), float(layer_pages.mean()),
                           max(layer_rounds) if layer_rounds else 0, b, layer_rounds)
            self.cache[key] = out
            return out
        per_req = geo.per_request_row_pages(hbf_ctx) * share
        if (not all_stacks and partitions is None and self.rounds_fn is not None
                and len(set(ctx.tolist())) == 1 and hbm_tokens is None):
            pages = float(per_req.sum())
            rounds = self.rounds_fn(b, int(ctx[0]))
            max_share = 1.0
        else:
            rounds, max_share, pages = self._per_stack_rounds(
                per_req, partitions, partition_banks, req_stacks, stack_policy
            )
        d = geo.demand(hbf_ctx, None if hbm_tokens is None else hbm_tokens)
        d = {key: value * r.get(scale[key], 1.0) for key, value in d.items()}
        link_sig = (round(max_share, 4),) if has_link else ()
        physical = d["burst_bytes"]
        shared = physical * (1 if all_stacks else self.stacks)
        if placed_loads is not None:
            rounds, maximum, pages = placed_loads[0]
            max_share = maximum / pages if pages else 0.0
            removed = (float(per_req.sum()) - pages) * bytes_per_scaled_page
            physical = max(0.0, physical - removed)
            shared = physical + float(read_placement.remote_pages[0]) * page_bytes * burst_scale
            link_sig = (pages, physical, shared, max_share)
        key = (all_stacks, b, rounds) + tuple(int(round(math.log1p(d[k]) * 200)) for k in sorted(d)) + link_sig
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        est = self.layer_ns + self.round_ns * rounds if rounds else 0.0
        if rounds and has_link:
            st_b = physical * max_share
            est = max(est, stack_link_floor_ns(
                st_b, shared, ucie_grade=self.ucie_grade, host_channels=self.host_channels,
                shared_link_gb_s=self.shared_link_gb_s,
            ))
        rows = [{"step": 0, "layer": layer, "est_ns": est, "bound_ns": rounds * self.read_ns} | d
                for layer in range(self.model.layers)]
        meta = ({"batch": b, "stacks": self.stacks, "analysis_batch": b, "all_stacks": True,
                 "selection": self.selection, "kv_format": self.kv_format}
                if all_stacks else
                {"batch": b * self.stacks, "stacks": self.stacks, "analysis_batch": b,
                 "selection": self.selection, "kv_format": self.kv_format})
        result = evaluate(rows, self.model, self.gpu, self.options, meta)
        row, layers = result.steps[0], result.layers
        attn = [x["attn_staged_ns" if self.options.staged else "attn_ns"] for x in layers]
        h = [est] * len(layers)
        gaps = hbf_gaps(h, [x["pre_ns"] for x in layers], attn, [x["post_ns"] for x in layers],
                        self.options.overlap, self.options.staged)
        gaps[0] += max(0.0, row["tpot_hbf_est_ns"] - sum(h) - sum(gaps))
        out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"], est, tuple(gaps), pages, rounds, b)
        self.cache[key] = out
        return out
