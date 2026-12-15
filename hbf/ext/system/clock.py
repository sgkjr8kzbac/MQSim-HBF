"""GPU TPOT step clock registered by ``hbf.ext.system`` into ``registry.clocks['tpot']``."""
import json
import math
from dataclasses import replace

import numpy as np

from ...frontend.weights import resolve_weight_split, weight_pages_and_rounds
from ...lifetime.clock import StepClock, StepTime, stack_link_floor_ns, stack_read_load
from ...lifetime.geometry import F1
from .evaluate import SystemOptions, evaluate, resolve_packaging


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
                 kv_format="bf16", ucie_grade=None, host_channels=16, shared_link_gb_s=None):
        self.model, self.gpu, self.geometry = model, gpu, geometry
        options = options or SystemOptions()
        if shared_link_gb_s is not None:
            shared_link_gb_s = float(shared_link_gb_s)
        caps = [cap for cap in (options.shared_link_gb_s, shared_link_gb_s) if cap is not None]
        self.shared_link_gb_s = min(caps, default=None)
        self.options = replace(options, shared_link_gb_s=self.shared_link_gb_s)
        self.read_ns, self.banks, self.stacks = read_ns, banks, stacks
        self.packaging = resolve_packaging(self.gpu, self.options, self.stacks)
        self.weight_split = resolve_weight_split(
            self.model, self.options.weights,
            weight_hbf_frac=self.options.weight_hbf_frac,
            weight_hbf_layers=self.options.weight_hbf_layers,
        )
        page_bytes = getattr(geometry, "page_bytes", 4096)
        pre_post = zip(self.weight_split.layer_hbf_pre_bytes, self.weight_split.layer_hbf_post_bytes)
        weight_pr = [
            [weight_pages_and_rounds(b, stacks=self.stacks, banks=self.banks, page_bytes=page_bytes)
             for b in phases]
            for phases in pre_post
        ]
        self._weight_layer_pages = tuple(sum(p for p, _ in phases) for phases in weight_pr)
        self._weight_layer_rounds = tuple(sum(r for _, r in phases) for phases in weight_pr)
        self.layer_ns, self.round_ns, self.balance = layer_ns, round_ns, balance
        self.ratios = dict(ratios or {})
        self.selection, self.kv_format = selection, kv_format
        self.ucie_grade = ucie_grade
        self.host_channels = int(host_channels)
        self.cache = {}

    def describe(self):
        desc = {"layer_ns": self.layer_ns, "round_ns": self.round_ns, "balance": self.balance,
                "ratios": self.ratios, "read_ns": self.read_ns, "banks": self.banks, "stacks": self.stacks,
                "selection": self.selection, "kv_format": self.kv_format, "overlap": self.options.overlap,
                "attach": self.packaging.attach, "hbm_stacks": self.packaging.hbm_stacks,
                "effective_hbm_gb": self.packaging.gpu.hbm_gb,
                "effective_hbm_gb_s": self.packaging.gpu.hbm_gb_s,
                "base_die_sram_mib": self.packaging.base_die_sram_mib,
                "ucie_grade": self.ucie_grade, "shared_link_gb_s": self.shared_link_gb_s}
        if self.options.kv_release != "auto":
            desc["kv_release"] = self.options.kv_release
        if self.weight_split.has_hbf_weights:
            desc.update({
                "weights": self.options.weights,
                "weight_hbf_gb": self.weight_split.total_hbf_bytes / 1e9,
                "weight_hbm_gb": self.weight_split.total_hbm_bytes / 1e9,
                "weight_hbf_frac": self.weight_split.hbf_frac,
            })
        if self.options.timing == "aic":
            from .aic import DEFAULT_FRAMEWORK, DEFAULT_VERSION, load_aic_tables
            tables = load_aic_tables(
                self.gpu.name,
                framework=self.options.aic_framework,
                version=self.options.aic_version,
                tables_dir=self.options.aic_tables_dir,
            )
            desc.update({
                "timing": "aic",
                "aic_commit": tables.commit if tables is not None else None,
                "aic_framework": (tables.framework if tables is not None
                                  else (self.options.aic_framework or DEFAULT_FRAMEWORK)),
                "aic_version": (tables.version if tables is not None
                                else (self.options.aic_version or DEFAULT_VERSION)),
            })
        return desc

    def _evaluate(self, rows, b, all_stacks, *, hbm_resident_bytes=None):
        """(step row, layer rows) of ``evaluate`` for one step of ``b`` requests (per stack unless all_stacks)."""
        meta = ({"batch": b, "stacks": self.stacks, "analysis_batch": b, "all_stacks": True,
                 "selection": self.selection, "kv_format": self.kv_format}
                if all_stacks else
                {"batch": b * self.stacks, "stacks": self.stacks, "analysis_batch": b,
                 "selection": self.selection, "kv_format": self.kv_format})
        meta["attention_dense"] = all(self.ratios.get(key, 1.0) == 1.0 for key in ("attended", "elements", "pages"))
        if hbm_resident_bytes is not None:
            meta["hbm_resident_bytes"] = hbm_resident_bytes
        if self.weight_split.has_hbf_weights:
            meta |= {
                "hbf_banks": self.banks, "hbf_read_ns": self.read_ns,
                "hbf_round_ns": self.round_ns, "hbf_layer_ns": self.layer_ns,
                "hbf_page_bytes": getattr(self.geometry, "page_bytes", 4096),
                "ucie_grade": self.ucie_grade, "host_channels": self.host_channels,
            }
        result = evaluate(rows, self.model, self.gpu, self.options, meta)
        return result.steps[0], result.layers

    def _gaps(self, row):
        """Continuous idle durations and the decoder layer owning each following read."""
        if not math.isfinite(row["tpot_hbf_est_ns"]):
            return (math.inf,) * self.model.layers, None
        windows = json.loads(row["hbf_idle_windows_est"])
        return (tuple(ns for _, ns in windows),
                tuple(min(phase // 3, self.model.layers - 1) for phase, _ in windows))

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
        multiplier = 1 if all_stacks else self.stacks
        # Reads can be repeated across aliases or reduced by token selection.
        # Strict capacity checks must instead use physical allocation, including in the cache key.
        hbm_resident_bytes = None
        if self.options.strict_hbm_fit:
            hbm_resident_bytes = float(np.sum(geo.hbm_bytes(hbf_ctx, hbm_tokens=hbm_tokens)))
        has_link = self.ucie_grade is not None or self.shared_link_gb_s is not None
        scale = {"burst_bytes": "burst", "hbm_bytes": "hbm", "attended_tokens": "attended",
                 "attended_elements": "elements", "hbf_elements": "elements", "dequant_ops": "dequant"}
        placed_loads = (None if read_placement is None else
                        read_placement.rounds(self.banks, self.balance, share))
        if read_placement is not None:
            burst_scale = r.get("burst", 1.0)
            stack_bytes = read_placement.stack_burst_bytes * burst_scale
            max_stack_bytes = stack_bytes.max(axis=1)
            physical = stack_bytes.sum(axis=1)
            shared = physical * multiplier + read_placement.remote_burst_bytes * burst_scale
        def round_and_share(pages):
            rounds, maximum, total = stack_read_load(
                pages, partitions, partition_banks, req_stacks, stack_policy,
                banks=self.banks, stacks=self.stacks, balance=self.balance,
            )
            if not total:
                return rounds, 0.0, total
            share_on_stack = 1.0 / self.stacks if stack_policy == "striped" else maximum / total
            return rounds, share_on_stack, total

        if hasattr(geo, "layer_row_pages"):
            per_req_layers = geo.per_request_layer_row_pages(hbf_ctx) * share
            res = [round_and_share(pages) for pages in per_req_layers]
            layer_rounds = tuple(item[0] for item in res)
            max_share_l = tuple(item[1] for item in res)
            layer_pages = np.array([item[2] for item in res], dtype=float)
            layer_demands = [
                {key: value * r.get(scale.get(key), 1.0) for key, value in ld.items()}
                for ld in geo.layer_demand(hbf_ctx, None if hbm_tokens is None else hbm_tokens)
            ]
            if hbm_resident_bytes is None and any("hbm_reuse_write_bytes" in ld for ld in layer_demands):
                hbm_resident_bytes = float(np.sum(geo.hbm_bytes(hbf_ctx, hbm_tokens=hbm_tokens)))
            d_sig = tuple(
                int(round(math.log1p(val) * 200))
                for k in sorted(scale)
                for val in (sum(ld[k] for ld in layer_demands), max(ld[k] for ld in layer_demands))
            )
            link_sig = tuple(round(s, 3) for s in max_share_l) if has_link else ()
            if placed_loads is not None:
                layer_rounds, _, totals = map(tuple, zip(*placed_loads))
                layer_pages = np.array(totals, dtype=float)
                for demand, link_bytes, stage_bytes in zip(layer_demands, shared, physical):
                    demand["kv_link_bytes"] = float(link_bytes / multiplier)
                    demand["kv_staging_bytes"] = float(stage_bytes)
                link_sig = (totals, tuple(max_stack_bytes), tuple(shared), tuple(physical))
            copies = tuple(ld.get("hbm_reuse_write_bytes", 0.0) for ld in layer_demands)
            key = ("L", all_stacks, b, layer_rounds, d_sig, link_sig, hbm_resident_bytes, copies)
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
                    wire_bytes = layer_demands[l]["burst_bytes"]
                    st_b = wire_bytes * max_share_l[l] if placed_loads is None else max_stack_bytes[l]
                    tot_b = wire_bytes * multiplier if placed_loads is None else shared[l]
                    est = max(est, stack_link_floor_ns(
                        st_b, tot_b, ucie_grade=self.ucie_grade, host_channels=self.host_channels,
                        shared_link_gb_s=self.shared_link_gb_s,
                    ))
                h.append(est)
            rows = [{"step": 0, "layer": l, "est_ns": h[l], "bound_ns": layer_rounds[l] * self.read_ns}
                    | layer_demands[l] for l in range(self.model.layers)]
            row, layers = self._evaluate(rows, b, all_stacks, hbm_resident_bytes=hbm_resident_bytes)
            h_eff = [x["hbf_est_ns"] for x in layers] if self.weight_split.has_hbf_weights else h
            gaps, gap_layers = self._gaps(row)
            if self.weight_split.has_hbf_weights:
                eff_rounds = tuple(r_l + w_r for r_l, w_r in zip(layer_rounds, self._weight_layer_rounds))
                w_pages_mean = sum(self._weight_layer_pages) / len(self._weight_layer_pages)
                eff_pages_mean = float(layer_pages.mean()) + (w_pages_mean if all_stacks else w_pages_mean / self.stacks)
            else:
                eff_rounds = layer_rounds
                eff_pages_mean = float(layer_pages.mean())
            out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"],
                           sum(h_eff) / len(h_eff), gaps, eff_pages_mean,
                           max(eff_rounds) if eff_rounds else 0, b, eff_rounds,
                           gap_layers=gap_layers, gap_layer_count=self.model.layers)
            self.cache[key] = out
            return out
        per_req = geo.per_request_row_pages(hbf_ctx) * share
        rounds, max_share, pages = round_and_share(per_req)
        d = geo.demand(hbf_ctx, None if hbm_tokens is None else hbm_tokens)
        d = {key: value * r.get(scale[key], 1.0) for key, value in d.items()}
        link_sig = (round(max_share, 4),) if has_link else ()
        st_b = d["burst_bytes"] * max_share
        tot_b = d["burst_bytes"] * multiplier
        if placed_loads is not None:
            rounds, _, pages = placed_loads[0]
            st_b, tot_b = max_stack_bytes[0], shared[0]
            link_sig = (pages, st_b, tot_b, physical[0])
        key = (all_stacks, b, rounds, hbm_resident_bytes) + tuple(
            int(round(math.log1p(d[k]) * 200)) for k in sorted(d)
        ) + link_sig
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        est = self.layer_ns + self.round_ns * rounds if rounds else 0.0
        if rounds and has_link:
            est = max(est, stack_link_floor_ns(
                st_b, tot_b, ucie_grade=self.ucie_grade, host_channels=self.host_channels,
                shared_link_gb_s=self.shared_link_gb_s,
            ))
        if placed_loads is not None:
            d["kv_link_bytes"] = tot_b / multiplier
            d["kv_staging_bytes"] = physical[0]
        rows = [{"step": 0, "layer": layer, "est_ns": est, "bound_ns": rounds * self.read_ns} | d
                for layer in range(self.model.layers)]
        row, layers = self._evaluate(rows, b, all_stacks, hbm_resident_bytes=hbm_resident_bytes)
        h = [x["hbf_est_ns"] for x in layers] if self.weight_split.has_hbf_weights else [est] * len(layers)
        gaps, gap_layers = self._gaps(row)
        if self.weight_split.has_hbf_weights:
            eff_rounds = rounds + max(self._weight_layer_rounds, default=0)
            w_pages_mean = sum(self._weight_layer_pages) / len(self._weight_layer_pages)
            eff_pages = pages + (w_pages_mean if all_stacks else w_pages_mean / self.stacks)
            h_mean = sum(h) / len(h)
        else:
            eff_rounds = rounds
            eff_pages = pages
            h_mean = est
        out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"], h_mean, gaps,
                       eff_pages, eff_rounds, b, gap_layers=gap_layers, gap_layer_count=self.model.layers)
        self.cache[key] = out
        return out
