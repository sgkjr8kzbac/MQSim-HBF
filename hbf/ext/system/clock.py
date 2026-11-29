"""GPU TPOT step clock registered by ``hbf.ext.system`` into ``registry.clocks['tpot']``."""
import math

import numpy as np

from ...frontend.weights import resolve_weight_split, weight_pages_and_rounds
from ...lifetime.clock import StepClock, StepTime, stack_link_floor_ns, stack_read_load
from ...lifetime.geometry import F1
from ...lifetime.interference import hbf_gaps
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
        self.options = options or SystemOptions()
        self.read_ns, self.banks, self.stacks = read_ns, banks, stacks
        self.packaging = resolve_packaging(self.gpu, self.options, self.stacks)
        self.weight_split = resolve_weight_split(
            self.model, self.options.weights,
            weight_hbf_frac=self.options.weight_hbf_frac,
            weight_hbf_layers=self.options.weight_hbf_layers,
        )
        page_bytes = getattr(geometry, "page_bytes", 4096)
        weight_pr = [
            weight_pages_and_rounds(b, stacks=self.stacks, banks=self.banks, page_bytes=page_bytes)
            for b in self.weight_split.layer_hbf_bytes
        ]
        self._weight_layer_pages = tuple(p for p, _ in weight_pr)
        self._weight_layer_rounds = tuple(r for _, r in weight_pr)
        self.layer_ns, self.round_ns, self.balance = layer_ns, round_ns, balance
        self.ratios = dict(ratios or {})
        self.selection, self.kv_format = selection, kv_format
        self.ucie_grade = ucie_grade
        self.host_channels = int(host_channels)
        # Propagate options.shared_link_gb_s in cascade mode; if both are set, keep the tighter cap.
        opt_link = self.packaging.shared_link_gb_s
        if shared_link_gb_s is not None and opt_link is not None:
            self.shared_link_gb_s = min(float(shared_link_gb_s), float(opt_link))
        elif shared_link_gb_s is not None:
            self.shared_link_gb_s = float(shared_link_gb_s)
        else:
            self.shared_link_gb_s = opt_link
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
            if self.weight_split.has_hbf_weights:
                meta |= {
                    "hbf_banks": self.banks, "hbf_read_ns": self.read_ns,
                    "hbf_round_ns": self.round_ns, "hbf_layer_ns": self.layer_ns,
                    "hbf_page_bytes": getattr(geo, "page_bytes", 4096),
                    "ucie_grade": self.ucie_grade, "host_channels": self.host_channels,
                }
            result = evaluate(rows, self.model, self.gpu, self.options, meta)
            row, layers = result.steps[0], result.layers
            attn = [x["attn_staged_ns" if self.options.staged else "attn_ns"] for x in layers]
            h_eff = [x["hbf_est_ns"] for x in layers] if self.weight_split.has_hbf_weights else h
            if math.isfinite(row["tpot_hbf_est_ns"]):
                gaps = hbf_gaps(h_eff, [x["pre_ns"] for x in layers], attn, [x["post_ns"] for x in layers],
                                self.options.overlap, self.options.staged)
                gaps[0] += max(0.0, row["tpot_hbf_est_ns"] - sum(h_eff) - sum(gaps))
            else:
                gaps = [math.inf] * len(layers)
            if self.weight_split.has_hbf_weights:
                eff_rounds = tuple(r_l + w_r for r_l, w_r in zip(layer_rounds, self._weight_layer_rounds))
                w_pages_mean = sum(self._weight_layer_pages) / len(self._weight_layer_pages)
                eff_pages_mean = float(layer_pages.mean()) + (w_pages_mean if all_stacks else w_pages_mean / self.stacks)
            else:
                eff_rounds = layer_rounds
                eff_pages_mean = float(layer_pages.mean())
            out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"],
                           sum(h_eff) / len(h_eff), tuple(gaps), eff_pages_mean,
                           max(eff_rounds) if eff_rounds else 0, b, eff_rounds)
            self.cache[key] = out
            return out
        per_req = geo.per_request_row_pages(hbf_ctx) * share
        rounds, max_share, pages = round_and_share(per_req)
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
        if self.weight_split.has_hbf_weights:
            meta |= {
                "hbf_banks": self.banks, "hbf_read_ns": self.read_ns,
                "hbf_round_ns": self.round_ns, "hbf_layer_ns": self.layer_ns,
                "hbf_page_bytes": getattr(geo, "page_bytes", 4096),
                "ucie_grade": self.ucie_grade, "host_channels": self.host_channels,
            }
        result = evaluate(rows, self.model, self.gpu, self.options, meta)
        row, layers = result.steps[0], result.layers
        attn = [x["attn_staged_ns" if self.options.staged else "attn_ns"] for x in layers]
        h = [x["hbf_est_ns"] for x in layers] if self.weight_split.has_hbf_weights else [est] * len(layers)
        if math.isfinite(row["tpot_hbf_est_ns"]):
            gaps = hbf_gaps(h, [x["pre_ns"] for x in layers], attn, [x["post_ns"] for x in layers],
                            self.options.overlap, self.options.staged)
            gaps[0] += max(0.0, row["tpot_hbf_est_ns"] - sum(h) - sum(gaps))
        else:
            gaps = [math.inf] * len(layers)
        if self.weight_split.has_hbf_weights:
            eff_rounds = rounds + max(self._weight_layer_rounds, default=0)
            w_pages_mean = sum(self._weight_layer_pages) / len(self._weight_layer_pages)
            eff_pages = pages + (w_pages_mean if all_stacks else w_pages_mean / self.stacks)
            h_mean = sum(h) / len(h)
        else:
            eff_rounds = rounds
            eff_pages = pages
            h_mean = est
        out = StepTime(row["tpot_hbf_est_ns"], row["gpu_ns"], row["tpot_hbm_ns"], h_mean, tuple(gaps),
                       eff_pages, eff_rounds, b)
        self.cache[key] = out
        return out
