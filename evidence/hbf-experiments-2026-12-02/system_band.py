"""Shared event-clock system evaluation for the HBF experiment drivers."""
from dataclasses import replace

from hbf.ext.system.evaluate import evaluate


def add_submit_options(parser):
    parser.add_argument("--submit", choices=("refill", "fence"), default="refill")
    parser.add_argument("--inflight-pages", type=int)
    parser.add_argument("--refill-pages", type=int)


def evaluate_band(rows, model, gpu, opts, meta, events, communication_ms, *, details=None):
    variants = {
        "serial-staged": opts,
        "prefetch1-staged": replace(opts, overlap="prefetch:1"),
        "serial-stream": replace(opts, kv_consume="stream"),
    }
    if meta.get("selection") == "dynamic":
        del variants["prefetch1-staged"]
    results = {}
    capacity = {}
    for label, options in variants.items():
        # Keep the modeled latency and explicitly report whether the buffers fit.
        result = evaluate(rows, model, gpu, replace(options, strict_hbm_fit=False), meta,
                          event_layer_times=events)
        context = result.context
        results[label] = result
        capacity[label] = {
            name: context[name] for name in (
                "hbf_fits_hbm", "hbm_fit_message", "effective_hbm_gb",
                "hbm_staging_gb", "hbm_required_gb",
            )
        }
    if details is not None:
        details["hbf_wait_ms_by_mode"] = {
            label: sum(layer["wait_est_ns"] or 0 for layer in result.layers) / 1e6
            for label, result in results.items()
        }
        details["lm_head_ms_by_mode"] = {
            label: result.context["lm_head_ns"] / 1e6 for label, result in results.items()
        }
        details["linear_ms_by_mode"] = {
            label: sum(layer["pre_ns"] + layer["post_ns"] for layer in result.layers) / 1e6
            for label, result in results.items()
        }
    tpot = {label: result.steps[0]["tpot_hbf_est_ns"] / 1e6 + communication_ms
            for label, result in results.items()}
    return results["serial-staged"], tpot, capacity
