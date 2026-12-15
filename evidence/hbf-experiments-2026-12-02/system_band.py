"""Shared event-clock system evaluation for the HBF experiment drivers."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import hbf
from hbf.device.config import PARAMETERS
from hbf.ext.system.aic import default_tables_dir

from hbf.ext.system.evaluate import evaluate


def probe_key(name, settings, binary):
    """Invalidate cached probes on parameter, driver, simulator, or AIC changes."""
    root = Path(__file__).resolve().parent
    tables = default_tables_dir()
    files = [Path(binary), PARAMETERS, *sorted(Path(hbf.__file__).parent.rglob("*.py")),
             *sorted((root / "revised").glob("*.py")), Path(__file__),
             root / "kv-study-405b/performance/performance.py", root / "priority/measure.py",
             *sorted(tables.rglob("*.npz")), *sorted(tables.rglob("*.json"))]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode())
    for path in files:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return f"{name}-{digest.hexdigest()[:20]}"


def stock_baseline(result, rows, model, gpu, opts, meta, events):
    """Keep the trace weight split intact, including on older packaging clocks."""
    if result.context.get("baseline_hbm_stacks") != gpu.hbm_stacks:
        stock = replace(opts, attach="cascade", hbm_stacks=gpu.hbm_stacks,
                        shared_link_gb_s=None, strict_hbm_fit=False)
        result = evaluate(rows, model, gpu, stock, meta, event_layer_times=events)
    return result.steps[0]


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
        details["aic_fallbacks"] = sorted({reason for r in results.values()
                                            for reason in r.context.get("aic_fallbacks", ())})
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
