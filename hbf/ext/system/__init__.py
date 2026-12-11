"""Built-in extension ``hbf.ext.system``: GPU roofline, AIConfigurator lookup, decode TPOT, TPOT clock, and GPU prefill rate."""
from .aic import clear_aic_cache, default_tables_dir, load_aic_tables
from .clock import Clock
from .evaluate import (EventLayerTime, SystemOptions, aic_source_metadata, check_hbm_capacity,
                       decode_activation_workspace_bytes, evaluate, event_replay_fingerprints, linear_ns,
                       main, parse_overlap, read_layers,
                       reconcile_event_layer_times, report_lines, resolve_packaging, timeline)
from .gpu import GPUS, GpuSpec, aic_prefill_tok_s, load_gpu, prefill_tok_s

__all__ = ["GPUS", "Clock", "EventLayerTime", "GpuSpec", "SystemOptions", "aic_prefill_tok_s", "check_hbm_capacity",
           "clear_aic_cache", "decode_activation_workspace_bytes", "default_tables_dir", "evaluate",
           "linear_ns", "load_aic_tables", "load_gpu", "main", "parse_overlap", "prefill_tok_s", "read_layers",
           "register", "report_lines", "resolve_packaging", "timeline"]


class _SystemEvaluator:
    """Adapter exposing ``hbf.ext.system`` to core via ``registry.evaluators['system']``."""

    SystemOptions = SystemOptions
    load_gpu = staticmethod(load_gpu)
    evaluate = staticmethod(evaluate)
    aic_source_metadata = staticmethod(aic_source_metadata)
    event_replay_fingerprints = staticmethod(event_replay_fingerprints)
    reconcile_event_layer_times = staticmethod(reconcile_event_layer_times)
    check_hbm_capacity = staticmethod(check_hbm_capacity)
    resolve_packaging = staticmethod(resolve_packaging)
    report_lines = staticmethod(report_lines)
    main = staticmethod(main)

    @staticmethod
    def step_tpot_ns(layer_rows, model_spec, gpu_name, *, batch, mode, kv_format):
        gpu_spec = load_gpu(gpu_name)
        selection = "static" if mode in ("dense", "sink_recent") else "dynamic"
        meta = {"model": model_spec.name, "gpu": gpu_spec.name, "batch": batch, "stacks": 1,
                "analysis_batch": batch, "selection": selection, "kv_format": kv_format,
                "overlap": "serial", "kv_consume": "stream"}
        return evaluate(layer_rows, model_spec, gpu_spec, SystemOptions(), meta).steps[0]["tpot_hbf_est_ns"]


def register(registry):
    registry.register_clock("tpot", Clock)
    registry.register_prefill_rate("gpu_roofline", prefill_tok_s)
    registry.register_prefill_rate("gpu_aic", aic_prefill_tok_s)
    registry.register_evaluator("system", _SystemEvaluator())
