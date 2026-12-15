"""Endurance CLI: analytic curves, event simulation, calibration, and CSV summaries."""
import argparse
import csv
import itertools
import json
import math
import sys
from dataclasses import asdict, fields
from pathlib import Path

from ..config_options import add_options, has_non_default, option_values
from ..device.config import PARAMETERS, load as load_device_cfg
from ..frontend.trace.requests import (
    PREFIX_MODES, load_requests, load_workload, per_stack, presets as workload_presets,
    workload_from_requests,
)
from ..frontend.weights import WeightOptions, validate_weight_options
from ..util import write_table
from .analytic import analytic, validate_analytic_workload
from .clock import calibrate
from .geometry import CAUSES, PARTITIONS, Device, geometry_for, validate_lifetime_policy
from .report import report_lines, sim_report_lines
from .sim import CapacityError, SimOptions, simulate

METRICS = ("mean_batch", "mean_context", "mean_tpot_ms", "tpot_m5_ms", "max_step_extra_ms",
           "tpot_m5_die_ms", "max_step_extra_die_ms", "tpot_m5_bank_ms", "max_step_extra_bank_ms", "req_per_s",
           "tokens_per_s", "pages_per_request", "threshold_steps", "refreshes_per_request", "kv_write_gb_s") + tuple(
    f"{cause}_gb_s" for cause in CAUSES) + (
    "program_gb_s", "program_bw_share", "wa", "erase_amp", "erase_wa", "refresh_to_kv", "erases_per_s", "avg_pec_per_day",
    "max_pec_per_day", "pe_per_mtok", "break_even_x", "staging_peak_mib", "pending_units_per_channel",
    "unit_open_s", "replay_buffer_mib", "legal") + (  # event simulation only (empty for --analytic)
    "mean_scheduled_tpot_ms", "evicted_gb", "recompute_tokens", "stalls", "free_segments_min", "stranded_frac", "violations_skip",
    "violations_overlap", "violations_live_erase", "legalize_gb", "analytic_avg_pec_per_day",
    "analytic_refresh_to_kv")
SPARSE_MODES = ("dense", "uniform_tokens", "uniform_pages", "sink_recent")


def _list(text, kind=str, name="value"):
    """Comma-separated values. ``key=value`` pieces belong to the item before them (``kivi2:group=32,residual=128``
    is one format) and a JSON object is one item (a model spec), so their own commas do not split them."""
    text = str(text).strip()
    if text.startswith("{"):
        items = [text]
    else:
        items = []
        for piece in (piece.strip() for piece in text.split(",")):
            if not piece:
                continue
            if items and "=" in piece and ":" not in piece:
                items[-1] += "," + piece
            else:
                items.append(piece)
    if not items:
        raise ValueError(f"--{name} needs at least one value")
    try:
        return [kind(item) if kind is not float else float(item) for item in items]
    except ValueError:
        raise ValueError(f"--{name}: cannot parse {text!r}") from None


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m hbf lifetime", description="Endurance of KV cache stored on HBF")
    parser.add_argument("config", nargs="?", type=Path,
                        help="optional TOML or JSON config ([device], [kv], [trace], [placement], [lifetime], [ext.*])")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="override a config key, e.g. --set kv.format=kivi2 (repeatable)")
    parser.add_argument("--analytic", action="store_true",
                        help="closed-form steady state instead of the event simulation (which needs --hours)")
    parser.add_argument("--model", default="llama-3.1-8b", help="model preset(s), comma separated")
    parser.add_argument("--gpu", default=None,
                        help="GPU preset (hbf.ext.system; default b200 when ext/system is loaded)")
    parser.add_argument("--format", dest="kv_format", default="bf16",
                        help="KV format(s), comma separated (presets in hbf/frontend/kv/formats.py and "
                             "hbf/ext/kv_terms/formats.py, e.g. bf16,fp8,kivi2)")
    parser.add_argument("--kv-spec",
                        help="KV group spec (hbf/ext/kv_terms/kvspec.py presets, e.g. hybrid:local_tier=hbf, cla:share=2, ssm)")
    parser.add_argument("--mode", choices=SPARSE_MODES, default="dense",
                        help="read selection of a decode step (non-dense modes take ratios from calibration)")
    parser.add_argument("--fraction", type=float, default=.1, help="selected share (uniform_*, sink_recent)")
    parser.add_argument("--select-tokens", type=int, default=16, help="uniform_tokens block (default 16)")
    parser.add_argument("--count", type=int, default=4, help="sink_recent: sink tokens")
    parser.add_argument("--seed", type=int, default=1,
                        help="seed of the request stream (simulation) and of the calibration snapshot's selection")
    add_options(parser, SimOptions)
    parser.add_argument("--partition", choices=tuple(PARTITIONS), default="none",
                        help="segments per request group: none (1,024-bank superblocks), channel (64), die (16)")
    workload = parser.add_argument_group("workload (presets in hbf/configs/workloads.json)")
    workload.add_argument("--workload", default="long32k", help="preset(s), comma separated: "
                          + ", ".join(workload_presets()))
    workload.add_argument("--requests-csv", type=Path,
                          help="import request-level trace (unified CSV or Mooncake JSONL) instead of --workload")
    workload.add_argument("--requests-format", choices=("auto", "csv", "mooncake"), default="auto",
                          help="format of --requests-csv (default: auto by extension)")
    workload.add_argument("--requests-retain-s", type=float,
                          help="idle prefix retention (s) for --requests-csv (defaults to --retain-s or 0)")
    workload.add_argument("--requests-prefix-mode", choices=PREFIX_MODES, default="conversation",
                          help="Mooncake hash_ids prefix grouping mode (default: conversation)")
    workload.add_argument("--requests-max", type=int,
                          help="optional maximum number of requests to load from --requests-csv")
    workload.add_argument("--requests-no-loop", action="store_true",
                          help="do not loop --requests-csv when --hours exceeds trace duration")
    workload.add_argument("--concurrency", type=int, default=8,
                          help="closed loop: requests (sessions for agentic) in flight per GPU (default 8)")
    workload.add_argument("--rate", type=float, help="Poisson arrivals per second per GPU instead of a closed loop")
    workload.add_argument("--max-batch", type=int, default=256, help="Poisson: running requests at most")
    workload.add_argument("--input-len", help="override the input length (fixed:N, lognormal:median=,sigma=, ...)")
    workload.add_argument("--output-len", help="override the output length")
    workload.add_argument("--history", help="sessions: override the initial history length")
    workload.add_argument("--calls", type=int, help="sessions: calls per session")
    workload.add_argument("--think-s", type=float, help="sessions: seconds between calls")
    workload.add_argument("--prefix-groups", type=int, help="shared-prefix groups")
    workload.add_argument("--prefix-tokens", type=int, help="tokens per shared prefix")
    workload.add_argument("--prefix-share", type=float, help="share of requests that use a shared prefix")
    workload.add_argument("--zipf", type=float, help="Zipf exponent of the prefix popularity")
    workload.add_argument("--retain-s", type=float, help="idle lifetime of finished KV (prefix cache), seconds")
    wear = parser.add_argument_group("endurance")
    add_options(wear, SimOptions, "wear")
    device = parser.add_argument_group("device (defaults from hbf/configs/parameters.json and the OCP spec)")
    add_options(device, SimOptions, "device")
    device.add_argument("--topology", default="ocp",
                        help="device topology preset (default ocp; also ocp-16x64, ocp-16x32, ocp-8ch)")
    device.add_argument("--pages-per-block", default="256",
                        help="pages per NAND block, comma separated (spec section 11.5.1.8 hints 256/512/1024 "
                             "at 4 KiB; SPLASH and FlashAccel use 192)")
    device.add_argument("--capacity-gib", type=float, default=512.0, help="KV capacity per stack (default 512)")
    device.add_argument("--ucie-grade", type=int, choices=(1, 2, 3),
                        help="optional per-stack UCIe speed grade (1/2/3) link cap")
    device.add_argument("--shared-link-gb-s", type=float,
                        help="optional aggregate HBF link cap (GB/s) shared across all stacks")
    device.add_argument("--read-ns", type=int, help="tR for the Clock and calibration (default 4096)")
    device.add_argument("--aggregate-gb-s", type=int, help="core-die channel bandwidth for calibration")
    system = parser.add_argument_group("system model and interference")
    add_options(system, SimOptions, "system")
    add_options(system, WeightOptions)
    from ..registry import REGISTRY
    sys_ev = REGISTRY.get_evaluator("system")
    if sys_ev is not None:
        add_options(system, sys_ev.SystemOptions, skip=("shared_link_gb_s",))
    calib = parser.add_argument_group("clock calibration against phase A (analysis-only pipelines)")
    calib.add_argument("--no-calibrate", action="store_true",
                       help="use the F1 constants (valid for the HBF command model at tR 4,096 ns) and kappa 1")
    calib.add_argument("--calibration-dir", type=Path, help="cache of calibration runs (default OUTPUT/calibration)")
    calib.add_argument("--calib-context", type=int,
                       help="context of the calibration runs (default: the workload's mean context, 1K-32K)")
    sim = parser.add_argument_group("event simulation (without --analytic; design-B section 4)")
    add_options(sim, SimOptions, "sim")
    parser.add_argument("--output", type=Path)
    return parser


def _workloads(args):
    """Workloads of the run: one from ``--requests-csv`` (unified CSV or Mooncake JSONL), else the presets
    named by ``--workload`` with the command-line overrides."""
    if args.requests_csv is not None:
        load_kw = {"max_requests": args.requests_max}
        if args.requests_format == "mooncake" or (
            args.requests_format == "auto" and args.requests_csv.suffix.lower() in (".jsonl", ".ndjson")
        ):
            load_kw["prefix_mode"] = args.requests_prefix_mode
        records = load_requests(args.requests_csv, fmt=args.requests_format, **load_kw)
        req_retain = (args.requests_retain_s if args.requests_retain_s is not None
                      else (args.retain_s if args.retain_s is not None else 0.0))
        return [workload_from_requests(
            records,
            name=args.requests_csv.stem,
            prefix_tokens=args.prefix_tokens,
            retain_s=req_retain,
            max_batch=args.max_batch,
            loop=not args.requests_no_loop,
            seed=args.seed,
            source=f"Request trace {args.requests_csv.name} ({len(records)} requests)",
        )]
    overrides = {"input": args.input_len, "output": args.output_len, "history": args.history, "calls": args.calls,
                 "think_s": args.think_s, "prefix_groups": args.prefix_groups, "prefix_tokens": args.prefix_tokens,
                 "prefix_share": args.prefix_share, "zipf": args.zipf, "retain_s": args.retain_s,
                 "max_batch": args.max_batch, "concurrency": args.concurrency, "seed": args.seed}
    if args.rate is not None:
        overrides |= {"arrival": "poisson", "rate": args.rate}
    return [load_workload(name, **overrides) for name in _list(args.workload, name="workload")]


def configure(args):
    """Run configuration from parsed arguments (raises ValueError on bad input)."""
    from ..models import load_model
    from ..registry import REGISTRY
    sys_ev = REGISTRY.get_evaluator("system")
    if args.observe_hbm and args.analytic:
        raise ValueError("--observe-hbm requires the event simulation")
    explicit_sys = args.observe_hbm or args.gpu is not None or (
        sys_ev is not None and has_non_default(args, sys_ev.SystemOptions, skip=("shared_link_gb_s",))
    )
    sys_ev = REGISTRY.get_evaluator("system", required=explicit_sys)
    validate_weight_options(
        args.weights,
        weight_hbf_frac=args.weight_hbf_frac,
        weight_hbf_layers=args.weight_hbf_layers,
    )
    if args.analytic and args.prefill == "colocated":
        raise ValueError("--prefill colocated requires the event simulation")
    if args.analytic and args.weights != "hbm":
        raise ValueError("HBF-resident weights require the event simulation for capacity and wear accounting")
    if args.prefill_write_model == "arrival":
        if args.analytic:
            raise ValueError("--prefill-write-model arrival requires the event simulation")
        if args.prefill == "disaggregated" and args.prefill_transfer_gb_s is None:
            raise ValueError("--prefill-write-model arrival requires --prefill-transfer-gb-s with disaggregated prefill")
    if not args.analytic:
        if args.hours is None:
            raise ValueError("The event simulation needs --hours (simulated time); use --analytic for the "
                             "closed-form steady state")
    params = json.loads(PARAMETERS.read_text())
    models = [load_model(name) for name in _list(args.model, name="model")]
    formats = _list(args.kv_format, name="format")
    workloads = _workloads(args)
    ppbs = _list(args.pages_per_block, int, "pages-per-block")
    xs = _list(args.rd_threshold, float, "rd-threshold")
    limits = _list(args.pe_limit, float, "pe-limit")
    if any(value < 1 for value in ppbs) or any(value <= 0 for value in xs + limits):
        raise ValueError("pages per block, X and P/E limits must be positive")
    if type(args.stacks) is not int or args.stacks < 1 or args.capacity_gib <= 0 or args.rd_hot <= 0:
        raise ValueError("--stacks, --capacity-gib and --rd-hot must be positive")
    if args.retention_h < 0:
        raise ValueError("--retention-h must be non-negative")
    if args.read_share is not None and not 0 < args.read_share <= 1:
        raise ValueError("--read-share must be in (0, 1]")
    if args.partition != "none" and args.alloc not in ("packed", "dedicated", "hbm_decode"):
        raise ValueError("--partition applies to packed, dedicated and hbm_decode")
    if args.stack_policy != "none" and args.stacks > 1 and args.alloc == "vllm_pool":
        raise ValueError(
            f"--stack-policy {args.stack_policy} with --stacks {args.stacks} does not support "
            f"--alloc {args.alloc}; use packed, dedicated, or hbm_decode"
        )
    if args.m5 == "suspend" and args.suspend_ns is None:
        raise ValueError("--m5 suspend needs --suspend-ns (OCP v0.7.0 has no suspend; the value is product specific)")
    val_ctx = _calib_context(workloads[0], args.calib_context)
    for model in models:
        for fmt in formats:
            geo, _ = geometry_for(model, fmt, kv_spec=args.kv_spec, context=val_ctx)
            validate_lifetime_policy(geo, args.alloc)
            if not args.analytic and args.alloc == "vllm_pool":
                if hasattr(geo, "is_uniform") and not geo.is_uniform:
                    raise ValueError(f"--alloc vllm_pool requires uniform layers (not {model.name} with --kv-spec)")
                if args.block_tokens is not None and any(args.block_tokens % tpp for tpp in geo.tpp):
                    raise ValueError(f"--block-tokens ({args.block_tokens}) must be a multiple of every HBF "
                                     f"tensor's tokens per page ({geo.tpp}) for {model.name}/{fmt}")
    dev_overrides = {key: value for key, value in (("read_ns", args.read_ns), ("aggregate_gb_s", args.aggregate_gb_s))
                     if value is not None}
    device_flags = ["--topology", args.topology] if args.topology != "ocp" else []
    for key, value in dev_overrides.items():
        device_flags += ["--" + key.replace("_", "-"), str(value)]
    dev_cfg = load_device_cfg(args.topology, **dev_overrides)
    generation = {}
    if args.mode != "dense":
        generation = {"fraction": args.fraction, "select_tokens": args.select_tokens, "count": args.count,
                      "seed": args.seed}
    gpu_name = (args.gpu or "b200") if sys_ev is not None else None
    gpu_spec = sys_ev.load_gpu(gpu_name) if sys_ev is not None else None
    weight_opts = option_values(args, WeightOptions)
    if sys_ev is not None:
        sys_vals = option_values(args, sys_ev.SystemOptions, skip=("shared_link_gb_s",)) | weight_opts
        if args.shared_link_gb_s is not None:
            sys_vals["shared_link_gb_s"] = args.shared_link_gb_s
        sys_opts = sys_ev.SystemOptions(**sys_vals)
        # Validate packaging (attach / hbm_stacks vs gpu.hbm_stacks) up front.
        sys_ev.resolve_packaging(gpu_spec, sys_opts, args.stacks)
    else:
        sys_opts = None
    sim_options = option_values(args, SimOptions, skip=("share", "x", "pe_limits", "t_prog", "t_bers")) | weight_opts
    sim_options.update(t_prog=args.program_ns or params["program_ns"], t_bers=args.erase_ns or params["erase_ns"])
    if not args.analytic:
        SimOptions(**sim_options)
    from ..run import lifetime_config_from_args
    return {"models": models, "gpu": gpu_spec, "gpu_name": gpu_name, "formats": formats,
            "replay_config": lifetime_config_from_args(args, formats, gpu_name),
            "kv_spec": args.kv_spec, "topology": args.topology,
            "banks": dev_cfg.units, "dies": dev_cfg.hbf_dies, "banks_per_die": dev_cfg.banks_per_die,
            "host_channels": dev_cfg.host_channels, "page_bytes": dev_cfg.page_bytes,
            "mode": args.mode, "generation": generation, "partition": args.partition,
            "workloads": workloads, "requests_csv": str(args.requests_csv) if args.requests_csv else None,
            "requests_format": args.requests_format, "pages_per_block": ppbs, "x_values": xs, "pe_limits": limits,
            "read_share": args.read_share, "capacity_gib": args.capacity_gib,
            "ucie_grade": args.ucie_grade, "shared_link_gb_s": args.shared_link_gb_s,
            "read_ns": args.read_ns or params["read_ns"], "device_flags": device_flags,
            "options": sys_opts, "calibrate": not args.no_calibrate, "analytic": args.analytic,
            "calibration_dir": args.calibration_dir, "calib_context": args.calib_context} | sim_options


def _calib_context(workload, given):
    if given:
        return given
    if workload.sessions:
        mean = workload.history.mean() + workload.calls / 2 * (workload.input.mean() + workload.output.mean())
    else:
        mean = workload.input.mean() + workload.prefix_share * workload.prefix_tokens + workload.output.mean() / 2
    return int(min(32768, max(1024, 2 ** math.ceil(math.log2(max(mean, 1))))))


def snapshot_batch(workload, stacks):
    """Running requests per stack for the calibration snapshot (kappa depends on the batch)."""
    if workload.arrival != "closed" or workload.sessions:
        return None
    return max(1, math.ceil(workload.concurrency / stacks))


def _model_ref(model):
    """How calibration names ``model``: its preset name when it is that preset (the cache key stays as before),
    else its full JSON, so a preset with overridden fields is calibrated as itself."""
    from ..models import load_model
    try:
        if load_model(model.name) == model:
            return model.name
    except ValueError:
        pass
    return json.dumps(asdict(model), sort_keys=True)


def make_clock(config, model, kv_format, workload, directory):
    """Clock for one (model, format, workload): TPOT clock when ext/system is loaded, else ReadTimeClock."""
    from ..registry import REGISTRY
    kv_spec = config.get("kv_spec")
    ctx = _calib_context(workload, config.get("calib_context"))
    geometry, fmt = geometry_for(model, kv_format, kv_spec=kv_spec, context=ctx)
    use_tpot = config.get("gpu") is not None
    selection = "static" if config["mode"] in ("dense", "sink_recent") else "dynamic"
    banks = config.get("banks", 1024)
    host_channels = config.get("host_channels", 16)
    link_kw = dict(ucie_grade=config.get("ucie_grade"), host_channels=host_channels,
                   shared_link_gb_s=config.get("shared_link_gb_s"))
    if not config["calibrate"]:
        if use_tpot:
            tpot_cls = REGISTRY.get_clock("tpot")
            return tpot_cls(model, config["gpu"], geometry,
                            read_ns=config["read_ns"], banks=banks, stacks=config["stacks"], selection=selection,
                            kv_format=fmt.name, options=config["options"], **link_kw), geometry, None
        rt_cls = REGISTRY.get_clock("read_time")
        return rt_cls(geometry, model.layers,
                      read_ns=config["read_ns"], banks=banks, stacks=config["stacks"], **link_kw), geometry, None
    cache = config["calibration_dir"] or Path(directory) / "calibration"
    calib = calibrate(cache, _model_ref(model), config["gpu_name"], kv_format, mode=config["mode"],
                      generation=config["generation"], context=ctx,
                      device=config["device_flags"], policy=config["policy"], partition=config["partition"],
                      snapshot_batch=snapshot_batch(workload, config["stacks"]), kv_spec=kv_spec)
    if use_tpot:
        tpot_cls = REGISTRY.get_clock("tpot")
        clock = tpot_cls(model, config["gpu"], geometry, layer_ns=calib["layer_ns"], round_ns=calib["round_ns"],
                         balance=calib["balance"], ratios=calib["ratios"],
                         read_ns=config["read_ns"], banks=banks, stacks=config["stacks"], selection=selection,
                         kv_format=fmt.name, options=config["options"], **link_kw)
    else:
        rt_cls = REGISTRY.get_clock("read_time")
        clock = rt_cls(geometry, model.layers, layer_ns=calib["layer_ns"], round_ns=calib["round_ns"],
                       balance=calib["balance"], ratios=calib["ratios"],
                       read_ns=config["read_ns"], banks=banks, stacks=config["stacks"], **link_kw)
    return clock, geometry, calib


def run(directory, **config):
    """Write meta.json, calibration.json, endurance_summary.csv and report.md into ``directory``; returns rows.

    With ``analytic`` false (no ``--analytic``) every (model, format, workload, ppb, X) is simulated
    (``simulate``) and endurance_timeseries.csv and endurance_segments.csv are written too.
    """
    directory = Path(directory)
    analytic_mode = config.get("analytic", True)
    if analytic_mode:
        for workload in config["workloads"]:
            validate_analytic_workload(workload)
    directory.mkdir(parents=True, exist_ok=False)
    if not analytic_mode:
        rows, calibrations = _simulation_run(directory, config)
    else:
        rows, calibrations = _analytic_rows(directory, config)
    write_table(directory / "endurance_summary.csv", rows)
    from ..run import resolved_lifetime_config
    (directory / "config.json").write_text(
        json.dumps(resolved_lifetime_config(config), indent=2, ensure_ascii=False, default=str) + "\n"
    )
    opts_meta = None
    if config.get("options") is not None:
        so = config["options"]
        opts_meta = {"overlap": so.overlap, "kv_consume": so.kv_consume}
        if so.kv_release != "auto":
            opts_meta["kv_release"] = so.kv_release
        if so.weights != "hbm":
            opts_meta["weights"] = so.weights
            if so.weight_hbf_frac is not None:
                opts_meta["weight_hbf_frac"] = so.weight_hbf_frac
            if so.weight_hbf_layers is not None:
                opts_meta["weight_hbf_layers"] = so.weight_hbf_layers
        if so.timing != "roofline":
            opts_meta["timing"] = so.timing
            if so.aic_framework is not None:
                opts_meta["aic_framework"] = so.aic_framework
            if so.aic_version is not None:
                opts_meta["aic_version"] = so.aic_version
            if so.aic_tables_dir is not None:
                opts_meta["aic_tables_dir"] = str(so.aic_tables_dir)
        if so.attach != "cascade" or so.hbm_stacks is not None or so.base_die_sram_mib != 64.0 or so.strict_hbm_fit:
            opts_meta["attach"] = so.attach
            if so.hbm_stacks is not None:
                opts_meta["hbm_stacks"] = so.hbm_stacks
            if so.base_die_sram_mib != 64.0:
                opts_meta["base_die_sram_mib"] = so.base_die_sram_mib
            if so.strict_hbm_fit:
                opts_meta["strict_hbm_fit"] = True
    meta = {key: value for key, value in config.items()
            if key not in ("models", "gpu", "workloads", "options", "calibration_dir", "replay_config")}
    meta |= {"models": [model.name for model in config["models"]], "gpu": config["gpu_name"],
             "workloads": [{"name": w.name, "description": w.describe(), "source": w.source}
                           for w in config["workloads"]],
             "options": opts_meta,
             "tool": "endurance", "analytic": analytic_mode, "argv": sys.argv}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n")
    if calibrations:
        (directory / "calibration.json").write_text(json.dumps(calibrations, indent=2) + "\n")
    lines = report_lines(rows, config, calibrations) if analytic_mode else sim_report_lines(rows, config, calibrations)
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return rows


def _read_share(config, clock, calib):
    """Pages read per stored page per step: --read-share, the calibration's, or the sparse fraction."""
    share = config["read_share"] or (calib["read_share"] if calib else 1.0)
    if config["mode"] != "dense" and calib is None and config["read_share"] is None:
        share = config["generation"].get("fraction", 1.0)
        clock.ratios = {"pages": share}
    return share


def _device_for(config, ppb):
    return Device(
        banks=config.get("banks", 1024),
        pages_per_block=ppb,
        page_bytes=config.get("page_bytes", 4096),
        capacity_gib=config["capacity_gib"],
        partition=config["partition"],
        dies=config.get("dies"),
        banks_per_die=config.get("banks_per_die"),
        host_channels=config.get("host_channels"),
        topology=config.get("topology", "ocp"),
    )


def _simulation_run(directory, config):
    """Simulate every combination; writes the timeseries and segment CSVs, returns (summary rows, calibrations)."""
    rows, calibrations, series, segments, requests = [], [], [], [], []
    for model, kv_format, workload in itertools.product(config["models"], config["formats"], config["workloads"]):
        clock, geometry, calib = make_clock(config, model, kv_format, workload, directory)
        if calib is not None:
            calibrations.append({"model": model.name, "format": kv_format, "workload": workload.name} | calib)
        share = _read_share(config, clock, calib)
        stack_policy = config.get("stack_policy")
        sim_workload = workload if (stack_policy is not None and config["stacks"] > 1) else per_stack(workload, config["stacks"])
        for ppb, x in itertools.product(config["pages_per_block"], config["x_values"]):
            device = _device_for(config, ppb)
            values = {option.name: config[option.name] for option in fields(SimOptions) if option.name in config}
            options = SimOptions(**(values | {"x": x, "share": share, "pe_limits": tuple(config["pe_limits"])}))
            sim = simulate(geometry, clock, sim_workload, device, options, model=model, gpu=config["gpu"])
            # The closed form assumes disaggregated prefill and keeps model weights in HBM.
            ref = {}
            if options.weights == "hbm" and options.prefill == "disaggregated":
                try:
                    ref = analytic(geometry, clock, workload, device, policy=config["policy"], x_values=(x,),
                                   pe_limits=config["pe_limits"], share=share, hot=config["hot"],
                                   retention_s=config["retention_s"], prefix_reads=config["prefix_reads"],
                                   t_prog=config["t_prog"], t_bers=config["t_bers"], m5=config["m5"],
                                   suspend_ns=config["suspend_ns"], block_unit=config["block_unit"],
                                   stacks=config["stacks"], align=config["align"], retain_kv=options.retain_kv)[0]
                except (ValueError, ZeroDivisionError, TypeError):
                    ref = {}
            key = {"model": model.name, "format": kv_format, "mode": config["mode"], "read_share": share}
            rows.append(key | sim.result | {name: ref.get(name[len("analytic_"):]) for name in
                                            ("analytic_avg_pec_per_day", "analytic_refresh_to_kv",
                                             "analytic_kv_write_gb_s", "analytic_req_per_s")})
            tag = {"model": model.name, "format": kv_format, "workload": workload.name, "pages_per_block": ppb, "x": x}
            series += [tag | row for row in sim.timeseries]
            segments += [tag | row for row in sim.segment_rows()]
            if sim.request_times is not None:
                requests += [tag | row for row in sim.request_times.values()]
    write_table(directory / "endurance_requests.csv", requests)
    write_table(directory / "endurance_timeseries.csv", series)
    write_table(directory / "endurance_segments.csv", segments)
    return rows, calibrations


def _analytic_rows(directory, config):
    """Closed-form rows of every combination (``analytic``); returns (rows, calibrations)."""
    rows, calibrations = [], []
    for model, kv_format, workload in itertools.product(config["models"], config["formats"], config["workloads"]):
        clock, geometry, calib = make_clock(config, model, kv_format, workload, directory)
        if calib is not None:
            calibrations.append({"model": model.name, "format": kv_format, "workload": workload.name} | calib)
        share = _read_share(config, clock, calib)
        for ppb in config["pages_per_block"]:
            device = _device_for(config, ppb)
            for row in analytic(geometry, clock, workload, device, policy=config["policy"],
                                x_values=config["x_values"], pe_limits=config["pe_limits"], share=share,
                                hot=config["hot"], retention_s=config["retention_s"],
                                prefix_reads=config["prefix_reads"], t_prog=config["t_prog"],
                                t_bers=config["t_bers"], m5=config["m5"], suspend_ns=config["suspend_ns"],
                                block_unit=config["block_unit"], stacks=config["stacks"], align=config["align"],
                                retain_kv=config.get("retain_kv", "all")):
                rows.append({"model": model.name, "format": kv_format, "mode": config["mode"],
                             "read_share": share} | row)
    return rows, calibrations


def summarize_run(directory, head_dim=None):
    """METRICS of the first row of endurance_summary.csv (``head_dim`` is accepted for hbf.sweep)."""
    path = Path(directory) / "endurance_summary.csv"
    with path.open(newline="") as stream:
        first = next(csv.DictReader(stream), None)
    if first is None:
        return dict.fromkeys(METRICS)

    def parse(text):
        if text in (None, ""):
            return None
        if text in ("True", "False"):
            return text == "True"
        try:
            return float(text)
        except ValueError:
            return text
    return {key: parse(first.get(key)) for key in METRICS}



def main(argv=None):
    from ..run import config_to_lifetime_argv, default_run_dir, parse_config_and_flags
    parser = build_parser()
    try:
        args = parse_config_and_flags(parser, argv, config_to_lifetime_argv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    directory = args.output or default_run_dir("endurance-")
    try:
        config = configure(args)
        run(directory, **config)
    except (OSError, ValueError, CapacityError) as error:
        parser.error(str(error))
    print(Path(directory).resolve())


if __name__ == "__main__":
    main()
