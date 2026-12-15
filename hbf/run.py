"""Unified configuration loading (TOML/JSON), ``--set`` overrides, and run/check helpers."""
import csv
import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .config_options import config_keys, tuple_flags
from .frontend.kv.placement import BatchSpec
from .frontend.weights import WeightOptions
from .lifetime.sim.options import SimOptions


def _section_keys(section, names):
    """Config keys ``<section>.<name>`` that map to the CLI option of the same name."""
    return {f"{section}.{name}": name for name in names.split()}


SECTIONS = ("device", "trace", "kv", "placement", "backend", "lifetime", "ext")

# Dotted config key -> hbf run option key (underscore form of the long CLI flag).
RUN_KEY_MAP = {
    **_section_keys("device", "topology aggregate_gb_s planes plane_rule read_plane_ns coalesce_ns cache_read read_ns "
                    "program_ns erase_ns pages_per_block blocks_per_plane batch_pages"),
    **_section_keys("trace", "mode steps seed fraction count unit hot_fraction hot_units select_tokens access_csv "
                    "physical prefill plane_group mocs read_burst read_unit host_order ucie_grade group_sense"),
    "trace.plane_groups": "plane_group",
    **_section_keys("kv", "model layers heads head_dim context format tensors layout density"),
    **_section_keys("placement", "batch stacks contexts generated check_writes"),
    **_section_keys("backend", "analysis_only hbf_write write_order hbfsim_die_blocking "
                    "hbfsim_event_timing hbfsim_speed_grade hbfsim_submit hbfsim_inflight_pages "
                    "hbfsim_refill_pages"),
    "backend.name": "backend",
    **_section_keys("ext.system", "gpu selection"),
    **_section_keys("ext.kv_terms", "kv_spec select_static reuse query_groups full_tensors"),
    **config_keys(BatchSpec, "placement"),
    **config_keys(WeightOptions, "ext.system"),
}

# Dotted config key -> hbf lifetime option key.
LIFETIME_KEY_MAP = {
    **_section_keys("device", "topology pages_per_block capacity_gib ucie_grade shared_link_gb_s read_ns "
                    "aggregate_gb_s"),
    **_section_keys("kv", "model format"),
    **_section_keys("trace", "mode fraction select_tokens count seed requests_csv requests_format requests_retain_s "
                    "requests_prefix_mode requests_max requests_no_loop"),
    **_section_keys("placement", "partition"),
    **_section_keys("lifetime", "analytic workload concurrency rate max_batch input_len output_len history calls "
                    "think_s prefix_groups prefix_tokens prefix_share zipf retain_s no_calibrate calibration_dir "
                    "calib_context"),
    **_section_keys("ext.system", "gpu"),
    **_section_keys("ext.kv_terms", "kv_spec"),
    **config_keys(SimOptions, "lifetime"),
    **config_keys(WeightOptions, "ext.system"),
}


def _system_option_keys():
    from .registry import REGISTRY
    ev = REGISTRY.get_evaluator("system")
    return config_keys(ev.SystemOptions, "ext.system") if ev is not None else {}


def _run_key_map():
    return RUN_KEY_MAP | _system_option_keys()


def _lifetime_key_map():
    return LIFETIME_KEY_MAP | _system_option_keys()


def load_config(source):
    """Load a run config from a TOML/JSON file path or a dict; validate top-level sections."""
    if source is None:
        return {}
    if isinstance(source, dict):
        data = json.loads(json.dumps(source))
    else:
        path = Path(source)
        text = path.read_text()
        if path.suffix.lower() == ".toml":
            data = tomllib.loads(text)
        elif path.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a mapping of sections")
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ValueError(f"Unknown config section(s) {sorted(unknown)}; expected subset of {list(SECTIONS)}")
    return data


def parse_value(text):
    """Parse a ``--set`` value string into bool/None/int/float/list/dict, or keep as string."""
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(config, items):
    """Apply ``--set section.key=value`` overrides onto a deep copy of ``config``."""
    out = json.loads(json.dumps(config))
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}: expected section.key=value")
        key, raw = item.split("=", 1)
        parts = [p.strip() for p in key.split(".") if p.strip()]
        if len(parts) < 2 or parts[0] not in SECTIONS:
            raise ValueError(f"Invalid --set key {key!r}: must start with one of {list(SECTIONS)}")
        cur = out
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
            if not isinstance(cur, dict):
                raise ValueError(f"Cannot set nested key {key!r}: {part!r} is not a section")
        cur[parts[-1]] = parse_value(raw)
    return out


def flatten_config(config, prefix=""):
    """Flatten a nested section dict into dotted ``section.key`` pairs."""
    flat = {}
    for key, value in (config or {}).items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and (not prefix or prefix == "ext"):
            flat.update(flatten_config(value, dotted))
        else:
            flat[dotted] = value
    return flat


def _option_argv(flag_name, value):
    flag = "--" + flag_name.replace("_", "-")
    if value is None or value is False:
        return []
    if value is True:
        return [flag]
    if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value)):
        return [flag, json.dumps(value)]
    if isinstance(value, list):
        out = []
        for item in value:
            out += [flag, str(item)]
        return out
    return [flag, str(value)]


def resolve_grid_key(key, tool_name="analysis"):
    """Map a dotted config key (or flat option name) to the tool's CLI option key."""
    if "." not in key:
        return key
    table = _run_key_map() if tool_name == "analysis" else _lifetime_key_map()
    if key not in table:
        raise ValueError(f"Unknown config key {key!r} for {tool_name}")
    return table[key]


def config_to_run_argv(config):
    """Translate a structured config dict into CLI argv tokens for ``hbf run``."""
    argv = []
    key_map = _run_key_map()
    flat = flatten_config(config)
    # Resolved artifacts group generation and protocol flags, and allow flat overrides.
    for section in ("trace.generation", "trace.protocol"):
        for key, value in (flat.pop(section, None) or {}).items():
            flat.setdefault(f"trace.{key}", value)
    for dotted, value in flat.items():
        if dotted in ("device.channels", "device.chips", "device.dies", "device.address_map",
                      "trace.shared_link_gb_s", "trace.channels", "trace.channel_groups"):
            continue
        if dotted == "placement.alloc" and value == "layer_major":
            continue
        if dotted == "backend.name":
            if value in ("rounds", "mqsim", "hbfsim"):
                argv += ["--backend", value]
            elif value is not None:
                raise ValueError(f"Unknown backend.name {value!r}: choose 'rounds', 'mqsim', or 'hbfsim'")
            continue
        if dotted == "backend.hbfsim_die_blocking":
            if value is True:
                argv.append("--hbfsim-die-blocking")
            elif value is False:
                argv.append("--no-hbfsim-die-blocking")
            elif value is not None:
                raise ValueError(f"backend.hbfsim_die_blocking must be a boolean, got {value!r}")
            continue
        if dotted.startswith("lifetime.") or (dotted in ("ext.system", "ext.kv_terms") and value is None):
            continue
        if dotted not in key_map:
            raise ValueError(f"Unknown config key {dotted!r} for run")
        opt = key_map[dotted]
        if isinstance(value, list) and opt in (*tuple_flags(BatchSpec), "contexts", "generated", "full_tensors"):
            value = ",".join(str(item) for item in value)
        argv += _option_argv(opt, value)
    return argv


def config_to_lifetime_argv(config):
    """Translate a structured config dict into CLI argv tokens for ``hbf lifetime``."""
    argv = []
    key_map = _lifetime_key_map()
    flat = flatten_config(config)
    formats = flat.pop("kv.formats", None)
    if formats is not None:
        flat.setdefault("kv.format", formats)
    for dotted, value in flat.items():
        if dotted.startswith("backend.") or (dotted in ("ext.system", "ext.kv_terms") and value is None):
            continue
        if dotted not in key_map:
            raise ValueError(f"Unknown config key {dotted!r} for lifetime")
        opt = key_map[dotted]
        if isinstance(value, list):
            argv += ["--" + opt.replace("_", "-"), ",".join(str(v) for v in value)]
        else:
            argv += _option_argv(opt, value)
    return argv


def system_option_extras(options, weights=None, *, weights_in_trace=False):
    """Non-default ``ext.system`` options (weights, timing, packaging) in their serialized order.

    Default options give an empty dict, so default ``config.json`` and ``meta.json`` stay as they
    were before R13. ``weights`` (a ``WeightOptions``) replaces the weight fields of ``options``;
    ``weights_in_trace`` adds the ``weights_in_trace`` flag that ``meta.json`` carries.
    """
    w = options if weights is None else weights
    out = {}
    if options.kv_release != "auto":
        out["kv_release"] = options.kv_release
    if w.weights != "hbm":
        out["weights"] = w.weights
        if weights_in_trace:
            out["weights_in_trace"] = True
        if w.weight_hbf_frac is not None:
            out["weight_hbf_frac"] = w.weight_hbf_frac
        if w.weight_hbf_layers is not None:
            out["weight_hbf_layers"] = w.weight_hbf_layers
    if options.timing != "roofline":
        out["timing"] = options.timing
        if options.aic_framework is not None:
            out["aic_framework"] = options.aic_framework
        if options.aic_version is not None:
            out["aic_version"] = options.aic_version
        if options.aic_tables_dir is not None:
            out["aic_tables_dir"] = str(options.aic_tables_dir)
    if (options.attach != "cascade" or options.hbm_stacks is not None
            or options.base_die_sram_mib != 64.0 or options.shared_link_gb_s is not None or options.strict_hbm_fit):
        out["attach"] = options.attach
        if options.hbm_stacks is not None:
            out["hbm_stacks"] = options.hbm_stacks
        if options.base_die_sram_mib != 64.0:
            out["base_die_sram_mib"] = options.base_die_sram_mib
        if options.shared_link_gb_s is not None:
            out["shared_link_gb_s"] = options.shared_link_gb_s
        if options.strict_hbm_fit:
            out["strict_hbm_fit"] = True
    return out


def _resolved_system_ext(gpu_name, options, *, selection=None):
    """Serialize ``ext.system`` options for ``config.json``."""
    if options is None:
        return None
    out = {"gpu": gpu_name, "overlap": options.overlap, "kv_consume": options.kv_consume}
    if selection is not None:
        out["selection"] = selection
    return out | system_option_extras(options)


def resolved_run_config(cfg, shape, layout_name, mode, generation, input_csv, physical, tensors,
                        plane_groups, prefill_layout, protocol, system, kv_format, requests,
                        check_writes, kv_spec, backend_name, *, hbfsim_die_blocking=None,
                        hbfsim_event_timing=False, hbfsim_speed_grade=None, hbfsim_submit=None,
                        topology=None, model=None, stacks=1, batch=None, kv_format_arg=None, kv_spec_arg=None,
                        density_arg=None, weights=None, hbf_write=False, write_order=None):
    """Build the resolved CLI configuration written to a snapshot's config.json."""
    from dataclasses import asdict
    from .device.config import load, topology_name
    from .frontend.kv.tensors import _tensor_meta
    from .models import load_model

    generation = generation or {}
    placed = requests if isinstance(requests, BatchSpec) else None
    emulated = requests if isinstance(requests, tuple) else None

    def named_spec(spec, loader):
        if spec is None:
            return None
        try:
            if loader(spec.name) == spec:
                return spec.name
        except ValueError:
            pass
        return asdict(spec)

    def parameterized(spec):
        params = ",".join(f"{key}={value}" for key, value in spec.params.items())
        return f"{spec.name}:{params}" if params else spec.name

    system_ext = None
    if system:
        from .registry import REGISTRY
        evaluator = REGISTRY.get_evaluator("system", required=True)
        heads, local_batch, model, stacks = system["heads"], system["analysis_batch"], system["model"], system["stacks"]
        batch = system["batch"]
        system_ext = _resolved_system_ext(
            named_spec(system["gpu"], evaluator.load_gpu), system["options"], selection=system["selection"],
        )
    elif emulated is not None:
        heads, local_batch = emulated[1], emulated[0]
    elif placed is not None:
        local_batch = len(placed.requests)
        heads = shape.kv_heads // local_batch
    else:
        heads, local_batch = shape.kv_heads, 1
    if batch is None:
        batch = local_batch * stacks
    if not system and weights is not None and weights.weights != "hbm":
        system_ext = {key: value for key, value in asdict(weights).items() if value is not None}

    topology = topology or topology_name(cfg)
    device = {"topology": topology, "channels": cfg.channels, "chips": cfg.chips, "dies": cfg.dies,
              "address_map": cfg.address_map}
    default_device = load(topology) if backend_name == "hbfsim" else None
    for key in ("planes", "plane_rule", "read_plane_ns", "coalesce_ns", "cache_read", "aggregate_gb_s",
                "read_ns", "program_ns", "erase_ns", "pages_per_block", "blocks_per_plane", "batch_pages"):
        value = getattr(cfg, key)
        if default_device is None or getattr(default_device, key) != value:
            device[key] = value

    if kv_format is not None and kv_format_arg is None:
        kv_format_arg = parameterized(kv_format)
    if kv_spec is not None and kv_spec_arg is None and not (model is not None and model.layer_pattern):
        kv_spec_arg = parameterized(kv_spec)
    trace_protocol = {} if protocol is None else asdict(protocol)
    trace_protocol.pop("shared_link_gb_s", None)
    placement = {"batch": batch, "stacks": stacks, "alloc": "layer_major", "check_writes": check_writes}
    if placed is not None:
        placement.update(
            {key.removeprefix("placement."): getattr(placed, "allocation" if flag == "alloc" else flag)
             for key, flag in config_keys(BatchSpec, "placement").items() if key.startswith("placement.")}
        )
        placement.update(contexts=[r.prompt for r in placed.requests], generated=[r.generated for r in placed.requests])
        placement["lifetime_bucket_bounds"] = list(placement["lifetime_bucket_bounds"])

    backend = {"name": backend_name, "hbf_write": hbf_write, "write_order": write_order}
    if backend_name == "hbfsim":
        backend.update(hbfsim_event_timing=hbfsim_event_timing, hbfsim_speed_grade=hbfsim_speed_grade,
                       hbfsim_die_blocking=hbfsim_die_blocking)
        if hbfsim_submit is not None:
            submit, inflight, refill = hbfsim_submit
            backend["hbfsim_submit"] = submit
            if submit == "refill":
                backend.update(hbfsim_inflight_pages=inflight, hbfsim_refill_pages=refill)

    return {
        "device": device,
        "trace": {
            "mode": mode,
            "access_csv": str(Path(input_csv).resolve()) if input_csv else None,
            "physical": physical,
            "prefill": bool(prefill_layout),
            "plane_groups": list(plane_groups),
            "protocol": trace_protocol or None,
            "generation": {k: v for k, v in generation.items() if f"trace.{k}" in RUN_KEY_MAP},
        },
        "kv": {
            "model": named_spec(model, load_model),
            "layers": shape.layers,
            "heads": heads,
            "head_dim": shape.head_dim,
            "context": shape.context,
            "layout": layout_name,
            "format": kv_format_arg,
            "density": density_arg if kv_format is not None else None,
            "tensors": ([_tensor_meta(spec) for spec in tensors]
                        if tensors is not None and kv_format is None else None),
        },
        "placement": placement,
        "backend": backend,
        "ext": {
            "system": system_ext,
            "kv_terms": {
                "kv_spec": kv_spec_arg,
                "select_static": bool(generation.get("select_static", False)),
                "reuse": generation.get("reuse", 0.0),
                "query_groups": generation.get("query_groups", 1),
                "full_tensors": generation.get("full_tensors"),
            },
        },
    }


def lifetime_config_from_args(args, formats, gpu_name):
    """Encode the same option keys accepted by ``config_to_lifetime_argv``."""
    config = {}
    seen = set()
    for dotted, flag in _lifetime_key_map().items():
        if flag in seen:
            continue
        seen.add(flag)
        value = gpu_name if flag == "gpu" else getattr(args, "kv_format" if flag == "format" else flag, None)
        if value is None:
            continue
        if isinstance(value, Path):
            value = str(value.resolve())
        elif isinstance(value, (tuple, list)):
            value = ",".join(map(str, value))
        elif flag == "rd_threshold":
            value = str(value)
        section, *parents, key = dotted.split(".")
        current = config.setdefault(section, {})
        for parent in parents:
            current = current.setdefault(parent, {})
        current[key] = value
    config["kv"].pop("format")
    config["kv"]["formats"] = formats
    system = config.setdefault("ext", {})
    if gpu_name is None and args.weights == "hbm":
        system["system"] = None
    return config


def resolved_lifetime_config(config):
    """Build the structured resolved config dict written to ``config.json`` for lifetime runs."""
    if "replay_config" in config:
        return config["replay_config"]
    # Keep the description for callers that construct the internal run settings directly.
    return {
        "device": {
            "topology": config.get("topology", "ocp"),
            "pages_per_block": config["pages_per_block"],
            "capacity_gib": config["capacity_gib"],
            "stacks": config["stacks"],
            "read_ns": config["read_ns"],
            "program_ns": config["t_prog"],
            "erase_ns": config["t_bers"],
            "device_flags": config["device_flags"],
        },
        "kv": {
            "models": [m.name for m in config["models"]],
            "formats": config["formats"],
        },
        "trace": {
            "mode": config["mode"],
            "generation": config["generation"],
            "requests_csv": config.get("requests_csv"),
        },
        "placement": {
            "alloc": config["policy"],
            "partition": config["partition"],
            "align": config["align"],
            "block_tokens": config["block_tokens"],
            "free_order": config["free_order"],
        },
        "lifetime": {
            "analytic": config["analytic"],
            "workloads": [w.name for w in config["workloads"]],
            "x_values": config["x_values"],
            "pe_limits": config["pe_limits"],
            "hot": config["hot"],
            "read_share": config["read_share"],
            "retention_s": config["retention_s"],
            "prefix_reads": config["prefix_reads"],
            "m5": config["m5"],
            "suspend_ns": config["suspend_ns"],
            "block_unit": config["block_unit"],
            "calibrate": config["calibrate"],
            "hours": config["hours"],
            "warmup_h": config["warmup_h"],
            "wear": config["wear"],
            "refresh": config["refresh"],
            "refresh_idle": config["refresh_idle"],
            "reclaim": config["reclaim"],
            "victim": config["victim"],
            "prefill": config["prefill"],
            "pre_open": config["pre_open"],
            "separate_prefix": config["separate_prefix"],
            "vllm_reuse": config["vllm_reuse"],
            "low_watermark": config["low_watermark"],
            "report_s": config["report_s"],
            "quantum_s": config["quantum_s"],
            "rd_slack": config["rd_slack"],
            "slots": config["slots"],
            "stagger": config["stagger"],
        },
        "ext": {
            "system": _resolved_system_ext(config["gpu_name"], config.get("options")),
            "kv_terms": {
                "kv_spec": config["kv_spec"],
            },
        },
    }


def split_config_and_overrides(tokens):
    """Extract optional leading CONFIG path and any ``--set`` overrides without touching other flags."""
    tokens = list(tokens)
    config_path = None
    if tokens and not tokens[0].startswith("-"):
        config_path = tokens.pop(0)
    overrides, rest = [], []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--set":
            if i + 1 >= len(tokens):
                raise ValueError("--set requires section.key=value")
            overrides.append(tokens[i + 1])
            i += 2
        elif tok.startswith("--set="):
            overrides.append(tok[6:])
            i += 1
        else:
            rest.append(tok)
            i += 1
    return config_path, overrides, rest


def parse_config_and_flags(parser, argv, to_argv):
    """Parse an optional leading CONFIG file and ``--set`` overrides, then let explicit CLI flags win.

    ``to_argv`` turns the merged config dict into argv tokens (``config_to_run_argv`` or
    ``config_to_lifetime_argv``); ``argv`` of ``None`` means ``sys.argv[1:]``.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    config_path, overrides, rest = split_config_and_overrides(tokens)
    if config_path is None and not overrides:
        return parser.parse_args(tokens)
    config = apply_overrides(load_config(config_path), overrides)
    return parser.parse_args(to_argv(config) + rest)


def default_run_dir(prefix=""):
    """Default output directory of a run: ``runs/<prefix><UTC time>-<8 hex digits>``."""
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return Path("runs") / f"{prefix}{now}-{uuid4().hex[:8]}"


def _index_decode_steps(rows, source):
    indexed = {}
    for row in rows:
        step = int(row["step"])
        if step >= 0:
            if step in indexed:
                raise ValueError(f"Duplicate {source} step {step}")
            indexed[step] = row
    return indexed


def summarize_check(directory):
    """Compare rounds estimate (analysis_steps.csv) against event-level backend (steps.csv) in ``directory``."""
    directory = Path(directory)
    with (directory / "analysis_steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"step", "pages"} <= set(reader.fieldnames or ()):
            raise ValueError("analysis_steps.csv must contain step and pages")
        est_by_step = _index_decode_steps((row for row in reader if row.get("group", "1") == "1"), "rounds")
    if not any(int(row["pages"]) > 0 for row in est_by_step.values()):
        raise ValueError("No HBF read steps to compare in group 1 of the rounds analysis")
    with (directory / "steps.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        time_fields = fields & {"hbfsim_ns", "mqsim_ns"}
        if not {"step", "read_pages"} <= fields or len(time_fields) != 1:
            raise ValueError("steps.csv must contain step, read_pages, and exactly one backend timing column")
        ev_by_step = _index_decode_steps(reader, "backend")
    time_col = time_fields.pop()
    backend = time_col.removesuffix("_ns")
    for step, row in est_by_step.items():
        if int(row["pages"]) > 0 and step not in ev_by_step:
            raise ValueError(f"Missing backend read timing for step {step}")
    # A fence drains each sub-batch (est_batches_ns); HBFSim refill reads a layer continuously (est_ns).
    stats_path = directory / "statistics.json"
    submit = json.loads(stats_path.read_text()).get("submit", "fence") if (
        backend == "hbfsim" and stats_path.is_file()) else "fence"
    reference = "est_ns" if submit == "refill" else "est_batches_ns"
    comparisons = []
    for step, ev in ev_by_step.items():
        read_pages = int(ev["read_pages"])
        est_row = est_by_step.get(step)
        if est_row is None and read_pages:
            raise ValueError(f"Missing rounds analysis for backend step {step}")
        rounds_pages = int(est_row["pages"]) if est_row is not None else 0
        if read_pages != rounds_pages:
            raise ValueError(f"Step {step} read page count mismatch: rounds={rounds_pages}, {backend}={read_pages}")
        if not read_pages:
            continue
        ev_ns = float(ev[time_col])
        est_batches = float(est_row["est_batches_ns"]) if est_row.get("est_batches_ns") not in (None, "") else None
        est_ns = float(est_row["est_ns"]) if est_row.get("est_ns") not in (None, "") else None
        bound_ns = float(est_row["bound_ns"]) if est_row.get("bound_ns") not in (None, "") else None
        ref_ns = est_ns if reference == "est_ns" else est_batches
        rel_err = (ref_ns - ev_ns) / ev_ns if (ref_ns is not None and ev_ns > 0) else None
        comparisons.append({
            "step": step,
            "read_pages": read_pages,
            time_col: ev_ns,
            "est_batches_ns": est_batches,
            "est_ns": est_ns,
            "bound_ns": bound_ns,
            "rel_error": rel_err,
        })
    summary = {"directory": str(directory.resolve()), "steps": comparisons}
    if backend != "mqsim":
        summary["backend"] = backend
        summary["submit"] = submit
        summary["reference"] = reference
    (directory / "check.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
