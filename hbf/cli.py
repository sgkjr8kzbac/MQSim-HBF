"""Generate or import logical accesses, run MQSim, and report the results."""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .backends.mqsim.build import build
from .backends.rounds.analysis import GROUP_SENSES, HOST_ORDERS, READ_UNITS, Protocol, check_group, check_protocol
from .config_options import add_options, has_non_default, option_values
from .device.config import MAX_BATCH_PAGES, load, topology_name
from .frontend.kv.layouts import LAYOUTS
from .frontend.kv.tensors import Shape, default_tensors, parse_density, parse_tensors
from .frontend.weights import WeightOptions, validate_weight_options
from .snapshot import has_selection_realism, pipeline

# Keep the original imports available to Python callers.
from .snapshot import (
    ALLOCATION_NAMES as ALLOCATION_NAMES,
    analysis_report as analysis_report,
    fixed as fixed,
    protocol_report as protocol_report,
    request_bytes as request_bytes,
    subbatch_count as subbatch_count,
    timing_report as timing_report,
    write_check_report as write_check_report,
)


def build_run_parser(prog="python -m hbf run"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("config", nargs="?", type=Path,
                        help="optional TOML or JSON run config ([device], [trace], [kv], [placement], [backend], [ext.*])")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="override a config key, e.g. --set kv.format=kivi2 (repeatable)")
    parser.add_argument("--topology", default="ocp",
                        help="ocp (16 host channels, Figure 4; default), ocp-8ch (8 host channels, grade 1), "
                             "16x64, 64x16 or any <channels>x<chips per channel>")
    parser.add_argument("--layout", choices=LAYOUTS, default="layer_contiguous")
    parser.add_argument("--mode", default="dense")
    parser.add_argument("--layers", type=int, help="default 1, or the --model's layers")
    parser.add_argument("--heads", type=int, help="KV heads per request (default 8, or the --model's)")
    parser.add_argument("--head-dim", type=int, help="default 128, or the --model's")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--fraction", type=float, default=.1)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--unit", type=int, default=0)
    parser.add_argument("--hot-fraction", type=float, default=.5)
    parser.add_argument("--hot-units", type=int, default=1)
    parser.add_argument("--select-tokens", type=int, default=16,
                        help="uniform_tokens / channel_select: tokens per selected block (Quest's page; default 16)")
    parser.add_argument("--select-static", action="store_true",
                        help="keep the step-0 sparse selection across all steps (eviction state)")
    parser.add_argument("--reuse", type=float, default=0.0,
                        help="fraction in [0, 1] of selected blocks reused from the prior step via HBM cache")
    parser.add_argument("--query-groups", default="1",
                        help="GQA query heads sharing one KV head for sparse selection union (integer >= 1, "
                             "or 'auto' with --model; default 1)")
    parser.add_argument("--full-tensors",
                        help="comma-separated tensor names read over their whole window in sparse selection modes "
                             "(auto-populated for --format loki)")
    parser.add_argument("--density", default="1",
                        help="share of each HBF tensor's window tokens stored compacted (e.g. 0.25 or 1/4; "
                             "default 1, numpy analysis engine only)")
    parser.add_argument("--batch-pages", type=int, default=MAX_BATCH_PAGES,
                        help=f"maximum pages per sub-batch (1–{MAX_BATCH_PAGES})")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--access-csv", type=Path)
    parser.add_argument("--format", dest="kv_format",
                        help="named KV storage format NAME[:key=value,...]: bf16, fp8, int4, int2, kivi4, kivi2 "
                             "(group, residual, think, fused, pow2), think (ratio), quest (page), "
                             "mla, mla_fp8 (lora, rope, split, indexer, indexer_hbm, q_heads), "
                             "loki (rank), sparq (channels, groups, dual); see hbf/frontend/kv/formats.py "
                             "and hbf/ext/kv_terms/formats.py")
    parser.add_argument("--kv-spec", help="layer and head groups PRESET[:key=value,...]: hybrid, ssm, cla, yoco, duo, "
                        "pyramid (see hbf/ext/kv_terms/kvspec.py); generated modes dense, uniform_tokens, sink_recent only")
    parser.add_argument("--tensors", help="JSON list or file of stored tensor formats, "
                        'e.g. \'[{"name":"K","bits":2,"dims":128},{"name":"V","bits":16,"dims":128}]\'; '
                        "default BF16 K and V with head_dim channels")
    parser.add_argument("--aggregate-gb-s", type=int,
                        help="total NAND channel bandwidth in GB/s, split evenly over the channels "
                             "(default 1024, from SPLASH; OCP grades are 384, 1536 and 3072)")
    parser.add_argument("--plane-group", type=int, action="append", dest="plane_groups",
                        help="planes per lock-step group for the mechanism analysis; repeat to compare "
                             "(1 = independent planes, the default)")
    parser.add_argument("--prefill", action="store_true",
                        help="write every address of the layout (padding included) in order before the "
                             "reads, as the OCP spec requires (automatic for single-request multi-plane MQSim runs)")
    parser.add_argument("--plane-rule", choices=("independent",),
                        help="T-PLANE multi-plane rule; without it MQSim keeps its upstream same-page rule")
    parser.add_argument("--planes", type=int,
                        help="planes per MQSim die (with --topology Cx1 this gives the real die/plane hierarchy)")
    parser.add_argument("--read-plane-ns", type=int,
                        help="T-CMD: a read command for n planes costs the single-plane command plus (n-1) "
                             "times this step, instead of ONFI's 6*t_WC + t_DBSY per extra plane")
    parser.add_argument("--cache-read", action="store_true",
                        help="T-CACHE: a die senses the next read while at most one earlier batch waits "
                             "for transfer (buffers are accounted per die; the OCP spec has two per bank)")
    parser.add_argument("--coalesce-ns", type=int,
                        help="T-CMD: hold newly received transactions this long before dispatching, so that "
                             "a batch leaves as full multi-plane commands")
    parser.add_argument("--mocs", type=int,
                        help="analysis: outstanding commands per host channel (OCP MOCS: 1 or 256-16384, power "
                             "of two); enables the protocol-limited rounds. Any protocol flag enables them; "
                             "without --mocs there is no credit limit")
    parser.add_argument("--read-burst", action="store_true",
                        help="analysis: the product supports burst reads (one command per contiguous run)")
    parser.add_argument("--read-unit", choices=READ_UNITS, default="page",
                        help="rounds and HBFSim: read whole pages or only the 64 B units with wanted tokens")
    parser.add_argument("--host-order", choices=HOST_ORDERS, default="fcfs",
                        help="analysis: fcfs queues a page's commands together (they hold credits during the "
                             "sense); trigger sends one 64 B read first and the rest as cache hits")
    parser.add_argument("--group-sense", choices=GROUP_SENSES, default="arrived",
                        help="analysis, lock-step groups: arrived senses only pages whose commands arrived; "
                             "whole senses the group's offset at the first command (an assumption)")
    parser.add_argument("--ucie-grade", type=int, choices=(1, 2, 3),
                        help="analysis: bound rounds by the host link (48/94/188 GB/s per channel)")
    parser.add_argument("--backend", choices=("rounds", "mqsim", "hbfsim"), default=None,
                        help="execution backend: rounds (analytic only), mqsim (default), or hbfsim "
                             "(raw-physical C++ event simulator); config key [backend] name")
    parser.add_argument("--analysis-only", action="store_true",
                        help="alias for --backend rounds: write the mechanism analysis without running "
                             "an event-level simulator")
    parser.add_argument("--hbfsim-die-blocking", action=argparse.BooleanOptionalAction, default=None,
                        help="HBFSim only: enable/disable die-level program/erase blocking "
                             "(0001-die-blocking patch; default on)")
    parser.add_argument("--hbfsim-event-timing", action="store_true",
                        help="HBFSim only: stream reads on all HBF stacks and use event latency for system TPOT")
    parser.add_argument("--hbfsim-speed-grade", type=int, choices=(1, 2, 3),
                        help="HBFSim only: UCIe speed grade (default 1 with up to eight host channels, else 2), "
                             "independent of NAND channel bandwidth")
    parser.add_argument("--hbfsim-submit", choices=("refill", "fence"), default=None,
                        help="HBFSim only: host read submission. refill (default) keeps a page window in flight "
                             "and tops it up as reads complete; fence issues each --batch-pages sub-batch and "
                             "waits for all of it, as MQSim does")
    parser.add_argument("--hbfsim-inflight-pages", type=int,
                        help="HBFSim refill only: reads in flight (default two per plane on every stack, the "
                             "two cache buffers per bank of OCP section 5.3.1)")
    parser.add_argument("--hbfsim-refill-pages", type=int,
                        help="HBFSim refill only: completed reads that trigger a top-up (default 1/8 of the window)")
    parser.add_argument("--output", type=Path)
    device = parser.add_argument_group("device parameters (defaults from hbf/configs/parameters.json; the OCP "
                                       "spec leaves them product specific)")
    device.add_argument("--read-ns", type=int, help="page sense time tR (default 4096, from SPLASH)")
    device.add_argument("--program-ns", type=int, help="page program time (default 100000)")
    device.add_argument("--erase-ns", type=int, help="block erase time (default 1000000)")
    device.add_argument("--pages-per-block", type=int, help="pages per erase block (default 256)")
    device.add_argument("--blocks-per-plane", type=int, help="blocks per plane (default 512)")
    system = parser.add_argument_group("system model (decode TPOT; needs --model)")
    system.add_argument("--model", help="model preset (hbf/configs/models.json) or JSON; sets --layers, --heads "
                                        "and --head-dim unless they are given")
    system.add_argument("--gpu", help="GPU preset (hbf/ext/system/gpus.json) or JSON (default b200)")
    system.add_argument("--batch", type=int, default=1,
                        help="decode batch B: the analysed storage holds ceil(B / stacks) requests per stack, "
                             "placed layer-major as extra KV heads (an emulation of a batch)")
    system.add_argument("--stacks", type=int, default=1, help="HBF stacks sharing the batch (default 1)")
    system.add_argument("--selection", choices=("auto", "static", "dynamic"), default="auto",
                        help="whether the pages a layer reads are known before its query (static: dense, "
                             "sink_recent) or not (dynamic: uniform_* selections, imported traces); dynamic "
                             "prefetch requires an explicit --kv-release assumption")
    add_options(system, WeightOptions)
    from .registry import REGISTRY
    sys_ev = REGISTRY.get_evaluator("system")
    if sys_ev is not None:
        add_options(system, sys_ev.SystemOptions)
    parser.add_argument("--hbf-write", action="store_true",
                        help="enable MQSim HBF write patches (T-HBFW1..T-HBFW4: static write, page-0 auto-erase, "
                             "GC disabled, per-block counts)")
    parser.add_argument("--write-order", choices=("read_first", "fifo"),
                        help="HBF write/read chip service order under T-HBFW2 (read_first default, or fifo)")
    batch = parser.add_argument_group("request placement (multi-request KV placement)")
    from .frontend.kv.placement import BatchSpec
    add_options(batch, BatchSpec)
    batch.add_argument("--contexts", help="prompt tokens of each request of a stack, comma separated "
                                          "(default: --context for every request)")
    batch.add_argument("--generated", default="0",
                       help="tokens generated so far by each request (one value or a comma separated list); "
                            "full pages are flushed to HBF, the partial page stays in HBM")
    batch.add_argument("--check-writes", action="store_true",
                       help="check the batch's write history against the per-block write order of OCP section "
                            "5.4.1 and report skips, overlaps and erases of live blocks")
    return parser


def batch_spec(args, per_stack, *, default_alloc=None):
    """The BatchSpec of the placement flags, or None for phase A's plain --batch emulation."""
    from .frontend.kv.placement import BatchRequest, BatchSpec

    def values(text, name):
        try:
            items = [int(item) for item in str(text).split(",")]
        except ValueError:
            raise ValueError(f"--{name} needs integers") from None
        if len(items) == 1:
            items *= per_stack
        if len(items) != per_stack:
            raise ValueError(f"--{name} lists {len(items)} values for {per_stack} requests per stack")
        return items
    alloc = args.alloc if args.alloc is not None else default_alloc
    if alloc != "vllm_pool" and (args.block_tokens is not None or args.free_order != "fresh"):
        raise ValueError("--block-tokens and --free-order apply to --alloc vllm_pool")
    prompts = values(args.contexts, "contexts") if args.contexts is not None else [args.context] * per_stack
    generated = values(args.generated, "generated")
    if min(prompts) <= 0:
        raise ValueError("A batch needs requests with a positive prompt")
    requires_placement = (len(set(prompts)) > 1 or any(generated) or args.partition != "none"
                          or args.frontiers != "single" or args.prefix_tokens != 0 or args.check_writes)
    if alloc is None and not requires_placement:
        return None, max(prompts)
    options = option_values(args, BatchSpec) | {"allocation": alloc or "packed", "intra": args.layout}
    spec = BatchSpec(tuple(BatchRequest(p, g) for p, g in zip(prompts, generated)), **options)
    return spec, max(prompts)


def _resolve_kv_format(args, model, head_dim):
    """The ``--format`` KV storage format, or None for plain BF16 K/V (MLA models always get one)."""
    from .frontend.kv.formats import parse_format
    from .registry import REGISTRY
    if model is not None and args.tensors is None and (args.kv_format is not None or model.attention == "mla"):
        kvspec_hook = REGISTRY.get_hook("kvspec", required=(model.attention == "mla"))
        if kvspec_hook is not None:
            return kvspec_hook.resolve_format(model, args.kv_format)
        return parse_format(args.kv_format, head_dim, model.q_heads // model.kv_heads)
    if args.kv_format is not None:
        return parse_format(args.kv_format, head_dim)
    return None


def _resolve_query_groups(args, model):
    """``--query-groups``: a positive integer, or ``auto`` (the model's query heads per KV head)."""
    if str(args.query_groups) == "auto":
        if model is None:
            raise ValueError("--query-groups auto needs --model")
        return model.q_heads // model.kv_heads
    try:
        query_groups = int(args.query_groups)
    except ValueError:
        raise ValueError("--query-groups must be a positive integer or 'auto'") from None
    if query_groups < 1:
        raise ValueError("--query-groups must be a positive integer or 'auto'")
    return query_groups


def resolve_backend(args, *, check_mode=False):
    """Resolve effective backend ('rounds', 'mqsim', or 'hbfsim') and check flag consistency."""
    explicit = getattr(args, "backend", None)
    analysis_only = bool(getattr(args, "analysis_only", False))
    if analysis_only and explicit not in (None, "rounds"):
        raise ValueError(f"--analysis-only is an alias for --backend rounds and cannot be combined with --backend {explicit}")
    backend = "rounds" if analysis_only else (explicit or "mqsim")
    if check_mode and backend == "rounds":
        raise ValueError("hbf check runs an event-level backend (mqsim or hbfsim) against rounds; "
                         "do not pass --analysis-only or --backend rounds")
    if getattr(args, "hbfsim_die_blocking", None) is not None and backend != "hbfsim":
        raise ValueError("--hbfsim-die-blocking / --no-hbfsim-die-blocking applies only to --backend hbfsim")
    if (getattr(args, "hbfsim_event_timing", False) or getattr(args, "hbfsim_speed_grade", None) is not None
        ) and backend != "hbfsim":
        raise ValueError("--hbfsim-event-timing and --hbfsim-speed-grade require --backend hbfsim")
    submit_flags = [getattr(args, name, None) for name in
                    ("hbfsim_submit", "hbfsim_inflight_pages", "hbfsim_refill_pages")]
    if any(flag is not None for flag in submit_flags) and backend != "hbfsim":
        raise ValueError("--hbfsim-submit, --hbfsim-inflight-pages and --hbfsim-refill-pages require --backend hbfsim")
    if getattr(args, "hbfsim_submit", None) == "fence" and any(flag is not None for flag in submit_flags[1:]):
        raise ValueError("--hbfsim-inflight-pages and --hbfsim-refill-pages apply only to --hbfsim-submit refill")
    return backend


def configure(args):
    """Pipeline arguments from parsed command-line arguments (raises ValueError on bad input)."""
    backend = resolve_backend(args)
    native = args.hbfsim_event_timing
    device_flags = {"aggregate_gb_s": args.aggregate_gb_s, "planes": args.planes, "plane_rule": args.plane_rule,
             "coalesce_ns": args.coalesce_ns, "read_plane_ns": args.read_plane_ns,
             "cache_read": args.cache_read or None, "read_ns": args.read_ns, "program_ns": args.program_ns,
             "erase_ns": args.erase_ns, "pages_per_block": args.pages_per_block,
             "blocks_per_plane": args.blocks_per_plane}
    # Only flags given on the command line override the topology's own settings (e.g. ocp).
    cfg = load(args.topology, batch_pages=args.batch_pages,
               **{key: value for key, value in device_flags.items() if value is not None})
    if native:
        if args.model is None:
            raise ValueError("--hbfsim-event-timing requires --model")
        if args.prefill or args.hbf_write or args.check_writes or args.write_order is not None:
            raise ValueError("--hbfsim-event-timing currently supports read-only decode traces")
        cfg = replace(cfg, stacks=args.stacks, stack_interleave="page")
    if backend == "hbfsim":
        from .backends.hbfsim.run import validate_hbfsim_options
        validate_hbfsim_options(
            cfg,
            cache_read=bool(args.cache_read),
            read_plane_ns=args.read_plane_ns,
            coalesce_ns=args.coalesce_ns,
            plane_rule=args.plane_rule,
            hbf_write=bool(args.hbf_write),
            physical=bool(args.physical),
        )
    model = None
    if args.model is not None:
        from .models import load_model
        model = load_model(args.model)
    def given(value, from_model, default):
        return value if value is not None else from_model if model else default
    layers = given(args.layers, model and model.layers, 1)
    heads = given(args.heads, model and model.kv_heads, 8)
    head_dim = given(args.head_dim, model and model.head_dim, 128)
    if args.kv_format is not None and args.tensors is not None:
        raise ValueError("--format and --tensors are mutually exclusive")
    from .registry import REGISTRY, ensure_loaded
    ensure_loaded()
    if args.mode not in REGISTRY.modes:
        raise REGISTRY.missing_error("mode", args.mode)
    kv_format = _resolve_kv_format(args, model, head_dim)
    tensors = kv_format.tensors if kv_format else parse_tensors(args.tensors)
    density = parse_density(args.density)
    if density != 1:
        REGISTRY.get_hook("selection_k5", required=True)
        base_tensors = tensors if tensors is not None else default_tensors(Shape(layers, heads, head_dim, args.context))
        tensors = tuple(replace(spec, density=density) if spec.tier == "hbf" else spec for spec in base_tensors)
    if not 0 <= args.reuse <= 1:
        raise ValueError("--reuse must be in [0, 1]")
    query_groups = _resolve_query_groups(args, model)
    if (args.access_csv is None and (args.select_static or args.reuse or query_groups != 1)
            and args.mode not in ("uniform_tokens", "uniform_pages", "channel_select")):
        raise ValueError("--select-static, --reuse and --query-groups apply to uniform_tokens, uniform_pages and channel_select only")
    if type(args.batch) is not int or args.batch < 1 or type(args.stacks) is not int or args.stacks < 1:
        raise ValueError("--batch and --stacks must be positive")
    analysis_batch = args.batch if native else -(-args.batch // args.stacks)
    for group in args.plane_groups or (1,):
        check_group(cfg, group)
    protocol = None
    if (args.mocs is not None or args.read_burst or args.read_unit != "page" or args.host_order != "fcfs"
            or args.ucie_grade is not None or args.group_sense != "arrived"):
        protocol = Protocol(args.mocs, args.read_burst, args.read_unit,
                            args.host_order, args.ucie_grade, args.group_sense)
        check_protocol(cfg, protocol)
    shape = Shape(layers, heads * analysis_batch, head_dim, args.context)
    generation = {key: getattr(args, key) for key in (
        "steps", "seed", "fraction", "count", "unit", "hot_fraction", "hot_units", "select_tokens"
    )}
    if args.select_static:
        generation["select_static"] = True
    if args.reuse:
        generation["reuse"] = args.reuse
    if query_groups != 1:
        generation["query_groups"] = query_groups
    full_tensors = [name.strip() for name in args.full_tensors.split(",") if name.strip()] if args.full_tensors else []
    if full_tensors:
        generation["full_tensors"] = full_tensors
    k5_hook = REGISTRY.get_hook("selection_k5")
    if k5_hook is not None:
        k5_hook.enrich_generation(kv_format, args.mode, generation)
    elif args.select_static or args.reuse or query_groups != 1 or full_tensors:
        REGISTRY.get_hook("selection_k5", required=True)
    validate_weight_options(
        args.weights,
        weight_hbf_frac=args.weight_hbf_frac,
        weight_hbf_layers=args.weight_hbf_layers,
    )
    if args.weights != "hbm" and model is None:
        raise ValueError(f"--weights {args.weights} requires --model")
    sys_ev = REGISTRY.get_evaluator("system")
    explicit_sys = (
        args.gpu is not None or args.selection != "auto"
        or (sys_ev is not None and has_non_default(args, sys_ev.SystemOptions))
    )
    if model is None and explicit_sys:
        raise ValueError("system options (--gpu, --overlap, --kv-consume, --selection, --timing, --attach, ...) need --model")
    system = None
    if model is not None:
        if (layers, heads, head_dim) != (model.layers, model.kv_heads, model.head_dim):
            raise ValueError(f"--model {model.name} has {model.layers} layers, {model.kv_heads} KV heads and "
                             f"head_dim {model.head_dim}; do not override them")
        ev = REGISTRY.get_evaluator("system", required=explicit_sys)
        if ev is not None:
            selection = args.selection
            if selection == "auto":
                selection = ("static" if args.access_csv is None
                             and (args.mode in ("dense", "sink_recent") or args.select_static) else "dynamic")
            sys_vals = option_values(args, ev.SystemOptions) | option_values(args, WeightOptions)
            options = ev.SystemOptions(**sys_vals)
            if options.mode == "prefetch" and options.kv_release == "auto" and selection != "static":
                raise ValueError("Prefetching the next layer's KV needs a static selection or an explicit "
                                 "--kv-release assumption")
            if 1 not in (args.plane_groups or (1,)):
                raise ValueError("The system model needs plane group 1 (independent planes) in --plane-group")
            gpu_spec = ev.load_gpu(args.gpu or "b200")
            ev.resolve_packaging(gpu_spec, options, args.stacks)
            system = {"model": model, "gpu": gpu_spec, "options": options, "batch": args.batch,
                      "stacks": args.stacks, "analysis_batch": analysis_batch, "selection": selection,
                      "kv_format": kv_format, "heads": heads}
    if tensors is not None and any(spec.density != 1 for spec in tensors):
        if args.prefill or backend != "rounds" or args.mode == "write_then_read" or args.check_writes:
            raise ValueError("Tensor density < 1 requires --analysis-only with no writes or --check-writes")
    requests = (analysis_batch, heads)
    not_placeable = (
        args.access_csv is not None or args.prefill
        or args.mode not in ("dense", "uniform_tokens", "sink_recent")
        or has_selection_realism(generation, args.mode) or density != 1
    )
    is_multi_or_placement = (
        analysis_batch > 1 or args.contexts is not None or str(args.generated) != "0"
        or args.partition != "none" or args.frontiers != "single"
        or args.prefix_tokens > 0 or args.check_writes
    )
    default_alloc = "packed" if (is_multi_or_placement and not not_placeable and not native) else None
    spec, context = batch_spec(args, analysis_batch, default_alloc=default_alloc)
    if context != shape.context:  # --contexts sets the stored context (equal prompts keep phase A's path)
        shape = Shape(shape.layers, shape.kv_heads, shape.head_dim, context)
    kv_spec = None
    if args.kv_spec is not None or (model is not None and model.layer_pattern):
        kvspec_hook = REGISTRY.get_hook("kvspec", required=True)
        if (args.access_csv is not None or args.mode not in kvspec_hook.GROUP_MODES
                or args.layout not in ("layer_contiguous", "striped_contiguous")):
            raise ValueError("--kv-spec (or a hybrid/SSM model) works with generated modes dense, uniform_tokens and "
                             "sink_recent, the layer_contiguous or striped_contiguous layout, and without --access-csv")
        if args.kv_spec is not None:
            kv_spec = kvspec_hook.parse_kvspec(args.kv_spec, layers, heads, shape.context)
        elif args.tensors is not None:
            kv_spec = kvspec_hook.from_model(model, tensors=tensors)
        else:
            kv_spec = kvspec_hook.from_model(model, kv_format or "bf16")
    if spec is not None:
        if args.access_csv is not None or args.prefill:
            raise ValueError("Request placement (--alloc, --contexts, --generated, --frontiers, --prefix-tokens, "
                             "--check-writes) uses generated accesses and cannot be combined with --access-csv or --prefill")
        requests = replace(spec, kv_spec=kv_spec) if kv_spec is not None else spec
    if native and (spec is not None or args.contexts is not None or kv_spec is not None):
        raise ValueError("--hbfsim-event-timing currently requires a uniform static KV layout")
    die_blocking = getattr(args, "hbfsim_die_blocking", None)
    return {"cfg": cfg, "shape": shape, "layout_name": args.layout, "mode": args.mode, "generation": generation,
            "input_csv": args.access_csv, "physical": args.physical, "tensors": tensors,
            "plane_groups": tuple(args.plane_groups or (1,)), "prefill_layout": True if args.prefill else None,
            "protocol": protocol, "system": system, "kv_format": kv_format,
            "requests": requests, "check_writes": args.check_writes, "kv_spec": kv_spec,
            "hbf_write": args.hbf_write, "write_order": args.write_order,
            "weights": args.weights, "weight_hbf_frac": args.weight_hbf_frac,
            "weight_hbf_layers": args.weight_hbf_layers, "model": model, "stacks": args.stacks,
            "backend": backend, "topology": args.topology, "batch": args.batch, "kv_format_arg": args.kv_format,
            "kv_spec_arg": args.kv_spec, "density_arg": args.density,
            "hbfsim_die_blocking": True if die_blocking is None else bool(die_blocking),
            "hbfsim_event_timing": native, "hbfsim_speed_grade": args.hbfsim_speed_grade,
            "hbfsim_submit": args.hbfsim_submit or "refill", "hbfsim_inflight_pages": args.hbfsim_inflight_pages,
            "hbfsim_refill_pages": args.hbfsim_refill_pages}


SUBCOMMANDS = ("run", "sweep", "lifetime", "check", "system", "interference")


def build_parser():
    """Top-level ``python -m hbf`` parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m hbf",
        description="HBF KV-cache page-level simulator, rounds model, and lifetime toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="run frontend + backend (rounds, MQSim, or HBFSim) from a config file and/or flags")
    sub.add_parser("sweep", help="run a Cartesian parameter sweep over a JSON grid")
    sub.add_parser("lifetime", help="run closed-form or event-simulated HBF endurance analysis")
    sub.add_parser("check", help="spot-check the rounds estimate against MQSim or HBFSim on the same address trace")
    sub.add_parser("system", help="re-evaluate decode TPOT on an existing run directory")
    sub.add_parser("interference", help="re-time an existing run with write/erase interference")
    return parser


def _main_run(argv, *, force_mqsim=False):
    from .run import config_to_run_argv, default_run_dir, parse_config_and_flags, summarize_check
    prog = "python -m hbf check" if force_mqsim else "python -m hbf run"
    parser = build_run_parser(prog=prog)
    try:
        args = parse_config_and_flags(parser, argv, config_to_run_argv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        backend = resolve_backend(args, check_mode=force_mqsim)
        run = configure(args)
        if force_mqsim and 1 not in run["plane_groups"]:
            raise ValueError("hbf check needs --plane-group 1 in its rounds analysis")
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    directory = args.output or default_run_dir("check-" if force_mqsim else "")
    if backend == "rounds":
        binary = None
    elif backend == "hbfsim":
        from .backends.hbfsim.build import build as build_hbfsim
        binary = build_hbfsim(target="hbfsim")
    else:
        binary = build()
    try:
        pipeline(directory=directory, binary=binary, **run)
    except ValueError as error:
        parser.error(str(error))
    if force_mqsim:
        try:
            summary = summarize_check(directory)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        time_col = "hbfsim_ns" if summary.get("backend") == "hbfsim" else "mqsim_ns"
        label = "hbfsim" if time_col == "hbfsim_ns" else "mqsim"
        reference = summary.get("reference", "est_batches_ns")
        for row in summary["steps"]:
            err = "n/a" if row["rel_error"] is None else f"{row['rel_error'] * 100:+.2f}%"
            print(f"step {row['step']}: {label}={row[time_col]:.0f} ns  "
                  f"{reference.removesuffix('_ns')}={row[reference]} ns  err={err}")
    print(directory.resolve())
    return directory


def main(argv=None):
    from .registry import ensure_loaded
    ensure_loaded()
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0] in ("-h", "--help"):
        build_parser().parse_args(tokens)
        return
    command, rest = tokens[0], tokens[1:]
    if command == "run":
        return _main_run(rest, force_mqsim=False)
    if command == "check":
        return _main_run(rest, force_mqsim=True)
    if command == "sweep":
        from .sweep import main as sweep_main
        return sweep_main(rest)
    if command == "lifetime":
        from .lifetime.cli import main as lifetime_main
        return lifetime_main(rest)
    if command == "system":
        from .registry import REGISTRY
        try:
            ev = REGISTRY.get_evaluator("system", required=True)
        except ValueError as error:
            build_parser().error(str(error))
        return ev.main(rest)
    if command == "interference":
        from .lifetime.interference import main as interference_main
        return interference_main(rest)
    build_parser().error(f"invalid choice: {command!r} (choose from {', '.join(repr(c) for c in SUBCOMMANDS)})")


def console_main():
    """Run the CLI without passing result objects to sys.exit."""
    main()


if __name__ == "__main__":
    console_main()
