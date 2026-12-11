"""Execute a snapshot of HBF accesses and write its device and system results."""
import json
import sys
from dataclasses import asdict, replace

from .backends.mqsim.run import simulate
from .backends.mqsim.schedule import batches_from_trace, unwritten_reads
from .backends.rounds.analysis import analyze_trace
from .device.config import topology_name
from .frontend.addrtrace import AddressTrace, TraceValidator, iter_trace, write_trace
from .frontend.kv.layouts import LAYOUTS
from .frontend.kv.tensors import Shape, default_tensors, tensors_meta
from .frontend.trace.synthetic import generate
from .frontend.trace.tokens import read_access, write_access
from .frontend.weights import WeightOptions, attach_read_weights, attach_weights, validate_weight_options
from .util import dump, write_table


def fixed(value, digits):
    """A number with ``digits`` decimals, or a dash when there is none (a step without HBF pages)."""
    return "—" if value is None else f"{value:.{digits}f}"


def protocol_report(step_rows, protocol):
    report = ["## 协议约束（每主机通道命令额度）", "",
              f"MOCS = {protocol.mocs or '不限'}，读突发：{'支持' if protocol.read_burst else '不支持（每条读 64 B）'}，"
              f"读取单位：{'整页' if protocol.read_unit == 'page' else '只读需要的 64 B 段'}，"
              f"主机发送顺序：{'整页命令一起排队（fcfs）' if protocol.host_order == 'fcfs' else '先发一条触发感测（trigger）'}，"
              f"链路档位：{protocol.ucie_grade or '不计'}，"
              f"联动组感测：{'只感测命令已到的页（arrived）' if protocol.group_sense == 'arrived' else '一次感测整组（whole）'}。", "",
              "| 并行组 | Step | 读命令 | 只受额度限制的轮数 | 只受链路限制的轮数 | 全部约束下的轮数 | 利用率 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in step_rows:
        report.append(f"| {row['group']} | {row['step']} | {row['commands']} | {row['credit_rounds']} | "
                      f"{row['link_rounds']} | {row['protocol_rounds']} | {fixed(row['protocol_utilization'], 3)} |")
    return report


def timing_report(cfg, step_rows, plane_groups=(1,), protocol=None):
    from .backends.rounds.timing import HBF_COMMAND_MODEL, hbf_command_model
    report = ["## 读时间估计", "",
              f"tR = {cfg.read_ns} ns，每页传输 {cfg.transfer_ns} ns。理想下界：有效轮数 × tR、最忙核心通道的传输、"
              "最忙主机链路三者取大，不计命令开销，感测与传输完全重叠。估算：按核心通道逐轮累加命令、感测、R/B 和"
              "传输（含 cache read 的重叠），整层作为一次突发；按子批相加的估算与 MQSim 的运行方式对应。"]
    if cfg.chip_as_plane:
        report.append("chip 当 plane 的拓扑每页一条命令，没有估算，只给理想下界。")
    elif not hbf_command_model(cfg):
        report.append(f"注意：估算只在 HBF 命令模型（`{HBF_COMMAND_MODEL}`）、tR = 4,096 ns 下与 MQSim 校准过，"
                      "当前配置下未经验证。")
    if not cfg.chip_as_plane:
        per_die = cfg.planes
        if any(1 < group < per_die for group in plane_groups):
            report.append("联动组小于一个 die 时的估算仅提供分析结果。")
        if protocol is not None:
            report.append("协议约束（额度、链路）只按轮数拉长估算，没有 MQSim 对照（MQSim 没有 MOCS），"
                          "轮数只与 HBF-EventLab 的波次核对过。")
    report += ["", "| 并行组 | Step | 理想下界 ns | 估算 ns | 按子批估算 ns | 均衡部分 ns | 不均衡 ns | 协议 ns | 核心通道 ns | "
               "开销 ns | 单块最多读次数 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in step_rows:
        cells = [row[key] for key in ("group", "step", "bound_ns", "est_ns", "est_batches_ns", "t_balanced_ns",
                                      "t_imbalance_ns", "t_protocol_ns", "t_channel_ns", "t_overhead_ns",
                                      "max_block_reads")]
        report.append("| " + " | ".join("—" if cell is None else str(cell) for cell in cells) + " |")
    return report


ALLOCATION_NAMES = {"dedicated": "每个请求独占整段",
                    "packed": "全局写前沿顺序追加", "vllm_pool": "vLLM 式块池"}


def write_check_report(cfg, spec, check):
    kinds = check["kinds"]
    report = ["## 写入顺序检查", "",
              f"分配方式：{ALLOCATION_NAMES[spec.allocation]}（`{spec.allocation}`，分区 `{spec.partition}`），"
              f"{len(spec.requests)} 个请求，提示 token {', '.join(str(r.prompt) for r in spec.requests)}，"
              f"已生成 {', '.join(str(r.generated) for r in spec.requests)}。按快照的写入历史（prefill 整段写入，"
              "生成的 token 满一页时写入），逐块核对 OCP 规范 §5.4.1：块内从第 0 页起按页顺序写、不得跳页；"
              "写第 0 页会自动擦除整块。每块 "
              f"{cfg.pages_per_block} 页（假设）。", "",
              "| 写入页 | 其中 prefill | 填充页 | decode 写回 | 涉及块 | 跳页 | 回退写 | 重复写 | 擦除仍有数据的块 | 合法 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
              f"| {check['writes']} | {kinds['prefill']} | {kinds['padding']} | {kinds['decode']} | {check['blocks']} | "
              f"{check['skips']} | {check['backward']} | {check['overwrites']} | {check['live_erases']} | "
              f"{'是' if check['legal'] else '否'} |", "",
              "跳页和回退写（写块内比已写最高页更低、本周期未写过的页）都是规范 §11.5.2.6 的写顺序错误；重复写是同一页"
              "写两次（§11.5.2.2）；写第 0 页会自动擦除整块，块中已有的数据随之丢失。快照中的数据都仍在使用。"
              "按层优先预留的历史不含布局的填充页；一次按地址顺序写入整个区间（第 2 阶段 A 的 --prefill）时是合法的。"]
    return report


def analysis_report(layer_rows, step_rows):
    report = ["## 机制分析", "",
              "| 并行组 | Step | 层数 | 读页 | 轮数 | 子批轮数 | 最少轮数 | 核心通道下界轮数 | plane 利用率 | 均衡损失 | 感测放大 | 读放大 | 传输放大 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    amplification = {}
    for row in layer_rows:
        key = row["group"], row["step"]
        page, useful, burst = amplification.get(key, (0, 0, 0))
        amplification[key] = page + row["page_bytes"], useful + row["useful_bytes"], burst + row["burst_bytes"]
    for row in step_rows:
        page, useful, burst = amplification[row["group"], row["step"]]
        report.append(
            f"| {row['group']} | {row['step']} | {row['layers']} | {row['pages']} | {row['rounds']} | "
            f"{row['batch_rounds']} | "
            f"{row['min_rounds']} | {row['channel_rounds']} | {fixed(row['utilization'], 3)} | "
            f"{fixed(row['balance_loss'], 2)} | {fixed(row['sense_amplification'], 2)} | "
            f"{fixed(page / useful if useful else None, 2)} | {fixed(burst / useful if useful else None, 2)} |")
    return report


def request_bytes(cfg, layout, heads, contexts=None):
    """Stored KV of one request (all tiers; HBF tensors page-granular) and its HBM-tier part, averaged
    over ``contexts`` (per-request contexts of a placed batch; default the layout's context)."""
    totals, hbm_totals = [], []
    for context in contexts or [layout.shape.context]:
        stored = {}
        for spec in layout.all_tensors:
            try:
                stored[spec.name] = spec.stored_tokens(context)
            except ValueError:  # empty window at this context
                stored[spec.name] = 0
        per_head = sum(-(-stored[spec.name] // tokens) * cfg.page_bytes
                       for spec, tokens in zip(layout.tensors, layout.tokens_per_page))
        hbm = sum(stored[spec.name] * spec.token_bytes for spec in layout.hbm_tensors)
        totals.append(per_head + hbm)
        hbm_totals.append(hbm)
    scale = layout.shape.layers * heads
    return {"kv_bytes_per_request": round(sum(totals) / len(totals) * scale),
            "hbm_tier_bytes_per_request": round(sum(hbm_totals) / len(hbm_totals) * scale)}


def subbatch_count(layer_rows, plane_groups):
    """Sub-batches of a run without a schedule (no writes): the read sub-batches of every layer."""
    return sum(row["subbatches"] for row in layer_rows if row["group"] == plane_groups[0])


def has_selection_realism(generation, mode):
    """Whether the generator adds K5 selection realism (static or reused selection, query groups, full
    tensors, channel selection), which grouped KV specs and request placement do not support yet."""
    return bool(generation.get("select_static") or generation.get("reuse", 0)
                or generation.get("query_groups", 1) != 1 or generation.get("full_tensors")
                or generation.get("channels") is not None or generation.get("channel_groups")
                or mode == "channel_select")


def _layout_and_accesses(cfg, shape, layout_name, mode, generation, input_csv, tensors, requests, kv_spec,
                         kvspec_hook):
    """The run's KV layout and logical accesses: a placed batch (``BatchSpec``), layer and head groups
    (``kv_spec``, hbf.ext.kv_terms), or a plain layout with generated or imported accesses."""
    from .frontend.kv.placement import BatchSpec, PageTableLayout, generate_batch
    grouped_keys = ("steps", "seed", "fraction", "count", "select_tokens")
    if isinstance(requests, BatchSpec):
        per_request = Shape(shape.layers, shape.kv_heads // len(requests.requests), shape.head_dim, shape.context)
        batch_req = replace(requests, kv_spec=kv_spec) if kv_spec is not None and requests.kv_spec is None else requests
        layout = PageTableLayout(cfg, per_request, batch_req, tensors=tensors)
        return layout, list(generate_batch(cfg, layout, mode, **{key: generation[key] for key in grouped_keys}))
    if kv_spec is not None:
        layout = kvspec_hook.GroupedLayout(cfg, shape, kv_spec, tensors or default_tensors(shape),
                                           requests=requests[0] if isinstance(requests, tuple) else 1,
                                           intra="striped" if layout_name == "striped_contiguous" else "contiguous")
        return layout, list(generate(cfg, layout, mode, **{key: generation[key] for key in grouped_keys}))
    layout = LAYOUTS[layout_name](cfg, shape, tensors=tensors)
    return layout, list(generate(cfg, layout, mode, **generation) if input_csv is None else read_access(input_csv))


def pipeline(cfg, shape, layout_name, directory, binary, *, mode="dense", generation=None,
             input_csv=None, physical=False, tensors=None, plane_groups=(1,), prefill_layout=None,
             protocol=None, system=None, kv_format=None, requests=None, check_writes=False, kv_spec=None,
             skip_trace_files=False, hbf_write=False, write_order=None,
             weights="hbm", weight_hbf_frac=None, weight_hbf_layers=None, model=None, stacks=1,
             backend=None, hbfsim_die_blocking=True, hbfsim_event_timing=False, hbfsim_speed_grade=None,
             hbfsim_submit="refill", hbfsim_inflight_pages=None, hbfsim_refill_pages=None,
             topology=None, batch=None, kv_format_arg=None, kv_spec_arg=None, density_arg=None):
    """Schedule the accesses, write the mechanism analysis (with read-time estimates), and run
    MQSim or HBFSim unless running rounds-only (``backend='rounds'`` or ``binary is None``).

    Single-request multi-plane MQSim runs without an imported trace auto-prefill the layout when
    ``prefill_layout`` is ``None`` (the default). ``requests`` is (requests per stack, KV heads per
    request) of a ``--batch`` emulation: an imported trace must use every request's heads.
    """
    effective_backend = backend if backend is not None else ("rounds" if binary is None else "mqsim")
    if effective_backend not in ("rounds", "mqsim", "hbfsim"):
        raise ValueError(f"Unknown backend {effective_backend!r}: choose 'rounds', 'mqsim', or 'hbfsim'")
    is_mqsim = effective_backend == "mqsim"
    is_hbfsim = effective_backend == "hbfsim"
    if hbfsim_event_timing and (not is_hbfsim or system is None or cfg.stacks != system["stacks"]
                                or system["analysis_batch"] != system["batch"]):
        raise ValueError("HBFSim event timing requires a system model and an address trace for all stacks")
    if is_hbfsim:
        from .backends.hbfsim.run import validate_hbfsim_options
        hbfsim_geom = validate_hbfsim_options(cfg, hbf_write=bool(hbf_write), physical=bool(physical))
        if hbfsim_speed_grade is not None:
            from .backends.hbfsim.convert import hbfsim_geometry
            hbfsim_geom = hbfsim_geometry(cfg, speed_grade=hbfsim_speed_grade)
        if hbfsim_event_timing or hbfsim_speed_grade is not None:
            from .backends.hbfsim.convert import SPEED_GRADES
            grade = hbfsim_geom.speed_grade
            max_channels = SPEED_GRADES[grade]["max_channels"]
            if hbfsim_geom.channels_per_stack > max_channels:
                raise ValueError(f"HBFSim grade {grade} allows at most {max_channels} host channels per stack; "
                                 f"the selected topology has {hbfsim_geom.channels_per_stack}")
        from .backends.hbfsim.run import resolve_submit
        hbfsim_submit, hbfsim_inflight_pages, hbfsim_refill_pages = resolve_submit(
            hbfsim_geom, hbfsim_submit, hbfsim_inflight_pages, hbfsim_refill_pages)
        if binary is None:
            raise ValueError("backend='hbfsim' requires the compiled hbfsim binary")
    else:
        hbfsim_geom = None
    generation = {
        "steps": 1, "seed": 1, "fraction": .1, "count": 4, "unit": 0,
        "hot_fraction": .5, "hot_units": 1, "select_tokens": 16,
    } | (generation or {})
    if kv_format is not None and input_csv is None:
        from .registry import REGISTRY
        k5 = REGISTRY.get_hook("selection_k5")
        if k5 is not None:
            k5.enrich_generation(kv_format, mode, generation)
    from .frontend.kv.placement import BatchSpec, check_write_order
    placed = isinstance(requests, BatchSpec)
    has_density = tensors is not None and any(spec.density != 1 for spec in tensors)
    if (kv_spec is not None or placed) and has_selection_realism(generation, mode):
        raise ValueError("select_static, reuse, query_groups, full_tensors and channel_select are not yet "
                         "supported with --kv-spec (or a hybrid/SSM model) or request placement")
    if (kv_spec is not None or placed or check_writes) and has_density:
        raise ValueError("Tensor density < 1 is not yet supported with --kv-spec (or a hybrid/SSM model), "
                         "request placement or --check-writes")
    kvspec_hook = None
    if kv_spec is not None:
        from .registry import REGISTRY
        kvspec_hook = REGISTRY.get_hook("kvspec", required=True)
    layout, accesses = _layout_and_accesses(cfg, shape, layout_name, mode, generation, input_csv, tensors,
                                            requests, kv_spec, kvspec_hook)
    if has_density and any(access.op == "W" for access in accesses):
        raise ValueError("Tensor density < 1 does not support write accesses")
    write_check = None
    if placed and (check_writes or is_mqsim):
        snapshot = layout.snapshot
        checked = check_write_order(cfg, snapshot) | {"kinds": snapshot.kinds}
        if is_mqsim:
            if not checked["legal"]:
                raise ValueError(f"Placement '{requests.allocation}' has an OCP section 5.4.1 illegal write history "
                                 "and cannot run on MQSim; use --alloc packed or --alloc dedicated")
            if getattr(layout, "_prefix_stride", 0) > 0:
                raise ValueError("MQSim requires --prefix-reads coalesced (virtual per_request copies are not "
                                 "written to flash)")
        if check_writes:
            write_check = checked
    if input_csv is not None and isinstance(requests, tuple) and requests[0] > 1:
        seen = {access.kv_head // requests[1] for access in accesses}
        if len(seen) < requests[0]:
            raise ValueError(f"The access trace reads {len(seen)} of the {requests[0]} requests that --batch puts on "
                             f"a stack (KV heads r x {requests[1]} + h); a batched trace must cover them all")
    validate_weight_options(weights, weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers)
    weight_model = model if model is not None else (system["model"] if system is not None else None)
    has_weights = weights != "hbm"
    if has_weights and weight_model is None:
        raise ValueError(f"--weights {weights} requires --model")
    directory.mkdir(parents=True, exist_ok=False)  # after the inputs are known to be valid
    access_path = directory / "access.csv"
    write_access(access_path, accesses)
    read_unit = protocol.read_unit if protocol is not None else "page"
    system_meta = None
    if system is not None:
        from .run import system_option_extras
        stored = (layout.request_bytes(cfg) if placed or kv_spec is not None else
                  request_bytes(cfg, layout, system["heads"]))
        so = system["options"]
        stock_windows = kv_spec is None or (system["model"].layer_pattern and kv_spec_arg is None)
        topology_grade = hbfsim_geom.speed_grade if is_hbfsim else None
        system_meta = stored | {
            "model": system["model"].name, "gpu": system["gpu"].name,
            "model_spec": asdict(system["model"]), "gpu_spec": asdict(system["gpu"]),
            "batch": system["batch"],
            "stacks": system["stacks"], "analysis_batch": system["analysis_batch"], "selection": system["selection"],
            "attention_dense": bool(input_csv is None and mode == "dense" and not has_density and stock_windows),
            "kv_format": kv_format.name if kv_format else "tensors" if tensors else "bf16",
            "read_unit": read_unit, "hbf_read_ns": cfg.read_ns, "hbf_banks": cfg.units,
            "hbf_page_bytes": cfg.page_bytes, "host_channels": cfg.host_channels,
            "ucie_grade": (protocol.ucie_grade if protocol is not None else None) or topology_grade,
            "hbf_round_ns": cfg.read_ns + cfg.multiplane_read_command_ns(1) + cfg.rb_ns,
            "hbf_layer_ns": (cfg.coalesce_ns or 0) + cfg.host_ns + cfg.transfer_ns,
            "overlap": so.overlap, "kv_consume": so.kv_consume} | system_option_extras(
            so, WeightOptions(weights, weight_hbf_frac, weight_hbf_layers), weights_in_trace=True)
        if hbfsim_event_timing:
            system_meta.update(all_stacks=True, hbf_timing="hbfsim")
    if prefill_layout is None:
        prefill_layout = (is_mqsim and cfg.planes > 1 and input_csv is None
                          and not placed and mode != "write_then_read")
    if prefill_layout and any(access.op == "W" for access in accesses):
        raise ValueError("--prefill writes the whole layout; the accesses must not contain writes")
    # Step 1 (frontend): convert logical accesses to a validated address trace.
    emit_placement_writes = bool(placed and is_mqsim)
    use_hbf_write = bool(hbf_write or write_order is not None or emit_placement_writes)
    expected_steps = range(generation["steps"]) if input_csv is None else ()
    def make_trace():
        meta, chunks = iter_trace(
            cfg, layout, accesses, prefill=prefill_layout, emit_placement_writes=emit_placement_writes,
            expected_steps=expected_steps, protocol=protocol, layout_name=layout_name,
            config_meta={"mode": mode, **generation} if input_csv is None else {"input_csv": str(input_csv)},
            stream_reads=hbfsim_event_timing, request_heads=requests[1] if isinstance(requests, tuple) else None,
        )
        if hbfsim_event_timing and has_weights:
            return attach_read_weights(
                cfg, meta, chunks, weight_model, weights=weights,
                weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers,
            )
        return meta, chunks

    trace_meta, chunk_stream = make_trace()
    access_writes = any(access.op == "W" for access in accesses)
    prefill_weights = bool(has_weights and (
        (is_mqsim and (prefill_layout or emit_placement_writes or cfg.planes > 1))
        or (is_hbfsim and (prefill_layout or access_writes))
    ))
    needs_schedule = (is_mqsim or (not is_hbfsim and (
        prefill_layout or emit_placement_writes or prefill_weights or access_writes
    )))

    if has_weights and not hbfsim_event_timing:
        kv_trace = AddressTrace(meta=trace_meta, chunks=list(chunk_stream))
        eff_stacks = system["stacks"] if system is not None else stacks
        combined, _ = attach_weights(
            cfg, kv_trace, weight_model,
            weights=weights, weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers,
            include_lm_head=True, prefill_weights=prefill_weights, stacks=eff_stacks,
        )
        trace_meta, chunk_stream = combined.meta, combined.chunks
    weight_meta = trace_meta.get("weights")

    def validated(stream):
        validator = TraceValidator(cfg, trace_meta["resident"])
        for chunk in stream:
            validator.feed(chunk)
            yield chunk

    chunks = None
    if hbfsim_event_timing or (skip_trace_files and not needs_schedule and not is_hbfsim):
        batches = []
        layer_rows, step_rows = analyze_trace(cfg, validated(chunk_stream), plane_groups, protocol, timing=True)
    else:
        chunks = list(validated(chunk_stream))
        if not skip_trace_files:
            write_trace(directory, trace_meta, chunks)
        batches = batches_from_trace(cfg, chunks) if needs_schedule else []
        layer_rows, step_rows = analyze_trace(cfg, chunks, plane_groups, protocol, timing=True)

    from .run import resolved_run_config
    dump(directory / "config.json", resolved_run_config(
        cfg, shape, layout_name, mode, generation, input_csv, physical, tensors, plane_groups,
        prefill_layout, protocol, system, kv_format, requests, check_writes, kv_spec,
        effective_backend,
        topology=topology, model=weight_model, stacks=system["stacks"] if system else stacks, batch=batch,
        kv_format_arg=kv_format_arg, kv_spec_arg=kv_spec_arg, density_arg=density_arg,
        weights=WeightOptions(weights, weight_hbf_frac, weight_hbf_layers),
        hbf_write=hbf_write, write_order=write_order,
        hbfsim_die_blocking=hbfsim_die_blocking if is_hbfsim else None,
        hbfsim_event_timing=hbfsim_event_timing,
        hbfsim_speed_grade=hbfsim_geom.speed_grade if is_hbfsim else None,
        hbfsim_submit=(hbfsim_submit, hbfsim_inflight_pages, hbfsim_refill_pages) if is_hbfsim else None,
    ))
    meta_doc = {
        "shape": asdict(shape), "layout": layout_name,
        "system": system_meta,
        "format": None if kv_format is None else {"name": kv_format.name, "params": kv_format.params,
                                                  "attn_dims": kv_format.attn_dims},
        "batch": None if not placed else {
            "allocation": requests.allocation, "partition": requests.partition,
            "intra": requests.intra, "flush_order": requests.flush_order,
            "block_tokens": requests.block_tokens, "free_order": requests.free_order,
            "align": requests.align,
            "requests": [[r.prompt, r.generated] for r in requests.requests],
            "write_check": write_check},
        "tensors": tensors_meta(layout),
        "generator": {"mode": mode, **generation} if input_csv is None else None,
        "input_csv": str(input_csv) if input_csv else None,
        "prefill": prefill_layout and
        f"every LPA in [{layout.base}, {layout.base + layout.span}) in order",
        "placement": "static",
        "protocol": None if protocol is None else asdict(protocol),
        "argv": sys.argv,
    }
    if kv_spec is not None:
        meta_doc["kv_spec"] = kvspec_hook.spec_meta(kv_spec)
    if weight_meta is not None:
        meta_doc["weights"] = weight_meta
    dump(directory / "meta.json", meta_doc)

    attn_dims = kv_format.attn_dims if kv_format else 2 * shape.head_dim
    for row in layer_rows:
        row["attn_dims"] = attn_dims
    if layer_rows:
        write_table(directory / "analysis_layers.csv", layer_rows)
        write_table(directory / "analysis_steps.csv", step_rows)
    unwritten = unwritten_reads(cfg, batches) if needs_schedule else 0
    hierarchy = (f"{cfg.channels} 通道 × {cfg.chips} chip × {cfg.dies} die × {cfg.planes} plane"
                 f"（地址映射 {cfg.address_map}）")
    switches = [f"核心通道合计 {cfg.aggregate_gb_s} GB/s", f"plane 规则 {cfg.plane_rule or '上游'}"]
    switches += [f"{name} {value}" for name, value in (
        ("T-CMD 每 plane 步长 ns", cfg.read_plane_ns), ("合并窗口 ns", cfg.coalesce_ns), ("t_DBSY ns", cfg.dbsy_ns))
        if value is not None]
    if cfg.cache_read:
        switches.append("T-CACHE 开")
    report = ["# 本次运行", "", f"布局 `{layout_name}`，拓扑 `{topology_name(cfg)}`：{hierarchy}；"
              f"{'，'.join(switches)}。子批 {len(batches) if needs_schedule else subbatch_count(layer_rows, plane_groups)} 个。"
              "机制分析的页位置：static。", ""]
    if unwritten and is_mqsim:
        report += [f"有 {unwritten} 次读的页在本次运行中没有写过。OCP 规范对这种读返回错误 0x7（表 12）；"
                   "机制分析按静态位置计算时假定数据已在 HBF 中。需要 MQSim 按规范放置时请加 `--prefill`。", ""]
    if layer_rows:
        report += analysis_report(layer_rows, step_rows) + [""]
        if protocol is not None:
            report += protocol_report(step_rows, protocol) + [""]
        report += timing_report(cfg, step_rows, plane_groups, protocol) + [""]
    if write_check is not None:
        report += write_check_report(cfg, requests, write_check) + [""]

    def append_system_result(event_layers=None):
        from .registry import REGISTRY
        ev = REGISTRY.get_evaluator("system", required=True)
        rows = [row for row in layer_rows if row["group"] == 1] if 1 in plane_groups else []
        if not rows:
            raise ValueError("The system model needs plane group 1 (independent planes) in --plane-group")
        timing = {} if event_layers is None else {
            "event_layer_times": ev.reconcile_event_layer_times(event_layers, rows)
        }
        outcome = ev.evaluate(rows, system["model"], system["gpu"], system["options"], system_meta, **timing)
        write_table(directory / "system_layers.csv", outcome.layers)
        write_table(directory / "system_steps.csv", outcome.steps)
        aic_source = ev.aic_source_metadata(outcome)
        if aic_source or event_layers is not None:
            path = directory / "meta.json"
            recorded = json.loads(path.read_text())
            if aic_source:
                recorded["system"].update(aic_source)
            if event_layers is not None:
                recorded["hbf_event_artifact_sha256"] = ev.event_replay_fingerprints(directory)
            dump(path, recorded)
        report.extend(ev.report_lines(outcome) + [""])
        if kv_format and kv_format.notes:
            report.extend(["KV 格式假设：", ""] + [f"- {note}" for note in kv_format.notes] + [""])
    if system is not None and not hbfsim_event_timing:
        append_system_result()
    if kv_spec is not None:
        report += [f"KV 分组 `{kv_spec.name}` 的假设：", ""] + [f"- {note}" for note in kv_spec.notes] + [""]
    result = None
    if is_mqsim:
        result = simulate(cfg, batches, directory, binary, physical=physical,
                          hbf_write=use_hbf_write, write_order=write_order)
        _, _, steps, stats = result
        report += ["## MQSim", "",
                   f"MQSim 用时 {stats['wall_seconds']:.3f} s，峰值 RSS {stats['peak_rss_kib']} KiB。", "",
                   "| Step | 读页 | MQSim ns | MQSim 估算 ns | 理想 HBF ns |",
                   "|---:|---:|---:|---:|---:|"]
        for row in steps:
            if row["step"] == -1:
                report.append(f"| −1（prefill 写，不计入读） | 0 | {row['mqsim_ns']} | — | — |")
                continue
            report.append(f"| {row['step']} | {row['read_pages']} | {row['mqsim_ns']} | "
                          f"{'—' if row['mq_est_ns'] is None else row['mq_est_ns']} | {row['ideal_ns']:.0f} |")
    elif is_hbfsim:
        from .backends.hbfsim.run import simulate_trace
        if hbfsim_event_timing:
            # Reconstruct the same deterministic layers after the bounded-memory rounds pass.
            _, event_chunks = make_trace()
            chunks = validated(event_chunks)
        result = simulate_trace(
            cfg, AddressTrace(meta=trace_meta, chunks=chunks), directory, binary=binary,
            speed_grade=hbfsim_geom.speed_grade, streaming=hbfsim_event_timing,
            die_blocking=bool(hbfsim_die_blocking),
            match_core_bw=True,
            read_bytes="page" if read_unit == "page" else "burst",
            initial_free_blocks_erased=True,
            write_order=write_order,
            submit=hbfsim_submit, inflight_pages=hbfsim_inflight_pages, refill_pages=hbfsim_refill_pages,
        )
        _, h_layers, h_steps, stats = result
        est_by_step = {row["step"]: row for row in step_rows if row.get("group", 1) == 1}
        refill = hbfsim_submit == "refill"
        # A fence drains every sub-batch, as MQSim does (est_batches_ns); refill keeps a layer's
        # reads flowing, which the whole-layer estimate (est_ns) describes.
        reference = "est_ns" if refill else "est_batches_ns"
        submit_text = (f"按完成补发：最多 {hbfsim_inflight_pages} 页在途，每完成 {hbfsim_refill_pages} 页补发一次，"
                       "每层每类读完再开始下一段" if refill else
                       f"整批等待：每个子批最多 {cfg.batch_pages} 页，全部完成后发下一批")
        report += ["## HBFSim", "",
                   f"HBFSim 用时 {stats['wall_seconds']:.3f} s（die 阻塞：{'开' if hbfsim_die_blocking else '关'}；"
                   f"提交方式：{submit_text}）。", "",
                   f"| Step | 读页 | 主机读取字节 | HBFSim ns | rounds 估算 ns（`{reference}`） | 理想 HBF ns |",
                   "|---:|---:|---:|---:|---:|---:|"]
        for row in h_steps:
            if row["step"] == -1:
                report.append(f"| −1（prefill 写，不计入读） | 0 | 0 | {row['hbfsim_ns']:.1f} | — | — |")
                continue
            est_r = est_by_step.get(row["step"], {})
            est_ns = est_r.get(reference)
            bound_ns = est_r.get("bound_ns")
            transfer = row["read_pages"] * cfg.page_bytes if read_unit == "page" else est_r.get("burst_bytes")
            report.append(
                f"| {row['step']} | {row['read_pages']} | {fixed(transfer, 0)} | {row['hbfsim_ns']:.1f} | "
                f"{'—' if est_ns is None else f'{est_ns:.0f}'} | "
                f"{'—' if bound_ns is None else f'{bound_ns:.0f}'} |"
            )
        if hbfsim_event_timing:
            report.extend(["", f"原生 {cfg.stacks} 栈，UCIe 档位 {hbfsim_geom.speed_grade}。{submit_text}。", ""])
            append_system_result(h_layers)
    (directory / "report.md").write_text("\n".join(report) + "\n")
    return result
