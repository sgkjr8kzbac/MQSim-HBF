"""Generate or import logical accesses, run MQSim, and report the results."""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from .backends.mqsim.build import build
from .backends.mqsim.run import simulate
from .backends.mqsim.schedule import batches_from_trace, unwritten_reads
from .backends.rounds.analysis import (GROUP_SENSES, HOST_ORDERS, READ_UNITS, Protocol, analyze_trace, check_group,
                                       check_protocol)
from .config_options import add_options, has_non_default, option_values
from .device.config import MAX_BATCH_PAGES, load, topology_name
from .frontend.addrtrace import AddressTrace, TraceValidator, iter_trace, write_trace
from .frontend.kv.layouts import LAYOUTS
from .frontend.kv.tensors import Shape, default_tensors, parse_density, parse_tensors, tensors_meta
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
    if cfg.dies == cfg.planes == 1:
        report.append("chip 当 plane 的拓扑每页一条命令，没有估算，只给理想下界。")
    elif not hbf_command_model(cfg):
        report.append(f"注意：估算只在 HBF 命令模型（`{HBF_COMMAND_MODEL}`）、tR = 4,096 ns 下与 MQSim 校准过，"
                      "当前配置下未经验证。")
    if cfg.dies != cfg.planes or cfg.planes > 1:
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
             hbfsim_submit="refill", hbfsim_inflight_pages=None, hbfsim_refill_pages=None):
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
    system_meta = None
    if system is not None:
        from .run import system_option_extras
        contexts = [r.context for r in requests.requests] if placed else None
        stored = layout.request_bytes(cfg) if kv_spec is not None else request_bytes(cfg, layout, system["heads"],
                                                                                         contexts)
        so = system["options"]
        system_meta = stored | {
            "model": system["model"].name, "gpu": system["gpu"].name,
            "model_spec": asdict(system["model"]), "gpu_spec": asdict(system["gpu"]),
            "batch": system["batch"],
            "stacks": system["stacks"], "analysis_batch": system["analysis_batch"], "selection": system["selection"],
            "kv_format": kv_format.name if kv_format else "tensors" if tensors else "bf16",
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
            stream_reads=hbfsim_event_timing,
        )
        if hbfsim_event_timing and has_weights:
            return attach_read_weights(
                cfg, meta, chunks, weight_model, weights=weights,
                weight_hbf_frac=weight_hbf_frac, weight_hbf_layers=weight_hbf_layers,
            )
        return meta, chunks

    trace_meta, chunk_stream = make_trace()
    prefill_weights = bool(has_weights and is_mqsim and (prefill_layout or emit_placement_writes or cfg.planes > 1))
    needs_schedule = (is_mqsim or (not is_hbfsim and (
        prefill_layout or emit_placement_writes or prefill_weights or any(access.op == "W" for access in accesses)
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
        if event_layers is not None:
            path = directory / "meta.json"
            recorded = json.loads(path.read_text())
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
                   f"| Step | 读页 | HBFSim ns | rounds 估算 ns（`{reference}`） | 理想 HBF ns |",
                   "|---:|---:|---:|---:|---:|"]
        for row in h_steps:
            if row["step"] == -1:
                report.append(f"| −1（prefill 写，不计入读） | 0 | {row['hbfsim_ns']:.1f} | — | — |")
                continue
            est_r = est_by_step.get(row["step"], {})
            est_ns = est_r.get(reference)
            bound_ns = est_r.get("bound_ns")
            report.append(
                f"| {row['step']} | {row['read_pages']} | {row['hbfsim_ns']:.1f} | "
                f"{'—' if est_ns is None else f'{est_ns:.0f}'} | "
                f"{'—' if bound_ns is None else f'{bound_ns:.0f}'} |"
            )
        if hbfsim_event_timing:
            report.extend(["", f"原生 {cfg.stacks} 栈，UCIe 档位 {hbfsim_geom.speed_grade}。{submit_text}。", ""])
            append_system_result(h_layers)
    (directory / "report.md").write_text("\n".join(report) + "\n")
    return result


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
                        help="analysis: read whole pages or only the 64 B units with wanted tokens")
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
                             "sink_recent) or not (dynamic: uniform_* selections, imported traces); prefetch "
                             "needs static")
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
            if options.mode == "prefetch" and selection != "static":
                raise ValueError("Prefetching the next layer's KV needs a static selection (dense or sink_recent, "
                                 "or --selection static)")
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
            "backend": backend,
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


if __name__ == "__main__":
    main()
