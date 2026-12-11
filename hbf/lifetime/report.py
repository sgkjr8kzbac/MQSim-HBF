"""Markdown reports and modelling-assumption lists for lifetime runs."""
import math

from .geometry import sci

def _fmt(value, digits=2):
    if value is None:
        return "—"
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if abs(value) >= 1e5 or (0 < abs(value) < 10 ** -digits):
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    return f"{value:,.{digits}f}"


def report_lines(rows, config, calibrations=()):
    """Chinese report section 寿命评估 with every assumption and its source tag."""
    limits = config["pe_limits"]
    policy, partition = config["policy"], config["partition"]
    names = {"packed": "紧凑追加（packed）", "dedicated": "每请求独占段（dedicated）",
             "hbm_decode": "生成的 KV 留在 HBM（hbm_decode）",
             "vllm_pool": "vLLM 空闲块池（vllm_pool，规范下不合法）"}
    kv_spec_note = f"；KV 规格 `{config['kv_spec']}`" if config.get("kv_spec") else ""
    topo = config.get("topology", "ocp")
    dies = config.get("dies", 64)
    bpd = config.get("banks_per_die", 16)
    banks = config.get("banks", dies * bpd)
    lines = ["# 寿命评估（解析稳态）", "",
             f"分配方式：{names[policy]}，分区 `{partition}`；读取方式 `{config['mode']}`{kv_spec_note}；"
             f"拓扑 `{topo}`（{dies} die × {bpd} bank = {banks:,} bank），"
             f"每个 stack 容量 {config['capacity_gib']:g} GiB，{config['stacks']} 个 stack 分担请求，"
             f"tPROG {config['t_prog'] / 1e3:g} µs，tBERS {config['t_bers'] / 1e3:g} µs，"
             f"保持刷新间隔 {config['retention_s'] / 3600:g} h（0 表示关闭），持续读偏斜 h = {config['hot']:g}。", ""]
    for w in config["workloads"]:
        lines.append(f"- 负载 {w.describe()}。来源：{w.source}")
    lines += ["", "下表每行是一个 stack 的稳态（写入速率、P/E 均按每个 stack 计）。P/E 每天按理想磨损均衡（AVGPEC）。"
              "“到 N 的天数”= N_PE / 每天 P/E。阈值步数 = X / (ppb × 读比例 × h)。写放大 = 编程页 / 主机 KV 页；"
              "擦除/编程和擦除/KV 分别以实际编程页和主机 KV 页为分母。等量 X 指读扰刷新写入等于 KV 写入时的 X"
              "（连续近似）。时钟批是查询时钟使用的整数批，吞吐按每 stack 实际并发权重计算。写入干扰同时给出按 die 阻塞（保守端，§11.5）与"
              "按 bank/plane 阻塞（乐观端）的 TPOT′ 与单步最大额外时延。", "",
              "| 模型 | 格式 | 负载 | ppb | X | 时钟批 | TPOT ms | TPOT′(die) ms | 最大单步(die) ms "
              "| TPOT′(bank) ms | 最大单步(bank) ms | KV 写 GB/s | 读扰刷新 GB/s | 保持刷新 GB/s "
              "| 重放 GB/s | 编程 GB/s | 刷新/KV | 写放大 | 擦除/编程 | 擦除/KV | P/E 每天 | "
              + " | ".join(f"到 {sci(limit)} 天" for limit in limits) + " | 阈值步数 | 刷新/请求 | 等量 X |",
              "|" + "---|" * 3 + "---:|" * (22 + len(limits))]
    for row in rows:
        cells = [row["model"], row["format"], row["workload"], str(row["pages_per_block"]), sci(row["x"]),
                 str(row["mean_batch"]), _fmt(row["mean_tpot_ms"]),
                 _fmt(row.get("tpot_m5_die_ms", row["tpot_m5_ms"])),
                 _fmt(row.get("max_step_extra_die_ms", row["max_step_extra_ms"])),
                 _fmt(row.get("tpot_m5_bank_ms", row["tpot_m5_ms"])),
                 _fmt(row.get("max_step_extra_bank_ms", row["max_step_extra_ms"])),
                 _fmt(row["kv_write_gb_s"], 3), _fmt(row["refresh_rd_gb_s"], 3), _fmt(row["refresh_ret_gb_s"], 3),
                 _fmt(row["replay_gb_s"], 3), _fmt(row["program_gb_s"], 3), _fmt(row["refresh_to_kv"]),
                 _fmt(row["wa"]), _fmt(row["erase_amp"]), _fmt(row["erase_wa"]), _fmt(row["avg_pec_per_day"], 1)]
        cells += [_fmt(row[f"days_to_limit_avg@{sci(limit)}"], 1) for limit in limits]
        cells += [_fmt(row["threshold_steps"], 1), _fmt(row["refreshes_per_request"]), _fmt(row["break_even_x"], 0)]
        lines.append("| " + " | ".join(cells) + " |")
    first = rows[0] if rows else None
    if first:
        lines += ["", "其他列（见 endurance_summary.csv）：每秒请求与 token、写入按原因拆分、阵列编程带宽占比"
                  f"（例如第一行 {first['program_bw_share']:.4f}）、HBM 暂存峰值 {first['staging_peak_mib']:.1f} MiB、"
                  f"逐页涓流写时每主机通道同时未完成的 4 KiB 单元 {first['pending_units_per_channel']:.0f} 个"
                  f"（每个要开 {first['unit_open_s']:.2f} s；规范第 5.4.1 节第 7 条举例的产品上限是每通道 64 或 128 个）。"]
    lines += _calibration_lines(calibrations)
    lines += ["", "## 结论要点", "",
              "- 稠密读取时，一个装满的块每步被读 ppb 次，所以读扰阈值 = X / ppb 步，与 TPOT 和压缩格式无关"
              "（X = 1e5 / 1e6 / 1e7、ppb = 256 时为 390.6 / 3,906 / 39,063 步）。只有活得比这更久的数据（长输出、"
              "会话历史、共享前缀）才需要读扰刷新；稀疏选择把阈值步数放大 1 / 读比例 倍。",
              "- 固定负载下，压缩按压缩比减少 KV 写入和 P/E；在 HBF 带宽受限的最大吞吐下，每秒感测页数基本不变，"
              "压缩省下的是每 token 的 P/E（pe_per_mtok），而不是每秒的写入字节。",
              "- 阵列编程带宽 = 1,024 × 4 KiB / tPROG（tPROG = 100 µs 时 41.9 GB/s），KV 写入远低于它；"
              "真正的代价是编程和擦除占用 die 造成的读延迟（TPOT′，见 hbf/lifetime/interference.py）。",
              "", "## 假设", ""]
    lines += [f"- {item}" for item in assumptions(config)]
    return lines


def _calibration_lines(calibrations):
    if not calibrations:
        return []
    lines = ["", "## 时钟校准", "",
             "时钟按 phase A 的每层估算 est = layer_ns + round_ns × 轮数（对 MQSim 校准过的估算），"
             "两点（稠密 layer-major，批大小使每层约 32 与 128 轮）拟合 layer_ns、round_ns（截距为负时固定为 4,000 ns 只拟合斜率）；策略快照（`--alloc`）给出均衡系数 κ"
             "（实测轮数 / 理想轮数）和稀疏读取相对稠密的需求比例。", "",
             "| 模型 | 格式 | 负载 | 拟合批 | layer_ns | round_ns | 快照批 | κ | 读比例 | 单步热度 | 快照 phase A TPOT ms |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in calibrations:
        tpot = c["snapshot"]["tpot_ns"]
        lines.append(f"| {c['model']} | {c['format']} | {c['workload']} | {c['batches']} | {c['layer_ns']:.0f} | "
                     f"{c['round_ns']:.1f} | {c['snapshot']['batch']} | {c['balance']:.4f} | {c['read_share']:.4f} | "
                     f"{c['hot_step']:.2f} | "
                     f"{_fmt(tpot / 1e6 if tpot else None, 3)} |")
    return lines


SIM_NAMES = {"packed": "紧凑追加（packed）", "dedicated": "每请求独占段（dedicated）",
             "hbm_decode": "生成的 KV 留在 HBM（hbm_decode）",
             "vllm_pool": "vLLM 空闲块池（vllm_pool，规范下不合法）"}


def sim_report_lines(rows, config, calibrations=()):
    """Chinese report section 寿命评估 of an event simulation, with every assumption and its source tag."""
    limits = config["pe_limits"]
    extras = []
    if config.get("kv_spec"):
        extras.append(f"KV 规格 `{config['kv_spec']}`")
    if config.get("victim", "greedy") != "greedy":
        extras.append(f"回收选段 `{config['victim']}`")
    if config.get("prefill", "disaggregated") != "disaggregated":
        extras.append(f"prefill `{config['prefill']}`")
    if config.get("pre_open"):
        extras.append("理想化预开段 `--pre-open`：假设非 replay 擦除隐藏于 M5 关键路径之外，未验证空闲窗口调度")
    if config.get("separate_prefix"):
        extras.append("前缀独立前沿 `--separate-prefix`")
    if config.get("weights", "hbm") != "hbm":
        extras.append(f"权重放置 `{config['weights']}`")
    if config["policy"] == "vllm_pool":
        extras.append(f"vLLM 重用 `{config.get('vllm_reuse', 'fifo')}`、空闲顺序 `{config.get('free_order', 'fresh')}`")
    extra_note = ("；" + "，".join(extras)) if extras else ""
    topo = config.get("topology", "ocp")
    dies = config.get("dies", 64)
    bpd = config.get("banks_per_die", 16)
    banks = config.get("banks", dies * bpd)
    fleet = config.get("stack_policy") is not None and config["stacks"] > 1
    scope = "全机" if fleet else "每 stack"
    topology_scope = "显式模拟所有 stack" if fleet else "模拟单个 stack 的负载份额"
    lines = ["# 寿命评估（事件模拟）", "",
             f"分配方式：{SIM_NAMES[config['policy']]}，分区 `{config['partition']}`；读取方式 `{config['mode']}`；"
             f"拓扑 `{topo}`（{dies} die × {bpd} bank = {banks:,} bank），"
             f"每个 stack 容量 {config['capacity_gib']:g} GiB，{config['stacks']} 个 stack 分担请求（{topology_scope}）；"
             f"tPROG {config['t_prog'] / 1e3:g} µs，tBERS {config['t_bers'] / 1e3:g} µs；"
             f"保持刷新间隔 {config['retention_s'] / 3600:g} h（0 表示关闭），持续读偏斜 h = {config['hot']:g}；"
             f"模拟 {config['hours']:g} h，前 {config['warmup_h']:g} h 预热不计入速率；"
             f"磨损分配 `{config['wear']}`，刷新 `{config['refresh']}`，空闲条目刷新时 `{config['refresh_idle']}`，"
             f"回收 `{config['reclaim']}`，写入干扰 `{config['m5']}`（主反馈以 {config['block_unit']} 为阻塞单位，同时报告 die 与 bank 口径）"
             f"{extra_note}。", ""]
    for w in config["workloads"]:
        lines.append(f"- 负载 {w.describe()}。来源：{w.source}")
    lines += ["", f"下表按{scope}汇总半开观察窗口内的速率。P/E 每天按各物理块计算，"
              "平均为 AVGPEC，最大为 MAXPEC。“到 N 的天数”= N_PE / 每天 P/E。写放大 = 编程页 / 主机 KV 页。"
              "擦除/编程和擦除/KV 分别以实际编程页和主机 KV 页为分母。时钟步时与 TPOT 分位数使用实际调度的步时，"
              "包括所选阻塞单位的 M5 延迟。die 与 bank 列给出各阻塞口径在同一负载下的估计。"
              "解析列按每 stack 的稳态负载计算。", "",
              f"| 模型 | 格式 | 负载 | ppb | X | {scope}批 | 基础 TPOT ms | 时钟步时 ms | TPOT′(die) ms | 最大单步(die) ms "
              f"| TPOT′(bank) ms | 最大单步(bank) ms | {scope} KV 写 GB/s | 读扰刷新 GB/s "
              "| 保持刷新 GB/s | 搬移 GB/s | 重放 GB/s | 编程 GB/s | 刷新/KV | 写放大 | 擦除/编程 | 擦除/KV | P/E 每天（平均） "
              "| P/E 每天（最大） | " + " | ".join(f"到 {sci(limit)} 天（最大）" for limit in limits)
              + " | 驱逐 GB | 解析 P/E 每天 | 解析 刷新/KV |",
              "|" + "---|" * 3 + "---:|" * (24 + len(limits))]
    for row in rows:
        cells = [row["model"], row["format"], row["workload"], str(row["pages_per_block"]), sci(row["x"]),
                 _fmt(row["mean_batch"]), _fmt(row["mean_tpot_ms"]), _fmt(row.get("mean_scheduled_tpot_ms")),
                 _fmt(row.get("tpot_m5_die_ms", row["tpot_m5_ms"])),
                 _fmt(row.get("max_step_extra_die_ms", row["max_step_extra_ms"])),
                 _fmt(row.get("tpot_m5_bank_ms", row["tpot_m5_ms"])),
                 _fmt(row.get("max_step_extra_bank_ms", row["max_step_extra_ms"])),
                 _fmt(row["kv_write_gb_s"], 3), _fmt(row["refresh_rd_gb_s"], 3),
                 _fmt(row["refresh_ret_gb_s"], 3), _fmt(row["compaction_gb_s"], 3), _fmt(row["replay_gb_s"], 3),
                 _fmt(row["program_gb_s"], 3), _fmt(row["refresh_to_kv"]), _fmt(row["wa"]),
                 _fmt(row["erase_amp"]), _fmt(row["erase_wa"]),
                 _fmt(row["avg_pec_per_day"], 1), _fmt(row["max_pec_per_day"], 1)]
        cells += [_fmt(row[f"days_to_limit_max@{sci(limit)}"], 1) for limit in limits]
        cells += [_fmt(row["evicted_gb"], 1), _fmt(row["analytic_avg_pec_per_day"], 1),
                  _fmt(row["analytic_refresh_to_kv"])]
        lines.append("| " + " | ".join(cells) + " |")
    first = rows[0] if rows else None
    if first:
        lines += ["", f"每次模拟 {first['segments']} 个段（每段 {first['segment_pages']} 页），回收低水位 "
                  f"{first['low_watermark']} 段；第一行用了 {first['quanta']} 个量子、{first['wall_s']:.1f} s。"
                  "时间序列（运行与排队请求、TPOT、最近完成量子的时钟步时、各原因累计写入与擦除、空闲段、有效页、平均与最大 PEC、"
                  "最大读次数 / X）在 endurance_timeseries.csv，每段的 PEC、各原因擦除次数和有效页在 endurance_segments.csv。"
                  f"HBM 暂存峰值 {first['staging_peak_mib']:.1f} MiB。"]
    if first:
        lines += ["", "## 回放延迟", "",
                  "TPOT 按解码步取样。FIFO 排队延迟从到达计至准入，TTFT 从到达计至首 token。"
                  "分位数纳入对应结束事件发生在观察窗口内的样本。逐请求时间戳见 endurance_requests.csv。", "",
                  "| 模型 | 格式 | 负载 | ppb | X | 排队 P50 / P90 / P99 ms | TTFT P50 / P90 / P99 ms | TPOT P50 / P90 / P99 ms |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            metrics = [" / ".join(_fmt(row.get(f"{metric}_p{pct}_ms")) for pct in (50, 90, 99))
                       for metric in ("queue_delay", "ttft", "tpot")]
            cells = [row["model"], row["format"], row["workload"], str(row["pages_per_block"]), sci(row["x"])]
            lines.append("| " + " | ".join(cells + metrics) + " |")
        lines += ["", "逐 stack 的 KV 写入、编程、请求和块擦除速率见 endurance_summary.csv 的 stack_* 列。"
                  "条带化时，每个请求按参与的 stack 数等分。"]
    observed = [row for row in rows if "hbm_capacity_gb" in row]
    if observed:
        lines += [
            "", "## 解码期间的 HBM 容量观测", "",
            "每个已调度的解码步使用该步的读缓冲和激活工作区，并分别在步首和步尾（释放请求前）计算驻留 KV 与待写缓冲。"
            "容量使用十进制 GB。取两个时点中较大的总占用判断该步是否超限，"
            "将该步在预热结束后、仿真期限内的解码时间计入超限统计。"
            "该统计用于观测，覆盖已准入请求的 KV，prefill 的临时工作区和空闲缓存的 HBM 驻留未纳入。"
            "全 HBF 装法的激活和暂存由底片 SRAM 承担。", "",
            "| 模型 | 格式 | 负载 | ppb | X | 容量 GB | 峰值 GB | 峰值批 | 超限秒数 | 超限比例 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in observed:
            share = row["hbm_over_capacity_decode_share"]
            percent = "—" if share is None else f"{share:.2%}"
            lines.append(f"| {row['model']} | {row['format']} | {row['workload']} | "
                         f"{row['pages_per_block']} | {sci(row['x'])} | {_fmt(row['hbm_capacity_gb'], 3)} | "
                         f"{_fmt(row['hbm_required_peak_gb'], 3)} | {_fmt(row['hbm_peak_batch'], 0)} | "
                         f"{_fmt(row['hbm_over_capacity_s'], 3)} | {percent} |")
    lines += ["", "## 与解析模型的差别", "",
              "- 解析模型把生成的页当作从第一步起就在、每页按请求的全部解码步数计读次数；模拟按页的实际写入时间计，"
              "所以长输出（reasoning）的读扰刷新低于解析值。",
              "- 模拟按块计读：被搬移的数据落在正在填充的前沿段里，块中页少、每步读次数少，到 X 的时间更长；"
              "数据在到 X 前死去时它积累的读次数作废。整段由一个条目占满时两者一致（见 tests/test_endurance.py）。",
              "- 模拟里写入干扰会拖慢步时、降低请求速率；批大小和上下文随时间波动，TPOT 随批增大，"
              "所以按请求平均的步时高于平均批下的 TPOT（会话负载约低 10–15 % 的请求速率）。",
              "- 只在空闲段之间做磨损均衡：容量被空闲缓存占满时只有少数空闲段在轮转，最大 PEC 可以远高于平均值。"]
    lines += _calibration_lines(calibrations)
    lines += ["", "## 假设", ""]
    lines += [f"- {item}" for item in assumptions(config)]
    return lines


def assumptions(config):
    """Assumption list of the endurance model, each with its source tag (params.md tags in brackets).

    The closed form's list is unchanged; for an event simulation (``analytic`` false) the items that
    describe the closed form's shortcuts are replaced and the simulation's own items are appended.
    """
    items = _analytic_assumptions()
    if config.get("analytic", True):
        return items
    replace_items = {
        "一个请求的所有页": "读扰按块计：一个段（分区内所有 bank 的同一块号）里的条目每步各读一次自己的页，块读次数 = "
                    "实际覆盖的页数 × 读比例 × h；段内任一块读次数达到 X 时刷新整段。"
                    "命中共享前缀或会话历史时，缓存的每页在 prefill 读一次。",
        "每天 P/E = 编程页数": "每天 P/E 取预热后各段 PEC 的增量除以天数：平均即理想磨损均衡下的 AVGPEC，"
                         "最大即 MAXPEC（第 5.9.2.17–18 节）；wear ideal 时最大按平均报告。",
        "packed：每个新条目": "packed：每个新条目（请求、前缀或会话）的 prompt 从前沿的下一行起点开始（--align row，填充按实际计）；"
                         "解码页先在 HBM 暂存，每个量子结束时按分区攒成整行写入；请求结束时剩下的整页一起写入"
                         "（与解析模型的每请求页数一致），只有每 (层, head, 张量) 最后不满的一页留在 HBM 丢弃。",
        "闭环：每个 stack": "闭环：每个 stack 保持 round(concurrency / stacks) 个请求（会话负载为会话数）；"
                       "请求在准确的解码步完成并立即补上，prefill 分离，KV 写入完成后开始解码。启动时前 B 个请求的输出依次缩短"
                       "（第 i 个解码 out − round(i·out/B) 个 token），会话从第 ⌊i·calls/B⌋ 次调用开始，使完成时间错开；"
                       "预热时间不计入速率（假设）。TPOT 每个量子按当时运行请求的上下文计算。",
        "写入干扰（M5）": "写入干扰（M5）：默认 gaps 模式（主机把编程、擦除放进 HBF 空闲间隙，符合第 11.5 节“刷新与读不同时发往同一 die”），"
                     "按配置的 die 或 bank 阻塞单位，用已有写入在读取覆盖区域内的队列负载计算当前步延迟。"
                     "平均模型在量子内分摊，定时到达模型在首个可服务步计入；解码空闲期间可消化待服务写入。",
        "速率按每个 stack 计": "显式多 stack 策略按全机汇总。单 stack 份额模式使用该 stack 的并发或到达率，GPU 计算批为 b × N。",
        "vllm_pool：": None,
    }
    if config.get("weights", "hbm") != "hbm":
        replace_items["权重放在 HBM。"] = (
            f"权重放置为 `{config['weights']}`（R14）：HBF 常驻权重按固定条带均匀分布到所有 stack 与分区，"
            "与 KV 分开写入前沿与擦除段、不混装；每个 decode 步与每次 prefill 迭代按页累加权重块读次数，"
            "达到 X 时复用读干扰刷新逻辑搬移。"
        )
    out = []
    for item in items:
        prefix = next((key for key in replace_items if item.startswith(key)), None)
        if prefix is None:
            out.append(item)
        elif replace_items[prefix] is not None:
            out.append(replace_items[prefix])
    out += [
        "段级状态（设计 B 第 4.1 节）：段 = 分区内所有 bank 的同一块号（ppb 256 时超级块 1 GiB、通道块 64 MiB、die 块 16 MiB）；"
        "整行共用累计计数，部分行按实际覆盖 bank 计算读次数。",
        f"量子：每个量子至多 {config.get('quantum_s', 1.0):g} s，在最早的预计读扰阈值或保持到期处截断，但不短于最快的段阈值步数的 "
        f"{config.get('rd_slack', .01):g}（刷新最多晚这么多的 X，计数偏差不超过这个比例）；量子内步时不变，"
        "准入、完成、prefill 就绪及 HBF 读取轮数变化时重算时钟。暂存在 HBM 的页从编程后开始计 HBF 读次数。",
        "读扰与保持刷新：relocate（日志式分配的默认）把段内有效页写到前沿（dedicated 写到条目自己的新段），旧段在下次写第 0 行时才擦除；"
        "replay（第 5.7 节）原地重写第 0 行到最后写入的行，包括无效页和填充页（不得跳跃），需要一段的 HBM 副本。"
        "--refresh-idle evict 时段内的空闲缓存条目直接丢弃（以后重算）。",
        "回收：某分区空闲段少于低水位（默认 2 段 + 一个最大请求的段数）时，选需要搬移的页最少的段（贪心；相同时选数据最老的；"
        "`--victim cost_benefit` 按 (1−u)·age/(1+u) 选段），"
        "先驱逐其中的空闲条目（整条丢弃，记为重算 token），再把活跃页搬到前沿（compaction）；--reclaim compact 时空闲条目也搬移。"
        "准入时为请求预留全部预计页数（prefill + 解码）和低水位减一段；做不到时先强制回收，仍放不下就排队。",
        "磨损分配：none 取编号最小的空闲段，dynamic 取 PEC 最小的空闲段，ideal 同 dynamic，"
        "remap 按区域循环轮转（第 11.4.1 节区域重映射，无额外写入）。只在空闲段之间均衡，"
        "不搬移冷数据（没有静态磨损均衡），所以容量被空闲缓存占满时最大 PEC 会远高于平均。"
        "新条目放在有效页最少的分区，相同时选磨损最少的分区（wear none 时选编号最小的）。",
        "hbm_decode 的会话：上一次调用生成的 KV 不写入 HBF，由下一次调用的 prompt 一起写入（偏保守）。"
        "被驱逐的会话历史在下一次调用时整段重算并重写。",
        "vllm_pool：磨损按 packed 计，同时由 VllmTracker 跟踪每层块池的块号分配与释放，统计写序违规"
        "（skip/overlap/live_erase）、时间平均滞留比例（stranded_frac）与合法化所需重放写入量（legalize_gb）；"
        "该策略在规范下不合法（legal = False）。",
        "`--prefill colocated` 在同一 GPU 上串行调度 prefill 与 decode。定时分离式 prefill 在 KV 传输完成时提交 NAND，"
        "传输包含解码所需的 HBM 尾页和残留 KV。prefill_s 是窗口内准入所安排的 GPU prefill 时长，"
        "prefill_busy_s 是窗口内实际占用的时长。"
        "`--pre-open` 在空闲时预先打开段（非重放擦除不计入 M5 干扰，P/E 照计）；"
        "`--separate-prefix` 把共享前缀写到独立前沿以实现冷热分离。",
    ]
    return out


def _analytic_assumptions():
    items = [
        "写入顺序：NAND 块内地址连续、不得跳跃，写页 0（WL-0、STR-0）时自动擦除该块（OCP v0.7.0 第 5.4.1 节第 4、5、9 条）。"
        "第 4 条的“主机通道分配的全局地址范围内不得跳跃”按每个 NAND 块理解（与第 9 条和第 11.5.2.6 节一致）；"
        "若按每个主机通道字面理解，每个主机通道只能有一个追加日志，`dedicated` 不再合法。",
        "每次写页 0 都计一次 P/E，包括从未写过的块（规范字面、偏保守，假设）；块的读计数在擦除时清零（假设）。",
        "没有垃圾回收（第 11.4 节）；空间只能由主机回收（丢弃后重算、搬移或整块重写）。区域重映射（第 11.4.1 节）只改映射。",
        "读扰：主机在一个块被读 X 次后刷新它（第 11.5 节，产品相关；基片按块计读次数，第 4.4 节）。X 扫 1e5–1e7："
        "3D TLC 实测 5.5e4–5.2e5（STRAW 2025 [W]，作为未知 SLC 值的保守替代），经典 SLC 约 1e6（Cai 等 DSN 2015 [W]），"
        "1e7 是猜测 [G]（params.md 第 2、8 节）。",
        "稠密读取每步把每个 KV 页读一次，所以装满数据的块每步读 ρ = ppb × 读比例 × h 次；h（持续偏斜）未知，默认 1 [G]；"
        "稀疏模式的读比例取自校准快照（phase A 同批次的读页数 / 稠密读页数）。",
        "一个请求的所有页按该请求的解码步数 s 计刷新次数 ⌊s·ρ/X⌋（偏保守：生成的页按一开始就在计）；"
        "会话第 k 次调用写入的数据在之后每次调用中被读（每次 out 步，外加一次 prefill 读）。",
        "保持：数据寿命超过 T_ret 时每 T_ret 重写一次；T_ret = 24 h（第 9 节表 33 上电保持 24 h；第 11.5 节建议 24–48 h）。",
        "N_PE 由产品决定（第 9 节表 33 注 2，寄存器 MAXPEC/AVGPEC）；扫 1e4（pSLC 低端 [S]）、1e5（SPLASH、FlashAccel 的 SLC 假设 [P]）、"
        "1e6（FlashAccel 放宽保持后的 10× 假设 [P]）。",
        "每天 P/E = 编程页数 × 擦除放大 × 86,400 / 容量页数，即理想磨损均衡下的平均 PEC（AVGPEC，第 5.9.2.18 节）；"
        "实际最大 PEC 更高。",
        "容量取 --capacity-gib（默认 512 GiB，规范表 3 [P]），与每块页数无关。每块页数：第 11.5.1.8 节提示 1/2/4 MiB 块，"
        "即 4 KiB 页时 256/512/1024 页 [P]；SPLASH、FlashAccel 用 192 [P]。",
        "tPROG = 100 µs、tBERS = 1 ms 取自 SPLASH 表 1 [P]（hbf/configs/parameters.json）；规范未给出。",
        "packed：每个新条目（请求或会话）的 prompt 从一行（1,024 页，分区时 64/16 页）的起点开始，平均补 (行宽 − 1)/2 页填充（假设）；"
        "解码页先在 HBM 暂存，攒满一行再写；擦除放大为 1。",
        "dedicated：每个条目独占整段（超级块 1 GiB，分区时 64/16 MiB），擦除放大 = ⌈P/P_seg⌉·P_seg/P。",
        "hbm_decode：生成的 KV 留在 HBM；有后续调用时，上一轮输出在下一轮 prefill 转写 HBF。",
        "vllm_pool：磨损按 packed 计，但空闲块重用会写入仍有有效数据的块中间，违反第 5.4.1 节，规范下不合法。",
        "时钟：每层估算 est = layer_ns + round_ns × 轮数，轮数 = ⌈κ × 每层读页 / 1,024⌉（分区时取最忙分区）；"
        "F1 常数（4,000 ns + 4,406 ns × 轮数）只在 HBF 命令模型、tR = 4,096 ns 下与 MQSim 校准过；"
        "其余计算项、重叠方式和 HBM 基线沿用系统级评估（hbf/ext/system/evaluate.py）的假设。",
        "闭环：每个 stack 保持 concurrency / stacks 个请求（会话负载为会话数）在解码；prefill 分离（默认），"
        "KV 写入完成后才开始解码，不占解码时间。TPOT 取平均解码上下文下的值。",
        "共享前缀：per_request 时每个共享的请求每步各读一次前缀（序列级），once 时每步只读一次（级联注意力）；"
        "phase A 的按 (step, layer) 去重对应 once。解析用各前缀组的请求份额、并发重叠和空闲保留时间估计命中率与驻留时间。",
        "写入干扰（M5）：默认 gaps 模式（主机把编程、擦除放进 HBF 空闲间隙，符合第 11.5 节“刷新与读不同时发往同一 die”），"
        "以 die 为阻塞单位；OCP v0.7.0 没有挂起（suspend）。只算一遍，不反馈到请求速率。",
        "逐页涓流写需要每个运行请求每 (层, head, HBF 张量) 一个未完成 4 KiB 单元，每个单元要开 tpp × TPOT；"
        "第 5.4.1 节第 6、7 条要求单元在主机设定的时限内写完，产品上限举例为每通道 64 或 128 个，所以按行攒满再写。",
        "权重放在 HBM。若权重放在 HBF（规范第 13 节的用例），权重每 token 都被读，权重块每 X/ppb 步就要刷新一次，不在本模型范围内。",
        "速率按每个 stack 计；N 个 stack 时每个 stack 承担 1/N 的请求，GPU 计算批为 b × N。",
    ]
    return items
