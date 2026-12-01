"""Turn verified revised experiment output into compact tables and replay receipts."""
import argparse
import json
from pathlib import Path

from device import HERE, MODES, render_boundaries, render_comparison
from report import rows, table, write_csv


def fmt(value, digits=2):
    return f"{float(value):.{digits}f}" if value not in ("", None) else "—"


def mlink(stage, name, label):
    return f"[{label}](revised/{stage}/{name})"


def archive(source, dest):
    for f in sorted(source.iterdir()):
        if f.is_file() and f.suffix in (".csv", ".json", ".pdf", ".png"):
            (dest / f.name).write_bytes(f.read_bytes()) if f.suffix in (".png", ".pdf") else (
                dest / f.name).write_text(f.read_text())
        elif f.is_dir():
            if not any((f / item).is_file() for item in ("experiment.json", "summary.json", "hbfsim.cfg")):
                continue
            target = dest / "receipts" / f.name
            target.mkdir(parents=True, exist_ok=True)
            for name in ("experiment.json", "hbfsim.cfg", "layers.csv", "summary.json", "timeseries.csv",
                         "phase-timing.csv", "result.json"):
                if (f / name).is_file():
                    (target / name).write_text((f / name).read_text())


def typed_boundaries(path):
    data = rows(path)
    for r in data:
        for key in ("tpot", "pilot_tpot_ms", "next_tpot_ms", "node_tok_s", "baseline_ms", "baseline_tok_s",
                    "vs_b200_pct", "hbf_read_ms", "hbf_wait_pct", "actual_hbf_gb_s_stack",
                    "occupied_gib", "occupied_pct", "tp8_pct", "lm_head_pct", "linear_compute_floor_pct",
                    "linear_model_pct", "full_tpot_ms", "pilot_error_pct"):
            if r.get(key, ""):
                r[key] = float(r[key])
        r["prefetch_hbm_fits"] = {"True": True, "False": False}.get(r.get("prefetch_hbm_fits"))
    return data


def device_bottleneck(profile, measured, source):
    x = json.loads((source / profile["case"] / "experiment.json").read_text())
    cfg = dict(line.split("=", 1) for line in (source / profile["case"] / "hbfsim.cfg").read_text().splitlines()
               if "=" in line)
    n = float(cfg["hbf-page-size"])
    wire = n + float(cfg["hbf-oob-bytes"])
    channels = int(cfg["hbf-channels"])
    dies = channels * int(cfg["hbf-dies-per-channel"])
    gcc = float(cfg["hbf-ecc-decode-raw-bw"])
    grade = int(profile["grade"])
    hbio = {1: 384, 2: 1536, 3: 3072}[grade]
    # HBFSim command/address bytes are included in the shared TSV service.
    tsv = float(cfg["hbf-tsv-bw"]) * n / (wire + 64)
    array = dies * int(cfg["hbf-planes-per-die"]) * n / float(cfg["hbf-read-ns"])
    ceilings = {"NAND 通道": int(profile["rate_gb_s_stack"]), "阵列": array, "UCIe": hbio,
                "TSV": tsv, "ECC": dies * gcc * n / wire}
    minimum = min(ceilings.values())
    name = " / ".join(key for key, value in ceilings.items() if value - minimum <= 1)
    return dict(profile=profile["profile"], measured_gb_s_stack=measured, predicted_limiter=name,
                ecc_raw_per_die=gcc, ecc_payload_per_stack=ceilings["ECC"], tsv_payload_per_stack=tsv,
                ucie_per_stack=hbio, nand_payload_per_stack=ceilings["NAND 通道"],
                array_payload_per_stack=array, case=x["case"])


def fair_window(source):
    receipt = source / "pilot-128k-1024-b9-bf16-recent250" / "experiment.json"
    x = json.loads(receipt.read_text())
    assert 28.8 < x["all_hbm8_ms"] < 28.95 and x["batch"] == 9
    tps = 9000 / x["all_hbm8_ms"]
    old = [r for r in rows(HERE.parent / "priority/P2/boundaries.csv") if r["keep"] == "0.25"]
    result = []
    for r in old:
        result.append(dict(mode=r["mode"], batch=int(r["batch"]), tpot_ms=float(r["pilot_tpot_ms"]),
                           node_tok_s=float(r["node_token_s"]), hbf_read_ms=float(r["hbf_read_ms"]),
                           hbf_wait_pct=float(r["hbf_wait_pct"]), occupied_pct=float(r["hbf_resident_pct"]),
                           prefetch_hbm_fits=r["prefetch_hbm_fits"], baseline_batch=9,
                           baseline_ms=x["all_hbm8_ms"], baseline_tok_s=tps,
                           vs_b200_pct=100*(float(r["node_token_s"])/tps - 1)))
    return result


def device_report(stage, source, dest):
    data = typed_boundaries(source / "boundaries.csv")
    body = ["405B TP8，每卡 4 HBM + 4 HBF，36 层权重在 HBF。节点吞吐等于 batch 除以含 TP8 通信的 TPOT。"
            "容量按完整 KV 加 HBF 权重，原版 B200 用 8 HBM。", render_boundaries([r for r in data if r.get("batch") or r.get("status")]),
            mlink(stage, "boundaries.csv", "边界、下一整数与容量")]
    if stage in ("2", "3"):
        chosen = {}
        for r in data:
            if r.get("actual_hbf_gb_s_stack"):
                name = r["profile"]
                if name not in chosen or r["actual_hbf_gb_s_stack"] > chosen[name]["actual_hbf_gb_s_stack"]:
                    chosen[name] = r
        limits = [device_bottleneck(r, r["actual_hbf_gb_s_stack"], source) for r in chosen.values()]
        write_csv(dest / "device-ceilings.csv", limits)
        body += [table(("配置", "边界实测 (GB/s/栈)", "配置先到顶", "UCIe / TSV / ECC 有效上限 (GB/s/栈)"),
                       ((r["profile"], fmt(r["measured_gb_s_stack"]), r["predicted_limiter"],
                         " / ".join(fmt(r[k], 0) for k in ("ucie_per_stack", "tsv_payload_per_stack", "ecc_payload_per_stack")))
                        for r in limits)),
                 "瓶颈按配置上限与实测读带宽判定。TSV 有效上限扣除每页 OOB 和命令地址开销。"
                 "固定 101.25 GB/s/die 的 ECC 才对应约 1.62 TB/s 原始带宽，"
                 "现有配置生成器会随通道原始带宽抬升 ECC。"]
        if stage == "3":
            for r in limits:
                if "Grade 3" in r["profile"]:
                    body += [f"Grade 3 的本次配置将 ECC 设为 {r['ecc_raw_per_die']:.2f} GB/s/die，"
                             f"有效 ECC 上限约 {r['ecc_payload_per_stack']:.0f} GB/s/栈，"
                             f"因此先到顶的是 {r['predicted_limiter']}。"]
            groups = {}
            for r in data:
                if r.get("node_tok_s"):
                    groups.setdefault(r["profile"], []).append(f'{r["mode"]} {r["vs_b200_pct"]:+.1f}%')
            body += ["相对原版 B200 的吞吐变化为 " + "。".join(f"{key} " + " / ".join(val) for key, val in groups.items()) + "。"]
        if stage == "2":
            second = rows(source / "same-bandwidth.csv")
            second = [{k: float(v) if k in ("hbf_read_ms", "actual_hbf_gb_s_stack", *MODES) and v else v
                       for k, v in r.items()} for r in second]
            body += ["2.048 µs 档的 Grade 2 UCIe 与共享 TSV 的配置有效上限均为 1,536 GB/s/栈。"
                     "观察到的带宽低于两者，整层计时只能确认 NAND 的 2,048 GB/s 上限在它们之上。"
                     "两条链路各自的饱和程度仍未分辨。",
                     "512 GB/s 的两种限速方法都用 B16。随机选页在设备侧采用逐请求均匀抽取的 K/V 配对页。",
                     render_comparison(second), mlink(stage, "same-bandwidth.csv", "B16 同档对照")]
    if stage == "4":
        checks = [r for r in data if r.get("full_tpot_ms", "")]
        matched = []
        for row in checks:
            pilot = json.loads((source / row["case"] / "experiment.json").read_text())
            full = json.loads((source / row["full_case"] / "experiment.json").read_text())
            assert pilot["system"]["selection"] == full["system"]["selection"] == "dynamic"
            assert pilot["attended_tokens_mean_per_request"] == full["attended_tokens_mean_per_request"]
            assert "prefetch1-staged" not in pilot["tpot_band_ms"] and "prefetch1-staged" not in full["tpot_band_ms"]
            layer_deltas_ns = []
            for layer in (0, 35, 36, 125):
                def pair(receipt):
                    return next(r for r in rows(source / receipt["case"] / "layers.csv") if int(r["layer"]) == layer)
                p, f = pair(pilot), pair(full)
                assert int(p["read_pages"]) == int(f["read_pages"])
                layer_deltas_ns.append(abs(float(p["hbfsim_ns"]) - float(f["hbfsim_ns"])))
            matched.append(dict(profile=row["profile"], mode=row["mode"], batch=row["batch"],
                                pilot_tpot_ms=row["pilot_tpot_ms"], full_tpot_ms=row["full_tpot_ms"],
                                pilot_error_pct=row["pilot_error_pct"], full_meets_100_ms=row["full_meets_100_ms"],
                                max_representative_layer_delta_ns=max(layer_deltas_ns)))
        write_csv(dest / "pilot-vs-full.csv", matched)
        fair = fair_window(source)
        crossing = [r for r in matched if r["full_meets_100_ms"] != "True"]
        if crossing:
            details = "、".join(f'{r["profile"]} {r["mode"]} B{r["batch"]} 为 {r["full_tpot_ms"]:.3f} ms'
                                for r in crossing)
            body += ["以下 pilot 边界在全层核对时越过 100 ms，不能当作全层达标点。" + details + "。"]
        write_csv(dest / "fixed-window-fair.csv", fair)
        body += ["每个请求按 query 独立抽取 token 页，同一 token 页的 K 与 V 一起读。四层 pilot 与全层共用逐层种子。"
                 "25% 和 5% 两档的公平 HBM 基线用同一行访问记录，容量仍按全量 KV。"
                 "本实验模拟读路径，稀疏得分与选页算法在计时范围之外。",
                 table(("配置", "口径", "B", "pilot (ms)", "全层 (ms)", "pilot 相对差", "全层达标"),
                       ((r["profile"], r["mode"], r["batch"], fmt(r["pilot_tpot_ms"], 4), fmt(r["full_tpot_ms"], 4),
                         f'{r["pilot_error_pct"]:+.4f}%', r["full_meets_100_ms"]) for r in matched)),
                 "固定近期 25% 的全 HBM 基线同读近期窗口和 sink，B9 为 "
                 f"{fair[0]['baseline_ms']:.2f} ms、{fair[0]['baseline_tok_s']:.1f} token/s。",
                 table(("固定窗口径", "B", "TPOT (ms)", "吞吐 (token/s)", "相对公平 HBM"),
                       ((r["mode"], r["batch"], fmt(r["tpot_ms"]), fmt(r["node_tok_s"], 1), f'{r["vs_b200_pct"]:+.1f}%')
                        for r in fair)),
                 "固定窗口可预取时达到 " + f"{fair[1]['node_tok_s']:.1f} token/s；"
                 "动态 25% 两种串行口径为 " + " / ".join(f"{r['node_tok_s']:.1f}" for r in data
                      if r["profile"] == "动态选页 25%" and r.get("node_tok_s")) + " token/s。",
                 mlink(stage, "pilot-vs-full.csv", "逐边界全层核对")]
    if stage == "5a":
        body += ["每个 decode 步的 TP8 通信与 LM head 占比由计时器直接给出。"
                 "线性层算力下界用矩阵 FLOP 除以有效 GPU FLOP/s，线性层模型耗时还含 HBM 权重访问。"
                 "重叠口径中的这些比例不可相加。",
                 table(("配置", "口径", "TP8 通信 (%)", "LM head (%)", "矩阵计算下界 (%)", "线性层模型 (%)"),
                       ((r["profile"], r["mode"], fmt(r["tp8_pct"], 1), fmt(r["lm_head_pct"], 1),
                         fmt(r["linear_compute_floor_pct"], 1), fmt(r["linear_model_pct"], 1))
                        for r in data if r["batch"])),
                 "16K 和 32K 的全 HBM 容量上限均按全量 KV 和每卡 180 GB 减权重计算。"]
        prior = {(r["rate_gb_s_stack"], r["mode"]): float(r["vs_b200_pct"])
                 for r in rows(HERE.parent / "priority/P1/boundaries.csv") if r["context_k"] == "128"}
        body += ["相对 B200 的吞吐差从 P1 的 128K 变到短上下文时，变化量如下。"
                 "正值表示 HBF 的相对表现提高。",
                 table(("配置", "口径", "128K → 短上下文的变化 (百分点)"),
                       ((r["profile"], r["mode"], f'{r["vs_b200_pct"] - prior[r["rate_gb_s_stack"],r["mode"]]:+.1f}')
                        for r in data if r.get("batch")))]
    return "\n\n".join(body)


def capacity_report(stage, source):
    fits = rows(source / "fits.csv")
    checks = rows(source / "validation.csv")
    frontiers = rows(source / "frontier.csv")
    limits = {(r["rate"], r["mode"]): [] for r in fits}
    for r in checks:
        limits[r["rate"], r["mode"]].append(float(r["error_pct"]))
    failures = [(rate, mode, max(values)) for (rate, mode), values in limits.items() if max(values) > 1]

    def cell(row):
        if row["batch"] == "0":
            return "无达标 batch"
        fits_hbm = "是" if row["prefetch_hbm_fits"] == "True" else "否"
        return f'B{row["batch"]} / {fmt(row["node_tok_s"], 1)} / {fmt(row["occupied_pct"])}% / {fits_hbm}'

    by_target = {}
    for r in frontiers[:-1]:
        by_target.setdefault((r["rate"], r["target_ms"]), {})[r["mode"]] = r
    final = frontiers[-1]
    display = [[rate, target, *(cell(by_mode[m]) for m in MODES)]
               for (rate, target), by_mode in by_target.items()]
    display.append(["原版 B200", f'{fmt(final["tpot_ms"], 1)} ms',
                    f'B{final["batch"]} / {fmt(final["node_tok_s"], 0)} token/s', "—", "—"])
    body = ["405B 128K BF16。每档用 B8、24、56、96、152、200 六个 pilot 拟合，独立保留 B16、78、188 验证。"
            "固定上下文下 KV GiB 与 batch 成正比，拟合矩阵秩为 2。两个斜率列为最小范数表示，"
            "在 128K 上能辨识的是合并后的每请求斜率。容量包含驻留权重及 KV，同时检查 HBM 工作区。",
            table(("GB/s/栈", "口径", "截距 (ms)", "合并斜率 (ms/请求)", "拟合最大残差 (ms)", "独立验证最大误差"),
                  ((r["rate"], r["mode"], fmt(r["intercept_ms"]), fmt(r["combined_slope_ms_per_request"]),
                    fmt(r["max_residual_ms"], 3), f'{max(limits[r["rate"],r["mode"]]):.3f}%') for r in fits)),
            "每个单元格为最大 batch / 节点吞吐（token/s）/ HBF 驻留占比 / prefetch1 的 HBM 是否放得下。",
            table(("GB/s/栈", "TPOT (ms)", *MODES), display),
            " · ".join(mlink(stage, name, label) for name, label in
                       (("frontier.csv", "容量全表"), ("validation.csv", "三点独立核对"),
                        ("capacity-vs-tpot.png", "容量曲线"), ("capacity-vs-tpot.pdf", "曲线 PDF")))]
    if failures:
        body += ["以下全域线性 TPOT 拟合未过 1% 验收。"
                 + "、".join(f"{rate} GB/s {mode} {error:.2f}%" for rate, mode, error in failures) + "。"]
    second = source / "device-system-validation.csv"
    if second.is_file():
        body += ["对失败的口径，改用同六点拟合每层 HBF 读时间，再通过原系统时间线计算 TPOT。"
                 "容量表仅在这种方法通过同一组三点验收时改用该预测，保留原线性预测单独对照。",
                 table(("GB/s/栈", "口径", "B", "预测 / 实测 (ms)", "相对误差"),
                       ((r["rate"],r["mode"],r["batch"],f'{fmt(r["estimate_ms"],3)} / {fmt(r["measured_ms"],3)}',
                         f'{fmt(r["error_pct"],3)}%') for r in rows(second))),
                 mlink(stage, "linear-frontier.csv", "原线性 TPOT 容量估计") + " · "
                 + mlink(stage, "device-system-validation.csv", "分解模型核对")]
    return "\n\n".join(body)


def deployment_report(source):
    data = rows(source / "deployment.csv")
    fits = json.loads((source / "fits.json").read_text())
    assert len(data) == 32
    body = ["Mooncake 单遍，decode 与 prefill 分离，KV 随请求抵达。每一步按当前 batch 和每卡驻留 KV 重算 TPOT。"
            "各组回放后排空所有请求，时间占比、队列均值与 p50、p99 按相同的 trace 到达窗口统计，排空时间单列。"
            "拟合区间外按线性外推，并单列时间占比。HBF 时钟使用 P3 的拟合，8 HBM 使用相同格式的 pilot "
            "行数据在 cascade、8 栈下取得时延并拟合。INT4 全 HBM 注意力使用 roofline 回退。",
            f"每卡原版 B200 输入容量为 {float(next(r['configured_gib_per_stack'] for r in data if r['mode'] == '8-HBM')):.3f}"
            " GiB/逻辑栈，四个逻辑栈只用于寿命模拟器的容量和排队。模型权重已在 180 GB 中扣除。"
            f"按默认段粒度的有效容量为 {next(r['effective_total_gib'] for r in data if r['mode'] == '8-HBM')} GiB/卡。"
            "容量紧张时采用相同的 packed 分配器和 FIFO admission。",
            table(("KV", "口径", "到达率", "p50 / p99 (ms)", ">100 ms 时间", "队列峰值 / 均值 / 末值",
                   "平均并发", "拟合区外时间"),
                 ((r["format"].upper(), r["mode"], f'{float(r["rate"]):g}×',
                   f'{fmt(r["p50_ms"])} / {fmt(r["p99_ms"])}', f'{fmt(r["over100_pct"])}%',
                   f'{r["peak_queued"]} / {fmt(r["mean_queued"])} / {r["end_queued"]}', fmt(r["mean_running"]),
                   f'{fmt(r["outside_fit_pct"])}%') for r in data)),
            mlink("5b", "deployment.csv", "32 组部署全数据") + " · " + mlink("5b", "fits.json", "时钟系数和训练范围")]
    body += ["按 p99 不超过 100 ms 且到达窗口结束时无队列的标准，各口径在所测到达率中的最高倍数如下。",
             table(("KV", "口径", "最高达标到达率", "较高负载表现"),
                   ((fmt_name, mode, f"{max(passed):g}×" if passed else "所测档均未达标",
                     f"4× p99 {fmt(last['p99_ms'])} ms，结束排队 {last['end_queued']}，峰值 {last['peak_queued']}")
                    for fmt_name in ("bf16", "int4") for mode in (*MODES, "8-HBM")
                    for group in [[r for r in data if r["format"] == fmt_name and r["mode"] == mode]]
                    for passed in [[float(r["rate"]) for r in group
                                    if float(r["p99_ms"]) <= 100 and int(r["end_queued"]) == 0]]
                    for last in [next(r for r in group if float(r["rate"]) == 4)])),
             "8 HBM 的排队由驻留容量和分配器制约。HBF 的 p99 超线反映 decode 带宽与算力时钟，"
             "排队和外推比例可以从同一行判断。"]
    return "\n\n".join(body)


def mixed_report(stage, source, dest):
    cases = Path((source / "cases-current").read_text().strip())
    data = rows(cases / "summary.csv")
    assert len(data) == 7
    (dest / "summary.csv").write_text((cases / "summary.csv").read_text())
    archive(cases, dest)
    body = ["128K，1024 GB/s/栈，B8。连续回放第 32–39 层，层间没有 GPU 计算空隙。"
            "每层 decode 写回 16 页，导入档额外以 2.632 GB/s/卡均匀抵达。"
            "主对照使用 die 阻塞，写完成时间从到达计。导入率各组相同，读得越久就会收到越多导入页。",
            table(("阻塞", "策略", "含导入", "写入页数", "8 层读 (ms)", "读增量 (ms)", "读写全完 (ms)",
                   "写 p95 (µs)", "写最大 (µs)", "HBM 缓冲 (KiB)"),
                  ((r["blocking"], r["policy"], r["prefill"], r["writes"], fmt(r["read_ms"], 3), fmt(r["read_extra_ms"], 3),
                    fmt(r["all_work_ms"], 3), fmt(r["write_p95_us"]), fmt(r["write_max_us"]), fmt(r["hbm_buffer_kib"], 1))
                   for r in data)),
            mlink(stage, "summary.csv", "连续读写对照")]
    return "\n\n".join(body)


def retry_report(stage, source, dest):
    source = Path((source / "cases-current").read_text().strip())
    archive(source, dest)
    data = json.loads((source / "summary.json").read_text())
    tr = rows(source / "tr-variation.csv")
    original = next(r for r in rows(HERE.parent / "preflight/reproduction.csv")
                    if r["GB/s cap"] == "1024" and r["submit"] == "refill")
    assert abs(data[0]["modeled_hbf_ms"] - float(original["HBF ms"])) < .001
    assert [r["p"] for r in data if r["mode"] == "same-address"] == [0, 1e-4, 1e-3, .01]
    assert [r["p"] for r in data if r["mode"] == "cold-same-plane"] == [1e-4, 1e-3, .01]
    ratios = [float(r["uniform_mean_us"])/float(r["fixed_4us"])-1 for r in tr]
    labels = {"same-address": "同地址", "cold-same-plane": "同 plane 冷页"}
    body = ["1024 GB/s/栈、128K、B8、Grade 2。七层抽样，原读完成后按概率重发。"
            "同地址重发可能命中设备读缓冲。每个概率再用同一批样本、在同一 plane 读一个未访问的已驻留页，"
            "确保产生额外 NAND 感测，用于估计绕过缓存时的资源开销。冷页沿用模型的固定 tR，"
            "重试参考值 1.75×tR 没有注入事件。零重试组与 A3 的设备计时一致。"
            "tR 蒙特卡洛是解析估计，按各 plane 实际页数独立抽样 3–5 µs，每段用最慢 plane。",
            table(("重发方式", "重试概率", "样本重读页", "缓冲命中", "实际感测", "全模型 HBF 读增量 (ms)",
                   *[m + " 增量 (ms)" for m in MODES]),
                 ((labels[r["mode"]], f'{r["p"]:g}', r["retry_pages"], r["retry_buffer_hits"], r["retry_media_reads"],
                   fmt(r["modeled_hbf_ms"]-data[0]["modeled_hbf_ms"], 6),
                   *(fmt(r["delta_ms_by_mode"][m], 6) for m in MODES)) for r in data)),
            f"相对固定 4 µs，均匀 tR 的最慢 plane 段均值增量为 {min(ratios)*100:.2f}%–{max(ratios)*100:.2f}%。"
            + mlink(stage, "tr-variation.csv", "逐层 Monte Carlo")]

    return "\n\n".join(body)


def window_report(stage, source):
    data = rows(source / "windows.csv")
    assert len(data) == 6
    r1, r2, r4, r8 = [float(r["physical_read_gb_s_stack"]) for r in data[:4]]
    return "\n\n".join([
        "1024 GB/s/栈、128K、B8。设备计时抽取 0、17、35、36、63、92、125 层。"
        "全模型 TPOT 按权重放置外推，8192 页窗口及 1024 页阈值只跑一次。",
        table(("在途页/plane", "补发阈值 (页)", "实测读 GB/s/栈", *[m + " (ms)" for m in MODES]),
              ((r["window_pages_per_plane"], r["threshold_pages"], fmt(r["physical_read_gb_s_stack"]),
                *(fmt(r[m]) for m in MODES)) for r in data)),
        f"窗口从每 plane 2 页降为 1 页，实测带宽下降 {100*(1-r1/r2):.2f}%。"
        f"增到 4 / 8 页时相对 2 页变化 {100*(r4/r2-1):+.2f}% / {100*(r8/r2-1):+.2f}%。",
        mlink(stage, "windows.csv", "窗口和阈值全表")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    dest = HERE / args.stage
    dest.mkdir(exist_ok=True)
    if args.stage == "5":
        from capacity import validated_frontier
        if validated_frontier(args.source):
            from datetime import datetime
            (args.source / "end").write_text(datetime.now().astimezone().isoformat(timespec="seconds") + "\n")
    archive(args.source, dest)
    if args.stage in ("2", "3", "4", "5a"):
        body = device_report(args.stage, args.source, dest)
    elif args.stage == "5":
        body = capacity_report(args.stage, args.source)
    elif args.stage == "5b":
        body = deployment_report(args.source)
    elif args.stage == "6":
        body = mixed_report(args.stage, args.source, dest)
    elif args.stage == "7":
        body = retry_report(args.stage, args.source, dest)
    elif args.stage == "8":
        body = window_report(args.stage, args.source)
    elif args.stage == "9":
        from optional import render
        body = render(args.source, dest)
    else:
        raise ValueError(args.stage)
    body += f"\n\n从仓库根目录运行优先实验脚本，参数为 {args.stage} 和新的运行目录。[复现入口](revised/run.sh)"
    (args.source / "body.md").write_text(body + "\n")


if __name__ == "__main__":
    main()
