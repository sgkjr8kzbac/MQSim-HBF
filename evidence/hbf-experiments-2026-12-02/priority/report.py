"""Generate the priority README sections from HBFSim and lifetime receipts."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess

from measure import MODES, hbm_limit, perf

HERE = Path(__file__).resolve().parent
OLD = "origin/tmp/hbf-experiments-2026-12-01:evidence/hbf-experiments-2026-12-01"
P1 = [(128, r, "bf16", 1) for r in (384, 512, 768, 1024)] + [(64, r, "bf16", 1) for r in (384, 1024)]
P2 = [(128, r, f, 1) for f in ("fp8", "int4") for r in (384, 1024)] + [(128, 1024, "bf16", .25)]


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def csv_rows(path):
    return list(csv.DictReader(path.read_text().splitlines())) if path.is_file() else []


def table(columns, rows):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive_receipts(source, dest):
    for item in sorted(source.glob("*/experiment.json")):
        evidence = dest / "receipts" / item.parent.name
        evidence.mkdir(parents=True, exist_ok=True)
        for name in ("experiment.json", "hbfsim.cfg", "layers.csv"):
            (evidence / name).write_text((item.parent / name).read_text())
    for item in sorted(source.glob("boundary-*.json")):
        (dest / item.name).write_text(item.read_text())


def boundary_report(section, source, dest):
    archive_receipts(source, dest)
    jobs = P1 if section == "P1" else P2
    title = "问题 1 · HBF 带宽" if section == "P1" else "问题 2 · KV 压缩与近期窗口"
    rows, baseline, display, missing, validation = [], {}, [], [], []
    for ctx, rate, fmt, keep in jobs:
        tag = f"{ctx}k-{rate}-{fmt}-{keep:g}"
        measured = load(source / f"boundary-{tag}.json") or {}
        base_dir = source.parent / "p1" if fmt == "bf16" and section == "P2" else source
        capacity = hbm_limit(ctx, fmt)
        base = load(base_dir / perf.case_name(1024, ctx, capacity, fmt, pilot=True) / "experiment.json")
        b200, reference_tps = "—", None
        if base:
            b200_ms = base["all_hbm8_ms"]
            reference_tps = 1000 * capacity / b200_ms
            b200 = f"B{capacity} · {b200_ms:.2f} · {reference_tps:.1f}"
            baseline[ctx, fmt] = dict(context_k=ctx, format=fmt, batch=capacity, tpot_ms=b200_ms,
                node_token_s=reference_tps, aic_fallbacks="; ".join(base["all_hbm8_aic_fallbacks"]),
                hbm4_same_batch_ms=base["result"]["tpot_hbm_ns"] / 1e6 + base["tp_communication_ms"])
        else:
            missing.append(f"{ctx}K {fmt} 原版 B200 容量上限")
        cells = []
        for mode in MODES:
            info = measured.get(mode)
            if not info or not info["point"]:
                cells.append("—")
                missing.append(f"{tag} {mode} 边界")
                continue
            result = load(source / info["point"] / "experiment.json")
            nxt = load(source / info["next"] / "experiment.json")
            batch, tpot = info["batch"], result["tpot_band_ms"][mode]
            assert batch + 1 == nxt["batch"]
            assert tpot <= 100 and result["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]
            assert nxt["tpot_band_ms"][mode] > 100 or not nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"]
            tps = batch * 1000 / tpot
            fits = result["hbm_fit_by_mode"]["prefetch1-staged"]["hbf_fits_hbm"]
            read = result["result"]["hbf_read_est_ns"] / 1e6
            wait = result["hbf_wait_ms_by_mode"][mode] / tpot * 100
            occupied = result["hbf_resident_pages"] / result["hbf_usable_pages"] * 100
            delta = (tps / reference_tps - 1) * 100 if reference_tps is not None else None
            rows.append(dict(context_k=ctx, rate_gb_s_stack=rate, format=fmt, keep=keep, mode=mode,
                batch=batch, pilot_tpot_ms=tpot, next_tpot_ms=nxt["tpot_band_ms"][mode],
                next_hbm_fits=nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"], node_token_s=tps,
                hbf_read_ms=read, hbf_wait_pct=wait, prefetch_hbm_fits=fits,
                hbf_resident_gib=result["hbf_resident_pages"] * result["device"]["page_bytes"] / 2**30,
                hbf_resident_pct=occupied, hbf_address_span_pct=result["hbf_high_page"] / result["hbf_usable_pages"] * 100,
                hbm4_same_batch_ms=result["result"]["tpot_hbm_ns"] / 1e6 + result["tp_communication_ms"],
                vs_b200_pct=delta))
            diff = f" ({delta:+.1f}%)" if delta is not None else ""
            fit_text = "是" if fits else "否"
            cells.append(f"B{batch} · {tpot:.2f} · {tps:.1f}{diff}<br>{read:.2f} ms / {wait:.1f}% · {fit_text} · {occupied:.2f}%")
            if section == "P1" and ctx == 128 and rate == 1024:
                full = load(source / perf.case_name(rate, ctx, batch, fmt) / "experiment.json")
                if full:
                    full_ms = full["tpot_band_ms"][mode]
                    validation.append(dict(mode=mode, batch=batch, pilot_ms=tpot, full_ms=full_ms,
                                           error_pct=(tpot / full_ms - 1) * 100))
                else:
                    missing.append(f"1024 GB/s B{batch} 全层确认")
        display.append([f"{ctx}K / {rate} / {fmt.upper()}" + (" / 近期 25%" if keep < 1 else ""), *cells, b200])
    save(dest / "boundaries.csv", rows)
    save(dest / "all-hbm.csv", list(baseline.values()))
    save(dest / "full-vs-pilot.csv", validation)
    body = [f"### {section} {title}", "",
            "405B TP8，每卡 Grade 2、4 HBM + 4 HBF，36 层权重放 HBF。补发使用四栈合计 8,192 页上限、1,024 页阈值。边界用四个代表层测量并计入 TP8 通信。", "",
            "混合方案依次列 batch、TPOT（ms）、节点吞吐（token/s，括号内为相对原版 B200 的变化），以及 HBF 读时间、HBF 等待占 TPOT 比例、prefetch1 的 HBM 是否放得下、HBF 逻辑容量已用比例。已用容量包含驻留 KV 和 HBF 权重。原版 B200 列为 8 HBM 容量上限的 batch、TPOT（ms）、节点吞吐（token/s），容量按每卡 180 GB 减权重再除以每请求 KV，省略激活。", ""]
    if section == "P2":
        body += ["INT4 使用 group=128、fused=1。AIC 的 INT4 decode attention 回退至 roofline。25% 使用固定近期窗口加 sink 页，全部 BF16 KV 保持驻留，全 HBM BF16 对照使用稠密注意力。", ""]
    body += table(["上下文 / GB/s/栈 / KV", *MODES, "原版 B200 全 HBM"], display)
    if section == "P1":
        anchor = load(source / perf.case_name(1024, 128, 8, "bf16", pilot=True) / "experiment.json")
        if anchor:
            hbm4 = anchor["result"]["tpot_hbm_ns"] / 1e6 + anchor["tp_communication_ms"]
            assert abs(anchor["all_hbm8_ms"] - 35.1) < .2 and abs(hbm4 - 63.2) < .2
            body += [f"128K、B8 核对点加通信后，8 HBM 为 {anchor['all_hbm8_ms']:.2f} ms，4 HBM 为 {hbm4:.2f} ms。4 HBM 的全 HBM 结果仅作带宽对照，容量超限。", ""]
        if validation:
            error = max(abs(x["error_pct"]) for x in validation)
            details = "、".join(f"{x['mode']} B{x['batch']} {x['pilot_ms']:.5f} / {x['full_ms']:.5f} ms" for x in validation)
            flag = "，超过 0.5% 门槛" if error > .5 else ""
            body += [f"1024 GB/s、128K 的 pilot / 全 126 层为 {details}。最大相对差 {error:.6f}%{flag}。", ""]
        comparison = [r for r in rows if r["context_k"] == 128 and r["rate_gb_s_stack"] == 1024
                      and r["vs_b200_pct"] is not None]
        if comparison:
            deltas = " / ".join(f"{r['vs_b200_pct']:+.1f}%" for r in comparison)
            occupied = max(r["hbf_resident_pct"] for r in comparison)
            body += [f"问题 1。128K、1024 GB/s 下，三种口径的节点吞吐相对原版 B200 分别变化 {deltas}，HBF 占用最高 {occupied:.2f}%。", ""]
    else:
        v = csv_rows(HERE / "P1/full-vs-pilot.csv")
        if v:
            error = max(abs(float(x["error_pct"])) for x in v)
            flag = "，超过 0.5%，压缩结果保留这一误差风险" if error > .5 else ""
            body += [f"P1 的 BF16 pilot 与全层最大相对差 {error:.6f}%{flag}。", ""]
        dense = csv_rows(HERE / "P1/boundaries.csv")
        parts = []
        for mode in MODES:
            match = [r for r in rows if r["rate_gb_s_stack"] == 1024 and r["mode"] == mode and r["keep"] == 1]
            base = next((float(r["vs_b200_pct"]) for r in dense if r["rate_gb_s_stack"] == "1024"
                         and r["context_k"] == "128" and r["mode"] == mode), None)
            if base is not None and len(match) == 2 and all(r["vs_b200_pct"] is not None for r in match):
                parts.append(f"{mode} {base:+.1f}% / {match[0]['vs_b200_pct']:+.1f}% / {match[1]['vs_b200_pct']:+.1f}%")
        body += ["问题 2。1024 GB/s 下 BF16 / FP8 / INT4 相对各自全 HBM 基线的吞吐变化为 "
                 + "，".join(parts) + "。" if parts else "问题 2 的已测吞吐差见表。", ""]
    if missing:
        body += ["暂缺 " + "、".join(dict.fromkeys(missing)) + "。", ""]
    if rows:
        body += [f"[边界与下一整数](priority/{section}/boundaries.csv) · [全 HBM 对照](priority/{section}/all-hbm.csv) · [原始测点](priority/{section}/receipts/)", ""]
    return body


def lifetime_report(source, dest):
    archive_receipts(source, dest)
    data = load(source / "analysis.json") or load(source / "prefill.json")
    for path in source.glob("decode-timeseries-*.csv"):
        (dest / path.name).write_text(path.read_text())
    rows, wear = [], []
    body = ["### P3 问题 3、4 · Mooncake 重放与寿命", ""]
    if data:
        (dest / "analysis.json").write_text(json.dumps(data, indent=2) + "\n")
        r = data["rate"]
        body += [f"屋顶线用完整 405B 的 FLOP/token 和 8 卡 B200 的合计有效 FLOP/s，compute_eff=0.5，平均 prompt 12,035 token。节点 prefill 能力为 {data['node_prefill_tok_s']:,.0f} token/s，1× Mooncake 为 {data['mooncake_tok_s']:,.0f} token/s。r={r:.6f}，半档 {r/2:.6f}。该估算省略同节点 decode 与 prefill 的 GPU 资源争用。", "",
                 "sum_context 是节点全部正在 decode 的请求上下文之和。乘每 token 每 TP rank 的逻辑 KV 字节得每卡驻留量。用 1024 GB/s 稠密 pilot 拟合 TPOT(ms) = a + b × 每卡 KV(GiB) + c × batch。p50、p99 与最大值取活跃采样。超时占比按相邻采样间隔加权，分母包含空闲时段。", ""]
        for x in data["fit"]:
            rows.append([x["format"].upper(), x["mode"], f"{x['mean_ms']:.2f}",
                         f"{x['p50_ms']:.2f}", f"{x['p99_ms']:.2f}", f"{x['max_ms']:.2f}",
                         f"{x['over_100_share']*100:.1f}%", f"{x['max_fit_error_ms']:.3f} ms"])
    for stage in ("scaled", "pd"):
        for item in sorted((source / stage).glob("*/summary.csv")):
            for x in csv_rows(item):
                case, fmt = item.parent.name, x["format"]
                meta = load(item.with_name("meta.json"))
                step = meta["options"]["step_ms"]
                year = x["years_hottest_pe@1e+05"]
                wear.append(dict(case=case, format=fmt, rate=x["arrival_scale"], step_ms=step,
                                 max_pe_day=x["max_pec_per_day"], years_at_100k=year,
                                 completed=x["completed"], output_tokens=x["tokens_total"],
                                 trace_sha256=meta["trace_sha256"]))
                if stage == "scaled":
                    label = f"同节点 {float(x['arrival_scale']):.5f}×"
                else:
                    label = "PD " + case.removeprefix("pd-").removesuffix(f"-{fmt}")
                rows.append([fmt.upper(), f"{label} · {step:.2f} ms", "—", "—", "—", "—",
                             f"{float(x['max_pec_per_day']):.2f} P/E/天",
                             f"{float(year):.2f} 年" if year else "未观测到磨损"])
    save(dest / "wear.csv", wear)
    body += table(["KV", "部署或 TPOT 口径", "均值 (ms)", "p50 (ms)", "p99 (ms)", "最大值 (ms)",
                   ">100 ms 时间 / 磨损", "拟合最大残差 / 100k P/E 寿命"], rows)
    body += ["旧单遍 1× 的 BF16 / FP8 / INT4 为 114.4 / 68.6 / 45.8 P/E/天，对应 2.40 / 3.99 / 5.99 年。旧报告的 2.29 / 4.35 / 7.50 年来自 24 遍长回放。新同节点实验用旧脚本单遍重放。PD 以固定均值或 p99 步长近似随负载变化的步长。", ""]
    nfit = len(data["fit"]) if data else 0
    nscaled = sum(x["case"].startswith("rate-") for x in wear)
    npd = len(wear) - nscaled
    if nfit == 9 and nscaled == 6:
        over = " / ".join(f"{x['over_100_share']*100:.1f}%" for x in data["fit"] if x["format"] == "bf16")
        body += [f"问题 3、4。原始到达率的 BF16 在三种口径下超过 100 ms 的时间分别占 {over}。按节点 prefill 能力缩流后，各格式的磨损和预计寿命见表。", ""]
    else:
        body += [f"问题 3、4 当前完成 {nfit}/9 组拟合、{nscaled}/6 组缩流重放。", ""]
    prev = csv_rows(HERE / "P1/full-vs-pilot.csv")
    if prev:
        error = max(abs(float(x["error_pct"])) for x in prev)
        flag = "，超过 0.5%，以下估计保留该误差风险" if error > .5 else ""
        body += [f"P1 的 BF16 pilot 最大相对差为 {error:.6f}%{flag}。拟合系数、训练区间和超出区间的活跃时间占比见分析数据。", ""]
    body += [f"可选 PD 固定步长完成 {npd}/12 组。", ""]
    if data:
        evidence = ["[prefill 计算、TPOT 拟合与残差](priority/P3/analysis.json)"]
        evidence += [f"[{fmt.upper()} 逐点 TPOT](priority/P3/{path.name})" for fmt in perf.FORMATS
                     if (path := dest / f"decode-timeseries-{fmt}.csv").exists()]
        body += [" · ".join(evidence), ""]
    if wear:
        body += ["[磨损数据](priority/P3/wear.csv)", ""]
    return body


def conflicts_report(source, dest):
    from math import isclose

    def equal(a, b):
        if a == b:
            return True
        try:
            return isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-10)
        except ValueError:
            return False

    rows, gaps = [], []
    for group in ("results-read", "results-read-full"):
        old_path = f"{OLD}/kv-study-conflicts/{group}/summary.csv"
        raw = subprocess.check_output(["git", "show", old_path], text=True)
        old = {r["case"]: r for r in csv.DictReader(raw.splitlines())}
        refill, fence = ({r["case"]: r for r in csv_rows(source / label / "summary.csv")}
                         for label in (group, group + "-fence"))
        common = old.keys() & fence.keys() & refill.keys()
        if len(common) != len(old):
            gaps.append(f"{group} 有 {len(old)-len(common)} 点缺少配对")
        for case in sorted(common):
            x, f, r = old[case], fence[case], refill[case]
            changes = [k for k in x if not k.startswith("event_") and
                       (not equal(x[k], r[k]) or not equal(x[k], f[k]))]
            drift = [k for k in x if not equal(x[k], f[k])]
            rows.append(dict(case=case, group=group, pages=x["pages"], rounds=x["rounds"],
                media_page_pct=x["media_page_pct"], round_amplification=x["round_amplification"],
                old_fence_us=float(x["event_mean_layer_us"]), fence_us=float(f["event_mean_layer_us"]),
                refill_us=float(r["event_mean_layer_us"]), mechanism_differences=", ".join(changes),
                fence_differences=", ".join(drift)))
    save(dest / "read-comparison.csv", rows)
    mixed = source / "mixed"
    results = sorted(mixed.glob("summary-*.csv")) + sorted(mixed.glob("flush-step-b*/result.json"))
    mixed_diffs = []
    for file in results:
        name = file.parent.name + ".json" if file.suffix == ".json" else file.name
        raw = file.read_text()
        (dest / name).write_text(raw)
        old_name = file.name if file.suffix == ".csv" else f"{file.parent.name}/{file.name}"
        old_ref = f"{OLD}/kv-study-405b/sliding-read/mixed/{old_name}"
        old = subprocess.check_output(["git", "show", old_ref], text=True)
        if file.suffix == ".csv":
            before, after = (list(csv.DictReader(raw.splitlines())) for raw in (old, raw))
        else:
            before, after = ([json.loads(raw)] for raw in (old, raw))
        if len(before) != len(after) or any(
                current.keys() != ref.keys() or any(not equal(str(ref[k]), str(current[k])) for k in ref)
                for ref, current in zip(before, after)):
            mixed_diffs.append(name)
    body = ["### P4 问题 5 · 地址布局与读写冲突", "",
            "读回放沿用旧工作集、布局及地址顺序。表列 128K B8 固定种子。矩阵为三层设备抽样，重点组回放全 126 层。", ""]
    body += table(["128K B8 方案", "触发物理页 (%)", "读轮放大 (倍)", "旧 fence (µs/层)",
                   "新 fence (µs/层)", "refill (µs/层)"], [
        [r["case"].removeprefix("128k-b8-").removesuffix("-s97428")
         + ("（全层）" if r["group"] == "results-read-full" else ""), f"{float(r['media_page_pct']):.2f}",
         f"{float(r['round_amplification']):.2f}", f"{r['old_fence_us']:.3f}",
         f"{r['fence_us']:.3f}", f"{r['refill_us']:.3f}"]
        for r in rows if r["case"].startswith("128k-b8-") and r["case"].endswith("-s97428")])
    diffs = sum(bool(r["mechanism_differences"] or r["fence_differences"]) for r in rows)
    if rows:
        state = "一致" if not diffs else f"存在 {diffs} 个差异点，字段见 CSV"
        body += [f"问题 5。完成 {len(rows)} 个配对点，读轮数、触发页比例等机制指标和 fence 计时与旧值{state}。不同布局和选页策略的实际补发读时延见表。", "",
                 "[读矩阵逐点对照](priority/P4/read-comparison.csv)", ""]
    if gaps:
        body += ["待补 " + "、".join(gaps) + "。", ""]
    body += [f"可选 B8 完成 {len(results)}/4 份串行口径结果（512、1024 GB/s 与 B8、B12 集中写回）。串行口径在各层之间留有 GPU 计算间隙。", ""]
    if results:
        state = "发现差异 " + "、".join(mixed_diffs) if mixed_diffs else "数值与旧存档一致"
        body += [f"已生成的串行对照{state}。", ""]
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("P1", "P2", "P3", "P4"))
    parser.add_argument("source", type=Path)
    parser.add_argument("readme", type=Path)
    parser.add_argument("--status", default="0")
    args = parser.parse_args()
    source, section = args.source, args.section
    dest = HERE / section
    dest.mkdir(exist_ok=True)
    if section == "P3":
        body = lifetime_report(source, dest)
    elif section == "P4":
        body = conflicts_report(source, dest)
    else:
        body = boundary_report(section, source, dest)
    start, end = (datetime.fromisoformat((source / x).read_text().strip()) for x in ("start", "end"))
    state = "" if args.status == "0" else f"，退出码 {args.status}，表内保留已完成点"
    body += [f"墙钟耗时 {(end-start).total_seconds()/60:.1f} 分钟{state}。", "",
             f"从仓库根目录运行优先实验脚本，参数为 {section} 和运行目录。P3 使用同一目录中的 P1、P2 测点。[复现脚本](priority/run.sh)", ""]
    content = args.readme.read_text()
    marker = "## B3 70B 复刻 Exploring HBF Fig. 3"
    if "## 优先子集（P1–P4）" not in content:
        assert marker in content
        content = content.replace(marker, "## 优先子集（P1–P4）\n\n" + marker, 1)
    block = "\n".join(body).rstrip() + "\n\n"
    pattern = rf"^### {section} [\s\S]*?(?=^### P[1-4] |^## B3 |\Z)"
    if re.search(pattern, content, re.M):
        content = re.sub(pattern, lambda _: block, content, flags=re.M)
    else:
        content = content.replace(marker, block + marker, 1)
    args.readme.write_text(content)


if __name__ == "__main__":
    main()
