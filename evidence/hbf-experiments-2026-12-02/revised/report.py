"""Generate report sections from the revised experiment receipts."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"
PLAN = {
    "1": ("同节点寿命长回放", "15 分钟"),
    "2": ("C1 tR 与降带宽方式", "20 分钟"),
    "3": ("C3 405B 按档位配齐介质", "20 分钟"),
    "4": ("按 query 选页与公平 HBM 对照", "20 分钟"),
    "5": ("B6 TPOT 放宽后的容量", "20 分钟"),
    "5a": ("16K / 32K 短上下文边界", "15 分钟"),
    "5b": ("Mooncake 变步长部署对比", "45 分钟"),
    "6": ("C4 连续八层读写", "1–2 小时"),
    "7": ("C6 读重试与 tR 波动", "15 分钟"),
    "8": ("C2 / B7 在途窗口与阈值", "10 分钟"),
    "9": ("可选补测与回归", "按实际剩余时间"),
}
LEGACY = [
    ("B4", "已由 P1–P4 覆盖", "P1 已给出主要边界及 pilot 核对，取消剩余全层网格。64K 的 512 / 768 档移至第 9 项。"),
    ("B5", "已由 P1–P4 覆盖", "P2 已给出格式和窗口边界，B16 对照移至第 9 项。"),
    ("B6", "改为第 5 项", "容量主网格缩至 384 / 1024 GB/s，两档可选补测移至第 9 项。"),
    ("B7", "已由 P1–P4 覆盖", "补发口径复用 A3 和 P1。取消原提交方式总表，阈值改为第 8 项，少量 fence 点移至第 9 项。"),
    ("B8", "已由 P1–P4 覆盖", "P4 已复现两档串行混合与集中写回。"),
    ("B9", "已由 P1–P4 覆盖", "P4 已配对 51 个读点，写入回归移至第 9 项。"),
    ("C5 PD 固定步长", "已由 P1–P4 覆盖", "P3 固定步长对照重现相同磨损率，变步长部署对比改为第 5b 项。"),
    ("C3 70B", "取消", "405B 优先，70B 移至第 9 项。"),
    ("C7", "取消", "仅在第 9 项有余量时审查热模型来源。"),
]


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    if not data:
        return
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def table(headers, data):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, data)])


def prepare(text):
    if "| 5a |" in text:
        return text
    pattern = r"^\| B4 \|[\s\S]*?(?=^## A )"
    entries = [f"| {key} | {label} | {budget} | 待跑 |" for key, (label, budget) in PLAN.items()]
    legacy = table(("原计划", "状态", "原因"), LEGACY)
    replacement = "\n".join(entries) + "\n\n" + legacy + (
        "\n\n按编号顺序执行。稠密与固定窗口用四层 pilot，按 query 选页增加全层核对。"
        "原 B4 队列已停止，已完成测点保留于原运行目录。原任务的墙钟上限为 36 小时。\n\n"
    )
    text, count = re.subn(pattern, lambda _: replacement, text, flags=re.M)
    assert count == 1
    return re.sub(r"^待完成 B4、[^\n]*\n?", "", text, flags=re.M).rstrip() + "\n"


def long_life(source, dest):
    previous = rows(HERE.parent / "priority/P3/wear.csv")
    short = {(round(float(r["rate"]), 6), r["format"]): float(r["years_at_100k"])
             for r in previous if r["case"].startswith("rate-")}
    old = {"bf16": 2.29, "fp8": 4.35, "int4": 7.50}
    data = []
    for name in ("r", "half-r"):
        raw = source / name / "summary.csv"
        if not raw.exists():
            continue
        for r in rows(raw):
            rate, fmt = float(r["arrival_scale"]), r["format"]
            hottest = int(r["blocks_hottest_pe"])
            assert int(r["completed"]) == 12031 * (6 if name == "r" else 3)
            short_year = short[round(rate, 6), fmt]
            data.append({
                "rate": rate, "format": fmt, "sim_h": float(r["observation_s"]) / 3600,
                "completed": r["completed"], "avg_pec_per_day": float(r["avg_pec_per_day"]),
                "max_pec_per_day": float(r["max_pec_per_day"]), "hottest_erases": hottest,
                "avg_years_100k": float(r["years_mean_pe@1e+05"]),
                "max_years_100k": float(r["years_hottest_pe@1e+05"]),
                "p3_single_pass_max_years_100k": short_year, "old_24x_at_1x_max_years_100k": old[fmt],
            })
    write_csv(dest / "wear.csv", data)
    return "\n\n".join([
        "同节点寿命补充将 0.2552281× 重复 6 遍、0.1276140× 重复 3 遍，两组均约 23.2 模拟小时。"
        "P3 低到达率的部分压缩案例在单遍中最热块只擦 2–3 次，max_pec_per_day 易受少量擦除的离散计数影响而偏高。"
        "0.255× 是 GPU 全部时间用于 prefill 的供给上限。固定步长沿用 P3 的 100 ms。",
        table(("到达率", "KV", "模拟小时", "平均 P/E/天", "最热 P/E/天", "最热擦除次数",
               "100k 平均年数", "100k 最热年数", "P3 单遍最热年数", "旧 1× 长回放最热年数"),
              ((f'{r["rate"]:.6f}×', r["format"].upper(), f'{r["sim_h"]:.2f}',
                f'{r["avg_pec_per_day"]:.2f}', f'{r["max_pec_per_day"]:.2f}', r["hottest_erases"],
                f'{r["avg_years_100k"]:.2f}', f'{r["max_years_100k"]:.2f}',
                f'{r["p3_single_pass_max_years_100k"]:.2f}', f'{r["old_24x_at_1x_max_years_100k"]:.2f}')
               for r in data)),
        "[同节点长回放逐项数据](revised/1/wear.csv)" if data else "长回放尚无可用产物。",
        "从仓库根目录用已验证的 Mooncake trace 调用寿命脚本。",
        "```sh\npython \"$d/kv-study-endurance/run.py\" --trace \"$TRACE\" --output /path/to/new/r --rates 0.2552281 --repeat 6\n"
        "python \"$d/kv-study-endurance/run.py\" --trace \"$TRACE\" --output /path/to/new/half-r --rates 0.1276140 --repeat 3\n```",
    ])


def correct_fixed_window(text):
    fair = rows(HERE / "4/fixed-window-fair.csv")
    metrics = {r["mode"]: r for r in fair}
    for line in text.splitlines():
        if not line.startswith("| 128K / 1024 / BF16 / 近期 25% |"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        for i, mode in enumerate(("serial-staged", "prefetch1-staged", "serial-stream"), 1):
            cells[i] = re.sub(r"\([+-][0-9.]+%\)", f'({float(metrics[mode]["vs_b200_pct"]):+.1f}%)', cells[i], count=1)
        ref = fair[0]
        cells[-1] = f'B{ref["baseline_batch"]} · {float(ref["baseline_ms"]):.2f} · {float(ref["baseline_tok_s"]):.1f}'
        text = text.replace(line, "| " + " | ".join(cells) + " |", 1)
        break
    else:
        raise ValueError("Could not locate P2 fixed-window row")
    text = text.replace(
        "P3 的低到达率单遍中，最热块约只擦 2–3 次，离散计数会推高按天外推的 max_pec_per_day。",
        "P3 低到达率的部分压缩案例在单遍中最热块只擦 2–3 次，按天外推的 max_pec_per_day 易受离散计数影响。")
    text = text.replace("全 HBM BF16 对照使用稠密注意力。",
                        "该行的全 HBM BF16 对照读相同近期窗口和 sink。"
                        "[公平基线明细](revised/4/fixed-window-fair.csv)")
    p2 = HERE.parent / "priority/P2/boundaries.csv"
    points = rows(p2)
    for point in points:
        if point["keep"] == "0.25":
            point["vs_b200_pct"] = metrics[point["mode"]]["vs_b200_pct"]
    write_csv(p2, points)
    return text


def publish(stage, source):
    start, end = (datetime.fromisoformat((source / f).read_text().strip()) for f in ("start", "end"))
    minutes = (end - start).total_seconds() / 60
    status = int((source / "exit").read_text())
    state = f"{minutes:.1f} 分钟" + ("，有缺项" if status else "")
    text = prepare(README.read_text())
    if stage == "4":
        text = correct_fixed_window(text)
    text, count = re.subn(rf"^(\| {stage} \|.*\|) 待跑 \|$", rf"\1 {state} |", text, flags=re.M)
    assert count == 1
    if stage == "1":
        dest = HERE / stage
        dest.mkdir(exist_ok=True)
        body = long_life(source, dest)
        marker = "### P4 问题 5"
        text = text.replace(marker, f"#### 第 1 项 同节点寿命长回放\n\n{body}\n\n墙钟耗时 {state}。\n\n" + marker, 1)
    else:
        title = PLAN[stage][0]
        text = text.rstrip() + f"\n\n## 第 {stage} 项 {title}\n\n"
        text += (source / "body.md").read_text().strip() + f"\n\n墙钟耗时 {state}。\n"
    README.write_text(text)


if __name__ == "__main__":
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("stage", choices=PLAN)
    argp.add_argument("source", type=Path)
    args = argp.parse_args()
    publish(args.stage, args.source)
