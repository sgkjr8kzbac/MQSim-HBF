"""Write a short report from validated boundary and mitigation CSVs."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(row, key, digits=2):
    return f"{float(row[key]):,.{digits}f}"


knees = rows("slo-knees.csv")
mitigation = rows("kv-mitigation.csv")
base = mitigation[0]
text = [
    "# 70B HBF 带宽与 100 ms TPOT",
    "",
    "本实验复刻 Exploring HBF Fig. 3 的容量受带宽限制现象。"
    "模型和封装采用本地设置，因此论文的绝对吞吐可作为背景。 "
    "[Exploring HBF §III–IV](https://arxiv.org/html/2608.13868v1)",
    "",
    "## 固定条件",
    "",
    "- B200，4 HBM + 4 HBF 替换式配置。HBM 90 GB，HBF 四栈原始容量共 2 TiB。"
    "沿用前端 7% 预留，可分配容量约 1,904.64 GiB。",
    "- Llama 3.1 70B BF16，32,768 token 上下文，80 层。"
    "前 36 层权重驻留 HBF，约 61.61 GB，其余约 79.50 GB 在 HBM。"
    "完整 BF16 KV 始终驻留 HBF。",
    "- HBF 每栈 16 die × 64 plane，4 KiB 页，512 个块/plane，256 页/块。"
    "主机链路固定 Grade 2，单栈 1,536 GB/s。NAND 页读时延固定 4.096 µs。"
    "四档只改变栈内 NAND 通道读带宽。",
    "- HBFSim 回放全部 80 层的物理读轨迹，四个 stack 并行，"
    "8,192 页全局子批串行提交。TPOT 采用 serial / staged，"
    "B200 HBM 驻留算子使用 AIConfigurator 的 vLLM 0.24.0 实测表（6cd6f9686ab7）。"
    "HBF 权重层的 GPU 计算使用仓库解析模型。",
    "- 每点模拟一个稳态 decode step。容量扣除了已驻留的权重、完整 KV、布局填充和权重对齐。"
    "剩余容量以四栈可分配空间为分母。",
    "",
    "## 稠密 KV 的 batch 边界",
    "",
    "| 每栈 NAND 上限 (GB/s) | 每栈实际模拟读带宽 (GB/s) | 最大 batch | TPOT (ms) | 下一 batch / TPOT (ms) | HBF 剩余 (GiB) | 剩余比例 |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for row in knees:
    text.append(
        f"| {row['nand_gb_s_per_stack']} | {fmt(row, 'actual_read_gb_s_per_stack', 1)} "
        f"| {row['max_batch_within_100ms']} | {fmt(row, 'max_batch_tpot_ms')} "
        f"| {row['next_batch']} / {fmt(row, 'next_batch_tpot_ms')} "
        f"| {fmt(row, 'hbf_unallocated_gib_at_max_batch', 1)} "
        f"| {fmt(row, 'hbf_unallocated_pct_at_max_batch', 1)}% |"
    )
text.extend([
    "",
    "四档均完整回放了临界点两侧的相邻 batch。对更大的整数 batch，用"
    "每个独立子批的首个页感测时间加上通道传输下界，再加同一 AIC 系统模型的 GPU/HBM 时间，"
    "排除了满足 100 ms 的可能。 [完整边界点](dense-points.csv) · [延迟下界](dense-lower-bounds.csv)",
    "",
    "## 临界点减少 KV 读页",
    "",
    f"选择 {base['core_gb_s_per_stack']} GB/s 档、batch {base['batch']}。"
    "固定每个请求的驻留容量和权重，保留开头 16 个 token 和最近一段窗口。"
    "用 HBFSim 实际回放的 4 KiB KV 页数衡量读量。此处评估读流量和时延，模型质量需另行评估。",
    "",
    "| KV 读页减少 | 实际少读的页 | HBF 读时间 (ms) | GPU + HBM (ms) | TPOT (ms) | TPOT 减少 (ms) |",
    "|---:|---:|---:|---:|---:|---:|",
])
for row in mitigation:
    text.append(
        f"| {fmt(row, 'kv_pages_saved_pct')}% | {int(row['kv_pages_saved']):,} "
        f"| {fmt(row, 'hbf_ms')} | {fmt(row, 'gpu_hbm_ms')} "
        f"| {fmt(row, 'tpot_ms')} | {fmt(row, 'tpot_saved_ms')} |"
    )
text.extend([
    "",
    "[KV 减读明细](kv-mitigation.csv) · [图 PNG](fig3-mechanism.png) · [图 PDF](fig3-mechanism.pdf)",
    "",
    "## 复跑",
    "",
    "在 HBF 仓库根目录运行实验脚本，将实验目录复制到新路径后重建各点。"
    "每点另存 HBFSim 配置、层时延、子批时延、统计和 AIC 配置。"
    "脚本使用仓库中已编译的 HBFSim 和本地算子表。",
    "",
    "```bash",
    "bash /path/to/experiment/run-full.sh '384 2' '384 3' '512 3' '512 4' '768 5' '768 6' '1024 6' '1024 7' '1024 7 0.95' '1024 7 0.75'",
    "$HBF_PYTHON /path/to/experiment/dense_bound.py",
    "$HBF_PYTHON /path/to/experiment/summarize.py",
    "```",
    "",
    "最后两步要求把仓库根目录加到 `PYTHONPATH`。生成图需要 Matplotlib。",
    "",
])
(ROOT / "report.md").write_text("\n".join(text))
