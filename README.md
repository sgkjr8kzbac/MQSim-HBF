# MQSim-HBF

## 实验分支

本分支保留原有实验目录，便于复用历史命令。模拟器更新从 `master` 合入。运行新实验时请记录提交号、配置和数据来源，并将大体积输出放在本地 `runs/` 或仓库外。

- [历史研究说明](RESEARCH.md) · [研究计划](PLAN.md) · [研究报告](REPORT.md)
- [实验驱动](scripts/) · [早期脚本](evidence/scripts/) · [405B 与寿命实验](evidence/hbf-experiments-2026-12-02/)
- [重放结果与复现条件](evidence/replay-2026-12-12/README.md)。该批历史数据按 7% 预留比例生成，当前模拟器默认使用全部建模容量。

## 模拟器

MQSim-HBF 是面向大模型推理的 HBM–HBF 异构存储模拟器。它根据模型结构、KV Cache 格式和数据布局，将 Token 访问映射到高带宽闪存（HBF）的物理页，估算读写开销及其对推理性能和闪存寿命的影响。

- **解码性能**　用合成负载或逐层 Token 访问轨迹，分析一次解码实际读取的页数、读放大、GPU 等待时间和吞吐量。
- **写入与寿命**　用合成请求或 Mooncake 等请求轨迹，评估 KV 写入、空间回收和刷新带来的擦写压力。

## 分支与资料

| 分支 | 用途 | 入口 |
|---|---|---|
| [master](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/master) | 模拟器开发、构建和回归测试 | [架构与地址映射](docs/architecture.md) · [配置示例](examples/) |
| [experiments](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/experiments) | 运行实验、查阅历史报告和已归档的实验结果 | [实验脚本](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/experiments/scripts) · [结果与复现条件](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/experiments/evidence) |
| [research/hbf-kv](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/research/hbf-kv) | KV 压缩、稀疏选读与物理页布局的早期探索 | [研究笔记](https://github.com/sgkjr8kzbac/MQSim-HBF/blob/research/hbf-kv/docs/research/hbf-kv-survey-review.md) · [真实张量实验](https://github.com/sgkjr8kzbac/MQSim-HBF/tree/research/hbf-kv/evidence/kv-real) |

新克隆的仓库默认检出 `master`。复现实验时用 `git switch experiments` 或 `git switch research/hbf-kv` 进入对应分支，按该分支记录的版本和配置运行。已使用 Git worktree 时，可用 `git worktree list` 查看各分支所在目录。

## 安装

在 Linux 上使用 Python 3.11 或更高版本，在仓库根目录执行以下命令。运行解析模型只需要 CPU 和 NumPy，示例中的 GPU 由参数模型模拟。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e . -r requirements-dev.txt
```

## 快速开始

### 模拟一次解码

[示例配置](examples/run.toml) 使用 `rounds` 解析后端，模拟 Llama 3.1 8B 在 B200 上的一个解码步。批量为 8，每个请求的上下文长度为 8192，KV 格式为 `kivi2`。配置文件指定级联接入和 HBM 暂存（`cascade` + `staged`），KV 从 HBF 读出后先写入 HBM，再供 GPU 读取。

`uniform_tokens` 按块抽样。这里每块 16 个 Token，5% 的目标比例向上取整后，每层每个 KV 头从 512 块中均匀抽取 26 块。KIVI2 还会完整读取 HBM 中最近 128 个 Token 的残差窗口，和抽样范围重叠的位置只计一次。

```bash
python3 -m hbf run examples/run.toml --output runs/demo
```

先打开 `runs/demo/report.md` 查看汇总。实际读页数取决于选中数据在物理页上的分布。`run` 要求输出目录尚未创建，重复运行时请更换 `--output` 路径，并同步调整后续命令的输入路径。

| `runs/demo/` 下的文件 | 关注的指标 |
|---|---|
| `analysis_layers.csv` | 各层读取页数 `pages`、读放大 `read_amplification`、估算读时延 `est_ns` |
| `system_layers.csv` | 各层反量化时间 `dequant_ns`、等待数据就绪的时间 `wait_est_ns` |
| `system_steps.csv` | HBF 读时延 `hbf_read_est_ns`、单步解码时间 `tpot_hbf_est_ns`、吞吐量 `tokens_per_s_hbf`、层内等待占比 `hbf_wait_share` |
| `config.json`、`meta.json` | 本次运行的完整配置与运行信息 |

本例采用串行调度，各层的 `wait_est_ns` 包含 HBF 读取和 HBM 暂存写入。`hbf_wait_share` 等于各层等待时间之和除以各层执行时间之和。若要计算等待占完整解码步的比例，请将各层等待时间之和除以同一步的 `tpot_hbf_est_ns`，后者还计入输出头等开销。

### 调整参数

用 `--set section.key=value` 覆盖 TOML 或 JSON 配置。以下命令演示如何将 KV 格式改为 FP8。FP8 与 KIVI2 的残差窗口策略不同，即使抽样种子相同，实际参与注意力计算的 Token 集合也可能不同。单独比较位宽影响时应固定访问集合。

```bash
python3 -m hbf run examples/run.toml --set kv.format=fp8 --output runs/demo-fp8
```

第一条命令比较 Plane 独立工作与 16 个 Plane 联动的差异。第二条命令设置主机协议约束，使用 UCIe 档位 2，每通道 MOCS 为 256，按到达顺序发射。

```bash
python3 -m hbf run --backend rounds --layers 4 --context 8192 --mode uniform_pages --fraction 0.05 --plane-group 1 --plane-group 16
python3 -m hbf run --analysis-only --layers 4 --context 8192 --mode sink_recent --layout striped_contiguous --mocs 256 --host-order fcfs --ucie-grade 2
```

### 估算闪存寿命

用 `long32k` 请求负载比较 BF16 和 KIVI2 的稳态擦写压力。命令会打印输出目录，结果见 `endurance_summary.csv` 和 `report.md`。

```bash
python3 -m hbf lifetime --analytic --no-calibrate --model llama-3.1-8b --format bf16,kivi2 --workload long32k --rd-threshold 1e6
```

### 用事件级后端核对读时延

| 后端 | 用途 | 依赖与构建 |
|---|---|---|
| `rounds` | 解析估算、参数扫描 | Python 和 NumPy |
| `mqsim` | 命令级读写、擦除与块计数 | `git`、`make`、`g++`、GNU time。首次使用时从仓库内的固定版本源码构建 |
| `hbfsim` | 单栈及多栈事件级读时延 | Git、CMake 3.20+ 和 C++20 编译器。运行 `bash scripts/hbfsim_build.sh` 获取锁定的源码并构建 |

安装 MQSim 构建依赖后，第一条命令运行小规模页访问模拟，生成 `addr.npz`、`layers.npz` 和 `addr.json` 等文件。第二条命令在同一份地址轨迹上比较 `rounds` 和 MQSim，结果见 `check.json`。

```bash
python3 -m hbf run --layers 1 --heads 2 --context 512 --blocks-per-plane 32
python3 -m hbf check --layers 1 --heads 2 --context 512 --blocks-per-plane 32 --mode uniform_pages --fraction 0.25
```

---

## 参数扫描与结果分析

[扫描示例](examples/sweep.json) 同样采用 `cascade` + `staged`，使用上下文长度为 1024 的稠密负载，组合了 BF16、FP8 两种 KV 格式和 1、2、4 三个批量。每次扫描使用新的输出目录。第二条命令读取 `summary.csv`，按格式汇总满足 50 ms 单步时延约束的最大已测批量。

```bash
python3 -m hbf sweep examples/sweep.json --output runs/sweep
python3 scripts/knee_summary.py runs/sweep --slo 50
```

前两条命令复用 `runs/demo`，分别重算动态选读时延和估算写入干扰。第一条用 `query` 模拟当前层完成 QKV 投影后才确定读取目标的情形，即使有预取缓冲，也要等到此时才能发起相应读取。最后一条在另一组配置上核对读时延，需要先构建 HBFSim。

```bash
python3 -m hbf system runs/demo --overlap prefetch:1 --kv-release query --output runs/prefetch
python3 -m hbf interference runs/demo --write-gb-s 2.5 --output runs/interference
python3 -m hbf check --backend hbfsim --layers 2 --context 4096
```

寿命评估也支持按时间推进的事件模拟，例如 `python3 -m hbf lifetime --hours 24 --workload long32k`。更多选项见 `python3 -m hbf <子命令> --help` 和 [参数与输出](docs/usage.md)。

## 建模约定

- **容量**　默认 OCP 预设每栈 512 GiB，页大小 4 KiB，`op_ratio=0`，使用全部建模容量。部分历史实验使用 7% 预留空间，复现时以对应实验记录为准。[设备参数](hbf/configs/parameters.json)
- **数据路径**　`--attach` 指定接入方式，`--kv-consume` 指定 KV 的消费方式。默认组合为 `cascade` 和 `stream`，即级联接入、流式消费。单次运行和参数扫描的示例配置均显式选用 `staged`，计入 HBM 暂存的写入和后续读取。
- **预取**　`--overlap prefetch:1` 通过 HBM 暂存，最多提前一层发起读取。动态选读时，`--kv-release previous`、`current`、`query` 分别假设在上一层开始、当前层开始或当前层 QKV 投影完成时获知准确目标。筛选成本和预测误差需另行评估。
- **GPU 计时**　默认使用 `roofline` 估算。`--gpu` 接受 [GPU 预设](hbf/ext/system/gpus.json) 或自定义 JSON。使用 AIConfigurator 性能表时，先执行 `bash scripts/aic_fetch.sh`，再指定 `--timing aic`。输出会记录未命中的算子及回退原因。

## 文档与测试

- [架构与地址映射](docs/architecture.md) · [输入轨迹](docs/traces.md) · [命令迁移](docs/cli-migration.md)
- [硬件参数依据](docs/research/params.md) · [建模范围](docs/spec-unmodeled.md)

常规回归也会调用 MQSim 和 HBFSim。请先准备上表中两个后端的构建依赖，首次获取 HBFSim 源码需要网络。

```bash
python3 -m pytest -q -m 'not scale'
python3 -m pytest -q
```

第一条命令运行常规回归，第二条还会运行大规模 MQSim 测试。使用真实 GPU 性能表的集成用例还需准备 AIConfigurator 数据。

## 致谢与许可

- **MQSim**：CMU SAFARI [MQSim](https://github.com/CMU-SAFARI/MQSim)，许可见 [hbf/mqsim/LICENSE](hbf/mqsim/LICENSE)。
- **HBFSim**：[FlashLabAE/HBFSim](https://github.com/FlashLabAE/HBFSim)，MIT 许可，按需拉取到 `.build/hbfsim/`，本仓库不分发其源码。
- **Mooncake 轨迹**：[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) FAST'25 公开轨迹，Apache License 2.0，按需下载，不入仓。
