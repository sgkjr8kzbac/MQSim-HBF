# MQSim-HBF

## 实验分支

本分支保留原有实验目录，便于复用历史命令。模拟器更新从 `master` 合入。运行新实验时请记录提交号、配置和数据来源，并将大体积输出放在本地 `runs/` 或仓库外。

- [历史研究说明](RESEARCH.md) · [研究计划](PLAN.md) · [研究报告](REPORT.md)
- [实验驱动](scripts/) · [早期脚本](evidence/scripts/) · [405B 与寿命实验](evidence/hbf-experiments-2026-12-02/)
- [重放结果与复现条件](evidence/replay-2026-12-12/README.md)。该批历史数据按 7% 预留比例生成，当前模拟器默认使用全部建模容量。

## 模拟器

MQSim-HBF 模拟大模型推理中 KV Cache 在 HBM 和高带宽闪存 HBF 之间的放置、读取和写入。输入可以是合成负载、请求轨迹或逐层 Token 访问记录。模拟器生成页级访问轨迹，估算读写时延、单步解码时间、吞吐量和擦写寿命。

`master` 提供模拟器、构建工具、示例和回归测试。研究脚本、历史报告与汇总结果见 `experiments` 分支。

## 安装

Linux 环境需要 Python 3.11 或更高版本。以下命令在仓库根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e . -r requirements-dev.txt
```

| 后端 | 用途 | 依赖与构建 |
|---|---|---|
| `rounds` | 解析估算、参数扫描 | Python 和 NumPy |
| `mqsim` | 命令级读写、擦除与块计数 | `git`、`make`、`g++`、GNU time。首次使用时从仓库内的固定版本源码构建 |
| `hbfsim` | 单栈及多栈事件级读时延 | Git、CMake 3.20+ 和 C++20 编译器。运行 `bash scripts/hbfsim_build.sh` 获取锁定的源码并构建 |

可选的 GPU 查表计时需要先执行 `bash scripts/aic_fetch.sh`。使用 `--timing aic` 时，模型会在输出中记录未命中性能表的算子及回退原因。

## 快速开始

最小 MQSim 运行（产出 `addr.npz`、`layers.npz`、`addr.json` 和 `config.json`）：

```bash
python3 -m hbf run --layers 1 --heads 2 --context 512 --blocks-per-plane 32
```

rounds 估算加 MQSim 抽查，输出 `check.json`：

```bash
python3 -m hbf check --layers 1 --heads 2 --context 512 --blocks-per-plane 32 --mode uniform_pages --fraction 0.25
```

只跑 rounds（不编译 MQSim 或 HBFSim），比较独立 plane 和 16 plane 联动：

```bash
python3 -m hbf run --backend rounds --layers 4 --context 8192 --mode uniform_pages --fraction 0.05 --plane-group 1 --plane-group 16
```

用 `--set section.key=value` 覆盖配置：

```bash
python3 -m hbf run --set backend.name=rounds --set kv.model=llama-3.1-8b --set kv.layout=striped_contiguous --set kv.context=8192 --set kv.format=kivi2 --set placement.batch=8 --set ext.system.gpu=b200
```

启用主机协议约束（UCIe 档位 2、每通道 MOCS = 256、`fcfs` 发射顺序）：

```bash
python3 -m hbf run --analysis-only --layers 4 --context 8192 --mode sink_recent --layout striped_contiguous --mocs 256 --host-order fcfs --ucie-grade 2
```

寿命解析模型：

```bash
python3 -m hbf lifetime --analytic --no-calibrate --model llama-3.1-8b --format bf16,kivi2 --workload long32k --rd-threshold 1e6
```

以上命令会打印输出目录并保存 `config.json` 和 `meta.json`。扫描参数时，`--output` 需要指定新的输出目录。全部选项见 `python3 -m hbf <子命令> --help`。

---

## 配置与命令

可用 TOML 或 JSON 描述一次运行，通过 `--set section.key=value` 临时覆盖配置。示例见 [单次运行](examples/run.toml) 和 [参数扫描](examples/sweep.json)。

| 子命令 | 用途 | 示例 |
|---|---|---|
| `hbf run` | 一次完整模拟或 rounds 分析 | `python3 -m hbf run examples/run.toml --set kv.format=fp8` |
| `hbf check` | 同一份地址轨迹同时跑 rounds 和事件级后端（默认 MQSim，`--backend hbfsim` 换成 HBFSim），输出 `check.json` | `python3 -m hbf check --backend hbfsim --layers 2 --context 4096` |
| `hbf sweep` | 按 JSON 网格扫描配置，汇总 `summary.csv` | `python3 -m hbf sweep examples/sweep.json --output runs/sweep` |
| `hbf lifetime` | 解析稳态（`--analytic`）或事件模拟（`--hours N`）寿命评估 | `python3 -m hbf lifetime --hours 24 --workload long32k` |
| `hbf system` | 对已有运行目录重算不同 GPU、重叠策略下的 TPOT（需要 `ext/system`） | `python3 -m hbf system RUN_DIR --overlap prefetch:1` |
| `hbf interference` | 对已有运行目录计算写入与刷新干扰的解析近似 | `python3 -m hbf interference RUN_DIR --write-gb-s 2.5` |

`python3 scripts/knee_summary.py runs/sweep --slo 50` 可按配置汇总满足 50 ms 单步时延约束的最大已测批量。详情见 [参数与输出](docs/usage.md)。

## 建模约定

- 默认 OCP 预设每栈 512 GiB，页大小 4 KiB，`op_ratio=0`。复现早期实验时请核对预留比例。[参数文件](hbf/configs/parameters.json)
- `--attach` 选择接入方式。`--kv-consume stream` 模拟流式消费，`--kv-consume staged` 计入 HBM 暂存写入与后续读取。`--overlap prefetch:1` 使用暂存并允许提前一层预取。
- 动态稀疏访问配合预取时，`--kv-release previous`、`current`、`query` 分别假设在上一层开始、当前层开始或当前层 QKV 投影完成时获知准确访问目标。筛选成本和预测误差需另行评估。

## 文档与测试

- [架构与地址映射](docs/architecture.md) · [输入轨迹](docs/traces.md) · [命令迁移](docs/cli-migration.md)
- [硬件参数依据](docs/research/params.md) · [建模范围](docs/spec-unmodeled.md)

```bash
python3 -m pytest -q -m 'not scale'
python3 -m pytest -q
```

第一条命令运行常规回归，第二条还会运行大规模 MQSim 测试。HBFSim 和真实 GPU 性能表的集成用例需要对应的可选依赖。

## 致谢与许可

- **MQSim**：CMU SAFARI [MQSim](https://github.com/CMU-SAFARI/MQSim)，许可见 [hbf/mqsim/LICENSE](hbf/mqsim/LICENSE)。
- **HBFSim**：[FlashLabAE/HBFSim](https://github.com/FlashLabAE/HBFSim)，MIT 许可，按需拉取到 `.build/hbfsim/`，本仓库不分发其源码。
- **Mooncake 轨迹**：[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) FAST'25 公开轨迹，Apache License 2.0，按需下载，不入仓。
