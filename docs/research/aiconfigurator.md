# AIConfigurator 调研：能否用作 GPU 计时的实测查表

目的：评估能否用 NVIDIA AIConfigurator 的实测算子耗时表，替代或核对 `ext/system` 的 roofline 计时（待定清单第 8 项）。本次只读调研，没有改代码。

## 结论

可以用。许可证、GPU 和模型覆盖都满足需要。建议直接读取它的数据表，自己做插值，不依赖它的 Python 包（理由见第 4 节）。

抽查发现，roofline 对 B200 上 decode 尺寸的矩阵乘法偏乐观：小矩阵乘法实测比 roofline 慢 1.4–1.9 倍，大矩阵乘法慢 1.1–1.25 倍（第 3 节）。KV 放在 HBF 时，HBF 读时间是大头，这个误差对 TPOT 影响不大；但它会直接影响 HBM 基线的 TPOT，从而影响第 1 项“HBF 与 HBM 的差距”。

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 仓库 | https://github.com/ai-dynamo/aiconfigurator ，本次查看提交 `6cd6f96`（2026-10-28） |
| 许可证 | Apache-2.0（仓库 LICENSE；数据目录的 yaml 文件头也标 `SPDX-License-Identifier: Apache-2.0`） |
| 项目状态 | 0.12.0 是兼容版本，后续开发转到 AISimulate（`docs/aisimulate_migration.md`）。迁移说明要求等 `aisimulate==0.12.0` 正式发布后再切换，Python API 可能变化 |
| 数据位置 | `src/aiconfigurator/systems/data/<system>/<op>/<framework>/<version>/*.parquet` |

## 2. 覆盖范围

- **GPU**：A100、H100（SXM/PCIe）、H200、B200、B300、GB200、GB300、L40S、RTX PRO 6000 等。
- **框架**（以 B200 为例）：TensorRT-LLM 1.3.0rc20 / rc23、SGLang 0.5.14 / 0.5.16、vLLM 0.24.0。
- **模型**：支持矩阵 `systems/support_matrix/<system>.csv` 里，Llama-3.1-8B、Llama-3.1-70B、Qwen3-235B-A22B 在 B200、H100、H200 上都是 PASS。
- **算子表**：`gemm`、`attention`（context / generation）、`moe`、`comm`、`mla`、`quantize`、`sparse_attention` 等。不在覆盖范围内的组合，它会退回到较粗的估算模式（官方文档的说明）。

## 3. 数据格式与抽查

**GEMM 表**（`gemm_perf.parquet`，B200 / vLLM 0.24.0 共 142,968 行）：

- 列：`gemm_dtype`（`bfloat16`、`fp8`、`fp8_block`、`nvfp4`）、`m`、`n`、`k`、`latency`（毫秒）、`kernel_source`。
- `m` 有 74 个取值（1–32,768）。`n` 和 `k` 各 22 个取值：32、64、128、256、512、768、1024、1536、2048、2560、3072、3584、4096、5120、6144、7168、8192、10240、12288、16384、51200、65536。
- 模型的实际尺寸不一定在网格上，比如 Llama-3.1-8B 的 gate_up（n = 28,672）和 down（k = 14,336），需要插值。16,384 到 51,200 之间网格很稀，插值精度要专门核对。

**注意力表**（`generation_attention_perf.parquet`、`context_attention_perf.parquet`）：

- 列：`batch_size`、`isl`、`num_heads`、`num_key_value_heads`、`head_dim`、`kv_cache_dtype`（`bfloat16`、`fp8`）、`step`（上下文长度）、`latency`、`power`。
- decode 注意力：`batch_size` 为 1–2,048，`step` 最大到 131,071，`head_dim` 为 64–512。
- **测量时 KV 放在 HBM**，所以 decode 注意力不能直接查表用于 KV 在 HBF 的场景（见第 4 节）。

**抽查：B200 bf16 GEMM 实测与我们 roofline 的对比**

roofline 取 `max(权重字节 / (8 TB/s × 0.8), 计算量 / (2.25 PFLOP/s × 0.5))`，和 `ext/system` 的参数一致。

| m | n | k | 实测 (µs) | roofline (µs) | 实测 / roofline |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 4,096 | 9.7 | 5.2 | 1.86 |
| 1 | 6,144 | 4,096 | 10.9 | 7.9 | 1.38 |
| 256 | 4,096 | 4,096 | 10.5 | 7.6 | 1.38 |
| 1 | 16,384 | 4,096 | 23.6 | 21.0 | 1.12 |
| 64 | 16,384 | 4,096 | 23.5 | 21.0 | 1.12 |
| 1 | 4,096 | 16,384 | 26.1 | 21.0 | 1.24 |

小矩阵乘法有约 4–5 µs 的固定开销，roofline 没有体现。

## 4. 接入方案建议

**方案选择**

| 方案 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| 依赖它的包 | 安装 `aiconfigurator-core`，调用它的查询接口 | 直接用它的插值引擎（Rust 实现） | 依赖重（Rust 引擎、pandas、matplotlib 等）；正在迁移到 AISimulate，接口可能变 |
| **直接读数据表（建议）** | 固定提交号，像 HBFSim 一样拉取到 `.build/`，只抽出需要的表，转成 npz，自己做对数空间插值 | 依赖轻（只在抽取时用 pyarrow）；不受接口变化影响；版本可复现 | 插值要自己写，并验证 |

**哪些部分查表**

| 部分 | 时间来源 |
|---|---|
| prefill（数据都在 GPU 的 HBM 里） | GEMM 表 + context attention 表 |
| decode 线性层（权重在 HBM） | GEMM 表 |
| decode 注意力，KV 在 HBF | 不查表：KV 读时间由 HBF 后端给出，注意力计算量用解析式 |
| decode 注意力，HBM 基线 | generation attention 表 |
| MoE、多卡通信（以后需要时） | `moe`、`comm` 表 |

**放置**：作为 `ext/system` 的可选时钟（例如 `clock = "aic"`），roofline 保留为默认和后备；删掉扩展不影响核心。提交号和所用框架、版本记进 `meta.json`。

**验收**

1. 自写插值与它的引擎对比：在一个临时环境里装 `aiconfigurator-core==0.12.0`，抽 Llama-3.1-8B/70B 的实际尺寸各若干点，误差要求在 5% 以内。
2. 用查表时钟重算第 1 项的 HBM 基线 TPOT 和 HBF TPOT，报告和 roofline 的差别。

## 5. 风险

- 网格在大尺寸处很稀（n、k 从 16,384 直接跳到 51,200），插值误差要单独验证。
- 部分表标注为从其他版本复用（`reuse.yaml`，`provenance: legacy`），不全是同一版本实测。
- 数据随框架版本变化，结论要注明框架和版本。
- 表反映的是某个框架的内核实现，不代表理论最优。

## 参考

- [NVIDIA 技术博客：Removing the Guesswork from Disaggregated Serving](https://developer.nvidia.com/blog/removing-the-guesswork-from-disaggregated-serving)
- [NVIDIA Dynamo 文档：AI Configurator reference](https://docs.nvidia.com/dynamo/additional-resources/ai-configurator-reference.md)
- SPLASH（arXiv 2609.23816）§6.1：用 AIConfigurator 的 B200 内核表配合 Vidur 服务模拟。
