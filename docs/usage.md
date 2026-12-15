# 参数与输出

一次运行可以用一个 TOML 或 JSON 文件描述，分 7 个节，再用 `--set section.key=value` 临时覆盖：

```toml
[device]
topology = "ocp"              # 32 core 通道 × 2 die × 16 bank = 1,024 bank
pages_per_block = 256         # 假设值，见 hbf/configs/parameters.json

[trace]
mode = "uniform_tokens"
select_tokens = 16
fraction = 0.05
seed = 1

[kv]
model = "llama-3.1-8b"
layout = "striped_contiguous"
context = 8192
format = "kivi2"

[placement]
batch = 8
alloc = "packed"

[backend]
name = "rounds"               # "rounds"、"mqsim" 或 "hbfsim"

[ext.system]
gpu = "b200"
attach = "cascade"
kv_consume = "staged"
overlap = "serial"
```

## 扫描和寿命评估

拐点汇总命令为 `python3 scripts/knee_summary.py SWEEP_DIR --slo 50`。它读 `hbf sweep` 的输出，按除批大小以外的参数分组，给出每组的拐点批大小 B*、TPOT、吞吐、KV 占用、容量利用率和 HBF 带宽利用率。

- `summary.csv` 中的 `tokens_per_s_hbf` 和 `tokens_per_s_hbm` 按总输出 token 数除以总耗时计算。逐步速率的算术平均另存为 `mean_step_tokens_per_s_hbf` 和 `mean_step_tokens_per_s_hbm`。拐点表对不同种子的实验等权平均。
- `kv_bytes` 统计 HBF 驻留 KV，跨层共享页只算一次。每步平均 HBF 读量 `hbf_read_bytes` 等于 KV 传输量与权重传输量之和，分别见 `hbf_kv_transfer_bytes` 和 `hbf_weight_transfer_bytes`。单栈模拟多栈时，KV 按总批量与模拟批量之比折算，权重按全部分片计算一次。
- `tested_batches` 包括容量超限和运行失败的批量。任一种子超限或失败，该批量就不参与选点。超限批量列在 `hbm_infeasible_batches`，其他失败列在 `failed_batches`。有达标点且存在其他失败时标记 `incomplete`。旧版精简结果若缺少恢复权重或跨层复用所需的数据，相关指标可能留空，需重新运行扫描。

寿命模拟的常用选项：

| 选项 | 含义 |
|---|---|
| `--alloc` | 放置策略：`packed`、`dedicated`、`hbm_decode`、`vllm_pool` |
| `--partition` | 段大小：`none`（1,024 bank）、`channel`（64）、`die`（16） |
| `--prefill` | `disaggregated`（默认）或 `colocated` |
| `--reclaim`、`--victim` | 回收方式（`evict`、`compact`）和选段规则（`greedy`、`cost_benefit`） |
| `--rd-threshold`、`--retention-h` | 读干扰阈值 X、保持期 |
| `--requests-csv`、`--requests-retain-s` | 请求级轨迹、前缀保留时间 |
| `--separate-prefix` | 共享前缀使用独立写入前沿 |
| `--stacks`、`--stack-policy`、`--stack-assign`、`--prefix-scope` | stack 数与多 stack 放置（`--stack-policy` 默认 `none`：按 stack 平分负载、只模拟一个 stack） |
| `--prefix-mode`、`--prefix-block-tokens`、`--retain-kv` | 前缀按整组或按块管理、块大小、完成后保留哪些 KV |
| `--prefill-write-model` | 写读干扰里 prefill 写入按平均速率（`average`，默认）或按到达过程（`arrival`） |
| `--lifetime-bucket`、`--admission-cap`、`--low-watermark`、`--evict-watermark`、`--compact-watermark` | 按寿命分组的写入前沿、准入与回收水位 |
| `--m5`、`--block-unit` | 写读干扰模型（默认 `gaps`）与阻塞单位（`die` 或 `bank`） |
| `--gpu`、`--timing`、`--attach`、`--hbm-stacks`、`--weights` | TPOT 时钟的 GPU、计时方式、装法和权重位置（需要 `ext/system`） |

寿命事件模拟的 `mean_scheduled_tpot_ms` 是解码时钟实际使用的平均步时，计入上一量子的干扰反馈。
`tpot_m5_ms` 则用各量子的干扰估算汇总。时间序列的 `scheduled_tpot_ms` 记录最近完成量子的时钟步时。

## 请求和 Token 轨迹

除内置负载预设（`chat`、`long32k`、`agentic`、`reasoning`）和合成模式外，支持两类外部轨迹，字段定义与许可见 [docs/traces.md](traces.md)。

**请求级（Mooncake FAST'25）**：数据不入仓，用脚本下载到 `.build/traces/mooncake/` 并校验 SHA-256。`conversation_trace.jsonl` 共 12,031 条请求，约 3 MB，Apache-2.0。

```bash
bash scripts/download_mooncake.sh
```

统一 CSV 格式为 `arrival_s,prompt_tokens,output_tokens[,prefix_id]`（可选 `prefix_tokens` 列）。导入 Mooncake 时按 512 token 块哈希自动识别共享前缀组。可以直接驱动寿命模拟，并与合成稀疏模式组合：

```bash
python3 -m hbf lifetime --requests-csv .build/traces/mooncake/conversation_trace.jsonl --requests-retain-s 300 --stacks 4 --hours 24 --mode uniform_tokens --fraction 0.1 --rd-threshold 1e5
```

**token 级（`access.csv`）**：表头为 `step,layer,kv_head,kind,op,token_start,token_end,bits`，用 `python3 -m hbf run --access-csv PATH` 导入。GPU 采集脚本预留在 `hbf/frontend/trace/capture/`。
