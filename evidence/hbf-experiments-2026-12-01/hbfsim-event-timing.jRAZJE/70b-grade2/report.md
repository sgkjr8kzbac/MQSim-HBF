# 本次运行

布局 `striped_contiguous`，拓扑 `16x4`：16 通道 × 4 chip × 1 die × 16 plane（地址映射 cwdp）；核心通道合计 1024 GB/s，plane 规则 上游。子批 6956 个。机制分析的页位置：static。

## 机制分析

| 并行组 | Step | 层数 | 读页 | 轮数 | 子批轮数 | 最少轮数 | 核心通道下界轮数 | plane 利用率 | 均衡损失 | 感测放大 | 读放大 | 传输放大 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 80 | 56983552 | 13912 | 13912 | 13912 | 13912 | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |

## 读时间估计

tR = 4096 ns，每页传输 64 ns。理想下界：有效轮数 × tR、最忙核心通道的传输、最忙主机链路三者取大，不计命令开销，感测与传输完全重叠。估算：按核心通道逐轮累加命令、感测、R/B 和传输（含 cache read 的重叠），整层作为一次突发；按子批相加的估算与 MQSim 的运行方式对应。
注意：估算只在 HBF 命令模型（`--read-plane-ns 0 --coalesce-ns 1 --cache-read`）、tR = 4,096 ns 下与 MQSim 校准过，当前配置下未经验证。

| 并行组 | Step | 理想下界 ns | 估算 ns | 按子批估算 ns | 均衡部分 ns | 不均衡 ns | 协议 ns | 核心通道 ns | 开销 ns | 单块最多读次数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 56983552 | 253921904 | 253928780 | 56983552 | 0 | 0 | 0 | 196938352 | 256 |

## HBFSim

HBFSim 用时 308.787 s（die 阻塞：开）。

| Step | 读页 | HBFSim ns | rounds 估算 ns | 理想 HBF ns |
|---:|---:|---:|---:|---:|
| 0 | 56983552 | 89680807.0 | 253928780 | 56983552 |

原生 4 栈，UCIe 档位 2。每个全局子批最多 8192 页，完成后发下一批。

# 系统级评估

模型 `llama-3.1-70b`：80 层，hidden 8192，Q/KV head 64/8，head_dim 128，权重 141.10 GB。GPU `b200`：BF16 2250 TFLOP/s × 0.5，HBM 4 TB/s × 0.8，容量 90 GB（4 HBM stack，装法 `replace`）。

计算批 B = 4，HBF stack 4 个，完整批次 = 4；重叠方式 `serial`，KV 消费 `staged`，选择 `static`，KV 格式 `bf16`。每层 pre 34.5 µs、post 273.6 µs，lm_head 662.3 µs。

HBF 设备读时间取自 HBFSim 的逐层事件仿真。

GPU 计时：`aic`（`vllm 0.24.0`，提交 `6cd6f9686ab7`）。

## 每步结果

TPOT 单位 ms。tok/s 与 HBF/HBM 用 est（为空时见 bound 列）；等待占比是计算等待 HBF 的时间占各层时间之和的比例。

| Step | TPOT HBF est | TPOT HBF bound | TPOT HBM | HBF tok/s | HBM tok/s | HBF/HBM | HBF/HBM（bound） | GPU 计算 | 等待占比 | KV 全放 HBM 放得下 | HBF 方案 HBM 放得下 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 0 | 168.675 | 135.978 | 95.384 | 24 | 42 | 1.77 | 1.43 | 78.994 | 0.534 | 否 | 是 |

## 假设

- 线性层（QKV 投影、输出投影、MLP）和 lm_head 按 roofline 计时：max(2·B·P / F, P·w / BW)，F = tensor_flops × compute_eff，BW = hbm_bytes_s × memory_eff，w = weight_bits / 8。每个序列每步只有一个 query token（不考虑投机解码）；lm_head 每步一次。
- compute_eff = 0.5 是 prefill 的 MFU 数字（假设），用于 decode；按此值线性层在 B < 352 时受 HBM 带宽限制（B* = w·F / (2·BW)）。
- memory_eff = 0.8 是 decode 能达到的 HBM 带宽比例（假设）。
- tensor_flops 取 BF16 稠密峰值；weight_bits = 16 只决定权重字节，不改变算力。
- 权重放置为 `split`（HBF 侧 61.61 GB、HBM 侧 79.50 GB，占总权重 43.7%）：HBF 侧权重按固定条带均匀分布到所有 HBF stack 与 bank，对应读时间从 HBM 移到 HBF；norm、bias、RoPE、残差加法、embedding 查表和采样不计时间；norm 与 bias 权重不计容量。
- 注意力 FLOPs = 2 × (q_heads / kv_heads) × E。E 是被注意的 K、V 元素数：各数据张量（不含量化参数等辅助张量和选择元数据，含 HBM 层）读到的 token 数 × 维数，按 (请求, KV head) 汇总；K、V 读同一批 token 时E = A × (d_k + d_v)。没有 attended_elements 列时用 attn_dims × A。softmax、exp、缩放等逐元素运算忽略。
- 按 query head 选择 token 时，A 按 KV head 汇总，因此是上界。选择打分（如 Quest 页摘要、top-k）的 FLOPs 不计。
- 反量化时间 = dequant_ops / (vector_ops × compute_eff)，vector_ops = 75 TFLOP/s 取该 GPU 非 tensor FP32 峰值（假设），与注意力矩阵乘串行相加。
- HBFSim 在 4 个 stack 上并行执行完整批次，耗时按层汇总。
- est TPOT 使用 HBFSim 的逐层设备耗时（hbfsim_ns），bound TPOT 使用解析下界（bound_ns）。
- 层内 pre、注意力、post 依次执行；每层另加 layer_overhead_ns = 0 ns（kernel 启动等，假设）。
- HBM 基线：KV 以同一存储格式（64 B 粒度的 burst 字节加 HBM 层字节）全部从 HBM 读取，层时间 = pre + max(KV 字节 / BW, 注意力计算) + post。
- 容量：hbm_fits = 权重 + B × 每请求 KV 页占用 ≤ HBM 容量（KV 全放 HBM）；hbm_fits_hbf = 权重 + B × 每请求 HBM 层字节 + 预取缓冲 ≤ HBM 容量。HBM 容量按标称 GB 的十进制字节，比驱动报告的可用容量约小 7%，偏保守；激活、CUDA 上下文和内存碎片不计。
- HBM 按 memory_eff = 0.8 折算。HBFSim 计入本次配置的器件与主机接口时序。
- decode 追加写（新 token 的 KV 写入 HBF）以及 HBF 编程、擦除对读的干扰不计。
- serial + staged：HBF 读完一层写入 HBM 后再计算，层时间 = pre + h + a_staged + post，a_staged 计入 HBM 层与 HBF 层全部字节；写入 HBM 的开销不计；等待占比 = Σ h / T。
- serial 与 ideal 不计预取缓冲。
- 等待占比的分母 T 是各层时间之和，不含 lm_head 与 layer_overhead。
- 封装配置：attach = `replace`，有效 HBM 4 stack（90 GB、4 TB/s），HBF 4 stack。
- GPU 计时模式为 `aic`（AIConfigurator 实测查表，`vllm 0.24.0`，提交 `6cd6f9686ab7`）：decode 线性层（QKV、O、MLP、lm_head）查 GEMM 表，HBM 基线 decode 注意力查 generation_attention 表；KV 在 HBF 时的 decode 注意力不查表，仍用 HBF 后端读时间加解析计算量。超出表覆盖范围时回退到 roofline。
- AIC 查表带宽缩放：表数据在满配 8 HBM stack 下实测，当前 4 HBM stack 按 HBM 带宽比 0.5 缩放内存受限 SOL。
- AIC 查表回退：weights=split: HBF-resident linear layers use roofline compute/HBM split (AIC GEMM tables assume all weights reside in HBM)
