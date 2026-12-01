# 本次运行

布局 `striped_contiguous`，拓扑 `ocp`：32 通道 × 2 chip × 1 die × 16 plane（地址映射 ocp）；核心通道合计 512 GB/s，plane 规则 independent，T-CMD 每 plane 步长 ns 0，合并窗口 ns 1，T-CACHE 开。子批 80 个。机制分析的页位置：static。

## 机制分析

| 并行组 | Step | 层数 | 读页 | 轮数 | 子批轮数 | 最少轮数 | 核心通道下界轮数 | plane 利用率 | 均衡损失 | 感测放大 | 读放大 | 传输放大 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 80 | 655360 | 640 | 640 | 640 | 1280 | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 |

## 读时间估计

tR = 4096 ns，每页传输 256 ns。理想下界：有效轮数 × tR、最忙核心通道的传输、最忙主机链路三者取大，不计命令开销，感测与传输完全重叠。估算：按核心通道逐轮累加命令、感测、R/B 和传输（含 cache read 的重叠），整层作为一次突发；按子批相加的估算与 MQSim 的运行方式对应。

| 并行组 | Step | 理想下界 ns | 估算 ns | 按子批估算 ns | 均衡部分 ns | 不均衡 ns | 协议 ns | 核心通道 ns | 开销 ns | 单块最多读次数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 5242880 | 5757920 | 5757920 | 2621440 | 0 | 0 | 2621440 | 515040 | 228 |

# 系统级评估

模型 `llama-3.1-70b`：80 层，hidden 8192，Q/KV head 64/8，head_dim 128，权重 141.10 GB。GPU `b200`：BF16 2250 TFLOP/s × 0.5，HBM 8 TB/s × 0.8，容量 180 GB（8 HBM stack，装法 `cascade`）。

计算批 B = 4，HBF stack 4 个，每个 stack 的分析批 b = 1；重叠方式 `serial`，KV 消费 `stream`，选择 `static`，KV 格式 `bf16`。每层 pre 26.2 µs、post 241.2 µs，lm_head 328.3 µs。

## 每步结果

TPOT 单位 ms。tok/s 与 HBF/HBM 用 est（为空时见 bound 列）；等待占比是计算等待 HBF 的时间占各层时间之和的比例。

| Step | TPOT HBF est | TPOT HBF bound | TPOT HBM | HBF tok/s | HBM tok/s | HBF/HBM | HBF/HBM（bound） | GPU 计算 | 等待占比 | KV 全放 HBM 放得下 | HBF 方案 HBM 放得下 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 0 | 27.477 | 26.962 | 23.397 | 146 | 171 | 1.17 | 1.15 | 21.796 | 0.209 | 是 | 是 |

## 假设

- 线性层（QKV 投影、输出投影、MLP）和 lm_head 按 roofline 计时：max(2·B·P / F, P·w / BW)，F = tensor_flops × compute_eff，BW = hbm_bytes_s × memory_eff，w = weight_bits / 8。每个序列每步只有一个 query token（不考虑投机解码）；lm_head 每步一次。
- compute_eff = 0.5 是 prefill 的 MFU 数字（假设），用于 decode；按此值线性层在 B < 176 时受 HBM 带宽限制（B* = w·F / (2·BW)）。
- memory_eff = 0.8 是 decode 能达到的 HBM 带宽比例（假设）。
- tensor_flops 取 BF16 稠密峰值；weight_bits = 16 只决定权重字节，不改变算力。
- 权重全部放在 HBM（weights = hbm）。norm、bias、RoPE、残差加法、embedding 查表和采样不计时间；norm 与 bias 权重不计容量。
- 注意力 FLOPs = 2 × (q_heads / kv_heads) × E。E 是被注意的 K、V 元素数：各数据张量（不含量化参数等辅助张量和选择元数据，含 HBM 层）读到的 token 数 × 维数，按 (请求, KV head) 汇总；K、V 读同一批 token 时E = A × (d_k + d_v)。没有 attended_elements 列时用 attn_dims × A。softmax、exp、缩放等逐元素运算忽略。
- 按 query head 选择 token 时，A 按 KV head 汇总，因此是上界。选择打分（如 Quest 页摘要、top-k）的 FLOPs 不计。
- 反量化时间 = dequant_ops / (vector_ops × compute_eff)，vector_ops = 75 TFLOP/s 取该 GPU 非 tensor FP32 峰值（假设），与注意力矩阵乘串行相加。
- HBF 时间 h 是一个 stack 上 b = 1 个请求的分析结果；4 个 stack 并行读，由同一块 GPU 驱动。计算项和 HBM 项（attended_tokens、dequant_ops、hbm_bytes、burst_bytes）按 B/b = 4 放大，h 不放大。
- est TPOT 用 est_ns（整层设备视角，命令模型随配置），bound TPOT 用 bound_ns（下界）。某一步任一层 est_ns 为空时该步 est TPOT 为空，不回退到 bound。
- 层内 pre、注意力、post 依次执行；每层另加 layer_overhead_ns = 0 ns（kernel 启动等，假设）。
- HBM 基线：KV 以同一存储格式（64 B 粒度的 burst 字节加 HBM 层字节）全部从 HBM 读取，层时间 = pre + max(KV 字节 / BW, 注意力计算) + post。
- 容量：hbm_fits = 权重 + B × 每请求 KV 页占用 ≤ HBM 容量（KV 全放 HBM）；hbm_fits_hbf = 权重 + B × 每请求 HBM 层字节 + 预取缓冲 ≤ HBM 容量。HBM 容量按标称 GB 的十进制字节，比驱动报告的可用容量约小 7%，偏保守；激活、CUDA 上下文和内存碎片不计。
- 效率不对称：HBM 按 memory_eff = 0.8 折算；HBF 的 est 已含命令、R/B 和传输开销（按 MQSim 的命令模型校准），bound 是不含任何开销的下界。公平的对比是 est 对 HBM；bound 对 HBM 偏向 HBF。未给 --ucie-grade 时不计主机链路。
- decode 追加写（新 token 的 KV 写入 HBF）以及 HBF 编程、擦除对读的干扰不计。
- serial + stream：注意力边读边算（HBF 页到达即消费），层时间 = pre + max(h, a) + post，a 只计 HBM 层（如 KIVI 残差窗口）的字节；等待占比 = Σ max(0, h − a) / T。
- serial 与 ideal 不计预取缓冲。
- 等待占比的分母 T 是各层时间之和，不含 lm_head 与 layer_overhead。
- 封装配置：attach = `cascade`，有效 HBM 8 stack（180 GB、8 TB/s），HBF 4 stack。级联共享链路上限 = 4096 GB/s。
