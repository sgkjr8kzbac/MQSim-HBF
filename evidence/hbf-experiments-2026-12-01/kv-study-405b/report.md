# HBF 上的 405B KV cache 实验

## 模型、设备和计时

- Llama 3.1 405B、126 层、BF16 权重、八路张量并行。每张模拟 B200 配置 4 HBM + 4 HBF。每卡 36 层权重的 28.69 GB 放在 HBF，72.77 GB 放在 HBM。对称模拟一个 rank 的四个原生 HBF 栈，再加入 TP8 同步通信。全节点吞吐为同一个 batch 除以稳态 TPOT。 [Meta 模型规格](https://arxiv.org/html/2407.21783#S3)
- 每栈 16 host 通道、每通道 1 个 die、每 die 64 个 plane。原始容量 512 GiB/栈，可分配约 476.16 GiB/栈。页 4 KiB、页读 4.096 µs、编程 100 µs、擦除 1 ms。OCP Grade 2 UCIe 单栈峰值 1.536 TB/s 固定。扫描项是栈内 NAND 通道的有效载荷上限。HBFSim 线速包含 224 B OOB 的换算。
- 性能组逐层回放 KV 和 HBF 权重页，取 HBFSim 事件完成时钟，四栈共用每 8,192 页的完成栅栏。HBM 驻留权重的 GPU 算子使用 B200 AIConfigurator GEMM 实测表，八卡 NCCL 通信使用同版实测表插值。HBF 权重的 GPU 计算、staged attention、反量化使用解析模型。串行 staged 组检查 HBM 容量。该 TPOT 对应同上下文静态 batch 的一个 decode 步，部署时的排队、prefill、并行写入和卡间抖动需要单独验证。 [HBFSim 版本](https://github.com/FlashLabAE/HBFSim/tree/8ab183cc511770649c084eb58b048aabfc60afbc) [AIConfigurator 版本](https://github.com/ai-dynamo/aiconfigurator/tree/6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39)

## 1. HBF 读带宽不足

复刻 Exploring HBF 的 100 ms 内最大 batch 和该点的剩余容量。借鉴 SPLASH 的单变量带宽扫描，64K 与 128K 各自固定容量、读延迟、地址布局、子批和权重。在本地 4+4 配置复现相同机制。 [Exploring HBF Fig. 3](https://arxiv.org/html/2608.13868v1#S4) [SPLASH v3 Fig. 16](https://arxiv.org/html/2609.23816v3#S6.SS4)

128K、batch 8 的四档固定工作量实验。带宽为 4 KiB 介质页字节除以实际事件读时间。

| NAND 上限 GB/s/栈 | 读到 GB/s/栈 | NAND 利用率 | KV 读 ms | 权重读 ms | HBF 共计 ms | TPOT ms | 节点 token/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 384 | 315.8 | 82.2% | 53.52 | 22.74 | 76.26 | 128.74 | 62.14 |
| 512 | 397.6 | 77.6% | 42.51 | 18.07 | 60.58 | 113.05 | 70.76 |
| 768 | 536.4 | 69.8% | 31.50 | 13.40 | 44.90 | 97.37 | 82.16 |
| 1024 | 649.9 | 63.5% | 25.99 | 11.07 | 37.06 | 89.53 | 89.35 |

128K、batch 8、384 GB/s 下，省去所有子批启动时延后，仅介质页按满带宽传输至少 62.72 ms，叠加同一模型的串行 GPU/HBM 与 TP8 通信仍超过 115 ms。最高档实际约 650 GB/s/栈，对应此配置栈内上限的约 63%。剩余容量按地址范围上界保守计算，含权重、KV 和地址对齐。

| 上下文 | NAND GB/s/栈 | 100 ms 最大 batch | TPOT ms | 下一 batch TPOT ms | 节点 token/s | 每卡剩余 HBF GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 64K | 384 | 9 | 96.83 | 101.53 | 92.9 | 1,841.9 (96.7%) |
| 64K | 512 | 12 | 98.54 | 102.45 | 121.8 | 1,829.9 (96.1%) |
| 64K | 768 | 16 | 98.82 | 103.17 | 161.9 | 1,813.9 (95.2%) |
| 64K | 1024 | 18 | 97.96 | 100.90 | 183.8 | 1,805.9 (94.8%) |
| 128K | 384 | 4 | 91.44 | 100.88 | 43.7 | 1,845.9 (96.9%) |
| 128K | 512 | 6 | 97.15 | 104.97 | 61.8 | 1,829.9 (96.1%) |
| 128K | 768 | 8 | 97.37 | 104.71 | 82.2 | 1,813.9 (95.2%) |
| 128K | 1024 | 9 | 96.18 | 102.10 | 93.6 | 1,805.9 (94.8%) |

通过点与下一个 batch 均用 HBFSim 全层回放。再大的整数要么实测超过 100 ms，要么由时延下界排除。下界包含至少一次子批页读启动、总介质页按峰值带宽传输，以及相同的 GPU/HBM 和通信模型。

## 2. KV 压缩后的有效带宽

在 128K、batch 16、1024 GB/s/栈，三种格式读相同的逻辑 KV token，权重固定。FP8 以每张量静态 scale 建模。INT4 的 K/V 携带 FP16 scale 和 zero，打包后每头每 token 136 B，4 KiB 中装 30 token。BF16 和 FP8 的每个 K 或 V 页分别装 16 和 32 token。选择性读取控制组保留完整 BF16 KV，读最近 25% 和 16 个 sink token。

| 格式 | KV 读 GiB/卡/步 | 物理页降幅 | 实际 KV GB/s/栈 | BF16 等效 KV GB/s/栈 | KV 读 ms | TPOT ms | 节点 token/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 126.00 | 0.0% | 650.7 | 650.7 | 51.98 | 138.11 | 115.85 |
| FP8 | 63.00 | 50.0% | 649.8 | 1,299.7 | 26.02 | 91.01 | 175.81 |
| 打包 INT4 | 33.61 | 73.3% | 632.9 | 2,372.8 | 14.25 | 69.38 | 230.63 |
| BF16 仅选择读取 | 31.52 | 75.0% | 391.3 | — | 21.62 | 76.04 | 210.42 |

BF16 等效带宽用同样的 dense KV 工作量按 BF16 计的字节数除以本组的 KV 设备读时间。权重读占用和完整 dense attention 算术仍影响 TPOT。当前模型中，FP8 与 INT4 的 100 ms 剩余时延预算分别为 8.99 和 30.62 ms。表计入 INT4 量化元数据、页尾开销及解析反量化时间。生成质量和真实 CUDA 量化核需要独立验证。 [SAW-INT4 大模型实测 Fig. 7](https://arxiv.org/html/2604.19157#A4) [SPLASH 读取预算 Fig. 13](https://arxiv.org/html/2609.23816v3#S6)

| 128K、1024 GB/s/栈 | 100 ms 内最大 batch | TPOT ms | 下一 batch TPOT ms | 节点 token/s |
| --- | --- | --- | --- | --- |
| BF16 | 9 | 96.18 | 102.10 | 93.6 |
| FP8 | 18 | 97.96 | 100.90 | 183.8 |
| INT4 | 34 | 99.36 | 100.68 | 342.2 |

相同 batch 16、128K 在低带宽条件下的结果。

| 格式 | NAND GB/s/栈 | KV 读 ms | TPOT ms | BF16 等效 KV GB/s/栈 |
| --- | --- | --- | --- | --- |
| BF16 | 384 | 107.04 | 204.84 | 316.0 |
| FP8 | 384 | 53.52 | 130.18 | 632.0 |
| INT4 | 384 | 28.83 | 95.63 | 1,173.0 |

## 3. 直接存 KV 的寿命

完整 FAST’25 Mooncake 对话轨迹每轮包含 12,031 条请求和 4,122,048 个输出 token。输入长度中位数 6,909、P90 为 27,367、最长 126,195 token，输出长度中位数 350 token。主组没有前缀复用，采用四栈条带、追加式 packed 写和动态磨损分配。组间用相同的外部 100 ms 步间隔控制完成量。寿命引擎记录每段 program 和 erase，按 24 轮连续回放，约 23.65 小时，共 288,744 条请求和 98,929,152 个输出 token。BF16 prefill 写约 2.63 GB/s，decode 新 KV 写约 0.075 GB/s，每卡逻辑写入的约 97.2% 来自 prompt。这些寿命估计适用于给定的外部节奏和工作量。实体 4+4 系统能否维持此负载需要另行验证。 [Mooncake 公开轨迹](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release)

| 格式 | NAND 写 TB/卡 | 平均 GB/s/卡 | WA | 平均 P/E/天 | 最热段 P/E/天 | 三年需 P/E | 100k P/E 外推年 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 240.9 | 2.830 | 1.045 | 119.73 | 119.76 | 131,137 | 2.29 |
| FP8 | 125.5 | 1.474 | 1.090 | 62.43 | 62.92 | 68,903 | 4.35 |
| INT4 | 71.8 | 0.843 | 1.168 | 35.75 | 36.54 | 40,008 | 7.50 |

寿命取 P/E 阈值除以最热段擦除速率，按持续相同负载外推。每段内部按条带共同回收来估算磨损。详细数据含 10k、100k、1M 的耐久度敏感性。真实设备的温度、保留期、内部重映射与 NAND 耐久仍是独立变量。 [Exploring HBF Fig. 7](https://arxiv.org/html/2608.13868v1#S4) [Lachesis §3.2、§6](https://arxiv.org/html/2610.08378v2#S6) [Characterizing HBF Table III](https://arxiv.org/html/2609.39131v3#S5.T3)

## 4. 压缩后的寿命收益

固定完成量下，FP8、INT4 物理写入分别减少 47.9% 和 70.2%，最热段寿命变成 BF16 的 1.90 倍和 3.28 倍。加速相同请求的到达，写入更集中，绝对寿命随之下降。

| 到达速度 | BF16 年 | FP8 年 | INT4 年 |
| --- | --- | --- | --- |
| 1× | 2.40 | 3.99 | 5.99 |
| 2× | 1.27 | 2.12 | 3.18 |
| 4× | 0.71 | 1.19 | 1.78 |

4× 组给四栈总共 512 GiB 可用配额时，BF16 物理写入从 9.84 TB 升到 14.85 TB，其中约 5.02 TB 是 GC 搬移。同样工作量下 FP8、INT4 搬移约 2.7 GB、0.09 GB。只读约 25% token 的 BF16 寿命控制组在主组读扰阈值下逐段 P/E 完全一致。另用 Tool & Agent trace 检查负载构成敏感性，前缀复用及热点结果见寿命专项报告。

## 5. 把现有 KV cache 直接用于 HBF 的冲突

| 机制 | 本地对照 | 范围 |
| --- | --- | --- |
| HBM 式块表的 plane 热点 | 同样 1,651.5 万物理 KV 页，vLLM 式交错地址需要 2.00× 理想轮数，条带为 1.00×。HBFSim 样本每层 337.0→206.3 µs | 128K、batch 8，126 层轮数，3 层事件时延，采用仓库的 vLLM 式地址映射 |
| 细粒度稀疏读的放大 | 同样约 4.993% token，分散选择读 55.93% 的物理页，按页选取读 4.99%。126 层 KV 设备时间 20.07→3.99 ms，再加 plane 配额降到 1.57 ms | 完整 KV 占用相同，候选选择身份不同，未测精度 |
| 同 die 编程、擦除阻塞 | 8,192 页读波从 12.89 µs 升到 112.48 µs 或 1,112.44 µs。令读提前 25 µs 发出可恢复到 12.89 µs | 16/64 个 die，在 program 或 erase+program 后 1 µs 发读。HBFSim die 级阻塞控制实验 |
| 原地续写与局部回收 | 校验器拒绝覆盖、跳写和同块仍有活页时回收。每请求追加 96 token 时，逐 token 写新页的 BF16 编程数从 193,536 降至 HBM 合页的 12,096，暂存约 7.38 MiB/卡 | batch 8、126 层，未含后续快照回收 |

这组结果分别对应介质布局、实际 I/O 粒度、写入调度与回收的约束。停用会话的 save/restore KV 池还会遇到另一组写流量和复用问题，文献有生产轨迹对照。 [SPLASH Fig. 14–15](https://arxiv.org/html/2609.23816v3#S6.SS4) [HBFlex Fig. 17–19](https://arxiv.org/html/2609.18675v1#S6.SS4) [HBF Sucks? v4 §7](https://arxiv.org/html/2608.11668v4#S7)

## 数据和复现

- [性能汇总](performance/performance.csv)、[100 ms 边界](performance/slo-knees.csv)、[候选时延下界](performance/slo-lower-bounds.csv)、[性能图 PDF](performance.pdf)。每个实验目录含设备配置、逐子批与逐层事件时钟、页计数和系统数据。
- [寿命详细报告](../kv-study-endurance/report.md)、[28 个寿命场景 CSV](../kv-study-endurance/endurance-all.csv)、[寿命图 PDF](../kv-study-endurance/endurance.pdf)。
- [冲突详细报告](../kv-study-conflicts/report.md)、[全层稀疏读 CSV](../kv-study-conflicts/results-read-full/summary.csv)、[读写冲突 CSV](../kv-study-conflicts/results-write/summary.csv)、[追加写 CSV](../kv-study-conflicts/results-append/summary.csv)。
- [论文对照](literature.md)、[独立方法复核](method-audit.md)、[性能复现](reproduce.md)。按审核修正 NCCL 查询单位至 FP16 元素数并重新计算 TPOT 与边界。原始 HBFSim 设备时钟复用。
- [性能数据核对](verified.log)、[专项测试](targeted-tests.log)、[汇总数据校验和](data.sha256)。
