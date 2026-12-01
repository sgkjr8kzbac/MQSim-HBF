# HBF 读带宽、KV cache、调度与寿命实验汇总

实验时间为 2026 年 11 月 30 日晚至 12 月 1 日上午。本文按实验推进顺序汇总配置、参数改动、结果和证据。吞吐用十进制 GB/s 或 TB/s，容量用 GiB 或 TiB。除非另有说明，读带宽均为单个 HBF 栈口径，TPOT 是一个请求生成后续一个 token 的时间。

## 主要结果

| 实验问题 | 结果 | 计时口径 |
| --- | --- | --- |
| 当前 HBF 栈能读多快 | 1,024 plane、4 KiB 页、4.096 µs 感测对应 **1.024 TB/s** 理想阵列带宽。Grade 2 接口峰值为 **1.536 TB/s** | 理论上限和接口规格 |
| 整批栅栏消耗多少带宽 | 405B、128K、batch 8 在最快档从整批等完改为按完成补发，**650 → 989 GB/s/栈**，TPOT **89.53 → 76.82 ms** | 126 层 HBFSim 回放，四栈在途上限相同 |
| 带宽不足时能用多少容量 | 128K、100 ms 下，最快档整批等待最多 batch 9，占用 **5.2%**，补发最多 batch 12，占用 **6.4%** | 两种调度各自的性能边界 |
| KV 量化收益 | 128K、batch 16 整批等待时，FP8、打包 INT4 把 BF16 等效 KV 带宽从 **0.65** 提到 **1.30、2.37 TB/s/栈** | 同样的 dense KV 工作量，物理读速率约 0.63–0.65 TB/s |
| 写入撞上读的影响 | 单层纯读 **985 GB/s/栈**，16 页编程撞上读时约 **562–570 GB/s/栈**，擦除再编程撞上读时约 **109 GB/s/栈** | 受控混合读写，默认同 die 阻塞 |
| 直接存放 KV 的寿命 | Mooncake 等工作量回放中，FP8、INT4 分别减少 **47.9%、70.2%** 的物理写入。按 100k P/E 外推 **2.29 → 4.35 / 7.50 年** | 23.65 小时段级寿命模拟，固定节奏 |

## 1. 固定配置与参数对应关系

后续主实验采用 `ocp-16x64`。较早的三档接口实验使用 64 die × 16 plane，后来改为 16 die × 64 plane。两套几何均有 1,024 plane/栈，但 die 组织不同，涉及 die 冲突时以对应实验的配置为准。

| 项目 | 后续主实验设定 |
| --- | --- |
| GPU 封装 | 模拟 B200，每卡 4 HBM + 4 HBF，HBM 可用容量 90 GB |
| HBF 几何 | 每栈 16 个 host channel，每通道 1 个 die，每 die 64 个 plane |
| 每 plane / 每栈容量 | 512 block/plane，256 页/block，4 KiB/page。每 plane 512 MiB，每栈 512 GiB 原始容量 |
| 每卡 HBF 可用空间 | 四栈原始共 2 TiB。仓库前端保留 7%，性能路径约 1,904.64 GiB。寿命段级路径按整段取整为 1,904 GiB |
| NAND 时间 | `tR=4096 ns`，页编程 `100000 ns`，块擦除 `1000000 ns`。这些是模拟输入 |
| HBFSim 数据路径 | 每 plane 双页缓冲，OOB 224 B/page，ECC 编码和解码时延各 500 ns。配置的 TSV 带宽为 1,644 GB/s，1,024 GB/s 有效 NAND 上限对应每通道 67.5 GB/s 线速，包含 OOB |
| NAND 栈内带宽 | `--aggregate-gb-s` 扫 384 / 512 / 768 / 1024 GB/s/栈。只有标注为快介质敏感性的一组改成 1,536 GB/s |
| UCIe 主机接口 | `--hbfsim-speed-grade` 独立于 NAND。Grade 1 / 2 / 3 峰值为 0.384 / 1.536 / 3.072 TB/s/栈，后续内部带宽扫描固定 Grade 2 |
| 405B 模型 | Llama 3.1 405B BF16 权重，126 层，TP8。每卡模型分片有 1 个 KV head，模拟其中对称的一张卡的四个 HBF 栈，再加八卡通信 |
| 405B 权重 | 前 36 层约 28.69 GB/卡在 HBF，其余约 72.77 GB/卡在 HBM。BF16 KV 为 64,512 B/token/卡，128K 每请求 7.875 GiB/卡 |
| 时延模型 | HBFSim 事件时钟驱动 HBF 时间。B200 AIConfigurator vLLM 0.24.0 的 HBM 驻留 GEMM、LM head 和 NCCL 查表，HBF 权重计算、staged attention 和反量化使用解析模型。主实验按串行 staged 汇总 |

前端 7% 预留继承自仓库的容量管理设置。HBFSim 原始物理路径关闭设备自动 GC，预留不改变介质计时。同地址两层对照中，前端预留从 7% 改为 0% 后设备时延一致。复现实验使用 HBFSim `8ab183cc5117` 和 AIConfigurator `6cd6f9686ab7`。 [实际设备配置](kv-study-405b/performance/128k-1024-b8-bf16/hbfsim.cfg) · [OCP HBF v0.7.0 表 4](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/) · [几何与预留对照](hbfsim-event-timing.jRAZJE/geometry-op-audit.4jmCB5/config-summary.csv)

## 2. 模拟时间、读轮数与带宽如何区分

- **阵列理想带宽**按 `1,024 × 4,096 B ÷ 4.096 µs = 1.024 TB/s/栈` 计算，假设 plane 均衡且连续有数据可读。当前最快档的有效 NAND 通道上限也设为 1.024 TB/s，所以阵列与栈内通道先于 Grade 2 的 1.536 TB/s 接口到顶。
- **读轮数估算**用各批最忙的 bank 所需轮数乘页感测时间，衡量阵列排队和并行度。例如四栈 8,192 页均匀分布，每 plane 两页，阵列感测占 8.192 µs。相同读批在 HBFSim 约 12.89 µs。
- **HBFSim 事件时间**覆盖从提交到最后读完成的设备模拟时钟。主要路径为读命令及控制器排队、NAND 感测与页缓冲、NAND 通道、TSV、ECC、base-die SRAM、UCIe 回传。不同页的阶段可以重叠，资源竞争会延长完成时刻。模拟所用的页读、编程和擦除时间来自本实验设定。
- **物理有效读带宽/栈**用本卡实际读的物理页数 × 4 KiB ÷ 四个并行栈 ÷ HBF 读历时。混合组的读历时包含写阻塞等待。只比较 KV 时分子和时间均限定 KV，整步 HBF 读带宽同时覆盖 KV 和驻留 HBF 的权重。
- **BF16 等效 KV 带宽**以相同 dense 工作量的 BF16 KV 字节作为分子，以压缩组实际 KV 读历时作分母。用于衡量同样的逻辑数据能多快被处理。稀疏读同时改变读取范围和 attention 工作量，单独报告读页与 TPOT。
- **总 TPOT**还要计入 GPU/HBM 与 TP8 通信。405B、128K、batch 8、最快档整批等待的 89.53 ms，分解为 HBF 37.06 ms、GPU/HBM 45.49 ms、通信 6.99 ms。正式表已按 FP16 元素数校正 NCCL 查询索引，设备事件数据沿用原始回放。 [独立复核](kv-study-405b/method-audit.md)

论文也使用多种计时口径。SPLASH 用 OpenHBF 模拟读、编程、擦除并结合 Vidur 评估 TPOT，Fig. 15 单独分析 plane 读轮数，Fig. 16 扫容量和带宽。Exploring HBF 的 LLMSimulator 把读写带宽作为输入，Fig. 3 对比 100 ms 下的 batch 和容量利用率。HBFSim 官方带宽示例直接用页字节除以事件时钟返回的 `elapsed_ns`。本地另核对了上游 15 个单 bank 解析测试和 MQSim 的同地址抽样，相关结果见下一节。 [SPLASH §6](https://arxiv.org/html/2609.23816v3#S6) · [Exploring HBF §III–IV](https://arxiv.org/html/2608.13868v1) · [HBFSim 示例](https://github.com/FlashLabAE/HBFSim/blob/8ab183cc511770649c084eb58b048aabfc60afbc/examples/03_read_bandwidth_ceiling.py) · [论文方法汇总](kv-study-405b/literature.md)

## 3. 前期 8B/70B 实验与设备核对

### 3.1 从 rounds 初筛到原生四栈 HBFSim

最早用 8B 做 36 个参数点的 rounds 初筛。随后改成 70B、8 HBM + 4 HBF 级联、级联共享链路限为 4,096 GB/s、权重全在 HBM，扫 8K/32K/128K、batch 4/8/16 和 256/512/1024 GB/s/栈。128K、batch 4 的 HBF rounds 时延为 171.07 / 87.19 / 45.45 ms，对应 roofline TPOT 192.79 / 108.90 / 67.16 ms。保持同一读估计，GPU 改用 AIC 查表后 TPOT 为 193.61 / 109.72 / 67.98 ms。 [8B 初筛](hbf-bandwidth-local.WaRaW2) · [70B 初筛和 AIC 复算](hbf-bandwidth-70b.GJTfSf)

后续改用 4 HBM + 4 HBF 替换式配置，70B 的前 36 层权重进入 HBF，HBF/HBM 权重约 61.61/79.50 GB。接入原生四栈事件时钟，`--hbfsim-event-timing` 将 HBFSim 每层时间送入系统模型，`--hbfsim-speed-grade` 独立设置接口档位。128K、batch 4，NAND 统一配置 1,024 GB/s 和 4.096 µs，三个接口档的结果如下。Grade 1 的满配 host channel 为 8，Grade 2/3 为 16。

| 接口档位 | UCIe 峰值 GB/s/栈 | 模拟读带宽 GB/s/栈 | HBF 读 ms | TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| Grade 1 | 384 | 316.4 | 184.43 | 263.43 |
| Grade 2 | 1536 | 650.7 | 89.68 | 168.68 |
| Grade 3 | 3072 | 651.7 | 89.53 | 168.52 |

高两档接近，因为这一对照保持栈内介质与发请求方式。两层敏感性中，保持 65,536 页全局子批，将读感测从 4.096 改为 2.048 µs、栈内上限从 1,024 改为 1,536 GB/s 后，Grade 2 达到 **1.440–1.441 TB/s/栈**，约为接口峰值的 94%。默认介质和相同大子批为 **0.952–0.955 TB/s/栈**。 [三档全层结果](hbfsim-event-timing.jRAZJE/70b-grade-summary.csv) · [匹配几何的快介质对照](hbfsim-event-timing.jRAZJE/geometry-op-audit.4jmCB5/config-summary.csv)

### 3.2 复刻 Exploring HBF Fig. 3 的机制

70B、32K、Grade 2、4+4 和拆分权重固定。只扫每栈 NAND 上限，沿用 8,192 页全局整批等待，每个输入完整回放 80 层。

| NAND 上限 GB/s/栈 | 达标点有效读 GB/s/栈 | 100 ms 最大 batch | 达标点 TPOT ms | 未分配容量 |
| --- | ---: | ---: | ---: | ---: |
| 384 | 316.0 | 2 | 97.50 | 95.7% |
| 512 | 397.8 | 3 | 94.23 | 95.3% |
| 768 | 536.9 | 5 | 95.33 | 94.3% |
| 1024 | 649.6 | 6 | 93.60 | 93.6% |

1024 GB/s、batch 7 的 dense TPOT 为 101.19 ms。完整 BF16 KV 仍驻留，改为保留开头 16 token 加近期窗口，实际少读 4.93% / 24.95% KV 页可降至 99.59 / 91.91 ms。报告保留了原始页数及相邻 batch 的全层事件数据。 [70B 复刻报告](exploring-fig3-70b.kCTIDW/report.md)

在 1024 GB/s、batch 6 同一轨迹，bank 读轮数对应 38.63 ms 的阵列时间，HBFSim 得到 48.50 ms。MQSim 抽查同一栈的四个 KV 和四个权重子批，每批同样有 2,048 页。KV 批 HBFSim 12.932 µs、MQSim 13.289 µs，分别约 648.6、631.2 GB/s。权重批 12.893 对 12.925 µs，分别约 650.7、649.0 GB/s。该抽样和上游解析测试用于检查模型计时的量级与一致性，整机真实时延需要硬件数据校准。 [读轮数对照](exploring-fig3-70b.kCTIDW/rounds-vs-event.csv) · [MQSim 同地址抽样](exploring-fig3-70b.kCTIDW/backend-comparison.G28AOk/comparison.csv) · [上游解析检查](hbfsim-analytical-review.IQM533/analytical.json)

## 4. 405B 夜间主实验

### 4.1 只扫 NAND 带宽

模型换为 405B TP8，扫 64K / 128K，继续使用 Grade 2、BF16 和 8,192 页整批等待。128K、batch 8 的四档物理地址、权重、2,351.9 万个读页/卡，以及 52.48 ms 的 GPU/HBM 与通信合计保持一致。

| NAND 上限 GB/s/栈 | 实际读 GB/s/栈 | HBF 读 ms | 128K batch 8 TPOT ms | 64K / 128K 的 100 ms 最大 batch | 128K 边界仍剩容量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 384 | 315.8 | 76.26 | 128.74 | 9 / 4 | 96.9% |
| 512 | 397.6 | 60.58 | 113.05 | 12 / 6 | 96.1% |
| 768 | 536.4 | 44.90 | 97.37 | 16 / 8 | 95.2% |
| 1024 | 649.9 | 37.06 | 89.53 | 18 / 9 | 94.8% |

100 ms 扣掉其余各项只留 **47.52 ms** 给 HBF。384 和 512 GB/s 时读同一批数据超出这项预算。384 GB/s 即使按满速传送，不计子批启动，NAND 传输仍至少 62.72 ms，叠加其余时间也超过 115 ms。相同设备容量上，提高带宽使更多请求达标，这就是本实验的带宽不足判据。 [405B 主报告](kv-study-405b/report.md) · [全层数据](kv-study-405b/performance/performance.csv)

### 4.2 KV 格式与物理页布局

以下固定 128K、batch 16、1024 GB/s/栈、整批等待。FP8 与打包 INT4 均保留完整逻辑 KV，后者每个 head 的 K/V 和量化参数共 136 B/token，4 KiB 页放 30 token。

| KV 读取方式 | 物理 KV 读量 GiB/卡/步 | 物理 KV GB/s/栈 | BF16 等效 KV GB/s/栈 | HBF KV 读 ms | TPOT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 dense | 126.00 | 650.7 | 650.7 | 51.98 | 138.11 |
| FP8 dense | 63.00 | 649.8 | 1,299.7 | 26.02 | 91.01 |
| 打包 INT4 dense | 33.61 | 632.9 | 2,372.8 | 14.25 | 69.38 |
| BF16 完整存放，约 25% 选择性读 | 31.52 | 391.3 | — | 21.62 | 76.04 |

同档 100 ms 最大 batch 为 **9 / 18 / 34**，依次对应三种 dense 格式。低档 384 GB/s 的相同 batch 16，TPOT 为 **204.84 / 130.18 / 95.63 ms**。物理页减少是提高等效吞吐的来源，格式精度与实际反量化核耗时另行验证。 [压缩明细与边界](kv-study-405b/report.md#L39)

直接移植 KV 管理的对照也在这轮完成。128K、batch 8、读相同的 dense 物理页，仓库的 vLLM 风格映射需要条带布局约 2 倍读轮，三层样本读带宽为 **398 对 651 GB/s/栈**。同为约 5% token，离散读取触发 **55.93%** 物理页，按页选取触发约 **4.99%**。126 层读时间为 **20.071 → 3.995 ms**，加每 plane 配额后为 **1.566 ms**。写入对照中，每请求追加 96 个 token，BF16 逐 token 写新快照 **193,536 → 12,096 页编程**，后者先在 HBM 合页。原地覆盖、跳写、块内还有活页时直接回收均被校验器拒绝。 [现有 KV 布局与追加冲突专项报告](kv-study-conflicts/report.md)

### 4.3 直接写 KV 的寿命与压缩收益

Mooncake Conversation 主组按同一固定 100 ms 步进、相同请求到达、等输出量比较。连续回放 24 轮约 23.65 模拟小时，每组完成 288,744 个请求与 98,929,152 个输出 token，使用段级寿命引擎的实际逻辑编程与擦除计数。主组按四栈条带追加、动态磨损分配、无跨请求前缀命中。

| 格式 | NAND 写入 TB/卡 | 物理写入 GB/s/卡 | 最热段 P/E/天 | 按 100k P/E 外推寿命 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 240.90 | 2.830 | 119.76 | 2.29 年 |
| FP8 | 125.49 | 1.474 | 62.92 | 4.35 年 |
| 打包 INT4 | 71.75 | 0.843 | 36.54 | 7.50 年 |

BF16 在该负载中约 **97.2% 的逻辑 KV 写入来自 prefill**，prefill/新 decode 分别为 2.632 / 0.075 GB/s/卡。减读到 25% 且继续完整存放 BF16 KV 的对照，在默认读扰阈值下逐段擦除一致。限制到 512 GiB/卡的 4× 到达率试验中，BF16 产生约 5.015 TB 搬移写入，FP8 和 INT4 降至 2.714 GB 和 0.086 GB。长期年数是固定负载与 P/E 假定下的外推，可用于比较等量工作下的写入差异。 [寿命报告与 28 组对照](kv-study-endurance/report.md)

## 5. 放宽 TPOT 时，容量能够用到多少

保持 405B、128K、BF16、整批等待调度，读带宽不变，放宽 TPOT 后按可达最大整数 batch 统计容量。占用按每卡可分配空间统计，包含 HBF 权重、KV 和布局对齐。

| TPOT 上限 | 384 GB/s/栈 | 512 GB/s/栈 | 768 GB/s/栈 | 1024 GB/s/栈 |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 3.1% | 3.9% | 4.8% | 5.2% |
| 200 ms | 7.7% | 9.0% | 11.1% | 12.3% |
| 300 ms | 12.3% | 14.4% | 17.2% | 19.3% |
| 500 ms | 20.9% | 24.7% | 29.5% | 32.9% |
| 750 ms | 32.1% | 37.5% | 44.9% | 50.3% |
| 1 s | 42.8% | 50.3% | 60.2% | 67.3% |
| 1.5 s | 64.8% | 76.0% | 91.3% | 99.9% |

约 25%、50%、75% 的容量占用分别需要 batch 57、118、178，四档相应 TPOT 范围为 **0.38–0.59、0.75–1.17、1.11–1.73 秒/token**。超过原始边界的结果由 2,640 个 HBFSim 物理子批的实测模拟时钟和同一系统模型推算，13 组已完成全层回放用于核对。 [TPOT 档位 CSV](kv-study-405b/tpot-sweep/tpot-targets.csv) · [容量目标 CSV](kv-study-405b/tpot-sweep/capacity-targets.csv) · [曲线 PDF](kv-study-405b/tpot-sweep/capacity-vs-tpot.pdf)

## 6. 从整批等待改成按完成补发

8,192 页是仓库原来的全局子批上限，均匀分配到四栈时，每栈每批 8 MiB、每 plane 约两页。整批等完才发下一批会反复排空流水。早期保持硬件和地址不变，在 70B 两层样本仅扩大子批，8,192 / 16,384 / 32,768 / 65,536 页对应约 **0.651 / 0.795 / 0.895 / 0.953 TB/s/栈**。这是对分批敏感性的诊断。 [两层子批诊断](hbfsim-event-timing.jRAZJE/batch-diagnostic.eLFf5n/batch-summary.csv)

之后改用完成驱动，在途上限仍是四栈合计 **8,192 页**。先发到上限，每完成至少 **1,024 页**就用释放的额度补发。按每笔原生 HBFSim 完成事件归还额度，读取顺序、KV 和权重阶段边界保持一致。与原版整批等待相比，只改变同一阶段内的提交规则。页请求上限是本实验的主机调度设定。OCP MOCS 是通道级命令额度，单位与映射由接口实现决定。

| NAND 上限 GB/s/栈 | 128K batch 8 读带宽，旧 → 新 GB/s/栈 | HBF 读，旧 → 新 ms | TPOT，旧 → 新 ms | 100 ms 最大 batch，旧 → 新 |
| --- | ---: | ---: | ---: | ---: |
| 384 | 315.8 → 379.4 | 76.26 → 63.48 | 128.74 → 115.96 | 4 → 6 |
| 512 | 397.6 → 503.8 | 60.58 → 47.80 | 113.05 → 100.28 | 6 → 7 |
| 768 | 536.4 → 749.8 | 44.90 → 32.12 | 97.37 → 84.60 | 8 → 10 |
| 1024 | 649.9 → 989.4 | 37.06 → 24.34 | 89.53 → 76.82 | 9 → 12 |

8 组新全层回放累计核对 194,347,008 个介质读页。最高档达到 **96.6% 的 1,024 GB/s NAND 上限**、约 **64.4% 的 1,536 GB/s Grade 2 峰值**。低档虽然也接近各自栈内上限，512 GB/s 下 batch 8 仍略超 100 ms。控制组在 1024 GB/s、batch 8 下改成完成 4,096 页再补约 926 GB/s，2,048 / 1,024 / 512 / 256 页补发点均约 989 GB/s，均来自七层抽样。

完成驱动下，最快档 100 ms 的容量占用从 **5.2% 提到 6.4%**。约 50% 占用仍需 batch 118，七层抽样推算其 TPOT 从整批等待的 **747.67 降到 604.65 ms**。 [同地址全层对照](kv-study-405b/sliding-read/comparison.csv) · [100 ms 边界](kv-study-405b/sliding-read/slo-boundaries.csv) · [高占用抽样](kv-study-405b/sliding-read/sample-1024-b118-refill1024/result.json) · [对照图](kv-study-405b/sliding-read/sliding-window-comparison.pdf)

## 7. 补发调度中加入写入和擦除

沿用 405B、128K、batch 8 的第 36 层 KV 页地址，单层读量 **131,072 页、512 MiB/卡**。读写共享四栈 8,192 页在途上限，向独立的块写新页。扫 512 / 1024 GB/s 两档，共 20 个单层受控案例。下表是 1024 GB/s 档，默认采用同 die 阻塞和无 suspend 的写入模型，只有标注限制到同 plane 的对照改变阻塞粒度。

| 同时发生的操作 | 单层 KV 读历时 | 有效读 GB/s/栈 | 占 NAND 上限 |
| --- | ---: | ---: | ---: |
| 纯读 | 136.25 µs | 985 | 96% |
| 16 页 decode KV 写回，先于读 1 µs 发出 | 235.36 µs | 570 | 56% |
| 同一批 decode 写入，读进行中发出 | 238.99 µs | 562 | 55% |
| 一次 2 MiB prefill 写入 | 235.98 µs | 569 | 56% |
| prefill 分 8 小批，每批 16 页、间隔约 24.9 µs | 386.55 µs | 347 | 34% |
| 同样小批 prefill，限制到同 plane 阻塞 | 235.37 µs | 570 | 56% |
| 16 个块先擦除再编程，撞上读 | 1,235.32 µs | 109 | 11% |
| 将相同的 decode 写回移至读后 | 136.25 µs | 985 | 96% |

16 页写入量只有 **64 KiB**，本例却额外占住读请求需要的 16 个 die 约 100 µs。读后的写回保持读时延，但写入完成时刻从相对开始读约 100 µs 移至约 237 µs。小批 prefill 是按 Mooncake BF16 的 2.632 GB/s/卡写流量设置的定时注入，用来观察反复冲突。线上每次 prefill 的到达与地址分布可以不同。 [1024 GB/s 混写数据](kv-study-405b/sliding-read/mixed/summary-1024.csv) · [512 GB/s 混写数据](kv-study-405b/sliding-read/mixed/summary-512.csv)

对 **各层在同一 decode 步集中写回** 做了七层抽样。BF16 每 16 token 合满一个 K 页和一个 V 页，在这个受控步骤中每层对应 batch 8 的 16 页、batch 12 的 24 页编程。假设这些写都恰好在所在层的 KV 读前发出，测得每层额外约 99 µs。其余系统项保持相同。

| 1024 GB/s、128K | 纯读 TPOT | 集中写回步骤估计 TPOT | 整步有效 HBF 读带宽 |
| --- | ---: | ---: | ---: |
| Batch 8 | 76.82 ms | 89.30 ms | 989 → 654 GB/s/栈 |
| Batch 12 | 97.04 ms | 109.52 ms | 998 → 722 GB/s/栈 |

整步带宽包含 KV 和 HBF 权重，读等待时间放入分母。表中 TPOT 是集中写回步骤的条件估计。实际步骤发生频次取决于各请求合页进度、写回时机、prefill 流量及擦除安排。[Batch 8 七层数据](kv-study-405b/sliding-read/mixed/flush-step-b8/result.json) · [Batch 12 七层数据](kv-study-405b/sliding-read/mixed/flush-step-b12/result.json) · [读写事件核对](kv-study-405b/sliding-read/mixed/verified.log)

## 8. 复现入口和适用范围

- [70B 复刻与复跑命令](exploring-fig3-70b.kCTIDW/report.md) · [405B 全层性能与配置](kv-study-405b/reproduce.md) · [405B 专项测试 33 项通过](kv-study-405b/targeted-tests.log)
- [TPOT 容量扫描脚本](kv-study-405b/tpot-sweep/sweep.py) · [完成补发复现](kv-study-405b/sliding-read/reproduce.md) · [单层混写脚本](kv-study-405b/sliding-read/mixed/mixed.py) · [集中写回步骤抽样脚本](kv-study-405b/sliding-read/mixed/flush_step.py)
- [寿命复现](kv-study-endurance/reproduce.sh) · [KV 物理冲突报告](kv-study-conflicts/report.md) · [实验材料说明](ARTIFACTS.md)
- 代码基线为 `refactor/modular` 的 `ec77f25`。原生事件时钟相关本地改动已存档。后续 TPOT 扫描、完成补发和混写在 work 目录的实验脚本中复现。 [事件时钟接入说明](../../README.md#35-后端)
- 读带宽来自配置化时序的事件模拟。全层回放、少量层回放外推、段级寿命模型各自覆盖不同的问题。在线请求排队、跨卡抖动、真实程序 suspend、驱动提交开销和质量评估，需要与这些数值分别解释。
