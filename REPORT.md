# HBF 上的 LLM KV cache：当前结论

> 本文按研究计划的五项问题，只放**现行默认配置下仍成立**的结论，并注明出处。各轮的过程、完整表格、旧默认值下的数字和审查记录在 [docs/report-history.md](docs/report-history.md)（2026-11-30 拆分前的 REPORT 全文，章节名不变：其他文档里提到的“REPORT 的第 2 阶段 A、R9–R16 等章节”都在那里）。
>
> 以后的写法：每轮的过程和完整表格追加到历史记录，再在本文对应项下更新结论和链接。

## 共同口径

除另注外，本文的数字都在下面的设定下得到：

- **器件**：`ocp` 拓扑，每 stack 16 个主机通道、1,024 个 bank、512 GiB；HBF 命令模型；tR = 4,096 ns，tPROG = 100 µs，tBERS = 1 ms，每块 256 页。这些参数规范留给具体产品，取值和出处见 [params.md](docs/research/params.md)，结论只在扫描范围内成立。
- **系统**：B200，GPU 按 roofline 计时（compute_eff 0.5、memory_eff 0.8）。装法为加装（cascade）：8 个 HBM stack（180 GB、8 TB/s）完整保留，权重在 HBM，HBF 只存 KV。
- **批**：`--batch B` 是“各请求上下文相同、按层优先”的近似；多 stack 时一张 GPU 每步同步推进所有在跑请求。
- **读时间**：用 rounds 估算。事件级核对（HBFSim、MQSim）的误差带见第 6 节。

## 1. 第 1 项：HBF 带宽不足的表现

单个 stack，稠密读，每步时间（ms）。来源：第 2 阶段 A，[evidence/phase2a/](evidence/phase2a/)。

| 模型 | 上下文 | B | HBF 读（估算） | 理想下界 | TPOT（HBF） | TPOT（KV 在 HBM） | HBF/HBM | GPU 等待占比 | HBM 放得下 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8B | 8K | 1 | 1.26 | 1.05 | 3.60 | 2.51 | 1.43 | 0.36 | 是 |
| 8B | 8K | 32 | 36.23 | 33.55 | 38.57 | 7.71 | 5.00 | 0.94 | 是 |
| 8B | 32K | 4 | 18.18 | 16.78 | 20.52 | 5.03 | 4.08 | 0.89 | 是 |
| 8B | 32K | 32 | 144.51 | 134.22 | 146.85 | 23.82 | 6.17 | 0.98 | 是 |
| 8B | 128K | 16 | 288.88 | 268.44 | 291.23 | 45.29 | 6.43 | 0.99 | 否 |
| 70B | 8K | 1 | 3.15 | 2.62 | 24.87 | 22.14 | 1.12 | 0.13 | 是 |
| 70B | 32K | 4 | 45.45 | 41.94 | 67.16 | 28.43 | 2.36 | 0.68 | 否 |
| 70B | 128K | 4 | 180.80 | 167.77 | 202.52 | 48.56 | 4.17 | 0.89 | 否 |

1. **单 stack 的读时间 ≈ 读的字节数 ÷ 约 1 TB/s × 开销系数**。开销系数是命令和最后一轮传出的开销：KV 较大时约 1.08，读页少的点到 1.20。
2. **瓶颈在 NAND 感测，不在链路。**
   - 核心通道从 1,024 GB/s 提到 3,072 GB/s，读时间只少约 0.1 ms。1,024 GB/s 恰好等于 1,024 个 bank × 4 KiB ÷ 4.096 µs。
   - tR 减半，读时间约减半。
3. **TPOT 由 HBF 主导。**
   - 每步读约 4 GiB 的 KV 时，GPU 有 2/3 以上的时间在等 HBF。
   - 与 KV 放 HBM 相比，单 stack 慢 1.1–6.4 倍；tR = 8.2 µs 时可到 12 倍。
   - 70B 的权重读取长，KV 小时比值接近 1。
4. **HBF 的价值在容量，但带宽先于容量耗尽。**
   - 表中“HBM 放不下”的点，KV 全放 HBM 已经不可行。
   - 活跃比例 = 带宽 × TPOT ÷ 容量，是每步能读到的 KV 占容量的上限。单 stack、TPOT 50 ms 时约 9.3%。对照：SPLASH 26.7%、Exploring HBF 的 CONV+ 6.8%，这两个按 100 ms TPOT 算。
   - 调度对比（[sched-compare.md](docs/design/sched-compare.md)）中，到拐点时驻留只用了容量的三成左右。
   - 第 1 项的正式指标定为 SLO 下的拐点：最大并发和吞吐、活跃比例、容量构成（[handoff](docs/handoff.md) 6.8 节）。这组实验还没跑，参数待定。工具是 `hbf sweep` 加 [scripts/knee_summary.py](scripts/knee_summary.py)。
5. **多 stack 与 HBM 基线大致同一量级。**每个 GPU 配 8 个 stack（SPLASH 的设定）：

   | 模型 | 上下文 | B | HBF 读 | TPOT serial/stream | TPOT prefetch:1 | TPOT（KV 在 HBM） | HBM 放得下 |
   |---|---:|---:|---:|---:|---:|---:|:---:|
   | 8B | 32K | 32 | 18.18 | 20.52 | 24.38 | 23.82 | 是 |
   | 8B | 128K | 64 | 144.51 | 146.85 | 178.65 | 174.14 | 否 |
   | 70B | 32K | 64 | 90.56 | 112.28 | 130.20 | 129.09 | 否 |

   - roofline 下 HBF 比 HBM 快的部分来自效率折算不对称。改用 AIConfigurator 实测算子表（R13.4，[evidence/r13-aic-compare.csv](evidence/r13-aic-compare.csv)）后：
     - 128K、B=64 时 HBM 基线的 decode 注意力达到带宽的 88–90%，HBM 基线 TPOT 下降约 10–11%；
     - HBF 侧只变化 +0.4% 到 +0.6%；
     - 8 stack 的 HBF/HBM 比值从 0.84–0.85 收敛到 0.95。

     注意：32K、B ≥ 32 和全部 128K 的点超出 AIC 实测范围，按边界点外推。
   - prefetch 反而比 serial 慢：预取的数据要先写进 HBM 再读出来。只有注意力直接消费 HBF 送来的页（`stream`），HBF 的带宽才能叠加到 HBM 之上。
6. **多 stack 的放法和链路**（R11.6，Mooncake 前 3,600 条请求、0.5 倍到达率，[evidence/r11-multistack-eval.csv](evidence/r11-multistack-eval.csv)）：
   - 跨 stack 条带（`striped`）消除负载不均。N = 2 → 8 时，TPOT P90 从 14.6 降到 5.0 ms。
   - 每请求一个 stack（`per_request`）时，长请求所在的 stack 成为短板。N = 8 时 P90 停在 15.0–16.4 ms，慢 3.0–3.2 倍。
   - 8 个 stack 共用一条 1,536 GB/s 链路时，P90 从 5.0 恶化到 20.6 ms，所以每个 stack 需要独立链路。
7. **替换装法**（R13.5、R14）：
   - 用 HBF 替换部分 HBM 时，HBM 的容量和带宽按 stack 数线性缩小。
   - B200 上 8B 的权重（约 16 GB）放得进 `replace 1+7`（22.5 GB HBM）；70B（约 140 GB）在 `replace 4+4` 和 `1+7` 都放不下，要用 `--weights hbf` 或 `split`。
   - 权重放 HBF 后每步都读全部权重页，和 KV 抢 HBF 带宽。
   - 各装法下的系统性结果属于第 1 项的待跑实验。

## 2. 第 2 项：KV 压缩和稀疏对带宽不足的缓解

条带布局，128K，B=8，单 stack。每格为“HBF 读时间加速比 / TPOT 加速比”（相对 BF16），3 个种子的平均。来源：第 2 阶段 A，[evidence/phase2a/](evidence/phase2a/)。

| 读模式 | BF16 HBF 读 ms | fp8 | int4 | kivi4 | kivi2 | think | kivi2 + think | quest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 稠密 | 144.51 | 2.00 / 1.97 | 3.74 / 3.58 | 3.19 / 3.08 | 5.31 / 4.97 | 1.33 / 1.33 | 7.05 / 6.43 | 0.94 / 0.94 |
| sink + 近期 5% | 7.46 | 1.97 / 1.60 | 1.86 / 1.54 | 0.96 / 0.97 | 2.40 / 1.80 | 1.01 / 1.01 | 2.20 / 1.71 | 0.36 / 0.42 |
| 按 16 token 块选 1% | 2.97 | 1.00 / 1.00 | 0.70 / 0.81 | 0.61 / 0.74 | 0.62 / 0.75 | 0.97 / 0.98 | 0.64 / 0.76 | 0.24 / 0.37 |
| 按 16 token 块选 5% | 10.48 | 1.04 / 1.03 | 0.90 / 0.91 | 0.69 / 0.73 | 0.74 / 0.78 | 1.00 / 1.00 | 0.84 / 0.86 | 0.53 / 0.58 |
| 按 128 token 块选 5% | 9.74 | 1.73 / 1.52 | 2.18 / 1.77 | 2.03 / 1.69 | 2.75 / 2.05 | 1.22 / 1.17 | 2.79 / 2.07 | 0.50 / 0.55 |

1. **稠密读：读时间按字节比例缩短。**
   - kivi2 每 token 96 B，其中 32 B 是 scale 和 zero，所以收益是 5.3 倍，不是 8 倍。
   - TPOT 的收益略低，因为线性层和反量化的计算量不变。
2. **按 16 token 块稀疏选择时，压缩几乎没有收益，甚至变慢**（kivi2 选 1% 时为 0.62）。
   - 压缩后一页 2 bit 的 K 装 128 个 token，选中的 16 个仍要读整页，读放大从 1 变成 8。
   - 量化参数各占一组页，每个选中的块要读 4 页，BF16 只要 2 页。
   - 这是压缩和按页选择在感测粒度上的冲突。
3. **把选择块放大到压缩后一页的 token 数（128 token），收益回到 2–2.8 倍。**压缩格式要和选择粒度一起设计：要么选择块不小于压缩后一页的 token 数，要么把量化参数和数据放进同一页。后者是布局问题，还没做。
4. **Quest 的页摘要每步都要整体读。**1% 预算下读时间是不读摘要时的 4 倍（0.24）。这类元数据应放在 HBM、做得更小，或者分层选择。
5. **sink + 近期窗口的收益随布局和格式变化，规律不明显。**近期窗口只占少数页，轮数由最忙的 bank 决定。
6. **压缩和稀疏的作用不同**（[handoff](docs/handoff.md) 6.9 节）：
   - 压缩让吞吐约提高到 c 倍，但活跃比例不变。压缩同样帮助 HBM，会移动 HBF 和 HBM 的交叉点。
   - 稀疏让活跃比例约提高到 1/s 倍。
   - 第 2 项的正式实验按“只压缩 / 只稀疏 / 两者叠加”三部分跑，还没开始。

## 3. 第 3 项：KV 直接存在 HBF 上的寿命

**全尺寸事件模拟**（R6c，[evidence/r6-extrapolation.csv](evidence/r6-extrapolation.csv)）。设定：512 GiB 单 stack、Llama-3.1-8B BF16、`packed`、并发 8、24 小时（1 小时预热）、`m5=gaps`、B200 TPOT 时钟。

| 负载 | X | TPOT (ms) | 事件模拟 P/E 每天 | 解析 P/E 每天 | 刷新 ÷ KV 写入（模拟 / 解析） | 到 P/E 1e5 |
|---|---|---:|---:|---:|---:|---:|
| `long32k` | 1e5 / 1e6 | 38.85 | 403.9 | 415.7 | 0.00 / 0.00 | 247.6 天 |
| `agentic` | 1e5 | 55.57 | 339.1 | 360.3 | 22.34 / 22.99 | 294.9 天 |
| `agentic` | 1e6 | 54.11 | 38.5 | 42.8 | 1.44 / 1.85 | 7.13 年 |

1. **满负载时写入速率由 prefill 决定**，寿命约等于“容量 × P/E 上限 ÷ 写入速率”。
   - long32k 每秒写约 2.6 GB，每天约 400 次 P/E。P/E 上限 1e5 时约 8 个月用完，1e4 时不到一个月。
   - decode 写入很小：long32k 约占 1%，chat 约占 11%。
2. **读干扰刷新只影响反复被读的数据。**
   - 一份数据一生被读的步数乘每块页数，就是“不需要刷新”的阈值 X：chat 约 4.5 万，long32k 约 8.7 万，reasoning 约 52 万，agentic 约 234 万。产品的 X 低于它就要付出刷新。
   - agentic 在 X = 1e5 时，刷新写入是 KV 写入的 22 倍以上。
   - 每块页数越多，读干扰越早触发：刷新阈值折算的步数与每块页数成反比。
3. **真实请求流**（R7，Mooncake `conversation_trace`，4 stack，[evidence/r7-mooncake-eval.csv](evidence/r7-mooncake-eval.csv)）：
   - 300 s 前缀保留把 KV 写入从 1.41 降到 1.04 GB/s（−26.2%）。X = 1e6 时寿命延长 35.3%（452 → 611 天）。
   - 输出长尾（P90 597、最大 2,000 token）使 X = 1e5 时就触发刷新（刷新 ÷ KV 为 0.43–0.73）；输出均值接近的固定长度 `long32k` 为 0。
   - 叠加 10% 稀疏选页后，X = 1e5 下的刷新清零，日均 P/E 从 282.6 降到 163.7。单 stack 就能不饱和地承载全部 3.40 req/s，而稠密 BF16 单 stack 在 1.49 req/s 就饱和。
4. **多 stack 的磨损**（R11.6）：
   - `striped` 天然跨 stack 共享前缀，磨损完全均衡。
   - `per_request (least_loaded)` 破坏前缀共享，P/E 高 8–22%。
   - 按会话哈希（`session_hash`）在 X = 1e6 时与 `striped` 基本持平。
   - 按前缀 ID 哈希会让共享系统提示的流量集中到一个 stack，磨损不均达 5.43 倍。
5. **放置与回收**（R12，[evidence/r12-placement-eval.csv](evidence/r12-placement-eval.csv)）：
   - 按寿命分组的写入前沿：在相同输出工作量下减少了有效页搬移和 P/E。
   - 驱逐、压缩水位分开：写入量降 24.6%，每百万输出 token 的 P/E 降 6.9%。
   - 共享前缀全局只存一份：日均 P/E 降 13.5%，但磨损不均从 1.145 升到 1.439，并带来跨 stack 读流量。
   - 突发的 prefill 写入：按平均速率估算会低估写读干扰的均值和尾部（R12.5，缩小算例）。
6. **权重放 HBF 的读干扰**（R14，[evidence/r14-flint-sanity.csv](evidence/r14-flint-sanity.csv)）：
   - 权重块每步都被读，刷新周期 = X ÷（每块页数 × 每秒步数），模拟与解析式差 0.2% 以内。
   - 按 FLINT 的参数（X = 1e6、每块 1,024 页、50 token/s）：B = 1 时单个热块约 22.7 天到 1e5 P/E，与 FLINT 报告的热块 7–33 天同量级；同样吞吐、B = 16 时约 362 天。
   - 按理想磨损均衡算全盘约 1.9 年。
   - 我们 dense 70B 的刷新周期比 FLINT 的 dense 模型短很多，原因没查清（[handoff](docs/handoff.md) 8.6 节）。

## 4. 第 4 项：压缩后的寿命收益

下面的结构性结论来自第 2 阶段 B 的解析模型（[evidence/phase2b/endurance-formats.csv](evidence/phase2b/endurance-formats.csv)）。表中数字用的是重构前的默认值，属于初步结果，见历史记录。按现行默认值重跑列在 PLAN 的 T-B5。

1. **按处理的 token 算，寿命收益等于字节比例。**每百万 token 的 P/E 下降倍数：kivi2 约 5.4 倍，kivi2 + think 约 7.1 倍。
2. **按天算、满负载时，收益小得多：大部分收益变成了吞吐。**读得少，每步变快，同样并发下每秒处理的 token 更多，写入速率只降约 3 成。只有吞吐固定不变时，寿命才按字节比例延长。
3. **压缩不改变读干扰阈值折算的步数。**刷新 ÷ KV 写入在各格式下相同，压缩只按比例减少刷新的字节数。以刷新为主的 agentic，kivi2 的寿命约是 bf16 的 2 倍。
4. **稀疏选页能直接消除刷新**（第 3 项第 3 条，R7）。按 16 token 块做稀疏选择时，压缩对读几乎没有收益（第 2 项），但写入量仍按字节比例减少。

## 5. 第 5 项：现有 KV cache 方案直接用于 HBF 的冲突

**读路径**（8B，单 stack，第 2 阶段 A）：

| 冲突 | 代价 |
|---|---|
| vLLM 式块交错布局对上静态地址映射，每层只用到 1/16 的 bank | 稠密读慢 16 倍，5% 选择慢 8.5 倍 |
| 主机把一页的 64 条 64 B 命令一起排队（fcfs），MOCS 256 | 稠密读慢 16 倍，5% 选择慢 9.2 倍；先发触发命令则没有代价 |
| 16 token 选择块对上压缩后的大页 | 选 1% 时整数和 KIVI 格式慢 1.4–1.6 倍 |
| Quest 页摘要每步整体读 | 1% 预算下读时间是不读摘要时的 4 倍 |
| UCIe 档位 1（最多 8 通道，§5.1.2.1） | 相对同为 8 通道的档位 2/3 慢 33%，相对 16 通道 `ocp` 慢 2.65 倍 |
| 预取到 HBM 再读 | HBF 的带宽被 HBM 读回抵消 |

**写路径**：

1. **只有全局追加写（`packed`）和每请求独占整段（`dedicated`）满足 §5.4.1 的块内顺序写。**
   - vLLM 式块池在追加生成 token 后每个点都违规；空闲块乱序复用时违规数十万次以上。
   - 规范没有 GC（§11.4），违规无法在设备内吸收，主机侧的 KV 管理器要按段分配、整段回收。
   - 来源：[evidence/phase2b/placement.csv](evidence/phase2b/placement.csv)。按层预留的 `layer_major` 也违规，已在 R12.0 删除。
2. **违规的放置读并行度并不差，冲突完全在写路径上。**
   - 生成 token 的写出顺序必须在 bank 间轮换，否则同一层的新页挤在少数 bank 上。
   - 按通道或 die 分区能隔离写入干扰，代价是请求少时读变慢。
3. **写入对读的干扰**（定性结论，数字见历史记录第 2 阶段 B）：
   - decode 写入单独看可以忽略。
   - prefill 级别的写入（或 X = 1e5 时的刷新）有可见代价：不协调（`fifo`）时 TPOT 增加约 5–10%，主机把编程放进读的空闲间隙（`gaps`）时明显更小。
   - 不协调的擦除代价最大：tBERS 1 ms 时 TPOT 增加 3–52%，10 ms 时可变成原来的 2 倍到十几倍。规范把刷新交给主机（§11.5），主机必须把擦除集中到读的空隙里，或者按 die 轮流进行。
4. **阻塞单位决定尾延迟**（R5、R10.2，[evidence/r9-write-interference-3way.csv](evidence/r9-write-interference-3way.csv)）。单 plane 写、同 die 其余 15 个 plane 读的测点上：
   - 按 die 阻塞时，三个工具一致：MQSim 60.4 µs、HBFSim 60.6 µs、解析 60.0 µs；
   - 按 plane 阻塞时三者都接近 0。

   两种口径分别作为保守端和乐观端一起报告。
5. **读优先放在哪一层有差别**（R16）：
   - 主机侧读优先只能在同一批提交内把读排到写前面，越不过已经排队的写；
   - 设备内读优先（MQSim）能让读越过排队的写，例如两波写紧挨着到达时，额外时延从 230 µs 降到 103 µs。

## 6. 后端核对与误差带

| 核对 | 结果 | 来源 |
|---|---|---|
| rounds 对 MQSim（读时间） | 校准范围内误差 −4.7% 到 0，从不高于 MQSim；tR = 2,048 ns 的稠密读低估 5.3% | 第 2 阶段 A，[evidence/time-calibration.csv](evidence/time-calibration.csv)、[evidence/phase2a/mqsim-confirm.csv](evidence/phase2a/mqsim-confirm.csv) |
| 三个后端的读时间 | 15 个点 HBFSim/MQSim 为 0.90–1.01，中位数 0.943；rounds 在两者之间（稠密 128K：MQSim 1.32 ms、rounds 1.26 ms、HBFSim 1.20 ms）。差距来自 tR 4,000/4,096、子批栅栏和 MQSim 的 ONFI 半双工总线，是规范留白处的建模假设，作为误差带报告。以上都按子批整批等待；HBFSim 改为按完成补发（12-01 起 `hbf run` 的默认）后，稠密 128K 为 1.058 ms，是理想下界的 99.1%，低于 rounds 的整层估算 `est_ns` 1.136 ms | R9、R16，[evidence/r9-phase2a-3way.csv](evidence/r9-phase2a-3way.csv) |
| 每块计数 | MQSim 与前端逐块 `(R, W, E)` 完全一致；HBFSim 的 `block_counts.csv` 与 MQSim 逐块一致 | R6、R7、R15 |
| 寿命模型 | MQSim 缩小参数核对的 P/E 与刷新比误差 0.00%–4.04%；全尺寸事件模拟与解析值差约 3%–10% | R6，[evidence/r6-mqsim-verify.csv](evidence/r6-mqsim-verify.csv) |
| 多 stack | 4 stack 条带与 4,096 bank 单 stack 的 TPOT 差 < 1e-6；MQSim 按 stack 拆开跑与 rounds 差 < 8%；HBFSim N = 1/2/4 读页数完全一致 | R11.5 |
| GPU 计时 | AIConfigurator 插值与官方包差 ≤ 2.84%（1,296 个点） | R13.3，[evidence/r13-aic-validation.csv](evidence/r13-aic-validation.csv) |
| 系统时序 | 与 HBFSim + ServeLoop 对照：装法 14 组最大 5.65%，权重放 HBF 6 组最大 1.68%（目标 ≤ 15%） | R13.5、R14.6，[evidence/r13-5-serveloop-crosscheck.csv](evidence/r13-5-serveloop-crosscheck.csv)、[evidence/r14-weights-crosscheck.csv](evidence/r14-weights-crosscheck.csv) |

## 7. 主要假设与局限

- **器件参数**：tR、tPROG、tBERS、每块页数、P/E 上限和 X 由产品决定，结论按扫描范围给出。
- **规范提到但没有建模的行为**：读重试、热节流、tR 波动、攒批计时器、几种临时封锁等，见 [spec-unmodeled.md](docs/spec-unmodeled.md)。它们不改变读轮数，但会让读时间偏短。
- **GPU 计时**：默认 roofline。AIConfigurator 表只覆盖 vllm 0.24.0 与 B200/H100/H200，超出实测范围时外推；权重在 HBF 的线性层仍用 roofline。
- **批与调度**：批是同上下文近似；调度简化（没有分块 prefill 和抢占），只在拐点以下、容量充足时与 ServeLoop 一致；不考虑张量并行。
- **稀疏选页**：合成选页没有真实稀疏注意力的热点页，会影响读干扰的集中程度。
- **规范解读**：§5.4.1 的顺序写按“每个 NAND 块内”理解（[phase2b-decisions.md](docs/design/phase2b-decisions.md) 第 1 条）。
- **验证覆盖**：页级时间线只支持单 stack，多 stack 寿命没有逐页的 MQSim 核对。
- **后端**：
  - HBFSim 后端不发请求放置的写入，写调度只有 FIFO 加子批内读优先；
  - 全 HBM 基线没有按 HBM 容量限制准入的开环模拟。

## 8. 还没有结论的部分

- 第 1、2 项按 SLO 拐点的系统性实验：参数待与用户确定（[handoff](docs/handoff.md) 8.4 节），工具已就绪（第 6 阶段）。
- 第 4 项按现行默认值重跑（PLAN T-B5）。T-B7 之后放置方式的读并行度也要重跑确认。
- 第 5 项的真实模型轨迹：需要 GPU 采集（PLAN T-C1）。
