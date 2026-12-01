# HBF 与 KV cache 实验的论文对照

核对日期为 2026-12-01。数字注明模型、负载、对照和版本，供复现实验和解释结果使用。

## 1. HBF 的带宽不足

- **Exploring HBF Fig. 3、4、6** 最接近本地的大模型带宽扫描。作者用 Llama 3 405B 和 Llama 4 Maverick，在 1 至 16 张 GPU 上选择并行方式，测 100 ms TPOT 内每 GPU 最大 batch 和吞吐。三种平均输入/输出长度分别为 1,660/373、5.9K/499、103.5K/1.1K。解码端连续批处理，已完成请求由新请求补位。HBM4 对照为 8 个 36 GB、1.6 TB/s 的 HBM stack，混合方案为 1 HBM + 7 HBF，每 HBF stack 512 GB。CONV 使用单栈 0.35 TB/s、16 planes/die、3 µs 页读，目标设计使用 1.6 TB/s、25 planes/die、1 µs。低带宽方案的 405B 短负载最多约 95% 容量闲置。直接复刻指标是最大 batch 和剩余容量。本地 4+4 只扫读带宽，固定页时延、读写条件、地址布局和容量，可单独检验读带宽的影响。原论文两档也改变了写带宽和媒体假设。 [Exploring HBF v1 §III–IV](https://arxiv.org/html/2608.13868v1#S4)
- **SPLASH v3 Fig. 16(b)** 单独扫每 GPU HBF 总带宽 8、6、4、3.07 TB/s，测 Qwen3-235B-A22B 在 128K、512K、1M、100 ms TPOT 下的每 GPU 解码吞吐。1M 时 3.07 TB/s 的吞吐为 8 TB/s 的 0.45 倍。论文使用八卡 B200 节点、此模型 TP4、每卡 8 HBM + 8 HBF 级联、RULER、OpenHBF + Vidur + B200 AIConfigurator 核函数表。其 KV 包含 HBM 热窗口和 HBF 稀疏选择。Fig. 1 的 64 个 1M 用户，dense HBF 需 17 张 GPU，5% 稀疏读取需 5 张，是同一目标负载下的带宽/卡数示例。 [SPLASH v3 §1、§6.1、§6.4](https://arxiv.org/html/2609.23816v3#S6)
- **Characterizing v3 Table VI** 给出对照情形。GLM-5.2、HBM 放权重、级联架构、TP16，把每栈 HBF 读带宽由 1,000 降到 250 GB/s，1×/5× 轨迹的完成时间仅增 1.10%/2.40%，平均 TPOT 增 5.33/9.04 ms。其常读 KV 已优先放在 HBM。实验中应报 HBF KV 读在完整 decode 临界路径中的占比。 [Characterizing v3 §V-E](https://arxiv.org/html/2609.39131v3#S5.SS5)

## 2. KV 压缩的带宽收益

- **压缩落盘**保留原有 KV token，把每 token 字节数降到 BF16 的 1/2 或 1/4。比较时固定张量形状、模型权重精度、batch、上下文、放置及物理页大小，数实际读取数据页并计算 HBF KV 读时间、总 TPOT、SLO 最大 batch。记录量化 scale、零点、对齐、残留高精度窗口和解码核耗时是否计入。模型仅修改 KV 每元素字节数时，对应理想打包的数据量敏感性。**物理带宽**为实际读字节 / HBF 读耗时，**BF16 等效 KV 带宽**为同样语义下原 BF16 KV 字节 / 压缩组 KV 读耗时，二者都报。若量化前后 HBF KV 读时延为 `T16` 和 `Tq`，新增 GPU 量化/反量化及数据展开临界路径开销低于 `T16−Tq` 时才保有这部分 HBF 时间收益，计算时还需纳入真实 HBM 及 attention 数据路径。
- **SAW-INT4 Fig. 7** 提供大模型真实运行背景。GLM-4.7-FP8（358B）、8×H100、TP8、SGLang，平均约 8,192 输入和 1,024 输出，并发 1 至 256，同时报 per-request TPS 和每 GPU 系统 TPS。Fig. 6 的 +8% 至 +41% 系统吞吐则是 Qwen3-8B、单 H100 的长上下文结果。KIVI 的 2-bit 测试测量峰值显存、整体吞吐和质量。可借鉴其统计口径，引用时附 GPU 和模型。用于网络恢复的 CacheGen 测了 7B–70B、1.4K–16K 输入，压缩 3.5–4.3 倍，取回和处理耗时降低 3.2–3.7 倍，适合作为暂停会话恢复的参考。 [CacheGen，SIGCOMM 2024](https://doi.org/10.1145/3651890.3672274) [SAW-INT4 Appendix D](https://arxiv.org/html/2604.19157#A4) [KIVI](https://proceedings.mlr.press/v235/liu24bz.html)
- **少读页**与压缩落盘是两种对照。SPLASH Fig. 13 对 Qwen3-235B 扫 1%/5%/10% 检索预算，1% 相比 5% 提升 1.24–1.29 倍吞吐，10% 则下降 19–30%。其冷 KV 仍全量存盘。具有同样物理页预算时，Fig. 14 衡量 token 打包是否增加有效页面比例，Fig. 15 衡量 bank 热点导致的额外读轮数。`sink_recent` 或随机页选择可以作 I/O 机制对照，质量与 query-aware 页选择需独立评估。DeepSeek-V4.1-Flash（552B，1M）则把 CSA2 跨层共享和 FP4 合并，报 890 B/token 全局 KV 和相对 V4-Flash 约 4 倍缩小，另有有界重放使持久层 KV 足迹约缩 8 倍。 [SPLASH v3 §6.3–6.4](https://arxiv.org/html/2609.23816v3#S6) [DeepSeek-V4.1-Flash Fig. 1](https://arxiv.org/html/2609.19969#S1)

## 3. 直接存 KV 的寿命

- **Exploring HBF Fig. 7** 按 3 年持续负载外推每块 P/E，许多场景超过 100k。短上下文、更高解码吞吐和更宽松 SLO 会提高 KV 写入率。**Kyung 等 Fig. 4** 用 Llama 4 Maverick 400B 与 DeepSeek-R1 671B，BF16 权重和 KV，8 个 B200 级设备，每设备 5 个 512 GB HBF stack，模拟 1,000 个 decode step，按实际模拟时长推写率。其直接放置使用请求内顺序 append、假设 WAF 1.02，TBW 分子扣除权重容量。固定预留 KV 空间时，8K 到 32K 的寿命约提高 4 倍和 3 倍。长输出和较少反复 prefill 的作用可用输入/输出长度和写入分解验证。 [Exploring HBF v1 §IV](https://arxiv.org/html/2608.13868v1#S4) [High-Bandwidth Flash for KV Caches §III–V](https://doi.org/10.1109/LCA.2026.3695938) [本地论文原文](https://doi.org/10.1109/LCA.2026.3695938)
- **Lachesis v2 Fig. 11、13** 模拟八卡 B200、GLM-5.3 等 FP8 模型、分离式 prefill、4/4 等拓扑，实际模拟 5,000 s，汇总后 1,000 s。寿命尽量按相同吞吐比较，SLO 下极限吞吐另报。其假设 512 GiB、100k P/E、WAF 1.02，五年有机 KV 写带宽约 0.34 GB/s/stack。多 agent 对照中，短命段优先 HBM 使寿命较 HBM-first 提高 1.14–4.17 倍。**Characterizing v3 Table III** 用一张模拟 B200 跑 Qwen3-32B 的 25k 轮，在 4+4 下 FCFS 与 10% 缓冲的 cache-aware 调度预测 0.51 与 8.25 年，采用均匀磨损、WAF=1、100k P/E。 [Lachesis v2 §3.2、§6](https://arxiv.org/html/2610.08378v2#S6) [Characterizing v3 Table III](https://arxiv.org/html/2609.39131v3#S5.T3)

## 4. 压缩的寿命收益

- 对同一到达轨迹、相同完成请求与输出 token，记录 prefill/新 decode/GC 拷贝/刷新四类最终编程量，并报有效载荷字节、物理页、擦除数/千输出 token、WA 和各栈 P/E。总量寿命估计使用 `可磨损容量 × P/E 额度 ÷ NAND 物理写率`，NAND 物理写率已含 WA。最热块外推使用 `P/E 额度 ÷ 最热块 P/E 速率`，先核对有足够回收事件和观测窗，给平均、p99 与最大。采用 10k/100k 等可配置额度，说明刷新、占空比、磨损分配和固定权重区域。论文里的 100k 及缩短保留时间带来的收益属于媒体假设。
- 同样完成率时，若实际物理编程量严格减半且磨损分布和可磨损容量相同，寿命为约 2 倍。压缩释放的容量还可能减少 GC，收益可以超过字节数比例。用压缩释放的空间提高接纳率时，再报告高负载对照，观测吞吐提高后写带宽及寿命是否回到接近原水平。SPLASH §6.6 的 WA 主要含尾部超级块未填满的开销，10K 时 1.85、512K–1M 时 1.02、总体 1.17，在均匀磨损、100k P/E 和 3 TB 的假设下得 1.66 GB/s/卡的五年写入预算。FlashAccel 把 decode 新 KV 与 prefill 送达 KV 分开估算，在 Qwen3-480B、8×CSI、100 ms SLO 最重案例为 276 和 712 MB/s/GPU，采用放宽保留期后的 1M P/E 假设。以上资料提供计算边界和对照设计，压缩倍率需要在本地实际轨迹上测。 [SPLASH v3 §6.6](https://arxiv.org/html/2609.23816v3#S6.SS6) [FlashAccel v2 §VII-D](https://arxiv.org/html/2607.10186v2#S7.SS4)

## 5. 把现有 KV 管理直接用于 HBF 的冲突

- **传统 paged KV 的逻辑块**是一组 token 的分配与前缀共享单位，可非连续放在 HBM，支持 append、copy-on-write 和回收复用。HBF 的 4 KiB 编程页、擦除块和 plane 读并行度通过物理映射分别约束这些操作。相同读取字节量下比较随机、连续条带或按请求布局，报告每个调度波 `max(各 plane 读页数)` 和理想 `ceil(读页数 / plane 数)` 的比。SPLASH Fig. 15 的普通 striping、hash、head-aware striping 分别需要带 plane 限额方案的 2.6–9.2、2.2–5.7、1.8–4.6 倍读轮。HBFlex Fig. 17 在 DeepSeek-V3/Qwen3-235B 上以自身硬件计算的 wave amplification 为 5.97→3.95→2.25 倍。 [PagedAttention §4](https://arxiv.org/html/2309.06180#S4) [SPLASH v3 §6.4](https://arxiv.org/html/2609.23816v3#S6.SS4) [HBFlex Fig. 17](https://arxiv.org/html/2609.18675v1#S6.SS4)
- **小粒度写入与读阻塞**。HBFlex Fig. 18 在 DeepSeek-V4-Pro 上比较立即写回、成条带批量写回、选择 prefill 计算窗口写回，每迭代写导致的平均关键路径阻塞为 4.54 ms、69.12 µs、约 0.003 µs。实验采用 H200 级全 HBF 六栈、4 µs 读/75 µs 编程和 40 MB SRAM/stack。可用同一读轨迹分别测同 die/异 die、立即/缓冲写入的 p50/p95/p99；端到端还应区分 write backlog 和 GPU 等待。**混合寿命**另测 GC 搬移页。HBFlex Fig. 19 的四个 Bailian 轨迹上，WAF 从 11.98 降至寿命打包的 1.24，再降到延后 GC 的 1.04。 [HBFlex Fig. 18–19](https://arxiv.org/html/2609.18675v1#S6.SS4)
- **直接沿用 SSD 的 KV 池**是另一种负载。HBF Sucks? v4 保留 Mooncake 式的 inactive KV save/restore 路径，用 TokenSim 跑四条各两小时的真实生产轨迹（约 10.8K–172.8K 请求）。虽然整体 prefix hit 为 38–53%，flash 层仍写了读量的 1.14–4.90 倍。相同 bucketing 方案的请求 p50 改善总体 SSD 13.98%、HBF 2.69%，HBF 上按 16/128/512 token 逻辑块分别为 +9.20%/+0.72%/−1.85%。其 HBF 服务模型设随机与顺序带宽相同。报告本地 trace 回放时分别统计活跃解码 KV 访问和暂停后恢复的 KV 访问，整体 prefix hit 与 HBF hit 有独立的分母。 [HBF Sucks? v4 Table 8–9](https://arxiv.org/html/2608.11668v4#S7)
