# 文献检索结果整理（2026-11-30）

> 这是用户用 [hbf-kv-survey-review.md](hbf-kv-survey-review.md) 第 5 节的提示词让外部 AI 系统做的检索，检索截止 2026-11-30。本文是整理版：
> - 保留了全部论文、链接、关键数字和结论；
> - 去掉了原文中大量防御性的措辞；
> - 合并了部分表格列；
> - 原文全文在 11-30 的会话记录里。
>
> 云端会话抽查了 Swarm、LOCKS、Fathom、SolidAttention 四篇，确认存在且内容相符。其余条目没有逐一核对，引用前要读原文。“全文 / 摘要”指检索系统读到的深度。只放在研究分支 `research/hbf-kv` 上，不合进 master。

## 一句话结论

我们关心的几个组成部分都已有人做过：
- 写入前打包；
- 负载均衡；
- 副本和纠删码；
- 按 query 选读精度；
- 摘要字节的比较。

还没人做的是：**在固定物理页感测预算和并行单元约束下，联合选择 KV 的表示精度、页内组织、摘要表示和摘要放置，并计入摘要扫描、读放大、解码和追加写的成本。** 另一条证据更少的边界是：用真正可独立解码的多描述 KV 表示，把单元的忙闲不均变成可控的精度变化。这仍是假设。

**注意区分四种“页”**：NAND 物理感测页、SSD 的 I/O 块、DRAM 压缩块、GPU 的逻辑 KV 页。除 SPLASH 等 HBF 论文外，下表中的“页”大多不是物理页。

## 1. 论文表

“约束”一列：页 = 是否考虑页粒度；均衡 = 是否考虑并行单元负载均衡；写 = 是否考虑追加写或寿命。

### 1.1 HBF

| 论文 | 出处 | 层级 | 做法 | 约束 | 关键数字 | 深度 |
|---|---|---|---|---|---|---|
| SPLASH [2609.23816v3](https://arxiv.org/abs/2609.23816v3) | arXiv，v3 2026-11-18 | HBM + HBF | BF16 KV；页质心（存 HBF，base die 扫描）；按共选历史打包 | 页：物理 4 KiB；均衡：每 plane 限额 + head 错开条带；写：写前重排、写一次、按请求回收、寿命分析 | 打包使读页数最多减到 1/1.43；100 ms 预算下吞吐最高 4.5 倍（仿真） | 全文 |
| FlashAccel [2607.10186](https://arxiv.org/abs/2607.10186) | arXiv 2026-07 | HBM + HBF | 稠密 KV；megapage / megaplane；批量写回 | 页：物理组织；均衡：megaplane 并行；写：请求隔离、写回、回收 | 100 ms 下相对只用 HBM 吞吐最高 2.54 倍（仿真） | 全文 |
| HBFlex [2609.18675](https://arxiv.org/abs/2609.18675) | arXiv 2026-09 | HBF + base die SRAM | 解耦逻辑页、物理条带和计算块；共享前缀副本 | 均衡：前缀复制、热点分流到 SRAM、按放置调度；写：写缓冲、按寿命分组、延迟回收 | 相对 FlashAccel 1.58 倍、H3 3.30 倍（仿真） | 全文 |
| DASH [2608.14333](https://arxiv.org/abs/2608.14333) | arXiv 2026-08 | GPU / HBM / HBF | MoE 专家权重直读或经 HBM 中转；KV 写流水 | 均衡：路径分流，不是稀疏 KV 的 plane 限额 | — | 全文 |
| FLINT [DOI](https://doi.org/10.1109/LCA.2026.3729746) | IEEE CAL 2026 | HBM / HBF | 权重读取、突发缓冲、刷新、紧凑 FTL | 写：刷新与管理 | 相对所比较的混合架构约 1.17 倍 | 摘要 |
| Exploring HBF [2608.13868](https://arxiv.org/abs/2608.13868)，[DOI](https://doi.org/10.1109/LCA.2026.3705817) | arXiv / IEEE CAL | HBM / HBF | 特性与应用分析 | 讨论访问特性、并行需求、读写和寿命 | — | 摘要 |
| HBF Sucks? [2608.11668](https://arxiv.org/abs/2608.11668) | arXiv 2026-08 | HBM / HBF | 面向 KV 服务的全栈特性分析 | 讨论介质不匹配和寿命限制 | 直接套用现有运行时，延迟可能恶化 2–5.5 倍 | 摘要 |

### 1.2 SSD 和闪存上的 KV

| 论文 | 出处 | 层级 | 做法 | 约束 | 关键数字 | 深度 |
|---|---|---|---|---|---|---|
| SolidAttention [FAST'26](https://www.usenix.org/conference/fast26/presentation/zheng) | FAST 2026 | GPU / CPU / SSD | 块级代表信息、稀疏读、K/V 交错存放；KV 为 FP16，权重 INT4 | 页：SSD I/O 块 | 最高 3.1 倍加速，KV 内存占用降 98%；块变大会降低召回 | 全文 |
| Swarm [2603.17803](https://arxiv.org/abs/2603.17803) | arXiv 2026-03 | GPU / CPU / 多块 SSD | 共激活聚类、medoid、选择性副本 | 均衡：多 SSD 放置 + 副本选择 + 运行时均衡；写：支持在线增量，未见耐久性分析 | I/O 时间改善 2.41 倍，有效带宽 2.72 倍；相对不复制约 1.33 倍 | 全文 |
| DynaKV [2511.07427](https://arxiv.org/abs/2511.07427) | arXiv 2025-11 | 手机 RAM / 闪存 | 语义聚类、相关性布局、页对齐缓冲 | 页：是；写：追加缓冲，但聚类分裂可能迁移数据 | 1.47 倍加速（不全来自重排） | 全文 |
| KVSwap [2511.11907](https://arxiv.org/abs/2511.11907) | arXiv 2025-11 | RAM / 磁盘 | 内存中的低秩 K 用于预测，磁盘存完整 KV，分组读 | 页：磁盘读粒度 | 低秩只用于选读，磁盘上的 KV 没有低秩压缩 | 全文 |
| LoomKV [2611.32954](https://arxiv.org/abs/2611.32954) | arXiv 2026-11-24 | GPU / CPU / SSD | BF16 高字节无损编码、TileStream、FragPack | 写：量化了 SSD 写入减少 | 存储比 BF16 约 0.71、FP8 约 0.85–0.87；SSD 写入少约 29% | 全文 |
| Gandalf [2610.30791](https://arxiv.org/abs/2610.30791) | arXiv 2026-10 | CPU / SSD | 按注意力状态类型和复用收益决定是否放 SSD | 写：直接研究 SSD 寿命 | 平均估算寿命提升 7.3 倍 | 摘要与设计概述 |
| FlexGen [2303.06865](https://arxiv.org/abs/2303.06865) | ICML 2023 | GPU / CPU / 磁盘 | 权重和 KV 4-bit，联合放置与卸载 | — | 部分 4-bit 实验因数据放得进 CPU 内存，避开了磁盘 I/O | 全文 |
| LLM in a flash [2312.11514](https://arxiv.org/abs/2312.11514) | ACL 2024 | RAM / 闪存 | 权重稀疏加载、窗口化、行列捆绑 | 页：明确考虑大块连续读 | CPU / GPU 最高 4 / 20 倍；**附录里按共激活打包权重反而造成重复读取** | 全文 |

### 1.3 可选精度、渐进表示、前缀读取

| 论文 | 出处 | 层级 | 做法 | 关键数字 | 深度 |
|---|---|---|---|---|---|
| Fathom [2609.17652](https://arxiv.org/abs/2609.17652) | arXiv 2026-09 | GPU / CPU 内存 | 4-bit K 按通道存成位平面，每个 query 决定各通道读几位；64 token 一个量化块 | 1M 合成缓存上 GPU 时间最高快 1.67 倍；索引放 HBM 时不再更快 | 全文 |
| ReadKV [2610.11245](https://arxiv.org/abs/2610.11245) | arXiv 2026-10 | GPU | 存储精度与读取精度分离，嵌套量化，K/V 按 query 选精度 | 存 8 bit 读 4 bit 时困惑度增幅不超过 0.66% | 全文 |
| TRACE [2509.03377](https://arxiv.org/abs/2509.03377) | arXiv 2025-09 / 2026 | CXL DRAM | 位平面、指数差分、无损压缩与精度缩放；4 KiB 压缩块（不是 NAND 页） | 无损空间节省：权重约 25.2%，KV 约 46.9% | 全文 |
| Any-Precision LLM [2402.10517](https://arxiv.org/abs/2402.10517) | ICML 2024 | GPU | 嵌套非均匀权重量化 + 位平面；讨论 GPU 128 B 访问粒度 | 一份表示支持多种读取精度 | 全文 |
| SmartQuant [2407.15866](https://arxiv.org/abs/2407.15866) | IEEE CAL 2024 | CXL DRAM | 权重位平面，按精度读取 | 能耗最多降 40.3% | 全文 |
| BitStack [2410.23918](https://arxiv.org/abs/2410.23918) | ICLR 2025 | RAM 与存储 | 排序的残差块（符号矩阵 + 低秩幅值），按前缀增量加载 | Llama-3 8B 最小残差块约 0.66 MB | 全文 |
| PagedWeight [2607.16184](https://arxiv.org/abs/2607.16184) | arXiv 2026-07 | GPU / CPU | 位平面权重页，动态精度，按平面卸载和加载 | GPU 内存最多省 72%，吞吐最高 1.94 倍 | 全文 |
| MatryoshkaKV [2410.14731](https://arxiv.org/abs/2410.14731) | ICLR 2025 | GPU | 可训练正交投影，嵌套维度前缀 | 平均 60% 压缩时保留 90% 以上的任务表现 | 摘要 |
| Lynx [2607.01831](https://arxiv.org/abs/2607.01831) | arXiv 2026-07 | GPU / 跨节点网络 | 高位 anchor + 渐进残差，推测执行后校验 | 相对 8-bit 传输，首 token 时间最多改善约 1.43 倍 | 全文 |

### 1.4 摘要、稀疏选读、量化协同

| 论文 | 出处 | 层级 | 做法 | 关键数字 | 深度 |
|---|---|---|---|---|---|
| LOCKS [2607.24555](https://arxiv.org/abs/2607.24555) | arXiv 2026-07 | GPU / CPU（含 Grace） | 页质心 + 页内低秩基 + 逐 token 系数，摘要量化；逻辑页，测了不同页大小 | 摘要占 KV 的 4%–10%；约 488–490 B/页/head 的等预算对比中，页内局部基的页召回 90.5%，共享基 81.3%–81.9% | 全文 |
| Quest [2406.10774](https://arxiv.org/abs/2406.10774) | ICML 2024 | GPU | 每页逐通道 min/max，16 token 逻辑页 | 注意力最高快 7.03 倍，端到端最高 2.23 倍 | 全文 |
| PQCache [2407.12820](https://arxiv.org/abs/2407.12820) | SIGMOD 2025 | GPU / CPU | PQ 码 + 码本，GPU 缓存，CPU 存完整 KV | 比较 K 大小 1/128、1/64 等预算；m=2、b=6 时裸码 12 bit/token/head | 全文 |
| MagicPIG [2410.16179](https://arxiv.org/abs/2410.16179) | ICLR 2025 | GPU / CPU | CPU 上的 LSH 索引与采样 | 96K、K=10、L=150 时 CPU 哈希表 14 GB，GPU 投影约 384 KB | 全文 |
| ShadowKV [2410.21465](https://arxiv.org/abs/2410.21465) | ICML 2025 | GPU / CPU | 低秩 RoPE 前 K，8 token 平均 landmark，V 卸载 | 批大小最多 6 倍，吞吐最高 3.04 倍 | 全文 |
| InfiniGen [2406.19707](https://arxiv.org/abs/2406.19707) | OSDI 2024 | GPU / CPU | 部分通道预演下一层，KV 预取 | 端到端最高约 3 倍 | 全文 |
| Loki [2406.02542](https://arxiv.org/abs/2406.02542) | NeurIPS 2024 | GPU | PCA 低秩 K 选 token，再精确计算 | — | 摘要 |
| Double Sparsity [2408.07092](https://arxiv.org/abs/2408.07092) | arXiv 2024-08 | GPU / CPU | 通道稀疏的标签缓存 + token 稀疏 | 默认 1/16 通道 + 1/16 token；卸载实验最高 16.3 倍 | 全文 |
| RetroInfer [2505.02922](https://arxiv.org/abs/2505.02922) | PVLDB 2026 | GPU / CPU | 聚类索引 WaveIndex、分层近似、WaveBuffer | 相对稠密 / 稀疏方案最高 4.4 / 12.2 倍 | 全文 |
| Multipole Attention [2506.13059](https://arxiv.org/abs/2506.13059) | NeurIPS 2025 | GPU | 语义聚类，质心近似未选簇的贡献 | 注意力最高约 4.5 倍 | 全文 |
| ClusterKV [2412.03213](https://arxiv.org/abs/2412.03213) | arXiv 2024-12 | GPU / CPU | 语义簇、可召回缓存 | 32K 上下文用约 1–2K token；约 2 倍加速、2.5 倍吞吐 | 全文 |
| IceCache [2604.10539](https://arxiv.org/abs/2604.10539) | ICLR 2026 | GPU / CPU | 动态语义索引、叶节点分页、批量传输 | 256 token 预算达到全量 KV 约 99% 的 LongBench 表现 | 摘要 |
| Jet-QSparse [2611.01022](https://arxiv.org/abs/2611.01022) | arXiv 2026-11 | GPU | NVFP4 + 128 token 块稀疏 | GB300 上解码最高 1.94 倍；KV 容量 2.58–2.76 倍 | 摘要 |
| TriAttention（稀疏混合精度）[2611.07256](https://arxiv.org/abs/2611.07256) | arXiv 2026-11 | GPU | 每个 tile 在跳过、4-bit、8-bit 之间分配 | 相对 BF16 端到端最高 2.65 倍 | 摘要与方法概述 |
| TriAttention（三角函数 KV 压缩）[2604.04921](https://arxiv.org/abs/2604.04921) | ICML 2026 | GPU | RoPE 前中心、距离和范数估计重要性 | AIME25：2.5 倍吞吐或 10.7 倍 KV 缩减（不同操作点） | 摘要 |

两篇 TriAttention 是不同的论文，引用时要带 arXiv 编号。

### 1.5 向量检索和嵌入表（布局、复制、均衡的前例）

| 论文 | 出处 | 做法 | 关键数字 | 深度 |
|---|---|---|---|---|
| Bandana [1811.05922](https://arxiv.org/abs/1811.05922) | MLSys 2019 | 按共访图把 64–128 B 的嵌入向量分进 4 KB 块 | 有效带宽约 2–3 倍 | 全文 |
| Starling [2401.02116](https://arxiv.org/abs/2401.02116) | SIGMOD 2024 | 图索引节点按块重排，块级搜索 | 33M 条 128 维数据，2 GB 内存 + 10 GB 磁盘，召回 0.9 以上时延迟低于 1 ms | 全文 |
| SPANN [2111.08566](https://arxiv.org/abs/2111.08566) | NeurIPS 2021 | 内存存质心，SSD 存 posting list，平衡聚类，边界向量复制 | 同内存、约 90% 召回时约为 DiskANN 的 2 倍 | 摘要 |
| SPFresh [2410.14452](https://arxiv.org/abs/2410.14452) | SOSP 2023 | 增量分裂与重分配（不是写后不改） | — | 摘要 |
| SmartANNS [ATC'24](https://www.usenix.org/conference/atc24/presentation/tian) | ATC 2024 | 多 SmartSSD 动态调度 | QPS 最高 10.7 倍 | 摘要 |
| RecShard [2201.10095](https://arxiv.org/abs/2201.10095) | ASPLOS 2022 | 按访问统计细粒度分片、分层放置 | 训练吞吐 6 倍以上，均衡指标改善 12 倍以上 | 摘要与引言 |
| ECRec [DOI](https://doi.org/10.14778/3611479.3611514) | PVLDB 2023 | 嵌入表纠删码（训练容错） | 恢复最高 9.8 倍 | 全文相关章节 |

### 1.6 KV 副本、纠删码、多描述

| 论文 | 出处 | 做法 | 关键数字 | 深度 |
|---|---|---|---|---|
| GhostServe [2605.00831](https://arxiv.org/abs/2605.00831) | MLSys 2026 | KV 流式纠删码校验，精确恢复（容错） | checkpoint / 恢复约 2.7 / 2.1 倍 | 全文 |
| KevlarFlow [2601.22438](https://arxiv.org/abs/2601.22438) | arXiv 2026-01 | 后台 KV 复制，请求重路由（容错） | 平均恢复时间最多降 20 倍；故障期 p99 改善 2.8 倍 | 摘要 |
| ECPrefix [DAC'26](https://63dac.conference-program.com/presentation/?id=RESEARCH1632&sess=sess140) | DAC 2026 | 前缀 KV 纠删码，自适应条带，**以节点负载均衡为目标** | 首 token 时间最多降 52.3% | 摘要 |
| 多描述神经视频编码 [2412.07922](https://arxiv.org/abs/2412.07922) | arXiv 2024-12 | 视频的多描述编码（Transformer 是编码器的一部分） | 不是 KV，排除 | 摘要与引言 |

## 2. 按问题的结论

**Q1 压缩 KV 按物理页存放**
- 组成部分已有：FlexGen（低位宽 KV 卸载）、LoomKV（压缩贯穿到 SSD）、SolidAttention（稀疏选择与 SSD 大块读取的冲突）、LOCKS（量化、预算和逻辑页大小的组合）。
- 没找到：在固定每步 NAND 物理页感测数下，比较“位宽 × 选读预算”，并计入摘要扫描、读放大和反量化成本的工作。
- 按 4 KiB 页、head_dim 128、K/V 分开存算，16 / 8 / 4 / 2-bit 分别对应每页 16 / 32 / 64 / 128 个 token。要回答的问题是：同样的感测预算下，多读低精度 token 和少读高精度 token，哪个更好。
- 固定总感测数还不够，最忙的 plane 决定轮数（SPLASH 已处理）。

**Q2 可选精度的存储布局**
- 存一次、按精度读一部分，已有很多先例：Any-Precision LLM、SmartQuant、TRACE、Fathom、ReadKV、BitStack。“按 query 选读精度”本身不新。
- 没找到：HBF 或 SSD 上 KV 的位平面物理页布局，以及“一个位平面页覆盖更多 token”与“稀疏选读需要细粒度”之间冲突的定量研究。
- PCA / Matryoshka 前缀减少的是维数，位平面减少的是精度，两者不等价。

**Q3 摘要的字节、位置和扫描成本**

已有定量结果，但分母和配置不同，不能直接排名：

| 工作 | 摘要与放置 | 数字 |
|---|---|---|
| SPLASH | 每个 K 页一个质心，存 HBF，base die 扫描 | 扫描量是完整 K 的 1/16，占 K+V 约 3.125% |
| PQCache | CPU 上的 PQ 码 | K 预算 1/128、1/64；m=2、b=6 时 12 bit/token/head |
| Fathom | CPU 上位平面 K 兼作索引 | 32 通道低位扫描 136 bit/token，16 通道 68 bit，8 token FP16 landmark 256 bit |
| LOCKS | GPU 常驻的页内低秩摘要 | 约 488–490 B/页/head 的等字节对照 |
| Swarm | medoid 在 DRAM，簇数据在 SSD | Qwen3-32B、1M 前缀时 DRAM 0.412 GB；选择延迟 12.15 → 0.999 ms |
| MagicPIG | CPU 哈希表 | 96K 配置 14 GB |

- 最直接的受控比较是 LOCKS 的表 1：同字节下页内局部基好于共享基。但它没有证明页质心一定好于逐 token 草图。
- 没找到：同摘要总字节、同快层容量、同物理感测预算下，页质心与逐 token 草图的完整对照。

**Q4 写入前重排**
- 已有人直接做过。SPLASH 就是最严格的形式：在 HBM 里记录共选历史，驱逐时重排，写入后页的组成不再改变。
- 另有 Swarm（共激活聚类 + 副本，副本单独贡献约 1.33 倍）、DynaKV（会迁移部分旧数据）、Bandana（嵌入表的前例）。
- 反例：LLM in a flash 附录按共激活打包，热门部分被重复加载。相似或常一起被访问，不自动意味着好的打包。
- 剩下较窄的空间：压缩改变每页容量后，联合选择“页里放哪些 token、每个 token 用什么表示、要不要复制”，并限制写入、迁移和元数据成本。要区分预填时的静态聚类、驱逐前在热窗口内聚类、写入后在线重聚类三种情形。

**Q5 稀疏读的负载均衡**
- 限额：SPLASH 已做。单独加入限额后，token 召回最多变化 0.002，PG-19 困惑度最多变化 0.04。
- 副本：HBFlex（HBF 前缀复制）、Swarm（多 SSD 副本，运行时选负载较低的来源）。
- 纠删码：ECPrefix（前缀 KV，以节点负载均衡为目标）。
- 没找到：把“两次选择”（power of two choices）用于 HBF plane 级稀疏读的工作。
- 区别：副本改变的是从哪里读，不改变选中的集合；限额可能改变选中的集合。

**Q6 多描述编码与冗余**
- 副本和纠删码已有：KevlarFlow、GhostServe（容错），ECPrefix（均衡），Swarm、HBFlex。
- 真正的多描述编码，即任意一份可独立近似、多份更准，在 KV 上没找到。渐进编码（BitStack、Lynx）、普通纠删码、完整副本都不算多描述。

## 3. 与 SPLASH 最接近的工作

| 工作 | 为什么是直接竞争 | 与 SPLASH 的差别 | 要对照什么 |
|---|---|---|---|
| Swarm | 共激活分组 + 复制 + 负载均衡 | 多 SSD 软件系统，允许在线适配和副本 | 共选打包与相似度聚类谁好；复制增加的写入和容量值不值 |
| HBFlex | 同为 HBF 内存系统 | 侧重布局解耦、前缀复制、SRAM 热点分流 | 不改选择的调度/复制，对比可能改变选择的限额 |
| SolidAttention | 稀疏注意力与 SSD 粗粒度读的协同 | PC 上的 SSD，K/V 交错存放 | 每次 I/O 的有效 token 比例、代表信息的扫描成本、K/V 合放与分放 |
| DynaKV | 面向闪存的语义聚类布局 | 手机闪存，会增量迁移 | 在线聚类的收益是否被迁移写放大抵消 |
| FlashAccel | 同一 HBM–HBF 推理场景 | 稠密读，不做稀疏选页 | 压缩加稀疏是否仍胜过优化过的稠密读 |

组件级对照：Fathom、ReadKV、LOCKS、TRACE。
