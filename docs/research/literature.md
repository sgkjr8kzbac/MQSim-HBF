# HBF 用于 LLM 推理的文献调研与 MQSim-HBF 设计对照

> **阅读标记说明**：本文档汇总调研 9 篇 HBF（High-Bandwidth Flash）用于大语言模型（LLM）推理的代表性论文（2026 年 7–11 月 arXiv 预印本及录用稿）。全部 9 篇论文均已获取并精读完整 PDF 与全文正文，标注为 **`[P]`**（Primary full-text read；若仅读到摘要则标 `[A]`，本文无 `[A]` 条目）。文中所有数值均注明原始出处（章节、表、图编号），论文未提供或未建模的参数如实标明「未涉及 / 未给出」，不做猜测。对照基准为本仓库 [README.md](../../README.md) 第 1、3、4 节（基于 OCP HBF 规范 v0.7.0）。

## 调研范围与总览

| 优先级 | 简称 | arXiv ID 与版本 | 机构 / 去向 | 标记 | KV 是否存 HBF | 读干扰建模 | 模拟器是否开源 |
|---|---|---|---|---|:---:|:---:|:---:|
| 必读 | **FlashAccel** | `2607.10186v2` | 中科院计算所 / 国科大 / 微电子所（IEEE 双栏） | `[P]` | **是**（全 KV + 权重） | 未建模 | 否（改自开源 LLMCompass） |
| 必读 | **SPLASH** | `2609.23816v3` | NUS / Oxmiq Labs | `[P]` | **是**（冷 KV + 权重；热 KV 留 HBM） | 仅定性提及 | 否（OpenHBF 改自 MQSim/Ramulator + Vidur） |
| 必读 | **Exploring HBF** | `2608.13868v1` | POSTECH / ETH Zürich（IEEE CAL 2026） | `[P]` | **是**（全 KV + 权重） | 未建模 | 声明将开源（改自 LLMSimulator，尚无 URL） |
| 重点 | **FLINT** | `2608.25062v1` | Huawei Switzerland & China / ETH / HUST | `[P]` | **否**（仅只读权重；KV 留 HBM） | **是**（定量，核心贡献） | 否（自研 trace-driven + 开源 WSE/Ramulator 2.0） |
| 重点 | **HBFlex** | `2609.18675v1` | 北京大学 / HKUST / 阿里巴巴 | `[P]` | **是**（全 HBF，无 HBM；全 KV + 权重） | 未建模 | 否（自研 trace-driven） |
| 拓展 | **SlipStream** | `2611.14776v1` | Georgia Tech / NVIDIA Research / Stanford | `[P]` | **否**（仅只读权重；仅定性提共享前缀） | 仅脚注定性提及 | 否（改自开源 Accel-Sim + Ramulator2） |
| 拓展 | **Potential Apps** | `2608.13127v2` | 阿里巴巴达摩院 / 阿里云 / 湖畔实验室 / 北大 | `[P]` | **否**（仅权重 / MoE 专家；KV 留 HBM） | 未建模 | 否（自研事件驱动） |
| 拓展 | **HyPAIC** | `2611.04144v1` | SK hynix | `[P]` | **否**（仅只读权重；KV 留 LPDDR5x） | 仅局限章节提及 | 否（改自开源 AIConfigurator v0.11.0） |
| 拓展 | **DASH** (`Beyond Capacity`) | `2608.14333v1` | KAIST | `[P]` | **是**（Prefill KV + 溢出 Decode KV + 专家权重） | 未建模 | 否（改自开源 LLMSimulator） |

---

## 第一部分：分篇文献调研

### 1. FlashAccel（`arXiv:2607.10186v2`）`[P]`

> **完整标题**：*FlashAccel: Leveraging High-Bandwidth Flash (HBF) for High-Throughput LLM Inference*（Xinyu Wang et al., ICT/CAS, UCAS, IME/CAS, 2026-08-22）

**总结**：FlashAccel 面向数据中心高吞吐 LLM 推理，将 HBF 直接作为 GPU 大容量内存层同时承载全部模型权重与完整 KV cache，以突破 HBM 容量受限导致的 batch size 天花板（§I, §IV）。针对 HBF 的三大短板——$t_R=4\,\mu\text{s}$ 读延迟（HBM 的 40×）、plane 级负载不均导致的有效带宽骤降、以及异构存储缺乏持久化与统一编址——论文提出三层协同设计：硬件上将单 die 96 planes 聚合成 3 个 megaplane（每组 32 planes），并在 circuit die 与 base die 集成 32 MB/stack SRAM 预取缓存，提供级联（CSI）与共置（CLI）两种封装集成（§IV, Table III）；布局上对权重按计算图执行序跨 megaplane 轮询排布，对 KV cache 按 megapage 对齐层切片、采用单请求独占 24 MB megablock 消除跨请求 GC 写放大、并以 HBM 选择性复制（selective replication）吸收热点 straggler（§V）；软件上取消硬件 FTL，采用 F2FS 风格日志对象管理层加 `NandMmap`/`Group*`/`SramPrefetch` 统一虚拟地址编程模型（§VI）。在扩展 LLMCompass 上评估显示，100 ms SLO 下 `8×CSI` 相对 `8×H200` 平均实现 **2.49×** 每 GPU 吞吐与 **1.93×** 能效提升，同 batch 下端到端延迟与 HBM 仅差 **~4%**（Abstract, §VII-B–C, §VII-F）。

- **A. 实验方法**
  - **仿真器**：基于开源 **LLMCompass**（ISCA'24）构建事件驱动模拟器，底层由 **ScaleSim** 搜索 GEMM tiling 与计算耗时；扩展了 plane/megaplane 级 NAND 时序模型并区分 HBF 与 SRAM 缓存延迟（§VII-A）。未开源。
  - **GPU 与 HBM**：基线为 **DGX-H200**（8×H200，每卡 6 栈 HBM3e 共 **141 GB / 4.8 TB/s**，NVLink **900 GB/s**；16 卡跨节点改用 ConnectX-7 IB RDMA，带宽为 NVLink 的约 **1/9**）（§VII-A–B）。**CSI**：6 HBM3e + 6 级联 HBF（1,152 GB HBF + 141 GB HBM）；**CLI**：1 HBM3e + 5 HBF（带宽较 CSI 低 **16.7%**）（§IV, §VII-A–B）。
  - **HBF 建模**（Table III, §IV, §V-B, §VII-A/D/F）：仿 Kioxia XL-Flash 混合键合工艺，每栈 **8 Flash dies + 1 Base die**，容量 **192 GB Flash + 32 MB SRAM**（每 plane 32 KB × 96 × 8 = 24 MB circuit-die SRAM + 8 MB base-die SRAM），峰值读带宽 **768 GB/s/stack**（6 栈 CSI 读 **4.6 TB/s**、写 **245.8 GB/s**）。每 die **SLC**、96 WL 层、**4 KB page**、**192 pages/block**（768 KB/block）、**342 blocks/plane**（256 MB/plane）、**96 planes/die**（3 megaplanes × 32 planes，单 megapage 128 KB、megablock 24 MB）。时序：**$t_R = 4\,\mu\text{s}$**、**$t_{\text{Prog}} = 75\,\mu\text{s}$**，**未给出 $t_{\text{BERS}}$**。读能耗 **8 pJ/bit**（HBM3e **2.99 pJ/bit** 的 2.68×），整卡 TDP 升 **1.31×**（CSI）/ **1.23×**（CLI）；Array Die 面积 **149 mm²**（HBM3e 121 mm² 的 1.23×，存储密度 6.50×）。
  - **工作负载与基线**（Table II, §VII-A–B/E）：4 个模型——Qwen3-235B（GQA/MoE, FP16, 188 KB/tok）、Qwen3-Coder-480B（GQA/MoE, FP16, 248 KB/tok）、LLaMA3.1-405B（GQA/Dense, FP16, 502 KB/tok）、DeepSeekV3-671B（MLA/MoE, FP8 权重, 70 KB/tok）。固定上下文均值：LongProc **8.11K/2.53K**、AgentTaxo **15K/6K**；批大小取 50 ms / 100 ms SLO 下最大可行 BS（如 405B 15K/6K：`8×H200` BS=30 vs `8×CSI` 50 ms SLO 下 BS=110）；多轮复用用 `pi-mono` 真实 trace（§VII-E）。基线：`8×/16×H200`、`4/8/16×CLI/CSI` 及消融变体。指标：归一化吞吐、延迟分解、多轮 KV 命中率、tokens/J、TDP/面积、5 年 TBW。
- **B. KV cache 的写入与寿命**
  - **存放策略**：完整 KV cache 与权重全存 HBF；HBM 仅暂存中间激活、未凑满批的新生成 KV 与 straggler 副本（§IV, §V-B）。
  - **写/擦/GC/保留期**：严格 append-only；每请求独占 24 MB megablock（块隔离分配），空闲不足时直接整对象擦除**最早请求**，零有效页搬移（**WA = 1**）（§V-B, §VI-A, §VI-B2）。**未建模读干扰、刷新或动态磨损均衡**。引用 WARM/FCR 指出保留期 3 年→3 天最高提 P/E **50×**，本文保守取 **10×**（SLC **100K → 1M P/E**）（§II-C, §VII-D）。
  - **寿命计算**：动机中据 DeepSeek 报告测算 Prefill **22.7 TB/day/GPU**、Decode **26.9 TB/day/GPU**，1 TB SLC @ 100K P/E / 5 年可提供 **55 TB/day**（~55 P/E/day）（§II-C）。实测最坏配置为 `8×CSI` 跑 Qwen3-480B（100 ms SLO，1,138 tok/s）：decode 写 **276 MB/s** + prefill 写（按 2.58:1 折算）**712 MB/s** = **988 MB/s/GPU**（仅占 245.8 GB/s 写带宽的 **0.4%** / 3.9 ms/s）；5 年累计写 **148,570 TB**，对比 1,152 GB × 1M P/E = **1,125,000 TBW** 绰绰有余——但注意若无 10× 保留期放松，100K P/E 仅提供 **112,500 TBW < 148,570 TB**，不足 5 年（§VII-D）。
- **C. 数据布局与放置**
  - 有效带宽模型 $B_{\text{eff}} = B_{\text{peak}} \cdot \frac{P_{\text{active}}}{P} \cdot \frac{\bar{L}}{L_{\max}}$（Eq. 1, §III-B）。硬件按 $M=32$ 聚合 megaplane（Fig. 9 扫描 $M=1\text{–}128$，选 $M=32$ 使 $L_{\max}/\bar{L}\approx 1.24$ 且 HBM 副本预留仅 ~6 GB）。
  - **权重**：按执行序跨全 megaplane 轮询排布成连续 hyperpage，相邻算子顺延衔接（§V-A, Fig. 7）。
  - **KV**：沿用 PagedAttention 逻辑块，按层切为对齐 128 KB megapage 的 layer KV slice；每步前将超均值的热点 megapage 选择性复制到 HBM 重定向读取，其余以 hyperpage 满并行读出（§V-B, Fig. 8）。写入时先在 HBM 凑满整 megablock 且全局攒够 $K$（总 megaplane 数）个 megablock 后通过 `GroupWrite` 整波并发写回（§V-B, §VI-B2）。
  - **前缀与 FTL**：支持多轮会话对象留存复用（§VII-E），无跨请求前缀树；**完全取消硬件 FTL**，由主机日志式对象层直接管理物理地址并通过 `NandMmap`/`GroupMmap` 写入 GPU 页表（§III-C, §VI-A–B）。
- **D. 调度与服务假设**
  - **PD 分离**：默认采用 PD 分离，分别评估 decode 吞吐（§VII-B）、prefill KV 传入写开销（§VII-D）与 prefill 多轮复用（§VII-E）。
  - **批处理与预取**：API 支持 `GroupAdd/Remove` 连续批处理语义，但性能仿真取稳态最大 BS，无抢占与 chunked prefill；通过显式 `SramPrefetch`/`SramRelease` 将 hyperpage 异步预取至 32 MB/stack SRAM 隐藏 $4\,\mu\text{s}$ 延迟（§VI-B3, Fig. 12）。
- **E. 压缩与稀疏**
  - 未引入额外 KV 量化或稀疏注意力（全量 exact attention），但依赖模型原生 GQA（188–502 KB/tok）与 MLA（DeepSeekV3 70 KB/tok）降低 KV 流量（Table II, §II-C）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：6 栈 CSI 读 **4.6 TB/s** ≈ H200 **4.8 TB/s**（差 4.2%），但峰值写仅 **245.8 GB/s**（读的 5.3%）（§VII-D）；未优化 Plain HBF 吞吐比 FlashAccel 低 **65%**（关预取降 **55%**、关 KV 布局降 **15%**、关权重布局降 **7%**，§VII-C, Fig. 15(b)）；优化后同 BS 延迟与 HBM 仅差 **~4%**（§VII-C）。
  2. **压缩/稀疏带宽提升**：未做消融（仅体现 MLA 70 KB/tok vs GQA 502 KB/tok 模型差异，Table II）。
  3. **KV 直接存放寿命**：最坏负载 **988 MB/s/GPU**、5 年 **148,570 TB**；**100K P/E 仅 112,500 TBW（不足 5 年）**，需依赖 **10× 保留期放松（1M P/E，1,125,000 TBW）** 方可满足（§VII-D）。
  4. **压缩/稀疏寿命提升**：未量化压缩/稀疏倍数；保留期放松 3 年→3 天文献上限 **50×**、本文取 **10×**（§VII-D）。
  5. **现有 KV 系统冲突**：PagedAttention 随机分布到 4,916 planes 致 $L_{\max}/\bar{L}=1.52$（§III-B）；传统 FTL+OS 两级转换需 GB 级映射表（§III-C）；16×H200 HBM 多轮命中率仍比 8×HBF 低 **50%**，而 8×CSI/CLI 最高免除 **89%** 重复 prefill 计算（§VII-E, Fig. 16）。

---

### 2. SPLASH（`arXiv:2609.23816v3`）`[P]`

> **完整标题**：*SPLASH: Co-Designing Flash-Aware Sparse Attention with a Virtualized HBM–HBF Hierarchy*（Aditya Anirudh Jonnalagadda et al., NUS & Oxmiq Labs, 2026-11-18）

**总结**：SPLASH 直击长上下文（128K–1M）推理中 HBF 存 KV cache 的核心矛盾——即便单栈读带宽追平 HBM3e（1 TB/s/stack，8 TB/s/GPU），3 TB 容量使带宽/容量比落差达 **16×**，100 ms 内稠密注意力最多仅能读完 **26%** 容量（§1, Fig. 1b）。为此，论文提出 **HBM–HBF 虚拟化层级 + 闪存感知稀疏注意力** 的软硬协同设计：硬件上通过双段 UCIe-A 菊花链将 8 栈 HBM3e 与 8 栈 HBF 一一串联，在 HBF base die 内置 **0.56 MB SRAM 区域块表（RBT）** 管理跨全栈 1,024 planes 的**请求独占 superblock（768 MB）**——请求结束整段擦除从而彻底消除页级 L2P 表与 GC——并首创 **查询驱动地址转换（Query-Driven Address Translation）**，由 GPU 发送 `SelectFetch` 命令在 base die 完成摘要打分、负载均衡选页与双缓冲 8 MB SRAM Bridge 流式返回（§5, Fig. 6–8）；算法上提出驱逐前**共选感知打包**（读页降 1.25×–1.43×）、**近闪存质心摘要评分**（扫描缩减 16×，隐藏于 HBM 热区注意力窗口的 70% 内）以及**每 plane 限额均衡选页**（消除 1.8×–9.2× 读轮膨胀）（§4, §6.4）。在 8×B200 节点、5 个长上下文模型（9B–480B）100 ms TPOT 下，SPLASH 相对最强基线（多为 Quest-HBF）实现最高 **4.5×** 单 GPU 吞吐提升（平均延迟较 FlashAccel 降 **4.9×**、较朴素稀疏 HBF 降 **4.5×**），能耗降 **1.1×–3.8×**，5% 检索预算下精度距稠密 **≤4 百分点**，7 nm base-die 面积仅 **4.36 mm²（4.4%）**，且 5 年写预算达 **1.66 GB/s/GPU**（总体 **WA = 1.17**）（§1, §6, Table 1）。

- **A. 实验方法**
  - **仿真与综合工具**（§6.1, §6.5）：自研 plane 级闪存模拟器 **OpenHBF**（改编自 **MQSim** 与 **Ramulator**，模拟每次 plane 级 read/program/erase，未开源），与服务仿真器 **Vidur** 耦合；B200 算子查表取自 **NVIDIA AIConfigurator**（commit `f254959`）；HBF base die 用 SystemVerilog RTL 编写，**Synopsys Design Compiler + GF 22FDX LVT @ 1 GHz** 综合并用 **3.6×** 系数折算 7 nm。
  - **GPU 与 HBM**（Table 1, §5.1, §6.1）：8× **NVIDIA B200**，NVLink 5（1.8 TB/s 双向/GPU）；8 栈 HBM3e（24 GB / 1 TB/s 每栈 → **192 GB / 8 TB/s**）；菊花链双段 **UCIe-A Raw Mode**（2×x64 @ 64 GT/s = **1.024 TB/s 单向**，延迟 **3 ns**）。
  - **HBF 建模**（Table 1, §2.4, §5.2–5.3, §6.5）：每 GPU **8 栈**（**3 TB / 8 TB/s**）；每栈 **16 dies × 64 planes/die = 1,024 planes**（CBA 键合），每 plane **512 blocks × 192 pages/block × 4 KB/page**（384 GB/stack，1 TB/s/stack，单 read round = 4 MB）。**SLC**，$N_{\text{PE}} = 10^5$；**$t_R = 4.096\,\mu\text{s}$**、**$t_{\text{PROG}} = 100\,\mu\text{s}$**、**$t_{\text{BERS}} = 1\,\text{ms}$**（注：本仓库 `parameters.json` 默认时序即取自此表）。能耗：GPU 计算 1,000 W / 等待 400 W，HBF idle 6.3 W/stack，HBM 读 **22.5 pJ/B**，HBF 读 **64 pJ/B**（2.84×），HBF 写 **640 pJ/B**，UCIe 3 pJ/B，选页引擎 0.30 pJ/MAC。7 nm 面积：**4.36 mm²**（base die 99.6 mm² 的 **4.4%**），含 **10.95 MB SRAM**（8 MB SRAM bridge + 0.56 MB RBT + 2.39 MB selection buffers）。
  - **工作负载与基线**（§6.1, §6.3, §6.6）：性能 5 模型（TP 匹配 KV heads）：GLM-4-9B-1M（TP=4）、Llama-3-70B-1M（TP=8）、Qwen3-235B-A22B（TP=4）、Qwen3-Coder-480B-A35B（TP=8）、MiMo-V2.5-Pro（TP=8，70 层中仅 10 层全注意力）；上下文 **128K / 512K / 1M**（主评测 RULER，100 ms TPOT 下取最大 BS）。精度：GLM-4-9B-1M & Llama-3-8B-1M 跑 RULER、SCBench、LongBench v2、PG-19。WA 轨迹：7 套长上下文数据集（10K–1M）。基线：HBM-only、Quest-HBM、H³、FlashAccel（理想无偏斜稠密读）、Naive sparse HBF、Quest-HBF（15 点中 12 点为最强基线）、Splash-GPU 及多项消融。
- **B. KV cache 的写入与寿命**
  - **分层驻留**：激活与 KV **热区**（sinks + 近期窗口，兼作新 token 写缓冲与打包缓冲）留 HBM；权重、驱逐的 KV **冷区**与质心 summary（+3.125% 容量）存 HBF（§3, §4.2, §5.2）。
  - **写/擦/GC/磨损/读干扰/保持期**：严格 append-only，每页仅写一次；每次 program 占目标 plane $100\,\mu\text{s}$，由 base-die 控制器排在**每层最后一次 read round 之后**，实测含 prefill 最多占 **0.24%** plane 时间（§5.2）。**请求独占 superblock** 彻底消除有效页搬移与传统 GC（§5.2, Fig. 6）；共享前缀用 superblock 引用计数统一擦除。磨损均衡、坏块替换、保持刷新与读干扰刷新均交由 base-die FTL 同 plane 块迁移完成（§5.2–5.3），**但全文未对读干扰做任何阈值设定、读计数或定量分析**。24 h 通电保持期下，超过 24 h 数据每日刷新，5 年仅耗 $10^5$ 预算的 **<2%**（§6.6）；另引用 Cai'12 / Luo'18 指出保持放宽可达 **50×** P/E。
  - **寿命精确核算**（§6.6）：$L = \frac{C \cdot N_{\text{PE}}}{\text{WA} \cdot R_W}$。$C=3\,\text{TB/GPU}$、$N_{\text{PE}}=10^5$、5 年寿命、实测总体 **WA = 1.17**（仅源于请求末个未满 superblock；**10K 时 1.85**，**512K–1M 时 1.02**）→ 写预算 **$R_W = 1.66\,\text{GB/s/GPU}$**（最小平均驻留 $\tau_{\min}=30.8\,\text{min}$）。实测写速率：Qwen3-235B decode 仅占预算 **1.8%**（1M）/ **11%**（128K）；单卡背靠背 prefill 峰值仅 **0.82 GB/s**（GLM-4-9B @ 128K，周转 62 min）或 **0.07–0.14 GB/s**（5 模型 @ 1M）。PD 分离下每 decode GPU 可承接 **2 个**（128K）或 **12–24 个**（1M）prefill GPU（§6.6）。
- **C. 数据布局与放置**
  - **页内映射**：K/V 分页、单页单层单 KV head，BF16 $d=128$ 下 **$n_p = 16$ tokens/页**；驱逐前基于历史共选 bitmap 做 16 维 PCA + 平衡递归二分打包成 16-token 页一次性写 HBF（§4.1）。
  - **条带与 superblock**：单请求落入单个负载最轻的 HBF stack；superblock 横跨 **1,024 planes**（**768 MB**，512 superblocks/stack）；连续页跨 plane 条带，不同 KV head 错开 $P/(2n_h)$ planes，V 相对 K 错开 $P/2$ planes（§4.3, §5.2–5.3，本仓库 `striped_contiguous` 即借鉴于此）。
  - **粒度失配与虚拟化 FTL**：读侧 8 MB 双缓冲 SRAM Bridge（2×4 MB）将 4 MB read round 拆为 HBM 突发流式返回并重叠感测/传输（§5.3）。摒弃页级 FTL（需 384 MB/stack DRAM），改用 **0.56 MB SRAM RBT**（9-bit 物理块号）+ base-die 内 **Query-Driven Address Translation**（4×128-lane 点积引擎，§5.2–5.3, Fig. 6–8）。
- **D. 调度与服务假设**
  - 基于 Vidur + OpenHBF 评估 100 ms TPOT 下固定最大稳态 decode 批吞吐；HBM 热区沿用 PagedAttention；未涉及 chunked prefill、抢占或请求排队策略。§6.6 同时涵盖单卡共置与 PD 分离（Splitwise）。明确 **read_first**：base-die 控制器将 program 安排在每层最后一个 read round 之后（§5.2）。
- **E. 压缩与稀疏**
  - 核心为全保留检索型 **Flash-Aware 稀疏注意力**（主评测 **5%**，扫描 **1%–10%**）：共选打包降读页 **1.25×–1.43×**（Fig. 14）；质心摘要缩减扫描 **16×**（无摘要延迟增 **2.4×**，Fig. 12）；per-plane cap $k=\lceil 2K_p n_h/P\rceil$ 较 plain striped / hashed / head-aware striped 降读轮 **2.6×–9.2× / 2.2×–5.7× / 1.8×–4.6×**（Fig. 15；无 cap 延迟增 **1.3×**，Fig. 12）。5% 预算下精度距 dense **≤4 百分点**（PG-19 困惑度增 ≤1%，cap 仅改 recall ≤0.002）（§4.3, §6.3）。1% 较 5% 吞吐再增 **1.24×–1.29×**，10% 降 **19%–30%**（Fig. 13）。**不减少写入量**（反增 3.125% summary 写入）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：单栈 HBF = HBM3e = **1 TB/s**（8 TB/s/GPU），但 3 TB 容量使带宽/容量比低 16×，100 ms 仅能稠密读 **26%** 容量（§1, Fig. 1b）；带宽降至 **3.07 TB/s/GPU**（OCP 档位 1 × 8）时 1M 吞吐跌至 **0.45×**（仍为 Quest-HBM 的 6.2×，Fig. 16b）；不均衡稀疏读损失 **1.8×–9.2×** 有效带宽（Fig. 15）。
  2. **压缩/稀疏带宽提升**：5% 稀疏使 3 TB @ 100 ms 带宽需求压至 **<2 TB/s**（§1）；1M 下 FlashAccel 稠密延迟平均为 SPLASH 的 **4.9×**（1.6×–7.0×），Naive sparse 为 **4.5×**，Quest-HBF 为 **1.8×**（Fig. 12）；64 用户 1M Qwen3-235B 需 GPU 数从 70（HBM）→ 17（dense HBF）→ **5（SPLASH）**（Fig. 1a）。
  3. **KV 直接存放寿命**：3 TB/GPU、$N_{\text{PE}}=10^5$、WA=1.17（10K 时 1.85，1M 时 1.02）→ 5 年写预算 **1.66 GB/s/GPU**；实测背靠背 prefill 仅 **0.07–0.82 GB/s**、decode 仅 **1.8%–11%** 预算，直接寿命 >10–60 年（未计读干扰）；每日保持刷新 5 年耗 **<2%**（§6.6）。
  4. **压缩/稀疏寿命提升**：**~0.97×**（不丢弃/不压缩写入，+3.125% summary 开销，§4.2）。
  5. **现有 KV 系统冲突**：传统页级 FTL 需 **384 MB/stack** DRAM 与高 GC WA（§5.2）；4/8/16/32 KB 页在朴素稀疏下致 **3.7×/4.7×/5.8×/6.8×** 读放大（Fig. 5b）；位置打包多读 **1.25×–1.43×**（Fig. 14）；GPU 侧评分抢带宽使 Splash-GPU 吞吐降 **3%–22%**（§6.2）；单次 program 占 plane 100 µs 需延后至读后（压至 ≤0.24%，§5.2）。

---

### 3. Exploring High-Bandwidth Flash for Modern LLM Inference（`arXiv:2608.13868v1`）`[P]`

> **完整标题**：*Exploring High-Bandwidth Flash for Modern LLM Inference: Opportunities and Challenges*（Dowon Son, Onur Mutlu, Jisung Park et al., POSTECH & ETH Zürich; **IEEE CAL 2026**, DOI `10.1109/LCA.2026.3705817`, 2026-08-14）

**总结**：本文是首个系统评估用 HBF 替代大部分甚至全部 HBM 作为 GPU 主存（同时承载权重与读写 KV cache）的架构探索研究（§I）。作者扩展开源 **LLMSimulator**，在 DGX Rubin NVL8 级别 GPU、PD 分离 decode 节点 + 连续批处理假设下，对比全 HBM4、Sandisk 目标带宽 HBF（1.6 TB/s/stack，含留 1 颗 HBM 的 `HBF` 与全 HBF + logic-die SRAM 的 `HBF+`）及基于现有低延迟 NAND 推演的 `CONV`/`CONV+`（0.35 TB/s/stack）（§III, Table I）。核心结论凝练为五大 Takeaway：只要达到 HBM 级读带宽，8 卡 0.1 s TPOT 下 `HBF`/`HBF+` 可获 **1.3–4.5× / 1.7–5.3×** batch size 增益且大幅降低最低 GPU 门槛（HBM4 至少 4 卡，1 卡 `HBF+` 多数场景 batch 反超 8 卡 HBM4；4 卡 `HBF+` 在 Llama4 Long 单卡 TPS 反超 8 卡 HBM4 **15%**）（§IV, Figs. 3–4）；但若仅靠现有 NAND 带宽（`CONV`/`CONV+`），高达 **95%** 容量被闲置且逊于 HBM4；同时新准入请求 KV 写入在 Llama4 上占 **5–13.9%** 执行时间，且 **3 年每块 P/E 在绝大多数场景远超 100K SLC 极限（最高逼近 500K）**，警示读带宽、写性能与耐久度缺一不可（§IV, Figs. 5–7）。

- **A. 实验方法**
  - **仿真器**：扩展开源 **LLMSimulator**（Duplex, MICRO'24）加入：(1) 非对称读写带宽 HBF 时序模型；(2) PD 分离连续批处理中新请求 KV 传输写入开销；(3) chunked attention 与 PP（§III）。声明**将开源**（尚无 URL）。属聚合带宽架构级模型，不模拟底层 page/plane 冲突或 FTL。
  - **GPU 与 HBM**（§II–III, Table I）：**DGX Rubin NVL8** 级 GPU，节点内（≤8 卡）NVLink **1,800 GB/s**，跨节点 IB **100 GB/s**。`HBM4`：8 栈 × 36 GB / 1.6 TB/s = **288 GB / 12.8 TB/s**。
  - **HBF 建模**（§II–III, Table I, Fig. 2）：16 核心 dies/stack，**512 GB/stack**，**4 KiB page**，**SLC（100K P/E）**，每栈 logic die 配 **3.13 MB SRAM** 预取双缓冲，功耗预期 **<80 W/stack**（vs HBM 40 W，未仿真能耗）。统一假设 **$t_{\text{PROG}} = 100\,\mu\text{s}$**，**未给出 $t_{\text{BERS}}$**、blocks/plane、pages/block。
    - `HBF`（1 HBM + 7 HBF）：3,620 GB，读 **1.6 / 11.2 TB/s**、写 **1.6 / 0.112 TB/s**（25 planes/die、$t_R=1\,\mu\text{s}$ → 1.6 TB/s/stack）；
    - `HBF+`（0 HBM + 8 HBF）：4,096 GB，读 **12.8 TB/s**、写 **0.128 TB/s**，每栈 40 MB logic-die SRAM（全卡 320 MB）存中间数据；
    - `CONV` / `CONV+`（1/7 与 0/8）：基于现有低延迟 NAND（16 planes/die, $t_R=3\,\mu\text{s}$ → **0.35 TB/s/stack**），总读 1.6/2.45 或 2.80 TB/s，总写 1.6/0.073 或 0.084 TB/s。
  - **工作负载与基线**（§III–IV）：**Llama 3 405B**（Dense）与 **Llama 4 Maverick**（MoE, 746 GB）；三组固定均值 $\langle L_{\text{IN}}, L_{\text{OUT}}\rangle$：`SHORT` **⟨1,660, 373⟩**（shareGPT）、`MID` **⟨5.9K, 499⟩**（LongBench）、`LONG` **⟨103.5K, 1.1K⟩**（∞Bench）。扫描 1–16 GPUs（自动搜索最优 DP+TP+PP+EP），SLO 扫描 0.05/0.1/0.2 s 及 24 h 离线。基线为 8-GPU `HBM4`。
- **B. KV cache 的写入与寿命**
  - **存放与写入**：权重与全部 KV 存 HBF；中间激活若写 HBF 会使每步写流量暴增 **100×**，故留 1 颗 HBM 或 320 MB SRAM（§III 脚注 1）。新准入请求的 prefill KV 写入计入 TPOT（`KV Write`）；decode 每步新 KV 写假设与 attention 计算重叠（§IV 脚注 2）。
  - **擦/GC/读干扰/寿命**：未建模 GC、WA（等价 WA=1、理想磨损均衡）或读干扰。统计 **3 年（GPU 质保期）每块 PEC** 对标 **100K SLC 红线**（§IV, Fig. 7）：绝大多数配置大幅超标——Llama4 SHORT 达 **~400K–500K**、MID **~250K–420K**、LONG **~120K–220K**；Llama3 SHORT 在线 **~120K–300K** / 离线 **~400K+**、MID **~100K–300K+**、仅 Llama3 LONG 1-GPU 在线在 100K 以下。定性提及保留期放松写（InstAttention）可缓解但仍需器件耐久度突破（Takeaway 5）。
- **C. 数据布局与放置**
  - 未建模具体页布局、条带化、前缀共享、分页或 FTL；仅假设 3.13 MB/stack SRAM 双缓冲吸收读延迟、理想 100% 读带宽利用。另发现留 1 颗 HBM 给中间数据浪费了整栈带宽，使 8-GPU MID 下 `HBF+` 批大小比 `HBF` 高 **24%**（§IV）。
- **D. 调度与服务假设**
  - 默认 **PD 分离 decode 节点** + **稳态连续批处理**（恒定到达率 = 完成率，完成即补满批，无抢占），含 chunked attention；无真实动态到达 trace（§III）。
- **E. 压缩与稀疏**
  - 未引入额外 KV 压缩或稀疏注意力（仅模型原生 GQA）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：现有 16-die Z-NAND 仅 **87.4 GB/s**、XL-Flash **262 GB/s**，保守 `CONV` 单栈 **0.35 TB/s**（HBM4 1.6 TB/s 的 **21.9%**），致 **95%** 容量闲置（Llama3 SHORT，§III–IV）；目标 `HBF+` 写带宽仅 **0.128 TB/s**（HBM4 的 **1/100**）（Table I）。
  2. **压缩/稀疏带宽提升**：未评测。
  3. **KV 直接存放寿命**：即便 3.6–4.1 TB/GPU 大容量且 WA=1，高算力 Rubin GPU 下 **3 年 PEC 仍达 100K–500K**（100K 极限下仅活 **0.6–0.75 年**，§IV, Fig. 7）。
  4. **压缩/稀疏寿命提升**：未评测。
  5. **现有 KV 系统冲突**：连续批处理新请求 KV 写入占 Llama4 TPOT 的 **5–13.9%**（§IV, Fig. 5）；纯 HBF 的 320 MB SRAM 限制短上下文大 batch（如 Llama4 在 BS=327 触顶，Fig. 3）；大 batch 摊薄 FFN 后瓶颈转向 Attention KV 读（§IV, Fig. 5）。

---

### 4. FLINT（`arXiv:2608.25062v1`）`[P]`

> **完整标题**：*FLINT: Efficiently Leveraging High Bandwidth Flash for Capacity-Scalable LLM Inference Acceleration*（Geraldo F. Oliveira, Arash Tavakkol, Onur Mutlu et al., Huawei Switzerland & China / ETH Zürich / HUST, 2026-08-25）

**总结**：FLINT 将 8 栈 4 TB SLC HBF 菊花链挂载于 HBM3e 之后，专作**只读模型权重容量层**（KV cache 与激活全留 HBM），重点解决既有 HBF 方案（如 H³）的三大瓶颈：静态预取与 MoE 动态路由失配导致的 86–96% 带宽浪费、就地（in-place）读干扰刷新导致的 20× 吞吐骤降、以及照搬 SSD 写路径 FTL 带来的 180 mm² 元数据开销（§1, §3.2）。论文提出三大硬件机制：(1) HBF base die 内 **Burst-Buffer Controller**（FR-FCFS 聚合细粒度 LLC miss 为跨 512 plane 的 2 MB burst），直接复用 NAND plane 原生 page/cache buffer 双缓冲，免去 HBM 专用 SRAM 预取缓冲与编译器指令（§4.1）；(2) **Phantom-Plane Refresh**，每片 die 增配 1 个轮转离线 plane（$32+1$，面积仅 **+3.1%**），从前台读 ECC 后分叉去重迁移并配低优先级 scrubber 补冷页，彻底消除刷新对读的阻塞（§4.2）；(3) 仅 **1.8 MB/栈** 的**只读 burst 粒度 FTL**（§4.3）。在 6 个前沿模型 128K decode 评估中，FLINT 单卡吞吐较 HBM+SSD / HBM-only / H³ 分别提升 **1,205× / 2.2× / 6.2×**，能耗降 **408× / 1.1× / 6.8×**，50 ms TPOT 所需 GPU 数较 HBM-only 少 **3.1×**（最高 **8×**），7 nm base die 仅增 **3.9 mm²**（Abstract, §6）。

- **A. 实验方法**
  - **仿真器**：自研 trace-driven 模拟器（未开源），由开源 **WSE Workload Generator** 生成 per-SM 事件流，MoE 路由分布从真实 GPU 跑 **MMLU** 实测采集；HBM3e 经 **Ramulator 2.0** 校准持续带宽比为 **67.8–69.9%**（取 0.70）；面积用 **CACTI 7 @ 22 nm** 折算 7 nm（§5, §6.3, Table 2–3）。
  - **GPU 与 HBM**（Table 2）：**NVIDIA B200**（148 SMs @ 2.5 GHz, MFU=0.5, L2 126 MB @ 21 TB/s, TDP 1000 W / 自旋 400 W / 空闲 100 W）；**192 GB HBM3e**（8×24 GB / 1 TB/s，预留 20 GB 给 KV cache，4 pJ/bit）；NVLink 18×450 GB/s/方向，HBM↔HBF D2D **1 TB/s/stack**（1 pJ/bit）。
  - **HBF 建模**（§2, §4.2–4.4, Table 2–3）：每卡 **8 栈共 4 TB**（8×512 GB, 8 TB/s 峰值）；每栈 **16 dies × 32 逻辑 planes/die（+1 phantom = 33 物理 planes）× 256 blocks/plane × 1,024 pages/block × 4 kB/page**；单次 burst = 512 planes × 4 kB = **2 MB**。**SLC**，**$t_R = 2\,\mu\text{s}$**、**$t_{\text{PROG}} = 50\,\mu\text{s}$**、**$t_{\text{ERASE}} = 3\,\text{ms}$**；单块就地刷新耗时 **$54.2\,\text{ms}$**（$3\,\text{ms}+1024\times 50\,\mu\text{s}$）；单 plane 读 ~2 GB/s、写 ~80 MB/s（16 phantom planes 刷新总写能力 **1.28 GB/s/栈**）。能耗：读 **20 pJ/bit**（扫描 10–25）、写 **100 pJ/bit**。面积：core die **+3.1%**；base die 7 nm 共 **3.9 mm²**（22 nm 14.3 mm²，含 1 MB burst 映射表、0.83 MB 读计数器+重定位表、8 MB program queues、512 kB migration bitmaps、256 kB 请求队列）。
  - **工作负载与基线**（§5）：6 模型（原生精度）——5 MoE（Qwen3-235B、Llama-4 Maverick 400B FP8、DeepSeek-V3 671B BF16、Kimi K2 1T FP8、DeepSeek-V4-Pro 1.6T FP8+FP4）+ 1 Dense（Llama-3.1-405B BF16）。仅 decode，$bsz \in \{1,4,16,64\}$，context $\in \{2,8,32,128\}\,\text{K}$（主报 128K）。基线：HBM+SSD、HBM-only（min-fit 4–8 卡）、HBM-only Capacity-Lifted Oracle、H³（2×2 MB LHB）。
- **B. KV cache 的写入与寿命（重点：只读 FTL 与读干扰刷新）**
  - **KV 存放**：**不放 HBF**，全留 HBM（Table 2 预留 20 GB），HBF 仅部署时写入只读权重（整栈擦除+重载约 **6.7 min**，§4.4）。
  - **读干扰阈值与刷新危机**（§2, §3.2, §6.2, Fig. 6, Fig. 13–14）：SLC 读干扰阈值 $10^5\text{–}10^6$ 次块读，仿真统一取 **$N_{\text{disturb}} = 10^6$ senses/block**，保持期 $>1\,\text{yr}$（Table 2）。128K $bsz=1$、50 tok/s 下，常驻热权重块**不刷新平均仅 25 秒即损坏**（MoE 6–29 s，Dense Llama3.1 5 min，Fig. 14）。若用传统就地刷新（54.2 ms/块）：突发模式阻塞通道 **26 s–22 min**（触发步减速 **303×–6,771×**、全周期均值 **4.8×**）；交错分布式模式每步插入 **0.7 s（0.09–1.8 s）** 阻塞，吞吐平均暴跌 **20×（13×–24×）**（§3.2, §6.2, Fig. 13）。
  - **Phantom-Plane Refresh**（§4.2, Fig. 8）：前台读 ECC 纠错后分叉查 Migration Bitmap 去重写入 8 MB Program Queue 再编程到离线 phantom plane，低优先级 Scrubber 补冷页，整块迁完原子切换重定位表并擦除旧块，全 plane 迁完轮转（遍历 $N+1$ plane 约 **7 min**，最坏刷新写需 0.86 GB/s/栈 < 1.28 GB/s 能力）。结果：**零吞吐减速**，刷新能耗增 **≤0.31%**（§6.1–6.2, Fig. 10–11, 13）。
  - **仅靠读干扰刷新的寿命下界**（§6.2, Fig. 14，50 tok/s 持续 decode）：扫描 $N_{\text{PE}} \in \{10^5, 10^6, 10^7\}$，最热权重块寿命几何均值分别为 **29 天**（$10^5$：MoE 仅 **7–33 天**，Dense 1.0 yr）、**0.8 年**（$10^6$：71 天–9.7 yr）、**8.0 年**（$10^7$：2.0–96.9 yr）；最热专家块刷新频次是均值的 **1.1×–7.9×**。
- **C. 数据布局与放置**
  - 权重块跨栈条带；单栈 256K 个 2 MB burst 跨 512 planes 确定性条带（$\text{block}=\lfloor b/1024\rfloor, \text{page}=b\bmod 1024$，§4.4）。
  - **只读 FTL**（§3.2 Table 1, §4.3, Table 3）：砍掉 GC、写日志、独立 WL 等 5 个写部件，仅保留 **1 MB 常量 burst 映射表**（比页级表少 512×，单周期查找）+ **0.83 MB 块重定位表与读计数器** + 极小 l2p plane map（合计 1.8 MB/栈 vs 传统 512 MB–1 GB 页级表 / 180 mm² @ 7 nm）；为免写路径，放弃掉电持久性（§4.4）。
- **D. 调度与服务假设**
  - 仅评估固定 batch 纯 decode trace，无 continuous batching / chunked prefill / PD 分离；硬件 burst scheduler 采用 **FR-FCFS** 聚合请求，Scrubber 读冷页为低优先级（§4.1–4.2, §5）。
- **E. 压缩与稀疏**
  - 未涉及 KV 压缩或稀疏注意力（利用 MoE 原生权重稀疏路由与 FP8/FP4 权重）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：单卡 8 栈峰值 8 TB/s 对标 HBM3e 8 TB/s（持续 5.6 TB/s）；静态预取 H³ 在 MoE 上浪费 **86–96%** 带宽（重取率 80–95%，有效仅 0.2–0.7 TB/s）；FLINT 有效消费率 **90–97%**，实现 **1.9–3.6 TB/s** 有效权重带宽（H³ 的 **4.0×–14.3×**，均值 **6.2×**）（§3.2, §6.1, Fig. 5/9）。
  2. **压缩/稀疏带宽提升**：未涉及。
  3. **KV 直接存放寿命**：虽未放 KV，但证明**哪怕零主机写入、仅放只读权重**，在 $N_{\text{disturb}}=10^6$、50 tok/s 下，$10^5$ P/E 仅活 **7–33 天（MoE 均 29 天）**、$10^6$ P/E 活 **0.8 年**，需 $10^7$ P/E 才达 **8.0 年**（§6.2, Fig. 14）——这为本仓库聚焦读干扰刷新寿命提供了全文献最硬核的旁证！
  4. **压缩/稀疏寿命提升**：未涉及（但证明 coalescing 消除重取将热块读频压至 ~1 次/tok，缓解 1.1×–7.9× 倾斜磨损，§6.2）。
  5. **现有系统冲突**：就地分布式刷新拖慢 decode **13×–24×（均 20×）**，突发刷新单步暴跌 **3,700×**（Fig. 13）；传统页级 FTL 需 **180 mm² @ 7 nm**（Table 3）；静态预取在 MoE 上浪费 **86–96%** 带宽（Fig. 5）。

---

### 5. HBFlex（`arXiv:2609.18675v1`）`[P]`

> **完整标题**：*HBFlex: A Flexible Memory System for Bridging Fine-Grained LLM States and Coarse-Grained HBF Parallel Execution*（Shuzhang Zhong, Weikai Xu, Meng Li et al., Peking University, HKUST & Alibaba Group, 2026-09-16）

**总结**：HBFlex 提出**无 HBM 的全 HBF（Full-HBF）**内存系统，在固定封装面积预算下将全部 6 栈用于 HBF 并同时存放模型权重与动态 KV cache（§1, §4.1）。论文精准诊断出细粒度 LLM 状态与粗粒度 HBF 并行执行的三大失配：(1) 请求完成/前缀重激活导致活跃集 plane 负载失衡（$\rho > 2\times$），PagedAttention/chunked CTA 随机离散读带来 **5.97×** read-wave 放大，而简单放大逻辑页（16→512 tokens）会引起高达 **1.58×** 的前缀重算放大；(2) 不可抢占的 $75\,\mu\text{s}$ 编程带来 **4.54 ms/iter** 写阻塞，且 PD 分离剥夺了 decode 侧吸收写回的长计算窗；(3) 混合不同生命周期的 KV 页导致 **11.98×–30×** GC 写放大（§3, Figs. 5–10）。HBFlex 通过四粒度解耦架构（逻辑页 / 物理条带 / work tile / 擦除块）+ **40 MB/栈 base-die SRAM** + **Prefill/Decode 共置**提出三项机制：多 Plane Group 条带化 + 前缀多副本重定向 + Top-10% 热 plane 卸载至 SRAM + 放置感知 CTA 调度（read-wave 放大降 **62.21%** 至 2.25×）；权重联合预取造窗 + decode KV 暂存至 prefill 窗口批量写回（写阻塞降至 **0.003 µs/iter**）；跨层同块打包 + 根请求起始时间寿命标签 + 90% 驱逐/95% GC 延迟回收（WAF 从 11.98× 降至 **1.04×**）（§4–5, §6.4）。在阿里百炼 4 条真实生产 trace 与 SWE-bench（最高 8K 并发）上，HBFlex 吞吐较 FlashAccel（CLI/CSI）和 H³ 最高提 **1.48×/1.58×** 和 **3.30×**，较 H³ 实现 **22.65× TTFT** 与 **1.89× TPOT** 加速（Abstract, §6.2）。

- **A. 实验方法**
  - **仿真器**：自研 trace-driven 模拟器（未开源），逐个建模独立 HBF 读、不可抢占写（program）与块擦除/GC（§1, §6.1）。
  - **GPU 与 HBM 对比配置**（§4.1, §6.1）：H200 级算力，各基线归一化至**相同封装面积预算**与相同单栈 SRAM（40 MB/栈）。基线 HBM3e 为 8 dies/栈、24 GB/栈、0.8 TB/s/栈；并行配置：DeepSeek-V4-Pro 用 TP=2×DP=4（8 卡），其余 3 模型 DP=4（4 卡）。
  - **HBF 建模**（§3, §4.1, §6.1）：全 HBF **6 栈/GPU**；每栈 **16 dies × 32 planes/die = 512 planes**（全卡 **3,072 planes**），每 plane **512 blocks × 512 pages/block × 4 KiB/page**（2 MiB/block, 512 GiB/stack, **3 TiB/GPU**）。时序：**$t_R = 4\,\mu\text{s}$**、**$t_{\text{PROG}} = 75\,\mu\text{s}$**（不可抢占）；**未给出 $t_{\text{BERS}}$**。带宽：单栈读 **488 GB/s**（6 栈 **2.93 TB/s**）、写 **27.2 GB/s**。每栈 **40 MB base-die SRAM**（全卡 240 MB；3 nm FinFlex 占 **8.06 mm²**，为 121 mm² base die 的 **6.7%**）。未建模能耗。
  - **工作负载与基线**（§6.1–6.2, Table 1）：4 模型——DeepSeek-V4-Pro（1.6T, 5 KB/tok KV）、DeepSeek-V3（35 KB/tok）、Hunyuan3、Qwen3-235B（95 KB/tok）。**4 条 Alibaba Bailian 生产 trace**（To-B, To-C, Thinking, Coding）+ **SWE-bench 并发 trace**（128–8K 并发任务）。基线：H³、FA-CLI（5 HBF+1 HBM）、FA-CSI、Integrated Stack（IS）、Naive HBF。
- **B. KV cache 的写入与寿命**
  - **存放与 5 年写预算**（§3.3）：全部动态与共享 KV 存 HBF。据 DeepSeek 线上 434B new-KV tokens/day / 1,814 GPUs 折算：DeepSeek-V3（35 KB/tok）原始写 **8.37 TB/day/GPU**，Qwen3（95 KB/tok）**22.73 TB/day/GPU**。按 **1 TB HBF、$N_{\text{PE}} = 10^5$、5 年**算，写预算 **54.8 TB/day**，原始写入仅占 **15.3%** / **41.5%**，留出 **6.5× / 2.4×** WAF 安全裕度。
  - **GC 写放大危机与寿命感知回收**（§3.3, §5.4, §6.4, Fig. 10b, Fig. 14, Fig. 19）：混放寿命导致基线 GC WAF 达 **~30×**（DeepSeek-V4-Pro：Coding 31×, Reasoning 29×）及 **11.98×**（Bailian 上 DSv3/Qwen3 均值），彻底击穿耐久度！HBFlex 利用多轮请求根起始时间与结束时间的高度相关性（Pearson/Spearman：To-B **1.000**、Thinking **0.994**、Coding **0.939**，Fig. 14），采用**跨层同块打包 + 根请求起始时间寿命区间标签 + 90% 逻辑驱逐 / 95% 物理 GC 延迟回收**，将平均 WAF 从 **11.98× → 1.24×（寿命打包）→ 1.04×（延迟回收，降幅 89.39%）**，重新落回安全裕度内。**未建模读干扰、刷新与保持期**。
- **C. 数据布局与放置**
  - **四粒度解耦**（§4.2, Fig. 11b）：逻辑 KV 页（细粒度前缀复用）≠ 物理条带（PG 内跨平面条带）≠ work tile（CTA 消费子集）≠ 擦除块（2 MiB 回收单元）。
  - **均衡机制**（§5.2, §6.4–6.5, Fig. 12/17/20）：划分 Plane Groups（PG）；高频共享前缀复制到多个 PG 零拷贝重定向；残余热点按 **top-10% planes** 将溢出页缓存至 base-die SRAM（仅占 **6–12 MB/栈**，20% 会暴涨至 14–35 MB/栈）；CTA 波次调度贪心最大化覆盖不同 plane。结果 read-wave 放大从 **5.97× → 3.95× → 2.25×（降 62.21%）**，为端到端 **4.08×–4.25×** 消融加速主因（Table 2）。
  - **FTL**：主机/运行时主导（Paged Logical KV Manager + Read Scheduler + Write/Erase Controller）+ base-die NAND 控制器协作，**保留动态页级映射**（§4.2, Fig. 11a）。
- **D. 调度与服务假设**
  - 面向 PagedAttention + chunked prefill + chunked CTA 动态高并发服务（Bailian & SWE-bench）。
  - **明确反对 PD 分离，主张 Fused PD 共置**（§4.1, §5.3, Fig. 9/13/18）：decode 单算子计算多短于 $75\,\mu\text{s}$ 编程延迟，必须共置 prefill，利用权重联合预取造窗并把 decode KV 暂存 base-die SRAM（相邻 prefill 间大多 <4K tokens / <20 MB，Fig. 13c）等 prefill 长计算窗批量写回，使写阻塞从 **4.54 ms → 69.12 µs（条带写）→ 0.003 µs/iter**。
- **E. 压缩与稀疏**
  - 未引入额外 KV 压缩或稀疏注意力（使用模型原生 MLA/GQA 及 INT8 权重预取大小）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：单栈 HBF **488 GB/s** vs HBM3e **0.8 TB/s**（0.61×）；细粒度随机读致 **5.97×** read-wave 放大（有效仅 16.8%），经 HBFlex 全套优化后仍存 **2.25×** 放大（Fig. 17）；端到端吞吐超 Naive HBF **4.15×–4.32×**（Table 2），超 FA-CLI/CSI/H³ 最高 **1.48×/1.58×/3.30×**（§6.2）。
  2. **压缩/稀疏带宽提升**：未涉及。
  3. **KV 直接存放寿命**：1 TB @ $10^5$ P/E / 5 年 = **54.8 TB/day**；原始 KV 写占 **15.3%**（DSv3）/ **41.5%**（Qwen3），但常规 GC WAF **11.98×–30×** 直接写死；寿命感知回收将 WAF 压至 **1.04×** 后满足 5 年（未计读干扰）（§3.3, §6.4）。
  4. **压缩/稀疏寿命提升**：未涉及（寿命提升来自 WAF 降 **89.39%**）。
  5. **现有 KV 系统冲突**：① PagedAttention+CTA 离散读致 **5.97×** 读波放大（12 MiB 读单 plane 冲突均值 >5、P99=7，Fig. 7a/17）；② 多轮前缀重激活致 $\rho > 2\times$（Fig. 5）；③ 放大逻辑页（16→512 tok）致前缀重算放大 **1.58×（Coding）/ 1.30×（Reasoning）**（Fig. 7b）；④ 立即写回阻塞 **4.54 ms/iter**（Fig. 18）；⑤ 常规 GC 致 **11.98×–30×** WAF（Fig. 10b/19）。

---

### 6. SlipStream（`arXiv:2611.14776v1`）`[P]`

> **完整标题**：*SlipStream: Enabling HBF for GPU Systems by Mitigating the Latency and SRAM Overheads*（Anish Saxena, Christos Kozyrakis, Aamer Jaleel et al., Georgia Tech, NVIDIA Research & Stanford, 2026-11）

**总结**：SlipStream 针对 HBF 高达 ~20 µs（HBM 的 20×）的端到端读延迟导致按需访存性能暴跌 **10.8×–12.8×**、而 $H^3$ 等虚拟地址序预取器需数百 MB SRAM 仍大幅失速的问题，提出**软硬协同的需求反压限速预取（staging）架构**（Abstract, §I）。软件侧离线捕获数据无关权重内核（及已知路由后的 MoE 内核）per-CTA 页需求序并由每 CTA 增设的 staging warp 发射 4 KB `STAGE` 指令；硬件侧在每 SM 增加 256 项页粒度 **SSHR（1.25 KB/SM）**、在 HBM base die 配 16–40 MB staging buffer，核心是**延迟到页面首次需求访问才释放 SSHR 槽位**实现需求反压，并配合返页按需分配与消费感知淘汰（§IV–V）。在 7 个稠密模型（16–800 GB）上，40 MB 缓冲即达理想 HBF 性能的 **92.4%**（16 MB 为 **88.8%**），远超 $H^3$-320 MB 的 **43.1%**；两 Qwen3 MoE 上达 **91.2%**（40 MB）；真实 GPU 重放开销仅 **1.2%–2.4%**（Abstract, §IV-C, §VI-A, §VII-B）。

- **A. 实验方法**
  - **仿真与实机验证**：周期级 **Accel-Sim v1.3 + 扩展 Ramulator2**（路由只读权重至 HBF，A100 校准误差 **0.7% MAPE**，未开源）+ **NVBit 1.7.6** + **CACTI 5.1**；并在真实 **A100 / H100 / Blackwell RTX PRO 6000**（vLLM + CUDA-graph decode）上实测 staging warp 重放开销（§III-B–C, §IV-C, §VI-G）。
  - **GPU 与 HBM**（Table I, Table III）：A100 级（108 SMs, 40 MB L2, 192 KB/SM L1/SMEM）；5 栈 HBM 共 **80 GB / 2 TB/s**，延迟 **~1 µs**，32 B 读粒度，40 W（3.97 pJ/bit）。
  - **HBF 建模**（Table I, Table III–IV, §III-A–B, §VI-F–G）：5 栈级联于 HBM base die，**256 GB/栈（共 1,280 GB）**、读带宽 **2 TB/s**、持续写带宽 **~1 GB/s**（3 年连续写估算）、**4 KB page**、默认端到端延迟 **20 µs**（扫描 **5 / 10 / 20 µs**）。§VI-F 叠加 Haven 风格 subarray 竞争（$t_R = 3, 5\,\mu\text{s}$）与读重试（$p_e=10^{-4}$，增 $1.75\,t_R$）；**未建模 $t_{\text{PROG}} / t_{\text{BERS}}$**。HBF 功耗 ~160 W（4× HBM）；40 MB staging buffer 占 3 nm base die **1.9%**（22 nm 6.3%）、增系统功耗 **3.7–4.9%**（GPU SSHR 7 nm 仅占 **0.02%**）。
  - **工作负载与基线**（Table II, §III-C, §VII-B）：7 个 FP16 稠密模型（8B–405B, BS=64）的 5 个权重内核 + 2 个 Qwen3 MoE（30B/235B, BS=1/8/64）；实机测 GPTQ-INT4/W8A8/FP16（BS=8）。基线：Ideal-HBF、HBF-naive（含 20× MSHR）、$H^3$（40/320 MB VA 序与理想序）、4 种 GPU 预取器及多卡 HBM-only。
- **B. KV cache 的写入与寿命**
  - **KV 存放**：**动态可变 KV 全留 HBM**，HBF 仅放只读权重；§VII-B 仅定性提及**长寿命共享前缀 KV** 适合一次写多次读存 HBF，未做实验。
  - **耐久与读干扰**：引用 $10^4\text{–}10^5$ P/E 与 3 年持续写仅 **~1 GB/s** 作为排除动态 KV 的依据（Table I, §II-B）；§VI-F 脚注 4 仅定性提权重仍有周期性读干扰刷新重写，无任何公式或阈值扫描。
- **C. 数据布局与放置**
  - 强调 **tile-major / consume-once** 4 KB 页布局（消除原生 W8A8 内核每页重访 **28.6–31×** 的粒度失配，§II-B #3, §IV-E1）；不可预取小权重/嵌入表留 HBM（流覆盖 **99.6%** 权重流量与 **91.9%** 容量，§IV-E2）。
  - **FTL**：§III-A 脚注 2 明确采用 **OS 管理的静态 4 KB 页放置**（无动态 FTL）。共享前缀讨论（§VII-B）主张沿用 PagedAttention block table。
- **D. 调度与服务假设**
  - 认可 PD 分离（§II-A），仿真聚焦固定 batch 单步 decode（BS=64/8/1），未建连续批处理/chunked prefill 排队调度；§VII-A 讨论结合 persistent megakernels 将 40 MB/16 MB 性能提至 96.1%/99.5%。
- **E. 压缩与稀疏**
  - 未涉及 KV 压缩或稀疏注意力（实机用 GPTQ-INT4/W8A8 权重，仿真含 MoE 稀疏激活）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：物理读带宽虽等于 HBM（2 TB/s），但 20 µs 延迟需 **40 MB** 在途量（HBM 20×），按需读有效带宽暴跌至 **6.0–7.1%**（慢 **10.8×–12.8×**），$H^3$-40 MB 仅 **7.3–11.4%**，SlipStream-40 MB 恢复至 **49.2–81.2%**（性能 **92.4%**，中位 AMAT 0.5–1.4 µs）（§VI-A/C/D）。
  2. **压缩/稀疏带宽提升**：未涉及 KV 压缩/稀疏。
  3. **KV 直接存放寿命**：仅定性给出 $10^4\text{–}10^5$ P/E 与 3 年 ~1 GB/s 持续写上限（Table I）。
  4. **压缩/稀疏寿命提升**：未涉及。
  5. **现有系统冲突**：缓存行（32/128 B）与 4 KB 页失配致原生 W8A8 重访 **28.6–31×**（§IV-E1）；VA 序预取 74–91% 时间耗于 order stalls，无反压理想序 82–85% 耗于 capacity stalls（§VI-B）。

---

### 7. Potential Applications of HBF in LLM Serving Systems（`arXiv:2608.13127v2`）`[P]`

> **完整标题**：*Potential Applications of HBF in LLM Serving Systems*（Yihan Yin, Shuangchen Li, Hongzhong Zheng et al., Peking University, Alibaba DAMO Academy, Alibaba Cloud & Hupan Lab, 2026-08）

**总结**：本文从云端 LLM 服务系统视角出发，将 HBF 定位为 **HBM 的容量导向扩展而非替代品**，提出有效可用带宽模型 $Bw_{\text{avail}} = Bw_{\text{phy}} \cdot U_{\text{intra}} \cdot U_{\text{inter}}$，论证**栈内集成 HBM/HBF** 最能兼顾 interposer 面积与 HBM 细粒度访存带宽（§3.1, Fig. 4）。在明确**将可变 KV cache 与运行时缓冲留在 HBM** 的前提下，论文用容量-常驻集合模型分析 HBF 扩展只读权重/专家副本的系统收益（§3.2, §4.1）：在 32×H100 跑 Qwen3-235B-A22B MoE 服务时，每卡 512 GB HBF 将常驻专家从 8 扩至 32，平均 TPOT 降 **10.5%–15.4%**、跨节点专家通信降至 **16.1%**（§4.2, Fig. 8）；在 27 模型真实生产 trace 多模型服务中，512 GB/组容量彻底消除 212 次 PCIe 模型加载，平均 TTFT 降 **28.7×**（196.1 → 6.8 ms），富余容量复制热点模型再降 **11%**（6.05 ms），高到达率（5 req/s）下加速达 **19.4×**（§4.3, Figs. 9–10）。

- **A. 实验方法**
  - **仿真器**：自研未开源事件驱动服务仿真器（Roofline 算子模型 + 批处理/专家/模型副本调度 + 通信/PCIe 模型 + 容量常驻模型，§4.1）。
  - **GPU 与 HBM**：实验一（MoE）：4×8 = **32 H100**（2P+2D 节点），80 GB HBM + 512 GB HBF/卡，scale-up 900 GB/s、scale-out 400 GB/s（Table 2）；实验二（多模型）：4×H100（2P+2D 组成 2 组），80 GB HBM/卡，PCIe Gen5 x16 64 GB/s，扫描 1×–6.4×（512 GB）权重容量（§4.3）。
  - **HBF 建模**：**高层次容量抽象（512 GB/GPU）**，直接假设栈内集成 + 预取与页粒度布局完全保住 HBM 有效带宽（上限评估），**无任何页大小、$t_R/t_{\text{PROG}}/t_{\text{BERS}}$、读写带宽、功耗或面积数值**（§4.1）。
  - **工作负载与基线**：MoE 为 Qwen3-235B-A22B（单专家副本 3.55 GB/卡），泊松 4–40 req/s，对数正态 1024/64 tok，Hotset-Zipf（16 热专家占 90%），基线 8 常驻专家/卡；多模型为 **600 s / 1,500 请求 / 27 模型（620 GB）生产 trace** 及 18 模型合成 trace（0.5–5 req/s），基线 Prism 1×（80 GB）。
- **B. KV cache 的写入与寿命**
  - **明确排除 KV 放 HBF**（§4.1：“We do not place the mutable KV cache or runtime buffers in HBF”）；仅 §2.3 一句定性提写慢与耐久限制，无任何寿命/P/E/读干扰数字。
- **C. 数据布局与放置**
  - 系统集群级：MoE 用 EPLB 分层副本扩展本地覆盖集；多模型用 Prism KVPR + 超 all-fit 边界后的静态热点复制（§4.2–4.3）。底层仅定性提需页粒度连续消费与延迟隐藏缓冲，无 FTL 或页映射建模。
- **D. 调度与服务假设**
  - **两项实验均默认 PD 分离**（2P+2D）；结合负载感知动态选路（MoE 平衡激活专家数；多模型按 prefill 负载分流）；未涉及 vLLM 分页或 chunked prefill 细节（§4.2–4.3）。
- **E. 压缩与稀疏**
  - 未涉及 KV 压缩或稀疏注意力（仅利用 MoE 专家稀疏性）。
- **F. 与我们五个研究问题直接可比的数字**
  - 问题 1–5 均**无底层 HBF 带宽缺口或 KV 寿命定量数据**；仅提供非 KV 场景（权重/专家常驻）的容量收益参考上限（MoE TPOT **-10.5%–15.4%**、跨节点流量降至 **16.1%**；多模型 TTFT 降 **28.7× / 19.4×**，§4.2–4.3）。

---

### 8. HyPAIC（`arXiv:2611.04144v1`）`[P]`

> **完整标题**：*HyPAIC: Personal AI Computer with High Bandwidth Flash for High Performance Trillion-Parameter LLM Inference*（Minho Ha et al., SK hynix Inc., 2026-11-03）

**总结**：SK hynix 的 HyPAIC 面向个人 AI 计算机（PAIC，如 128 GB LPDDR5x 的 DGX Spark），将两颗 576 GB / 1 TB/s HBF Cube 经 UCIe/CoWoS 直连 GPU die，构成 **1,152 GB HBF（2 TB/s）+ 128 GB LPDDR5x（273 GB/s）** 统一编址异构主存（§IV-A, Fig. 6）。设计严格区分**只读模型权重存 HBF、全部可变 KV cache 与激活留 LPDDR5x**，规避 HBF 写耐久度并并发读取权重与 KV，同时在 HBF base die 内置 **6 MB/cube LHB** 配合静态/投机预取隐藏 $3\,\mu\text{s}$ 读延迟（§III-B, §IV-A–C）。基于扩展 NVIDIA AIConfigurator v0.11.0 仿真，单台 560 W HyPAIC 在 1T 参数 Kimi K2.5（NVFP4, 2K/32K）上达到 8 台 DGX Spark 聚合吞吐的 **1.04×**（75.31 vs 72.02 E2E TPS）与 **3.59×** 能效（TPS/W），在小模型 Qwen3.5-35B-A3B 上维持 ≥50 decode TPS 的并发任务数提升 **4×**（4→16）（Abstract, §V-B–D, Table III）。

- **A. 实验方法**
  - **仿真器**：扩展开源 **NVIDIA AIConfigurator v0.11.0**，新增 LPDDR5x（KV）与 HBF（权重）并发访存模型（未开源）；主实验假设满带宽与 100% 预取命中，§V-F/G 做带宽与命中率敏感性扫描；明确**不建模** WL/GC/ECC/读干扰/scrubbing（§V-A, §VI）。
  - **GPU 与主存**（Table II, §IV-A）：DGX Spark（Blackwell GPU 500 TOPS NVFP4 Dense，128 GB / 273 GB/s LPDDR5x，200 GbE 多机，240 W TDP）；HyPAIC 因 HBF PHY 面积假设 GPU 算力降 10% 至 **450 TOPS**，整机峰值 **560 W**（+2×160 W HBF）。
  - **HBF 建模**（§II-D, §III-B, §IV-A–B）：2 颗 cube，每颗 **576 GB / 1 TB/s**、**16 channels × 64 planes/channel**、**4 KB page**（打满带宽需 ≥4 MB 聚合读）、**$t_R = 3\,\mu\text{s}$**，未给 $t_{\text{PROG}}/t_{\text{BERS}}$；base die 配 **6 MB/cube LHB**（3 nm 仅 **1.21 mm²**，占 121 mm² 的 1%）；单 cube TDP 保守取 **160 W**（HBM3e 的 4×）。
  - **工作负载与基线**（§V-A–B/D/H）：3 个 NVFP4 MoE 模型（Qwen3.5-35B-A3B、Qwen3.5-397B-A17B、Kimi K2.5 1T/32B），ISL/OSL ∈ {2K/32K, 32K/2K, 32K/32K}，主实验 BS=1（并发扫描测 ≥50 TPS 上限），无真实 trace。基线：1/2/4/8×DGX Spark、PAIC with H³、HBF-BW Net。
- **B. KV cache 的写入与寿命**
  - **不放 HBF**（全留 LPDDR5x，§III-B, §IV-B）；§VI 定性承认实际 HBF 需处理写耐久、WL、GC、读干扰与 scrubbing，无任何 P/E 或阈值数字。
- **C. 数据布局与放置**
  - 统一 VA 硬分区静态映射到 LPDDR5x 与两颗 HBF cube（引用 OCP v0.7，§IV-A, Fig. 6b）；MoE 单专家数十 MB 天然匹配 ≥4 MB 聚合读；扩展 CUDA/vLLM 驱动做页对齐与静态/动态预测预取（§IV-B–C, Fig. 9–10）；未涉 KV 布局或 FTL 内部结构。
- **D. 调度与服务假设**
  - 面向单用户/低 batch PAIC，明确指出资源受限时需 **PD 共置**（§II-B）；静态并发评估，无连续批处理或 chunked prefill 建模。
- **E. 压缩与稀疏**
  - 未涉额外 KV 压缩/稀疏注意力（依赖 NVFP4 权重量化、MoE 3.2% 激活稀疏及 Kimi K2.5 原生 MLA，§II-A, Fig. 1）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：单栈带宽/容量比落差 **16×**（576 GB @ 1 TB/s 全读 1.74 TPS vs 36 GB HBM3e 27.78 TPS，§III-B）；带宽缩减至 **40%**（0.8 TB/s）在多数场景仍胜 8×Spark，预取命中率跌至 **20%** 时 Kimi K2.5 吞吐最多仅降 **8.12%**（§V-F–G, Figs. 14–15）；H³（HBM KV）比 HyPAIC（LPDDR5x KV）吞吐仅高 **2.3%–8.3%** 而 TPS/W 反低 **10.46%**（Table IV）。
  2. **压缩/稀疏带宽提升 / 3–4. KV 寿命**：无数据。
  5. **现有系统冲突**：定性指出写耐久限制、4 KB 页与 ≥4 MB 聚合粒度要求、以及现有 CUDA/NUMA API 缺乏分层常驻与显式 tier 控制（§III-B, §IV-B–C）。

---

### 9. Beyond Capacity / DASH（`arXiv:2608.14333v1`）`[P]`

> **完整标题**：*Beyond Capacity: Scalable MoE LLM Inference via High-Bandwidth Flash with Direct GPU and HBM Paths*（Seeyeon Kim, Juhyeong Jin, Joo-Young Kim, KAIST, 2026-08-14）

**总结**：针对单卡部署大规模 MoE 模型（专家权重占 94.1%–98.8%）与长上下文 KV cache 突破 HBM 容量墙、而现有级联式 GPU–HBM–HBF 架构受限于单路中继带宽的问题，DASH 通过独立 UCIe 3.0（1.6 TB/s/链路）同时构建 **GPU–HBM、GPU–HBF、HBM–HBF** 三条路径，让 HBF 专家权重与 KV 经 Direct 路径与 HBM base-die 旁路 SRAM 中继（Relay，不访 DRAM）双路并发交付，使双堆叠峰值交付带宽从 3.2 TB/s 翻倍至 **6.4 TB/s**（§I, §IV, §VI-E）。同时结合权重与 KV 擦除块隔离、基于无偏置路由器等价重构的精确 Lookahead 提前选专家（隐藏 $t_R$），以及“prefill KV 整段直写 HBF、decode KV 在 HBM 凑满 8 MiB/stack page wave 后错峰回写 HBF”（隐藏 $t_{\text{PROG}}$）（§V）。在扩展 LLMSimulator（以 H100 实测算子校准）上评估，DASH 五模型几何平均吞吐较级联基线 RelayOnly 提升 **1.90×**（延迟降 **44.8%**），Qwen3 连续批处理 75% 负载 P90 延迟降 **53.5%**（Table III）；而在 Llama 4 Maverick 32K/128 连续批处理写压力下，推算 SLC 连续满载寿命仅 **0.645 年**（§VI-H）。

- **A. 实验方法**
  - **仿真器**：扩展首尔大学开源事件驱动 **LLMSimulator**（commit `4192527`），新增 HBF 时序/并行/SRAM/UCIe 链路与 chunked prefill 连续批处理调度器（未开源）；算子耗时在真实 **H100 PCIe 80 GB** 上实测插值（中位误差 **0.51%**，90% <3.52%）；CPU 卸载对比在 Xeon 8452Y 实测（§VI-A/C）。
  - **GPU、HBM 与互连**（§IV, §VI-A, Fig. 4/8）：单 H100 算力 + **2×24 GB HBM3E**（48 GB）+ **2×512 GB HBF**（1,024 GB，总 1,072 GB）；**UCIe 3.0 UCIe-A** 单路可用 **1.6 TB/s**（原始 2.048 TB/s，6.4–7.7 W/链路，边长 1.6 mm）；HBF base-die SRAM **18 MiB/stack**（2×8 MiB 双缓冲 + 2 MiB ECC），HBM base-die 中继 SRAM **9 MiB/stack**（2×4 MiB + 1 MiB ECC）。
  - **HBF 建模**（§VI-A/F/H, Fig. 12）：每栈 **512 GB**、**16 dies × 32 planes/die × 4 subarrays/plane**、**4 KiB page**（引 SanDisk 专利，单栈 page wave = **8 MiB**，双栈 16 MiB）。标称 **$t_R = 3\,\mu\text{s}$**（扫描 1–32 µs）、**$t_{\text{PROG}} = 100\,\mu\text{s}$**（扫描 50–5,000 µs），**未给 $t_{\text{BERS}}$**；扫描页大小 1–32 KiB、链路带宽 0.8–3.2 TB/s。容量性价比模型 $(r,\delta)=(1,0)$ 时增益 **11.17×**（§VI-G）。
  - **工作负载与基线**（Table II, §VI-B/E/H）：6 个 MoE 模型——Qwen3-235B（470 GB BF16）、Mixtral-8×22B（281 GB）、Grok-1（318 GB INT8）、Llama 4 Maverick（801 GB BF16）、DeepSeek-V3（689 GB FP8）、DeepSeek-V2（471 GB）。固定批 $B\in\{1,4,16,64\}$、序列至 **4K/1M**（Llama4 KV 197.41 GB）；连续批处理为 Qwen3（4K/128, $B_{\max}=32$, 512 chunk, 8,192 tok 预算, 5 条泊松 trace）；写压力测试为 Llama4（32K/128, $B_{\max}=32$）。基线：RelayOnly、DirectOnly、Compact-DASH、CPU/Hybrid 卸载。
- **B. KV cache 的写入与寿命**
  - **分层写入**：**Prefill KV** 一次写多次读，经 GPU–HBF 路径整段直写 HBF；**Decode KV** 先追加于 HBM，接近上限且每栈凑满 **8 MiB full page wave** 后经 HBM–HBF 批量回写（如 Llama4 4K/1M：总 197.41 GB 中 24.46 GB 留 HBM，172.96 GB 存 HBF）（§V-B, §VI-F）。
  - **擦/GC/寿命**（§V-A2, §VI-H, Eq. 6）：保留 NAND 异地写与块级 GC，**权重块与 KV 块隔离**避免 GC 搬移权重，预留 **16 GB** GC 空间。寿命公式 $\text{Lifetime}=\frac{C_{\text{KV}} E_{\text{SLC}}}{A_W R_{\text{HBF}} u}$，$E_{\text{SLC}}=10^5$。Llama4 32K/128 连续批处理实测（256 请求 / 1,623.76 s 写 1,648.34 GB，全为页对齐 prefill 写，padding=1.0）：逻辑写速 **$R_{\text{HBF}}=1,015.13\,\text{MB/s}$**，扣 801.42 GB 权重与 16 GB GC 预留后 **$C_{\text{KV}}=206.58\,\text{GB}$** → 即使最理想 **$A_W=1, u=1$**，连续运行寿命仅 **0.645 年（7.74 个月）**！**完全未涉及读干扰、刷新或保持期**。
- **C. 数据布局与放置**
  - 专家权重沿 hidden/intermediate 维切分跨多 die/plane 条带；单专家整分配至 Direct 或 Relay 路径之一；非专家注意力权重在 HBM/HBF 间复制以并发读取；KV 跨多 die/plane 条带并与权重擦除块隔离（§V-A–B, Fig. 5）。未涉及前缀共享、vLLM 块表或 FTL 表细节。
- **D. 调度与服务假设**
  - 单节点融合式 **连续批处理 + chunked prefill**（无 PD 分离；Mixed 混排比 Serial 分离 pass 峰值吞吐高 **10.3%–12.6%**，§VI-E）；写回安排在当前层 QKV 投影后，与 attention（读 HBM KV）和 HBM $W_{\text{out}}$ 重叠，使 **$t_{\text{PROG}} \le 500\,\mu\text{s}$ 零停顿**（5 ms 才暴露 19.94 s 停顿，§V-B, §VI-F, Fig. 12）；Lookahead 在 $t_R=3 / 32\,\mu\text{s}$ 分别降 TPOT **2.45%–3.86% / 10.53%–10.88%**（§VI-D）。
- **E. 压缩与稀疏**
  - 未涉额外 KV 压缩或稀疏注意力（利用 MoE 专家稀疏与模型原生 GQA/MLA）。
- **F. 与我们五个研究问题直接可比的数字**
  1. **带宽缺口**：双路 6.4 TB/s vs 单路 3.2 TB/s 带来 **1.79×–1.90×** 吞吐与 **-40.1% 至 -44.8%** E2E 延迟（4K/1M 溢出场景 1.92× / -48.0%），连续批处理 P90 延迟降 **50.4%–61.2%**（§VI-B/E, Table III）；最优 32 核 CPU 混合卸载仍慢 **8.22–12.32×**（§VI-C）。
  2. **压缩/稀疏带宽提升**：未涉及。
  3. **KV 直接存放寿命**：Llama4 32K/128 满载写速 **1,015.13 MB/s**，受 801 GB 权重挤压后 $C_{\text{KV}}=206.58\,\text{GB}$，即使 WA=1、全对齐 prefill 写、decode 留 HBM，100K P/E 寿命仅 **0.645 年**（§VI-H）。
  4. **压缩/稀疏寿命提升**：未涉及。
  5. **现有 KV 系统冲突**：细粒度 decode 写暴露 $t_{\text{PROG}}$ 需 HBM 聚满 8 MiB wave + 错峰调度；权重与 KV 混放引发无效权重搬移（§V-A2, §V-B(d)）。

---

## 第二部分：横向对比表

### 表 1：实验方法与模拟器对比

| 论文 | 建模方式 | 模拟器与基础框架 | 开源状态 | 算子 / 硬件校准 | GPU 与 HBM 平台 | 主要负载模型与上下文 | 真实请求 Trace |
|---|---|---|---|---|---|---|---|
| **FlashAccel** `[P]` | 事件驱动（megaplane 级） | 扩展 **LLMCompass** + ScaleSim + 自研 NAND | 未开源 | ScaleSim tiling；XL-Flash die-shot | 8/16×H200（141 GB / 4.8 TB/s HBM3e） | 4 模型（235B–671B），8.1K/2.5K、15K/6K | 多轮复用用 `pi-mono` |
| **SPLASH** `[P]` | 事件驱动（plane 级）+ RTL | 自研 **OpenHBF**（改 MQSim/Ramulator）+ **Vidur** + SV RTL | 未开源 | **AIConfigurator** B200 查表；GF22FDX 综合 | 8×B200（192 GB / 8 TB/s HBM3e） | 5 模型（9B–480B），**128K / 512K / 1M** | RULER + 7 套长文本数据集 |
| **Exploring HBF** `[P]` | 架构级（聚合带宽） | 扩展 **LLMSimulator**（Duplex） | 声明将开源 | 沿用 LLMSimulator | 1–16×DGX Rubin（288 GB / 12.8 TB/s HBM4） | Llama3-405B、Llama4 Maverick，1.7K/5.9K/103.5K | 无（取 3 基准均值） |
| **FLINT** `[P]` | Trace-driven（plane/burst 级） | 自研 + **WSE** + **Ramulator 2.0** + CACTI 7 | 未开源（WSE/Ram2 开源） | Ramulator 2.0（HBM 67.8–69.9%）；MMLU 实测路由 | B200（192 GB / 8 TB/s HBM3e） | 6 模型（235B–1.6T，5 MoE+1 Dense），2K–128K | MMLU 路由实测；无到达 trace |
| **HBFlex** `[P]` | Trace-driven（plane/GC 级） | 自研事件/轨迹模拟器 | 未开源 | 3 nm FinFlex SRAM 面积；H200 级算力 | 4/8×H200 级（全 HBF 无 HBM） | DSv4-Pro/DSv3/Hy3/Qwen3-235B | **4 条阿里百炼生产 trace** + SWE-bench |
| **SlipStream** `[P]` | 周期级 GPU+内存 + 实机 | **Accel-Sim v1.3 + Ramulator2** + NVBit + CACTI | 未开源（基座开源） | A100 实硅 **0.7% MAPE**；A100/H100/PRO 6000 实测 | A100 级（80 GB / 2 TB/s HBM） | 7 稠密（8B–405B）+ 2 Qwen3 MoE，BS=1/8/64 | 无（单步内核） |
| **Potential Apps** `[P]` | 系统事件驱动（容量抽象） | 自研 Roofline + 副本调度模拟器 | 未开源 | Roofline 解析 | 32×H100（MoE）/ 4×H100（多模型），80 GB HBM | Qwen3-235B；27 模型（1B–40B） | **27 模型生产 trace**（600 s） |
| **HyPAIC** `[P]` | 架构级分析模型 | 扩展 **AIConfigurator v0.11.0** | 未开源（基座开源） | AIConfigurator 模型 | DGX Spark PAIC（450–500 TOPS, 128 GB LPDDR5x） | Qwen3.5-35B/397B、Kimi K2.5 1T，2K–32K | 无 |
| **DASH** `[P]` | 事件驱动（subarray/链路级） | 扩展 **LLMSimulator**（SCALE Lab） | 未开源（基座开源） | H100 PCIe 实测算子（中位误差 **0.51%**） | 单 H100（48 GB HBM3E + 1,024 GB HBF） | 6 MoE（281B–801B），512–1M | 无（泊松合成 trace） |
| **本仓库 MQSim-HBF** | 逐命令事件（MQSim/HBFSim）+ 解析（rounds）+ 段级寿命 | **MQSim**（14 补丁）+ **rounds** + **HBFSim** | 本仓库 | MQSim ↔ rounds ↔ HBFSim 三方核对（误差 <5%/0.90–0.97×） | 单 stack 主体（ext/system B200 180 GB / 8 TB/s） | Llama-3.1-8B/70B 等，4K–128K，B=1–64 | **Mooncake FAST'25**（12,031 请求）+ 合成 |

### 实验输入从哪来

下表逐篇拆解 9 篇论文在 GPU 计算计时、访存模式、请求负载三类输入上的来源，以及真实 GPU 硬件在各篇实验中的实际角色（全部回原文核对，均标 `[P]` 与原始出处）：

| 论文 | GPU 计算时间来源 | 访存模式来源 | 请求负载来源 | 真实 GPU 用在了哪里 |
|---|---|---|---|---|
| **FlashAccel** `[P]` | **模拟器推算**：LLMCompass 搜索 GEMM tiling 并调用 **ScaleSim** 估算算子时延（§VII-A） | **模型形状推出**：权重按静态计算图执行序跨 megaplane 排布，KV 按 PagedAttention 块与上下文长度解析推导（§V-A–B, §VII-A） | **固定均值 + 真实多轮轨迹**：主吞吐用固定均值（LongProc 8.11K/2.53K、AgentTaxo 15K/6K，§VII-A）；§VII-E 多轮命中率用真实轨迹 `pi-mono` | **未使用真实 GPU**（纯 LLMCompass + ScaleSim 仿真，仅引用 H200 规格，§VII-A） |
| **SPLASH** `[P]` | **真实 GPU 实测算子表**：取自 **NVIDIA AIConfigurator** 实测的 **B200** kernel tables（GEMM、decode attention、fused MoE、all-reduce），耦合 Vidur（§6.1） | **真实模型实采 + 模型形状混合**：稀疏选页、共选打包读页数与放置读轮数由 GLM-4-9B-1M / Llama-3-8B-1M 跑真实基准测得（§4.1, §6.3–6.4, Figs. 11/14–15）；MoE 专家访存按均匀路由 + 模型形状推出（§6.1） | **公开长上下文基准数据集**：主吞吐取自 **RULER**（128K–1M，§6.1）；精度用 RULER、SCBench、LongBench v2、PG-19（§6.3）；写放大取自 **7 套长上下文数据集/书库**（§6.6） | ① 通过 AIConfigurator 复用 B200 实测算子表（§6.1）；② 运行 GLM-4-9B-1M 与 Llama-3-8B-1M 实测稀疏注意力精度、困惑度、打包读页数与读轮数（§6.3–6.4） |
| **Exploring HBF** `[P]` | **模拟器推算**：扩展开源 **LLMSimulator**（Duplex 架构级模型，§III） | **模型形状推出**：按 Llama 3 405B / Llama 4 Maverick 模型形状与上下文/批大小推导聚合读写量（§III） | **固定均值 + 稳态合成**：取 ShareGPT ⟨1,660, 373⟩、LongBench ⟨5.9K, 499⟩、∞Bench ⟨103.5K, 1.1K⟩ 均值，恒定到达率 = 完成率（§III） | **未使用真实 GPU**（全流程模拟器建模，参考 DGX Rubin NVL8 规格，§III） |
| **FLINT** `[P]` | **解析 roofline / 利用率模型**：由 trace 张量形状解析算 FLOP 并按 `B200 峰值 × MFU(0.5)` 折算（§5, Table 2）；HBM 持续效率（67.8–69.9%，取 0.70）用 **Ramulator 2.0** 校准（§5） | **真实 GPU 采集 + 模型生成**：**WSE Workload Generator** 按模型形状生成 per-SM 事件流，但 **5 个 MoE 模型的专家路由分布由真实 GPU 跑 MMLU 实测采集**并驱动全部 MoE trace（§5） | **固定长度纯 decode**：固定 `bsz ∈ {1,4,16,64}` 与上下文 `{2,8,32,128}K`，无动态到达轨迹（§5） | 仅用于**采集 5 个 MoE 模型在 MMLU prompt 上的真实路由专家分布**（§5） |
| **HBFlex** `[P]` | **模拟器推算**：按 H200 级算力与算子形状估算计算时延（动机 Fig. 9 用理想 2,000 TOPS；§4.1, §6.1） | **模型形状 + 轨迹调度推出**：由请求长度/前缀复用轨迹结合模型形状与模拟器的 PagedAttention/CTA 调度生成页访问流（§3.1, §5.2, §6.1） | **真实生产轨迹 + 实采 Agent 轨迹**：**4 条阿里百炼生产 trace**（To-B/To-C/Coding/Thinking）+ 运行 Qwen3 跑 **SWE-bench** 采集任务内请求间隔并缩放并发（§6.1–6.2） | 运行 Qwen3 执行 **SWE-bench** 任务以采集 Agentic 任务内请求间隔轨迹（§6.1）；系统性能由 trace-driven 仿真给出 |
| **SlipStream** `[P]` | **周期级 GPU 模拟器推算**：**Accel-Sim v1.3 + Ramulator2**（在带宽密集流式内核上与 A100 实硅校准至 **0.7% MAPE**，§III-B） | **真实 GPU 实采**：用 **NVBit 1.7.6** 离线捕获 7 个稠密模型与 2 个 MoE 融合内核的 per-CTA 权重页需求序（§III-C, §IV-A1, §VII-B） | **固定单步内核**：固定批大小单步 decode 内核（仿真稠密 BS=64、MoE BS=1/8/64；实机 BS=8），无在线请求轨迹（§III-C, §IV-C, §VII-B） | ① **NVBit** 采集真实访存页序（§III-C）；② A100 校准 Accel-Sim（§III-B）；③ 在真实 **A100 / H100 / Blackwell RTX PRO 6000**（vLLM CUDA-graph）上实测 84 类内核的 staging warp 重放开销（1.2%–2.4%，§IV-C–D, Fig. 6） |
| **Potential Apps** `[P]` | **解析 roofline**：依据模型配置计算算子 FLOP 与访存量，用计算吞吐和有效显存带宽估算时延（§4.1） | **模型形状 + 合成分布推出**：MoE 专家访问用合成 **Hotset-Zipf**（默认 16 热专家占 90%，Table 2, §4.2）；多模型按权重体积与路由推出（§4.3） | **合成 + 真实生产轨迹**：MoE 用泊松到达 + 对数正态 1024/64 tok（Table 2）；多模型用 **27 模型 600 s 真实生产 trace**（1,500 请求）与 18 模型合成扫描（§4.3） | **未使用真实 GPU**（全流程事件驱动 Roofline 仿真，§4.1） |
| **HyPAIC** `[P]` | **模拟器/校准算子模型推算**：扩展 **NVIDIA AIConfigurator v0.11.0**（§V-A） | **模型形状推出**：按 3 个 NVFP4 MoE 模型形状与固定 ISL/OSL 推导权重/KV 访存量，预取命中率按参数扫描（20%–100%，§V-A/G） | **固定长度静态并发**：固定 ISL/OSL（`2K/32K`、`32K/2K`、`32K/32K`），BS=1 或固定并发任务数扫描，无真实轨迹（§V-B/D） | **未直接实测硬件**（依赖 AIConfigurator 模型与 DGX Spark 公开规格，§V-A） |
| **DASH** `[P]` | **真实 GPU 实测算子表（+ 范围内插值）**：在真实 **H100 PCIe 80 GB** 上实测各模型算子延迟，未测形状在验证区间内插值（1,107 个验证点中位误差 **0.51%**、90% <3.52%，§VI-A(c)） | **模型形状推出**：按 6 个 MoE 模型形状、序列长度及连续批处理/chunked prefill 规则生成专家与页对齐 KV 访存流（§VI-A/E/H） | **固定长度 + 合成泊松轨迹**：固定批量/序列（BS=1–64，至 4K/1M，§VI-B）+ 5 条 **Poisson 合成到达轨迹**（4K/128 与 32K/128，§VI-E/H） | 在真实 **H100 PCIe 80 GB** 上实测全部模型算子时延表（§VI-A(c)）；另在 Xeon 8452Y CPU 上实测卸载对比基线（§VI-C） |

### 表 2：HBF 器件与微架构参数对比

| 论文 | 堆叠配置 / 单 GPU | 单栈几何（die × plane × block × page） | 页大小 | $t_R$ | $t_{\text{PROG}}$ | $t_{\text{BERS}}$ | 单栈读 / 写带宽 | Base-die SRAM / 栈 | 能耗 / 功耗 |
|---|---|---|---|---:|---:|---:|---|---|---|
| **FlashAccel** `[P]` | 6 栈 CSI / 5 栈 CLI | 8 die × 96 plane（3 megaplane）× 342 blk × 192 pg | 4 KB | 4 µs | 75 µs | 未给 | 768 GB/s / 41.0 GB/s（6 栈写 245.8 GB/s） | 8 MB base + 24 MB circuit | 读 8 pJ/bit；整卡 TDP 1.31×/1.23× |
| **SPLASH** `[P]` | **8 栈（3 TB）** | **16 die × 64 plane × 512 blk × 192 pg**（384 GB） | 4 KB | **4.096 µs** | **100 µs** | **1 ms** | **1 TB/s** / ~41 GB/s（推算） | **10.95 MB**（8 MB bridge + 0.56 MB RBT + 2.39 MB sel） | 读 64 pJ/B、写 640 pJ/B、idle 6.3 W/stack |
| **Exploring HBF** `[P]` | 7 栈（HBF）/ 8 栈（HBF+） | 16 die × 25 plane（HBF）或 16 plane（CONV）；512 GB | 4 KiB | 1 µs（HBF）/ 3 µs（CONV） | 100 µs | 未给 | 1.6 TB/s / 16 GB/s（CONV 0.35 / 10.5） | 3.13 MB 预取（HBF+ 再加 40 MB 中间数据） | <80 W/stack（背景引用，未仿真） |
| **FLINT** `[P]` | **8 栈（4 TB）** | 16 die × **32(+1 phantom) plane** × 256 blk × **1,024 pg** | 4 kB | **2 µs** | **50 µs** | **3 ms** | **1 TB/s** / 刷新 1.28 GB/s（16 phantom） | ~10.6 MB（8 MB prog Q + 1.83 MB FTL + bitmaps） | 读 20 pJ/bit、写 100 pJ/bit |
| **HBFlex** `[P]` | **6 栈（3 TiB，无 HBM）** | 16 die × 32 plane × 512 blk × **512 pg**（512 GiB） | 4 KiB | 4 µs | 75 µs | 未给 | **488 GB/s** / **27.2 GB/s** | **40 MB/栈**（3 nm 8.06 mm²，占 6.7%） | 未建模 |
| **SlipStream** `[P]` | 5 栈（1,280 GB） | 未细化；§VI-F 建 subarray 竞争 | 4 KB | 20 µs 端到端（扫 5/10/20；$t_R$=3/5 µs） | 未给 | 未给 | 400 GB/s（5 栈 2 TB/s）/ 写 ~1 GB/s 合计 | 3.2–8 MB/栈（位于 HBM base die） | HBF ~160 W 合计；40 MB 增耗 3.7–4.9% |
| **Potential Apps** `[P]` | 512 GB/GPU（抽象） | 未建模（仅定性提多 sub-array） | 未给 | 未给 | 未给 | 未给 | 假设保住 HBM 带宽 | 未给 | 未建模 |
| **HyPAIC** `[P]` | 2 cube（1,152 GB） | 16 ch × 64 plane/ch（576 GB/cube） | 4 KB | 3 µs | 未给 | 未给 | 1 TB/s / 只读 | **6 MB/cube** LHB（3 nm 1.21 mm²） | 保守 160 W/cube（HBM3e 4×） |
| **DASH** `[P]` | 2 栈（1,024 GB） | 16 die × 32 plane × **4 subarrays/plane**（512 GB） | 4 KiB（扫 1–32） | 3 µs（扫 1–32） | 100 µs（扫 50–5000） | 未给 | 单链路 1.6 TB/s（双栈双路 6.4 TB/s） | **18 MiB/栈**（16 MiB 双缓冲 + 2 MiB ECC） | UCIe 0.5–0.6 pJ/bit（6.4–7.7 W/链） |
| **本仓库默认 (`ocp`)** | 1 栈（512 GiB；可选多栈分摊） | 16 host ch（32 core ch）× 2 die × 16 bank = **1,024 bank** × 512 blk × **256 pg** | 4 KiB（规范 §4.1） | **4.096 µs**（扫 2–10） | **100 µs**（扫 75–350） | **1 ms**（扫 1–10） | 核心 **1,024 GB/s**（UCIe 0.384/1.536/3.072 TB/s） | 双缓冲 cache read（T-CACHE） | 未建模 |

### HBF 几何的读法

对照表 2 与 OCP HBF 规范 v0.7.0，不同论文与规范内部对单 stack 并行单元（plane / bank）数量与分组的读法存在显著差异，解读和对齐实验时需注意三点：

1. **论文口径（每 stack 512–1,024 个 plane，主流 16 die × 25–96 plane/die，无一目标配置采用 256）**：在显式给出 HBF 内部几何的论文中，绝大多数采用每 stack **16 个 die**、每 die **25–96 个 plane**——SPLASH 为 16 die × 64 plane = **1,024 plane**（Table 1, §2.4），HyPAIC 按 16 ch × 64 plane/ch = **1,024 plane**（§IV-B），FLINT（32+1 phantom，Table 2）、HBFlex（§6.1）与 DASH（32 plane × 4 subarrays，§VI-A(b)）均为 16 die × 32 plane = **512 plane**，FlashAccel 为 8 die × 96 plane（3 megaplanes）= **768 plane**（Table III, §IV），Exploring HBF 目标 `HBF`/`HBF+` 配置为 16 die × 25 plane = 400 plane 叠加 $t_R=1\,\mu\text{s}$ 才达 1.6 TB/s（§III, Table I）。**没有一篇目标 HBF 设计采用每 stack 256 个 bank/plane**（Exploring HBF 仅将 16 die × 16 plane = 256 plane 用作基于现有低延迟 NAND 的保守基线 `CONV`，并证明其在 3 µs 下仅 0.35 TB/s、高达 95% 容量闲置，§III–IV）。
2. **OCP HBF 规范 v0.7.0 自身不一致**：规范**表 3（第 16 页）**与 **§4.3（第 18 页）**（`16 dies/cube, 16 banks/channel` 等条目）推出每 stack **256 个 bank**；但 **§4.6 与图 4（第 23 页，明确标注 “for example”）**给出 16 host channels × 4 dies/channel × 16 banks/die，推出每 stack **1,024 个 bank**，两处定义相互矛盾。
3. **本仓库默认 `ocp` 几何与 SPLASH 的异同**：本仓库默认沿用规范 §4.6 / 图 4 的 **1,024 个 bank**（`16 host ch × 4 die × 16 bank`，对应 64 die × 16 bank/die，32 core ch × 2 die × 16 bank），与 **SPLASH（1,024 planes）的总并行单元数完全相同，但物理分组不同**（SPLASH 为 `16 dies × 64 planes/die`）。因此分组差异会直接影响按 die 阻塞与 `--partition die` 的粒度（见 [phase5-plan.md](../design/phase5-plan.md) R10.3 新增 `ocp-16x64` 与 `ocp-16x32` 预设的规划）。

### 表 3：KV Cache 写入与寿命处理对比

| 论文 | KV 存 HBF？ | 写入方式与缓冲 | GC 与写放大（WA） | $N_{\text{PE}}$ 假设与保留期 | 读干扰（RD）与刷新 | 寿命 / P/E 核心结论 |
|---|---|---|---|---|---|---|
| **FlashAccel** `[P]` | 全 KV | HBM 凑满 24 MB megablock × $K$ 个 `GroupWrite` 整波写 | 单请求独占 megablock，FIFO 整对象淘汰，**WA = 1** | 基准 100K；**依赖 10× 保留期放松 → 1M P/E**（文献上限 50×） | 未建模 | 最坏 988 MB/s/GPU、5 年 148,570 TB；100K 仅 112,500 TBW 不足，1M 达 1,125,000 TBW 足够（§VII-D） |
| **SPLASH** `[P]` | 冷 KV（热区留 HBM） | HBM 热区驱逐凑满跨 plane 4 KB 页，读轮后写（≤0.24% plane 时间） | 请求独占 768 MB superblock，零 GC 搬移；末段碎片致 **WA = 1.17**（10K: 1.85，1M: 1.02） | **100K P/E**（5 年）；24 h 每日刷新耗 <2%；提及放松可达 50× | 仅 §5.3 定性提由 FTL 负责，无阈值/定量 | 5 年写预算 **1.66 GB/s/GPU**，实测 prefill 0.07–0.82 GB/s、decode 1.8–11% 预算，**>10–60 年**（§6.6） |
| **Exploring HBF** `[P]` | 全 KV | 新请求 prefill KV 写入计入 TPOT（5–13.9%）；decode 写重叠 | 未建模 GC（等价 WA=1、理想 WL） | **100K P/E**（3 年质保期）；提及保留期放松仍不够 | 未建模 | 3.6–4.1 TB/GPU 下 **3 年 PEC 仍达 100K–500K**，绝大多数场景超标（Fig. 7, Takeaway 5） |
| **FLINT** `[P]` | **否**（仅只读权重） | 仅部署时一次性写权重（~6.7 min） | 无 GC；Phantom-plane 逐块迁移并隐式全 die 磨损均衡 | 基准 **100K**，扫描 **$10^5, 10^6, 10^7$**；保持 >1 yr | **核心**：$N_{\text{disturb}}=10^6$；无刷新 25 s 坏块；就地刷新慢 20×；Phantom-plane 零减速 | **仅读干扰刷新**：50 tok/s 下 $10^5$ 活 **29 天（MoE 7–33 d）**、$10^6$ 活 **0.8 yr**、$10^7$ 活 **8.0 yr**（Fig. 14） |
| **HBFlex** `[P]` | 全 KV（无 HBM） | 40 MB/栈 base-die SRAM 暂存，借共置 prefill 长计算窗刷写（阻塞 0.003 µs） | 常规 GC WAF **11.98×–30×**；寿命标签打包 + 90%/95% 延迟回收降至 **1.04×** | **100K P/E**（5 年，1 TB = 54.8 TB/day） | 未建模 | 原始写占 15.3%（DSv3）/ 41.5%（Qwen3），常规 GC 写死，优化到 WAF=1.04× 后满足 5 年（§3.3, §6.4） |
| **SlipStream** `[P]` | **否**（定性提共享前缀） | 权重只读（持续写 ~1 GB/s 排除动态 KV） | 未建模 | $10^4\text{–}10^5$ P/E（3 年） | 仅脚注定性提权重有读干扰刷新 | 未定量算寿命 |
| **Potential Apps** `[P]` | **否**（KV 留 HBM） | 不写 KV | 未建模 | 未给 | 未建模 | 未定量算寿命 |
| **HyPAIC** `[P]` | **否**（KV 留 LPDDR5x） | 不写 KV | 仅 §VI 提需未来建模 | 未给 | 仅 §VI 定性提及 | 未定量算寿命 |
| **DASH** `[P]` | Prefill + 溢出 Decode KV | Prefill 整段直写；Decode 在 HBM 凑满 8 MiB/stack wave 后错峰回写 | 权重与 KV 擦除块隔离 + 16 GB GC 预留；参数化 $A_W$（基准 1） | **100K P/E**（$E_{\text{SLC}}$） | 未建模 | Llama4 32K/128 写 1,015 MB/s、$C_{\text{KV}}=206.6$ GB，即使 $A_W=1$ 连续寿命仅 **0.645 年**（§VI-H） |
| **本仓库 MQSim-HBF** | **全 KV**（可选 `hbm_decode`） | Prefill 整段写；Decode 在 HBM 攒满 4 KiB 页轮换刷写；`read_first`/`gaps` | 全局 1 GiB superblock（可选 64/16 MiB）`greedy`/`cost_benefit`（120 GiB 紧容量吃满预留、驻留 118.9 GiB 时压缩 WA 达 5.6–6.9×，见 `sched-compare.md` §1.1/§5） | 扫描 **$10^4, 10^5, 10^6$**；24 h 保持刷新 | **核心**：扫描 **$X \in \{10^5, 10^6, 10^7\}$**；MQSim 逐块核对 | 8B `long32k` 单栈 416 P/E/d（$10^5$ 活 241 天）；`agentic` $X=10^5$ 刷新为写 23×（278 天）；Mooncake 4 栈 $X=10^5$ 活 354 天 |

### 表 4：数据布局、放置与 FTL 对比

| 论文 | Token / 权重到页映射 | Plane 并行与条带化 | 细粒度 vs 粗粒度失配对策 | 前缀共享粒度 | PagedAttention 兼容 | FTL / 地址映射形态 |
|---|---|---|---|---|---|---|
| **FlashAccel** `[P]` | 权重执行序 megapage；KV 按层切片对齐 128 KB megapage | 32 plane 聚 megaplane，跨全 megaplane 轮询 + hyperpage 读写 | HBM 选择性复制 straggler；HBM 凑满 $K$ 个 24 MB megablock 写 | 多轮对象整体留存（无跨请求前缀树） | 改造（放大块对齐 128 KB megapage） | **无硬件 FTL**；主机日志式对象层直接写 GPU 页表 |
| **SPLASH** `[P]` | K/V 分页、单层单 head、16 tok/页 + 驱逐前**共选打包** | 跨 1,024 planes 条带 + **头偏移 $P/(2n_h)$ + K/V 偏移 $P/2$** + **per-plane cap** | HBM 热区写聚批；8 MB 双缓冲 SRAM Bridge 流式拆解 4 MB 读轮 | **整组 superblock** 共享 + 引用计数 | 仅 HBM 热区沿用；HBF 弃页级块表 | **Base-die 轻量区域 FTL**：0.56 MB RBT + 查询驱动地址转换 |
| **Exploring HBF** `[P]` | 未建模 | 假设 16/25 planes 理想并行 | 3.13 MB/stack SRAM 双缓冲 | 未涉及 | 未涉及 | 未建模 |
| **FLINT** `[P]` | 权重确定性映射为 2 MB burst（跨 512 plane） | 512 plane 同步 burst + 每 die 1 phantom plane | **Burst-Buffer Controller** 聚 cache line + 复用 NAND page/cache buffer | 未涉及（KV 在 HBM） | 未涉及 | **Base-die 只读 FTL**（1.8 MB/栈：1 MB burst 表 + 0.83 MB 重定位/读计数） |
| **HBFlex** `[P]` | **四粒度解耦**（逻辑页 / 物理条带 / work tile / 2 MiB 擦除块）+ 跨层打包 | Plane Groups 条带 + 放置感知 CTA 贪心调度 | 多 PG 前缀副本重定向 + **Top-10% 热 plane 进 40 MB SRAM** | **保持细粒度逻辑页**（16 tok，防 1.58× 重算）+ 多 PG 复制 | **原生兼容** PagedAttention | 主机运行时页管理 + base-die 协同翻译（动态页级） |
| **SlipStream** `[P]` | 权重 **tile-major / consume-once** 4 KB 页 | 静态跨栈；subarray 竞争 | per-SM **SSHR** 需求反压 + 16–40 MB base-die staging buffer + 消费感知淘汰 | 定性提沿用 PagedAttention block table | 仅权重；前缀定性兼容 | **OS 静态 4 KB 页放置**（无动态 FTL） |
| **Potential Apps** `[P]` | 集群对象级（专家 3.55 GB / 整模型） | 仅定性提页粒度连续消费 | 栈内集成 HBM/HBF 保细粒度路径 | 未涉及 | 未涉及 | 未建模 |
| **HyPAIC** `[P]` | 权重硬分区 + 页对齐/size rounding | 16 ch × 64 planes，单专家 ≥4 MB | 6 MB/cube LHB + 静态/动态预取 | 未涉及 | 框架概念接口 | 统一 VA 静态分区（引用 OCP v0.7） |
| **DASH** `[P]` | 专家权重切片；KV 跨 die/plane 与权重擦除块隔离 | 16×32×4 subarrays（8 MiB/stack wave）+ 双路径整专家路由 | Prefill 直写；Decode 在 HBM 聚满 8 MiB wave 回写；18 MiB base-die SRAM | 未涉及 | 未涉及 | 简化 NAND 异地写 + 块级 GC 抽象 |
| **本仓库 MQSim-HBF** | 4 层映射（格式→布局→放置→§4.6 静态地址）；16 tok/页（BF16） | `striped_contiguous` / `striped_staggered`（借鉴 SPLASH） | Decode 在 HBM 凑满 4 KiB 页轮换刷写；支持 64 B 读突发 | **按整组管理**（对照 ServeLoop 16-tok 块） | 设 `vllm_pool`/`vllm_interleaved` 暴露冲突 | **纯静态地址映射（OCP §4.6）**，前端即主机端 FTL |

### 表 5：调度与服务假设对比

| 论文 | PD 分离 | 连续批处理 | Chunked Prefill | 抢占策略 | 读写协调 / 预取策略 | 负载 / 到达模型 |
|---|---|---|---|---|---|---|
| **FlashAccel** `[P]` | **是**（独立评 P/D） | 语义支持；仿真取 SLO 稳态最大 BS | 否 | 无（FIFO 淘汰最早请求缓存） | 显式 `SramPrefetch`；step 末批量写 | 固定均值（8.1K/15K）+ `pi-mono` |
| **SPLASH** `[P]` | **混合**（主评 D；§6.6 含共置与 PD 分离） | Vidur 稳态最大 BS（100 ms TPOT） | 否 | 无 | **base-die 控制器 read_first**（每层最后读轮后写） | RULER + 7 套长文本数据集 |
| **Exploring HBF** `[P]` | **是**（聚焦 decode 节点） | **稳态满批**（完成即补入） | 否（含 chunked attn） | 无 | 3.13 MB 预取；新请求 KV 写串行计入 TPOT | 3 组固定均值，恒定到达率 |
| **FLINT** `[P]` | 未涉及（纯 decode） | 否（固定 BS 1–64） | 否 | 无 | **Burst-Buffer 硬件自动流水** + Phantom-plane 离线刷 | MMLU 实测路由，无到达 trace |
| **HBFlex** `[P]` | **反对**（主张 **Fused PD 共置**） | **是**（高并发动态请求流） | **是**（Sarathi 式） | 准入排队 + 90% 驱逐 | 联合权重预取造窗 + **借 prefill 窗口批量写回** + CTA 放置感知调度 | **阿里百炼 4 条生产 trace** + SWE-bench（≤8K） |
| **SlipStream** `[P]` | 认可（主评单步 decode） | 否（固定 BS） | 否 | 无 | **Staging warp + SSHR 需求反压预取** | 单步权重内核（vLLM CUDA-graph 验证） |
| **Potential Apps** `[P]` | **是**（2P+2D） | 事件驱动批处理 | 未提 | 无（模型级驱逐） | EPLB 专家负载感知选路 / Prism 动态加载 | 泊松 + **27 模型 600 s 生产 trace** |
| **HyPAIC** `[P]` | **反对**（PAIC 需共置） | 否（BS=1 / 静态并发） | 否 | 无 | 静态稠密 + 动态投机预取至 LHB | 固定 ISL/OSL（2K/32K） |
| **DASH** `[P]` | **否**（单节点融合） | **是**（迭代边界 $B_{\max}=32$） | **是**（512 tok chunk） | 无（容量感知准入） | **Lookahead 提前选专家** + QKV 后错峰写回 | 5 条泊松合成 trace（4K/128、32K/128） |
| **本仓库 MQSim-HBF** | **默认分离**（可选整段串行共置） | 闭环 / 泊松 / 外部轨迹 | 否（已在 `sched-compare.md` 对比 ServeLoop） | **无抢占**（空间不足排队） | **主机在空闲间隙写（`gaps`）+ MQSim `read_first`** | 4 合成预设 + **Mooncake FAST'25** |

---

## 第三部分：对我们模拟器的启示

### 11 条设计选择 × 9 篇论文态度总览

> 图例：**支持** / **部分支持** / **反对** / **—（未涉及）**

| # | 我们的设计选择（README §3） | FlashAccel | SPLASH | Exploring | FLINT | HBFlex | SlipStream | Pot.Apps | HyPAIC | DASH | 文献共识与证据强度 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 静态地址映射（OCP §4.6） | 部分支持 | 提出重映射(KV) | — | 部分支持(权重) | 提出重映射 | 支持(权重) | — | 部分支持(权重) | 部分支持 | **规范强制规定；论文 KV 侧普遍引入重映射，适合作为研究问题 5「规范静态映射代价」对照（强）** |
| 2 | 1 GiB superblock 统一回收（可选 ch/die 划分） | **反对**(24 MB 单请求) | 支持(768 MB 单请求) | — | **反对**(4 MB 单块) | **反对**(2 MiB 块) | — | — | — | 部分支持 | **大段并发获支持，跨请求混装统一回收遭反对（强）** |
| 3 | 贪心回收（greedy） | **反对**(FIFO) | **反对**(无 GC) | — | — | 部分支持(须配寿命标签) | — | — | — | — | **纯贪心不足，需寿命隔离/标签（强）** |
| 4 | packed 追加写放置 | 部分支持(单请求内) | 支持(单请求内) | — | — | 部分支持(同寿命内) | — | — | — | 部分支持 | **顺序追加共识极强，无差别跨请求混装被反对（强）** |
| 5 | decode 新 token 先在 HBM 暂存凑满页再写 | **支持**(凑整 block) | **支持** | — | 部分(全留 HBM) | 部分(用 base-die SRAM) | 部分(留 HBM) | 部分(留 HBM) | 部分(留 DRAM) | **支持**(凑 8 MiB wave) | **全文献最强共识：绝不逐 token 写 HBF（极强）** |
| 6 | 前缀按整组管理，而非 16-token 块 | 部分支持 | **支持**(整 superblock) | — | — | **反对**(致 1.58× 重算) | **反对**(用块表) | — | — | — | **文献存在明显分歧，取决于上下文与复用形态（中）** |
| 7 | 默认分离式 prefill，KV 整段写入 | **支持** | 部分支持 | **支持** | — | **反对**(主张共置) | 部分支持(PD) | 部分支持(PD) | **反对**(PAIC) | 部分(整段写但共置) | **整段写获强支持；PD 分离在写窗口上存在分歧（中）** |
| 8 | 读干扰阈值 X 扫描 1e5–1e7 | — | — | — | 部分支持(固定 1e6, 扫 P/E) | — | 部分(仅定性) | — | — | — | **仅 FLINT 定量研究；KV 读干扰为全文献空白（强支持我方差异化）** |
| 9 | 按 die 阻塞 | **反对**(megaplane) | **反对**(plane) | **反对**(plane) | **反对**(plane) | **反对**(plane) | **反对**(subarray) | — | — | **反对**(plane/subarray) | **规范 §11.5 要求刷新按 die 回避读，论文普遍按 plane 建模；双口径并行报告（强）** |
| 10 | 写入给读让路（`read_first` + 空闲间隙写） | 部分支持 | 部分支持(base die 调度) | 部分支持 | 部分支持(phantom 隔离) | **支持**(窗口感知写) | — | — | — | **支持**(错峰写回) | **读优先与空闲窗写获普遍共识，但执行主体分主机 vs 控制器（强）** |
| 11 | 固定槽位、FCFS、不抢占调度 | 部分支持 | — | **支持** | 部分(仅 FR-FCFS) | **反对**(动态 CTA) | — | **反对**(负载感知) | — | 部分(无抢占但 chunked) | **中低负载充足容量下够用，近饱和与紧容量下偏简化（中）** |

### 逐条结论、依据与修改建议

#### 1. 静态地址映射（OCP §4.6）
- **结论**：**静态地址映射是 OCP HBF v0.7.0 规范 §4.6 的强制规定（并非本项目任意设计选择）。论文面向动态 KV 提出的重映射机制（如 SPLASH 的 RBT）适合作为研究问题 5「规范的静态映射要多付出多少代价」的对照，而不是「我们的设计被反对」。**
- **依据**：OCP HBF v0.7.0 §4.6 给出固定公式的静态地址映射；§11.4（第 117 页）规定器件不支持垃圾回收、不搬移有效数据；磨损均衡只能重映射地址，可以由 base die 自己做（厂商自定），也可以由主机以 zone 为单位做（zone 大小为 NAND 块的整数倍，且重映射前 zone 内数据须已失效，§11.4.1），两种都只改变后续写入的物理位置，即器件内部没有页级 FTL。面向只读权重的 SlipStream（§III-A 脚注 2，OS 静态 4 KB 页放置）、HyPAIC（§IV-A Fig. 6b，引 OCP v0.7 静态分区）及 FLINT（§4.3–4.4，1 MB 常量 burst 映射表）均遵循或贴近静态映射；面向动态 KV 的三篇系统选择在硬件或软件层引入重映射——SPLASH（§5.2–5.3）在 base die 设仅 **0.56 MB SRAM** 的区域块表（RBT），FlashAccel（§VI-A）采用主机日志对象层动态分配 megablock 并写入 GPU 页表，HBFlex（§4.2, §5.2）保留动态页表以支持多 PG 复制与 GC 迁移。
- **建议修改**：继续保留 OCP §4.6 静态映射为默认规范基线（本仓库严格评测 OCP v0.7.0 约束的核心定位），后续可在前端放置层增加一个**轻量级 RBT 块重映射对照模式**（对标 SPLASH §5.2），专门用于研究问题 5 定量回答「遵守规范 §4.6 静态映射相比 0.56 MB 区域重映射要多付出多少写放大与碎片代价」。
- **证据强度**：**强**（6 篇直接涉及；规范条款明确，SPLASH/HBFlex/FlashAccel 为研究问题 5 提供清晰的重映射对照对象）。

#### 2. 以 superblock 为段（1,024 个 bank，1 GiB）统一回收，可选按通道或 die 划分
- **结论**：**「跨全栈 bank 构成大段保读并行」获支持，但「多请求混装后 1 GiB 统一回收」遭文献反对；同时我方修订版实测表明，紧容量下回收预留空间（准入水位）对寿命影响极大。**
- **依据**：SPLASH（§5.2, Table 1）同样以全栈 1,024 planes 为一个 superblock（**768 MB**），但其核心前提是**单请求独占**，即便如此在 10K 短上下文下末段未满仍使 WA 升至 **1.85**（§6.6）。FlashAccel（§V-B）将独占回收单元缩小至 **24 MB megablock**；HBFlex（§3.3, §5.4, Fig. 10b）直接证明将不同寿命请求混装在同一回收段会导致 **11.98×–30×** GC 写放大，并改用 **2 MiB 单块 + Plane Group** 回收；FLINT（§4.2）刷新擦除也在单 plane 4 MB 块级完成。本仓库修订版 [docs/design/sched-compare.md](../design/sched-compare.md) §1.1、§3.1–3.2 与 §5 显示：在 120 GiB 栈紧容量下，我方压缩写放大为 **5.6×–6.9×**（有前缀 `5.57×`、无前缀 `6.94×`），但**该组双方容量并未对齐**——我方准入强制回收吃掉了 16 GiB 预留，峰值驻留达到 **118.5–118.9 GiB**，而 ServeLoop 被限制在 **104.0 GiB** 可用池（压缩 WA 仅 `0.32×–2.43×`）；因此该结果说明的是**「紧容量下，回收预留空间（准入水位 / OP）对寿命影响很大」**，不能作为调度差异的证据。当可用池进一步缩至 64 GiB（对齐计时）或 24 GiB（默认计时）时，我方 1 GiB 超块会因无空闲段报 `CapacityError`（`sched-compare.md` 附录 B）。
- **建议修改**：① 保留全栈 1 GiB superblock 作为 OCP §4.6 静态轮转的默认物理后果；② 增加严格的准入水位上限，禁止强制回收吃掉预留空间；③ 补强 `--partition channel`（64 MiB）与 `die`（16 MiB）在紧容量寿命实验中的对比，并将 `dedicated` 模式纳入寿命事件模拟的一等对照（对标 SPLASH 768 MB 独占 superblock）。
- **证据强度**：**强**（SPLASH / FlashAccel / HBFlex / FLINT 文献证据明确，我方 `sched-compare.md` §1.1/§5 进一步凸显预留水位的关键作用）。

#### 3. 贪心回收（greedy）
- **结论**：**仅靠无寿命隔离的贪心回收（greedy）在动态 KV 场景下被强反对，必须与寿命隔离或延迟回收联用。**
- **依据**：SPLASH（§5.2）与 FlashAccel（§VI-B2）分别通过请求独占 superblock 与独占 megablock（FIFO 淘汰最早请求）**完全消除 GC**，无需 greedy victim 选择；HBFlex（§5.4, Fig. 19）虽然保留了「优先挑最少有效页块」的贪心思想，但实证表明裸用常规 GC 会造成 **11.98×–30× WAF**，必须叠加**根请求起始时间寿命标签打包**（WAF 降至 1.24×）与 **90% 驱逐 / 95% GC 延迟回收**（降至 **1.04×**）。
- **建议修改**：在 `hbf/lifetime/sim/` 中保留 `greedy` 与 `cost_benefit` 作为基线，新增两项低成本策略以对标文献：① **寿命区间标签多写前沿**（将现有 `--separate-prefix` / `frontiers="class"` 扩展为按请求开始时间或预计输出分桶的 `lifetime_bucket` 前沿，直接复现 HBFlex §5.4）；② **驱逐水位与物理 GC 水位分离**（如 90% 触发空闲前缀驱逐、95% 才触发有效页搬移压缩）。
- **证据强度**：**强**（FlashAccel、SPLASH、HBFlex 三篇直接给出 WA 定量对比）。

#### 4. packed 追加写放置
- **结论**：**「严格顺序追加写」获全文献一致支持，但「跨请求无差别 packed 混装」在紧容量下被反对。**
- **依据**：SPLASH（§4.1, §5.2）、FlashAccel（§V-B, §VI-A）、DASH（§VI-H, padding=1.0）均坚持页对齐顺序追加写以遵守闪存只编程一次与零随机写规则；但三者都在**单请求或同寿命类别内部**打包，反对把长短生命周期截然不同的请求混写进同一擦除块（HBFlex §3.3, Fig. 10b 证其产生 30× WAF）。
- **建议修改**：不废除默认 `packed`（在 512 GiB 充足容量与 `align=stagger` 下其读并行度 $\kappa \le 1.04$ 且合规），但应在报告和文档中明确标注其适用边界（充足容量），并在紧容量与多轮前缀场景默认对比 `frontiers="class"` / 寿命分桶前沿与 `dedicated`。
- **证据强度**：**强**（4 篇 KV-on-HBF 论文均支持追加写且指出混装寿命的危害）。

#### 5. decode 新 token 先在 HBM 暂存，凑满一页再写
- **结论**：**获得全文献压倒性支持——「绝不逐 token 直写 HBF」是业内铁律，且多篇论文进一步建议暂存粒度大于单页（凑满整个读/写波或直接永久留 HBM）。**
- **依据**：所有 9 篇论文无一将逐 token decode KV 直接写入 HBF。4 篇非 KV-on-HBF 论文（FLINT、SlipStream、Potential Apps、HyPAIC）干脆将全部动态 KV 永久留在 HBM/LPDDR5x；在 5 篇 KV-on-HBF 论文中，SPLASH（§4.1, §5.2）将热区与新 token 留 HBM 直到凑满跨多 plane 的 4 KB 页再批量驱逐；DASH（§V-B(d), §VI-F）在 HBM 攒满整波 **8 MiB/stack page wave** 再写回；FlashAccel（§V-B）更激进地在 HBM 攒满 $K$ 个 **24 MB megablock** 后跨全 megaplane 并发写；HBFlex（§4.1, §5.3）虽取消 HBM，但用 **40 MB/栈 base-die SRAM** 暂存长达 <4K tokens（<20 MB）的 decode KV 直到 prefill 窗口批量刷写。
- **建议修改**：保持当前 HBM 暂存凑满 4 KiB 页刷写机制不变（已具备 `hbm_decode` 对照）；可考虑将刷写缓冲阈值从「凑满单页（16 token）」扩展为可配置参数（例如凑满整行/整 wave 再跨全 bank 轮换刷写），以直接对标 DASH（8 MiB wave）与 FlashAccel（megablock）并评估 HBM 缓冲容量 vs 写波并发度的权衡。
- **证据强度**：**极强**（全部 9 篇一致印证）。

#### 6. 前缀按整组管理，而不是按 16 token 块
- **结论**：**文献呈两极分化——SPLASH 支持按整段管理以消零碎元数据，HBFlex 与 SlipStream 反对粗粒度前缀（实测 1.58× 重算放大）；我方修订版 `sched-compare.md` 表明充足容量下整组与块级 P/E 差异较小（1.6%–6.4%），但仍建议补齐可配块级前缀以对标紧容量命中率与粗粒度重算效应。**
- **依据**：支持侧：SPLASH（§5.2）以整组 superblock 共享前缀并配引用计数，契合长系统提示词场景。反对侧：HBFlex（§3.1, Fig. 7b）在真实阿里百炼 Coding/Reasoning trace 上实证将前缀复用粒度从 16 token 放大到 512 token 会丢弃共享尾部，引起 **1.58×（Coding）/ 1.30×（Reasoning）** prefill 重算放大，因而坚持保留细粒度逻辑页 + 多 PG 前缀副本复制；SlipStream（§VII-B）同样主张沿用 PagedAttention 块表共享前缀。我方修订版 [docs/design/sched-compare.md](../design/sched-compare.md) §1.1、§3.1–3.2、§4 与 §5 表明：在 Mooncake 充足容量（512 GiB 栈 / 496 GiB 可用池）下，修正逐 512-token 前缀块记账与同窗 P/E 后，`X=1e6` 双方差仅 **−0.4%–+2.9%**；`X=1e5` 强读干扰下，在 `1.00×` 负载时我方仅偏高 **+6.4%**（`5.28 vs 4.96`），在 `0.50×` 和 `0.75×` 负载下更是仅偏高 **+1.6%** 和 **+2.5%**（均通过 ≤5% 标准）；命中率差距主要出现在 120 GiB 紧容量（ServeLoop 16-token 局部 LRU `10.1%` vs 我方整组驱逐 `8.3%`，§3.1、§5）。
- **建议修改**：保留整组前缀作为对照基线，在 `hbf/frontend/trace/requests.py` 与 `hbf/lifetime/sim/` 中补齐 **16–512 token 可配块级前缀缓存**（含 LRU 驱逐与部分命中，见 [phase5-plan.md](../design/phase5-plan.md) R12.4），用于准确评估紧容量命中率差异及研究问题 5 中与 HBFlex 1.58× 重算放大的对照。
- **证据强度**：**中**（SPLASH 支持 vs HBFlex/SlipStream 反对；我方修订版证实充足容量下对 P/E 影响温和，主要差异在紧容量与重算粒度）。

#### 7. 默认分离式 prefill，KV 整段写入
- **结论**：**「Prefill KV 整段对齐写入」获强烈支持；「默认 PD 分离」在主流数据中心论文中获支持，但 HBFlex 与 DASH 揭示了「融合共置（Fused PD）」在隐藏写延迟上的独特优势，建议两者平等对照。**
- **依据**：FlashAccel（§VII-D）、Exploring HBF（§III, §IV Fig. 5）、Potential Apps（§4.2–4.3）、SlipStream（§II-A）均默认或认可 PD 分离，且 FlashAccel、SPLASH（§5.2）、Exploring HBF、DASH（§V-B(c)）均采用 prefill KV 整段批量对齐写入 HBF。然而，**HBFlex（§4.1, §5.3, Fig. 9）旗帜鲜明反对 PD 分离**：指出 decode 单算子耗时远小于 $75\,\mu\text{s}$ 不可抢占编程时延，必须将 prefill 与 decode 共置才能用 prefill 长计算窗口将写阻塞压至 **0.003 µs/iter**；DASH（§VI-E）同样采用单节点融合 chunked prefill + decode 并测得 Mixed 比 Serial 吞吐高 **10.3%–12.6%**；HyPAIC（§II-B）在 PAIC 端亦采用共置。我方修订版 [docs/design/sched-compare.md](../design/sched-compare.md) §1.1、§3.1 与 §4 亦澄清：将 prefill 写入按执行区间均匀摊销后，简化共置调度与 ServeLoop 的 1 s 写入突发基本一致（`1.00×` 无前缀 `4.45 vs 4.12`，有前缀 `5.51 vs 5.17`）；E2E P50 在 `≤0.75×` 负载下仅差 **+8.0%–+12.9%**，而在 `1.00×` 负载下已处于饱和拐点附近，延迟数值本身不稳定（§1.2、§4；另见 `phase5-plan.md` R10.5）。
- **建议修改**：保留分离式 prefill 为默认基准（与 Exploring HBF、FlashAccel 直接对齐），并按 README §4 修正「prefill 整段在一步内突发写完」的简化，将同置/分离的 prefill 写入按计算或传输时长平滑展开（[phase5-plan.md](../design/phase5-plan.md) R12.5）；后续评估 Fused PD 时可在干扰模型中检验 HBFlex 的「用 prefill 计算窗吸收 decode 写回」主张。
- **证据强度**：**中**（PD 分离 vs Fused PD 是 2026 年 HBF 系统设计的核心路线分歧之一）。

#### 8. 读干扰阈值 X 扫描 1e5–1e7
- **结论**：**全文献最强差异化优势——仅 FLINT 对只读权重定量研究了读干扰（取 $10^6$），所有 5 篇 KV-on-HBF 论文均遗漏读干扰建模；我方扫描 $10^5\text{–}10^7$ 完全切中核心盲区。**
- **依据**：FlashAccel、SPLASH、Exploring HBF、HBFlex、DASH 全部未对 KV cache 的读干扰做任何定量建模（SPLASH 仅 §5.3 一句提及由 FTL 刷新）。唯一深度定量研究读干扰的 **FLINT（§2, §3.2, §6.2, Fig. 13–14）** 取 SLC 阈值 **$N_{\text{disturb}} = 10^6$**（指明 SLC 范围为 $10^5\text{–}10^6$），证明即使零主机写入，热权重块不刷新 **25 秒**即损坏，就地分布式刷新拖慢吞吐 **20×**，且在 $10^5$ P/E 下仅读干扰刷新就在 **7–33 天（均值 29 天）** 内写死 MoE 热块！这为本仓库发现「`agentic` 负载 $X=10^5$ 时读干扰刷新达 KV 写入 23×、远超主机写入成为第一磨损源」（REPORT §2B）提供了极为强力的文献背书。
- **建议修改**：**坚决保留** $X \in \{10^5, 10^6, 10^7\}$ 扫描并作为核心卖点突出！可补充两点增强：① 参考 FLINT Fig. 13 增加一个「**就地刷新阻塞读** vs **Phantom-plane 零阻塞刷新**」的写读干扰对照，量化主机间隙调度能否在不花 +3.1% 芯片面积的前提下逼近 Phantom-plane；② 在报告中显式补充「**只读权重放 HBF 的读干扰刷新寿命**」对照（README/phase2b-decisions #7 与 `phase5-plan.md` R14 已规划），直接和 FLINT Fig. 14 数值对表。
- **证据强度**：**强**（FLINT 提供了 $10^5\text{–}10^6$ 范围与灾难性后果的铁证，且 5 篇 KV 论文集体空白凸显我方贡献）。

#### 9. 按 die 阻塞
- **结论**：**规范要求刷新时按 die 回避读，论文普遍按 plane 建模；两种都报告，按 die 为保守端，按 plane 为乐观端。**
- **依据**：
  - **规范依据**：OCP HBF 规范 v0.7.0 **§11.5（第 118 页）**原文明确规定：*"If the host chooses to interleave refresh with active workloads, it shall ensure that refresh commands and read commands are not issued to the same die at the same time."* 因此，主机穿插刷新时的 **die 级互斥**是严格合规的保守下界。
  - **论文口径**：在涉及底层并发的 7 篇论文中，SPLASH（§2.4, §5.2：64 planes/die，program 仅阻塞所在 plane $100\,\mu\text{s}$）、FLINT（§2, §4.2：32+1 planes/die，phantom plane 核心依赖同 die 内其余 32 planes 无阻塞并行读）、HBFlex（§2.1, §3：32 独立 planes/die，每次 4 µs 读 / 75 µs 写仅占目标 plane）、FlashAccel（§IV, §VII-A：96 planes 聚 3 个独立 megaplanes）、Exploring HBF（§III：16/25 并发 planes/die）、SlipStream（§VI-F：subarray 级竞争）、DASH（§VI-A：32 planes × 4 独立 subarrays/plane）均按 **plane / megaplane / subarray** 粒度独立并行建模。
- **建议修改**：在 `hbf/lifetime/interference.py` 与后端对照中**同时报告两种阻塞口径**——以 `block_unit="die"`（含 HBFSim 打 die-blocking 补丁版）作为遵循规范 §11.5 的**保守端**，以 `block_unit="bank"`（plane 级阻塞，含 HBFSim 原生不打补丁版与 MQSim chip-as-plane 对照）作为对齐论文主流假设的**乐观端**（见 [phase5-plan.md](../design/phase5-plan.md) R10.2）。
- **证据强度**：**强**（规范 §11.5 条文明确给出刷新按 die 互斥要求，同时 7 篇论文一致给出 plane/subarray 级并发对照，双口径报告最为严谨）。

#### 10. 写入给读让路（`read_first`，以及主机在空闲间隙安排写入）
- **结论**：**「写让路于读」与「空闲计算窗口安排写」获强烈支持，但需补充「不可抢占写已启动后的尾延迟」与「写合并窗口」刻画。**
- **依据**：SPLASH（§5.2）由 base-die 控制器将所有 program 排在每层最后一个 read round 之后（实测仅占 ≤0.24% plane 时间）；HBFlex（§5.3, Fig. 13/18）由运行时通过权重联合预取和共置 prefill 主动构造无 HBF 读的计算窗批量写回，将每步写阻塞从 4.54 ms 压至 **0.003 µs**；DASH（§V-B, §VI-F, Fig. 12）由主机安排在 QKV 投影后重叠写回，使 $t_{\text{PROG}} \le 500\,\mu\text{s}$ 零停顿；FLINT（§4.2）亦给后台 scrubber 读赋低优先级并用 phantom plane 彻底隔绝刷新写。同时 HBFlex（§3.2）和 FLINT（§3.2）均提醒：一旦 50–100 µs 编程或 1–3 ms 擦除已经启动，**硬件不可抢占**，就会直接挡住随后到达的读。
- **建议修改**：保持 `read_first` 与 `gaps` 为核心策略；结合我方 R5 实测中发现的「部分 die 写入最慢 die 口径（P7）」与「写合并窗口（P9）」差异（REPORT §R5），在 `interference.py` 中把 `max_step_extra_ns` 作为尾延迟主指标之一，并在 `gaps` 中考虑单波编程/擦除不可分割（已启动时溢出至下一层）的约束。
- **证据强度**：**强**（5 篇论文从控制器、主机调度或空间隔离不同路径共同印证）。

#### 11. 固定槽位、先来先服务、不抢占的调度
- **结论**：**在充足容量且中低负载（拐点以下）时与 vLLM/ServeLoop 基本一致、可直接沿用；在近饱和负载与紧容量抢占场景下偏简化，按需借外部调度日志回放补足。**
- **依据**：Exploring HBF（§III）与 FlashAccel（§VII-B）同样使用稳态满批/无抢占假设，适合分析稳态带宽与均值写入；面向动态多轮/多租户在线服务的 HBFlex（§5.2, §6.2，Bailian & 8K 并发 SWE-bench）使用 PagedAttention + chunked prefill + 放置感知动态 CTA 调度，DASH（§VI-E）使用 512-token chunked prefill + 8,192-token 迭代预算（Mixed 比 Serial 提速 10.3%–12.6%），Potential Apps（§4.2–4.3）使用负载感知动态选路。我方修订版 [docs/design/sched-compare.md](../design/sched-compare.md) §1.1–1.2、§3.1–3.2、§4 与附录 B 给出精确适用边界：① **充足容量（512 GiB 栈 / 496 GiB 可用池）+ `≤0.75×` 负载**：简化调度与 ServeLoop 基本一致——批大小中位数差 `0.0%`，1 s 写入峰均比几乎重合（`8.11 vs 8.18`、`5.41 vs 5.46`），E2E P50 仅差 **8%–13%**（`+8.0%–+12.9%`），`X=1e6` 同窗 P/E 差 `−0.4%–+0.3%`，有前缀 `X=1e5` 差 `+1.6%–+2.5%`；② **`1.00×` 近饱和负载**：写入突发仍基本一致（无前缀 `4.45 vs 4.12`），但系统处于饱和拐点附近，E2E 与批大小数值不稳定；③ **紧容量抢占悬崖**：ServeLoop 在可用池 **104 GiB**（120 GiB 栈扣 16 GiB 预留）下即触发 **34.1%–42.1%** 抢占重算（有前缀 `34.1%`、无前缀 `42.1%`），可用池 **64 GiB**（对齐计时）升至 **65.5%**，可用池 **24 GiB**（默认计时）高达 **85.5%**，而简化调度因不抢占且在 120 GiB 下吃满预留（峰值驻留 118.5–118.9 GiB）触发 `5.6×–6.9×` 压缩写放大（§1.1、§5、附录 B）。
- **建议修改**：遵循修订版 `sched-compare.md` §5 与 [phase5-plan.md](../design/phase5-plan.md) §一的决定——保持核心简化调度不变（用于拐点以下与充足容量参数扫描），后续若需专门研究饱和拐点或紧容量抢占重算，再以 `scripts/sched_compare.py` 中经 ≤3% 校准的 `HbfWearReplayer` 为基础走方案 B（导入 ServeLoop 调度日志）。
- **证据强度**：**中**（文献按研究目标分化；我方修订版已精确标定简化调度的有效区与失效区）。

### 建议优先修改清单（按优先级排序）

| 优先级 | 改动方向 | 对应设计项 | 预期收益 | 证据强度 |
|---|---|---|---|---|
| **P0** | 在 `interference.py` 与 MQSim/HBFSim 对照中**同时报告按 die 阻塞（保守端，依据规范 §11.5）与按 plane/bank 阻塞（乐观端，对齐论文主流）**，并同步输出尾延迟 `max_step_extra_ns` | #9, #10 | 同时忠实体现 OCP §11.5 刷新约束与论文 plane 级并发口径，消除单一假设偏差 | **强** |
| **P1** | 寿命模拟增加**严格准入预留上限**、**寿命区间分桶前沿**（`lifetime_bucket`）与 **90%/95% 延迟回收**，并纳入 `dedicated` 单请求段对照 | #2, #3, #4 | 解决紧容量吃满预留导致的 5.6–6.9× 压缩 WA（`sched-compare.md` §1.1/§5）及更低容量 `CapacityError`（附录 B），直接对标 HBFlex（1.04×）与 SPLASH（1.17×） | **强** |
| **P1** | 按实际计算/传输时长**平滑展开 prefill 写入时间线**（对齐 README §4），并按需保留 **ServeLoop 调度日志回放**（方案 B）覆盖紧容量抢占与 Fused chunked PD 对照 | #7, #11 | 修正单步突发写入简化，支持检验 HBFlex「Fused PD 吸收写回」主张及紧容量抢占重算（可用池 104/64/24 GiB 下 ServeLoop 达 34%–42% / 65.5% / 85.5%，`sched-compare.md` §1.1/附录 B） | **强** |
| **P2** | 补齐 **16–512 token 可配块级前缀缓存**选项（保留整组管理作对照） | #6 | 量化紧容量前缀命中率差异（`10.1% vs 8.3%`，`sched-compare.md` §5）与粗粒度重算放大（对标 HBFlex 1.58×） | **中** |
| **P2** | 增加 **轻量区域块重映射（RBT）对照模式**（研究问题 5）与 **只读权重读干扰寿命对照** | #1, #8 | 定量回答「规范 §4.6 静态映射相比 SPLASH 0.56 MB RBT 多付多少代价」，并与 FLINT（Fig. 14 权重 29 天磨损）直接对表 | **强** |

---

## 第四部分：五项实验建议对齐的条件

为使本仓库五项核心研究问题（README §1）的实验结果能直接与上述论文同口径横向比较，下表逐项给出文献主流条件与建议对齐锚点。

### 实验 1：HBF 读带宽够不够（与 HBM 的差距）

- **对标论文**：SPLASH（§6.2, Fig. 1/9/16）、Exploring HBF（§III–IV, Table I, Figs. 3–6）、FlashAccel（§VII-A–C）、SlipStream（§VI-A/C）、DASH（§VI-B/E）。
- **建议对齐条件**：
  - **模型**：① **Llama-3.1-8B**（保留作为单栈快速回归与我方已有基准）；② **Llama-3.1-70B**（对标 SPLASH Llama-3-70B-1M、SlipStream）；③ **Qwen3-235B-A22B**（MoE 事实标准——SPLASH、FlashAccel、FLINT、HBFlex、Potential Apps、DASH **6 篇共同评测**！）或 **DeepSeek-V3 671B（MLA）**（FlashAccel、FLINT、HBFlex、DASH 4 篇共同评测）。
  - **上下文长度**：**8K / 32K / 128K**（Exploring HBF 1.7K/5.9K/103.5K；FLINT 2K–128K），加测 **512K / 1M** 长上下文锚点（对齐 SPLASH、DASH 4K/1M）。
  - **批大小与 SLO**：扫描 **B = 1, 8, 32, 64**（或 128），并反解 **50 ms TPOT SLO**（FlashAccel、FLINT）与 **100 ms TPOT SLO**（SPLASH、Exploring HBF、FlashAccel）下的**最大可行 batch size 与单 GPU decode 吞吐（tok/s）**。
  - **器件与平台参数**：GPU 对齐 **B200**（180–192 GB / 8 TB/s HBM3e，SPLASH、FLINT 与本仓库一致；可选 H200 141 GB/4.8 TB/s 对标 FlashAccel）；HBF 扫描 **单栈（512 GiB）** 与 **8 栈/GPU（3–4 TB，8 TB/s 峰值，对齐 SPLASH/FLINT/Exploring HBF）**；$t_R$ 主锚点 **4.096 µs**（SPLASH/FlashAccel/HBFlex），同步扫 **2 µs**（FLINT / OCP 档位 2）与 **1 µs / 3 µs**（Exploring HBF / DASH）及 **0.384 TB/s 最低档位**（对齐 SPLASH Fig. 16b 与 Exploring HBF `CONV` 0.35 TB/s）。
  - **核心指标**：每层 HBF 读时延与有效带宽（TB/s，vs 峰值利用率）、TPOT（ms）及 GPU 等待占比、50/100 ms SLO 下最大 batch size 与每 GPU TPS、HBF/HBM 延迟比与 HBM 是否装得下。

### 实验 2：压缩与稀疏能把带宽提升多少

- **对标论文**：SPLASH（§6.2–6.4, Figs. 9/12–15；目前**唯一**定量评测稀疏注意力用于 HBF KV 的论文），辅以原生 MLA 模型对照（DeepSeek-V3：FlashAccel、HBFlex、DASH）。
- **建议对齐条件**：
  - **模型**：**Llama-3.1-8B**（对标 SPLASH 精度模型 Llama-3-8B-1M）、**Llama-3.1-70B**、**Qwen3-235B-A22B**，加 **DeepSeek-V3（MLA）** 作为架构原生压缩对照。
  - **上下文与批大小**：**32K / 128K / 512K / 1M**；固定 **B = 8 / 32 / 64** 及 100 ms TPOT 最大 BS。
  - **压缩与稀疏条件**：
    - 量化：`bf16`、`fp8`、`kivi4`、`kivi2`、`kivi2+think`；
    - 稀疏预算对齐 SPLASH 主评测 **5%** 与敏感性扫描 **1% / 5% / 10%**（Fig. 13），块大小显式对照 **16-token 块**（Quest/SPLASH/vLLM 默认）与 **128-token 块**（匹配 2-bit 压缩后整页，展示我方独有发现：16-token 块下压缩 × 稀疏在感测粒度上的负叠加冲突！）；
    - 元数据策略：对比 Quest 摘要放 HBF（每步全读）vs 质心摘要 3.125%（SPLASH §4.2）放 HBM/近闪存隐藏；
    - 布局对照：`layer_contiguous` vs `striped_contiguous`（SPLASH 头偏移+K/V 偏移）vs 加 **per-plane cap** 理想均衡下界（对标 SPLASH Fig. 15 消除 1.8×–9.2× 轮数膨胀）。
  - **核心指标**：HBF 读时间加速比、TPOT 加速比、有效读页数与读放大倍数（对齐 SPLASH Fig. 5b/14）、bank 读轮数与均衡损失 $R/R^*$（对齐 SPLASH Fig. 15 与 HBFlex read-wave amplification Fig. 17）。

### 实验 3：KV 直接存在 HBF 上的寿命

- **对标论文**：FlashAccel（§VII-D）、SPLASH（§6.6）、Exploring HBF（§IV, Fig. 7）、HBFlex（§3.3, §6.4, Fig. 19）、DASH（§VI-H）、FLINT（§6.2, Fig. 14 权重读干扰参照）。
- **建议对齐条件**：
  - **模型**：**Llama-3.1-8B**（128 KiB/tok）、**Qwen3-235B**（188 KB/tok 或 95 KB/tok 变体，对齐 FlashAccel/SPLASH/HBFlex）、**Llama-3.1-70B**（320 KiB/tok）或 **DeepSeek-V3 MLA**（70 KB/tok，对齐 FlashAccel/HBFlex）。
  - **负载与轨迹**：
    - 生产真实请求轨迹：**Mooncake FAST'25**（本仓库已接，对标 HBFlex 阿里百炼 4 条 trace）；
    - 短/中/长上下文三档对照：对齐 Exploring HBF（**1.7K/373、5.9K/499、103.5K/1.1K**）与 SPLASH（**10K / 128K / 512K / 1M**）及 DASH（**32K/128**）；
    - 强读干扰高复用负载：保留我方 `reasoning`（2K 输出）与 `agentic`（64 轮会话复用），外加**只读权重参照点**（50 tok/s，对标 FLINT Fig. 14）。
  - **器件参数与寿命口径**：
    - 容量口径显式分列：**单栈 512 GiB**（我方基准）、**1 TB/GPU**（HBFlex 54.8 TB/day 基准，或 DASH 扣除权重后 $C_{\text{KV}}\approx 207\,\text{GB}$ 紧空间）、**3–4 TB/GPU**（SPLASH 3 TB / Exploring HBF 3.6–4.1 TB）；
    - $N_{\text{PE}}$ 扫描 **$10^4$ / $10^5$（全文献 SLC 共识主锚点） / $10^6$（FlashAccel 10× 保留期放松）**（对标 FLINT 可延伸至 $10^7$）；
    - 目标质保期同时报告 **3 年**（Exploring HBF、SlipStream）与 **5 年**（FlashAccel、SPLASH、HBFlex）；
    - 读干扰阈值扫描 **$X \in \{10^5, 10^6, 10^7\}$**（以 **$10^6$** 对标 FLINT Table 2；同步报告关闭读干扰 `X=∞` 的纯写入寿命，以便与 FlashAccel/SPLASH/HBFlex/Exploring HBF/DASH 逐项对表！）；
    - 每块页数扫描 **192**（SPLASH/FlashAccel）、**256**（本仓库默认）、**512**（HBFlex）、**1,024**（FLINT）；保持期刷新 **24 h**（OCP 规范/SPLASH）与关闭对照。
  - **核心指标**：逻辑写入速率（GB/s 与 TB/day/GPU，拆分 prefill/decode/刷新）、总写放大 **WAF**（拆分 GC 搬移与末段碎片）、日均 P/E、3 年/5 年累计 P/E、到 $10^5$ P/E 寿命（天/年）、5 年写预算余量与最小驻留时间 $\tau_{\min}$（min）。

### 实验 4：压缩与稀疏带来的寿命提升

- **对标论文**：**全文献尚无系统定量实验**（SPLASH 稀疏不降写反增 3.125%；FlashAccel/HBFlex 仅提及 MLA 相对 GQA 降低原始写量，以及 HBFlex 靠寿命回收降 WAF 89.39%）。本项是本仓库填补文献空白的核心实验之一。
- **建议对齐条件**：
  - **模型与格式**：Llama-3.1-8B / 70B 上对比 `bf16`、`fp8`、`int4`、`kivi4`、`kivi2`、`kivi2+think`，并以 **DeepSeek-V3 MLA** 作为原生架构对照；叠加 **1% / 5% / 10% 稀疏选页**（特别观测稀疏选页对 **读干扰刷新写量** 的削减——如我方 R7 在 Mooncake 上已测得 10% 稀疏令 $X=10^5$ 刷新清零、日均 P/E 降 42.1%，而 SPLASH 自身未意识到稀疏注意力对读干扰寿命的 20×–100× 保护作用！）。
  - **负载口径**：必须**同时报告两种吞吐口径**——① **固定外部到达率/固定吞吐（开环，如 Mooncake 真实 trace）**：寿命延长接近字节压缩比（直观反映服务固定业务量时的芯片寿命）；② **固定并发满载（闭环，如 `long32k` B=8）**：如实揭示「压缩加速读 → 吞吐升 3.7× → 寿命按天仅增 44%，按每百万 token P/E 降 5.4×」的回弹效应（REPORT §2B 第 4 项）。
  - **器件参数**：同实验 3（主锚点 $N_{\text{PE}}=10^5$、$X \in \{10^5, 10^6, \infty\}$、5 年口径）。
  - **核心指标**：每百万 token P/E 降幅、固定到达率下寿命延长倍数、满载闭环下吞吐与寿命（天/年）双维帕累托曲线、读干扰刷新/KV 写入比降幅。

### 实验 5：现有 KV 系统与 HBF 的冲突

- **对标论文**：HBFlex（§3, Figs. 5–10, 17–19）、SPLASH（§4–5, Figs. 5–6, 14–15）、FlashAccel（§III-B–C, §V-B）、FLINT（§3.2, §6.2, Fig. 13）、Exploring HBF（§IV, Fig. 5）、DASH（§V-B, §VI-F, Fig. 12）。
- **建议对齐条件**（覆盖五大冲突子项）：
  1. **vLLM 分页布局与 §5.4.1 写序/并行度冲突**：对照 `vllm_interleaved`/`vllm_pool`（含 `shuffled` 碎片）vs `striped_contiguous` + `packed`/`dedicated`；报告写序违规次数、读并行度 $\kappa$（对标 HBFlex 5.97×→2.25× read-wave 放大与 FlashAccel $L_{\max}/\bar{L}=1.52$）以及读时延惩罚倍数。
  2. **写/擦/刷新对读的干扰**：器件参数覆盖 $t_{\text{PROG}} \in \{50, 75, 100, 350\}\,\mu\text{s}$（FLINT/FlashAccel/SPLASH/pSLC）、$t_{\text{BERS}} \in \{1, 3, 10\}\,\text{ms}$（SPLASH/FLINT/TLC）；写入情景覆盖 decode 写、prefill 写（0.8–2.6 GB/s）、读干扰刷新（$X=10^5/10^6$）；模式对照 `fifo` / `gaps`（`read_first`）/ `suspend` / `random`（就地不协调刷新，对标 FLINT 20× 减速），并**双口径报告 `block_unit=die`（保守端，依据规范 §11.5）与 `block_unit=bank`（plane 级乐观端，对标全文献）**。
  3. **前缀缓存粒度冲突**：在 Mooncake 生产 trace（含 300 s TTL）上对比 **整组前缀**（SPLASH 路线）vs **16/512-token 块级前缀**（vLLM / HBFlex 路线），报告前缀命中率、重算放大（对标 HBFlex 1.58×）与 $X=10^5$ 读干扰热点刷新比。
  4. **回收段粒度、准入预留与 GC 写放大冲突**：在充足容量（512 GiB）与紧容量（对齐可用池，避免吃满预留）下对比 **1 GiB superblock** vs **64 MiB（channel）/ 16 MiB（die）** vs **单请求独占（`dedicated`）** vs **寿命分桶 + 延迟回收**，并对比规范 §4.6 静态映射 vs 轻量 RBT 重映射（SPLASH §5.2），报告 WAF（对标 HBFlex 11.98×–30× → 1.04× 与 SPLASH 1.02–1.85×）。
  5. **在线调度冲突（简化调度 vs vLLM 分块 prefill + 抢占）**：在 Mooncake 上按多负载档位（`0.50× / 0.75× / 1.00×`）与可用池档位（`496 / 104 / 64 / 24 GiB`）对比固定槽位 FCFS vs ServeLoop（chunked prefill 2,048 tok + 8,192 tok 预算 + 抢占重算 vs HBF 冷换出），并对比 PD 分离 vs Fused chunked PD（检验 HBFlex 写窗口吸收），报告批大小分布、抢占重算占比、E2E/TPOT 尾延迟及同窗平均 P/E。
