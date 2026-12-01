# 现有 KV cache 直接放入 HBF 的冲突实验

本组对照采用 Llama 3.1 405B BF16，TP8 的单 GPU 切片，共 126 层、每个请求在本卡 1 个 KV head、head dimension 128。每 GPU 4 个 HBF stack，采用 `ocp-16x64`，每栈 16 die、1,024 plane、512 GiB 原始容量。每页 4 KiB，每个擦除块 256 页，`tR` 4.096 µs、`tPROG` 100 µs、`tBERS` 1 ms。UCIe Grade 2，单栈 NAND 通道有效上限 1,024 GB/s。读实验每批最多 8,192 个跨四栈页请求，读完成后再提交下一批。设备实验只提取 KV 的读写切片，GPU 算子、模型权重、跨卡通信和线上排队另见性能主实验。 [Meta 模型报告](https://arxiv.org/html/2407.21783) · [HBFSim 仓库](https://github.com/FlashLabAE/HBFSim)

| 对照 | 论文方法 | 本地测量 |
| --- | --- | --- |
| 稀疏读放大 | SPLASH Fig. 14 对同一 token 预算比较页内布置 | 固定约 5% token 预算，比较随机离散 token 和页对齐访问的实际介质页数，再对已知页地址重放 |
| plane 并行冲突 | SPLASH Fig. 15 扫布局和每 plane 配额，HBFlex Fig. 17 比较实际读波与理想读波 | 比较仓库的 vLLM 风格地址映射、按层连续布局和条带布局，再做同页集调度和 plane 配额对照 |
| 写入阻塞 | HBFlex Fig. 18 记录即时刷写和延后刷写造成的读阻塞 | 同一组 decode 并行物理页读上混入程序或擦除操作，扫冲突 die 数和相对发起时刻 |
| 追加和回收 | SPLASH §5.4 在 HBM 聚合并写一次，块按请求管理 | 验证原地更新和提前回收的合法性，对比逐 token 写新快照与 HBM 合成整页后的实际 program 次数 |

[SPLASH v3 §4–6](https://arxiv.org/html/2609.23816v3) · [HBFlex §6.4](https://arxiv.org/html/2609.18675)

## 1. 页大小和布局

每个 BF16 K 或 V 向量为 256 B，每个 NAND 页包含一个 head 的 16 个 K 或 V 向量。离散随机 token 和页对齐实验保留相同数量的 token，两种选择的位置不同。两组都保留原有完整 KV cache，OCP 64 B 对齐的 host burst 只传实际需要的行，NAND 仍感测并传送完整 4 KiB 页。随机选择来自三个种子的合成数据，未运行真实注意力打分和精度验证。

以下为 128K、B8、种子 97428。读轮数比为完整 126 层逐子批的最忙 plane 页数之和除以理想均衡时所需轮数。HBFSim 时间为第 0、63、125 层样本的每层均值。

| KV 读取 | 地址布局 | 介质读取页占 dense 比例 | 读轮数比 | HBFSim µs/层 | 介质 GB/s/stack | 有用 GB/s/stack |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 全量 | vLLM 风格 | 100% | 2.00× | 337.02 | 398.25 | 398.25 |
| 全量 | 按层连续 | 100% | 1.00× | 206.28 | 650.65 | 650.65 |
| 全量 | 条带 | 100% | 1.00× | 206.28 | 650.65 | 650.65 |
| 离散 4.993% token | vLLM 风格 | 55.93% | 3.83× | 292.35 | 257.10 | 22.92 |
| 离散 4.993% token | 条带 | 55.93% | 2.00× | 159.21 | 472.11 | 42.09 |
| 4.993% token 页对齐 | vLLM 风格 | 4.993% | 4.96× | 40.53 | 165.35 | 165.35 |
| 4.993% token 页对齐 | 条带 | 4.993% | 3.73× | 32.62 | 205.44 | 205.44 |

- 相同 dense 页量下，仓库的 `vllm_interleaved` 在这套地址和 TP8 几何中平均只用到 2,048/4,096 个 plane，按层连续和条带都能用齐。128K/B8 的每栈带宽从 398 升至 651 GB/s，提升约 63%。完整 KV 占用 63.00 GiB/卡，条带的间隔再占 0.49 GiB。64K 和 128K、B8 和 B16 的四组 dense 对照中，vLLM 风格 HBFSim 样本都约为按层连续时间的 1.63 倍。这是仓库对 vLLM 风格块表的合成 LPA 排列。真实 vLLM 的 block table、GPU backend 布局和未来 HBF 地址映射有各自的实现。 [vLLM KV cache 管理](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [仓库布局代码](../../../hbf/frontend/kv/layouts.py)
- 条带布局下保留约 5% 的离散 token，NAND 仍读 55.87%–55.94% 的密集 KV 页，实际感测字节约为有用数据的 11.2 倍。128K/B8 的另外两个种子也给出 159.3 µs/层，而把同预算安排为整页访问后是 32.6–33.8 µs/层。页对齐时物理带宽利用率偏低，应用更少的实际介质页完成同样规模的有用请求，读时间仍下降。这个趋势对应 SPLASH Fig. 14 的页粒度效应。 [SPLASH v3 §6.4](https://arxiv.org/html/2609.23816v3#S6.SS4)
- 同一组 128K/B16 条带页对齐地址，只改变读取顺序，让各个 plane 轮转进入子批，全部 126 层的读轮数比从 3.71× 降至 2.98×，样本 HBFSim 每层时间从 63.72 µs 降至 51.56 µs。128K/B8 该读集恰好只占一个子批，重排时读轮数依然是 3.73×，所以收益依赖能否跨子批重新分配任务。该对照保留相同的逻辑页及 plane 分布，各试验使用独立物理块，避免读缓存污染。 [带宽、布局及读轮数完整 CSV](results-read/summary.csv) · [126 层逐层统计](results-read/layer-rounds.csv) · [HBFSim 采样子批日志](results-read/event-subbatches.csv)

### 128K、B8 的 126 层完整事件回放

固定条带布局、每层每 head 的 4.993% token 预算。每个测点的完整 KV 仍占 63.49 GiB/卡。最后一组在候选中成对选择 K 和 V，每个物理 plane 最多读 2 页。这个合成对照允许更换入选 token，量化满足配额时设备性能的潜力。

| 各层读取方式 | 126 层实际读介质页 | 126 层实际/理想读轮数 | HBFSim KV 读取合计 | 单栈有用带宽 |
| --- | ---: | ---: | ---: | ---: |
| 离散 token | 9,236,660 | 4,537/2,269 | 20.071 ms | 42.07 GB/s |
| 随机页对齐 | 824,544 | 941/252 | 3.995 ms | 211.35 GB/s |
| 页对齐和每 plane 2 页上限 | 824,544 | 252/252 | 1.566 ms | 539.12 GB/s |

同样的介质页数下加入每 plane 配额，设备读时延又下降 2.55 倍。SPLASH Fig. 15 使用实际注意力候选分数和该论文的地址布局，本地是同机制的合成对照。这组数字只覆盖 HBF 读事件，本组前端选择计算和模型精度未测，带权重的系统 TPOT 见性能主实验。 [126 层事件结果](results-read-full/summary.csv) · [逐子批计时](results-read-full/event-subbatches.csv) · [SPLASH v3 §6.4](https://arxiv.org/html/2609.23816v3#S6.SS4)

## 2. 追加、擦除块与写合并

仓库的 trace validator 拒绝重写活的第 0/1 页、跳过待编程页、仅释放第 0 页但仍有其他活页时回收整个块。完整释放后回收及顺序追加下一个空页都通过。现有 token-to-page 前端也会拒绝把单个 BF16 token 当成一次原始的部分页预填写。这些行为对应 OCP HBF v0.7.0 §5.4.1 和 §11.5.2.6。 [本地规范](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/) · [校验日志](results-append/validator.json)

HBFSim 写入对照在 B8、126 层、每请求续写 96 token 的同一请求规模进行。逐 token 方案每收到一个 token 就重新编程一个全新的页版本，旧版本的回收移出本实验。暂存方案将未满尾页留在 HBM，只编程已经装满或在本次结束时需要持久化的页。下表是每 GPU 的程序计数和未满尾页的 HBM payload 上界。实际页数和活跃请求进度、结束时是否持久化尾页相关。

| 格式 | 单页 token 数 | 一个装满的逻辑页需 program 次数，逐 token→暂存 | 本次总 program 页，逐 token→暂存 | 暂存上界 |
| --- | ---: | ---: | ---: | ---: |
| BF16 K 或 V | 16 | 16→1 | 193,536→12,096 | 7.383 MiB |
| FP8 K 或 V | 32 | 32→1 | 193,536→6,048 | 7.629 MiB |
| fused INT4 K+V+量化参数 | 30 | 30→1 | 96,768→4,032 | 3.791 MiB |

96 token 使 fused INT4 每个数据流在三个满页后再写一个 6-token 尾页，这次程序页减少 24 倍，满页长流的比较是 30 倍。在逐 token 新页方案下，BF16 和 FP8 每次都占用同样数量的 4 KiB 页，所以其物理写入量一样。新块预擦除、有效页复制、重建快照可能需要的旧页读取、长期磨损和真实 GPU 缓冲不计入此对照。 [程序计数](results-append/summary.csv) · [逐批写入记录](results-append/program-steps.csv)

## 3. 写和擦除占住 plane 或 die

从 128K/B8 dense 的一个 KV 层取 8,192 个连续读取页，四栈 4,096 个 plane 各读两页。向部分 die 的另一个块发出一页写入，再扫读取发起相对于 program 的时间。每组都验证实际物理读页、program 页和擦除块计数，read-buffer hit 为 0。下表采用 16/64 个 die 的 program 比读取早 1 µs，或 64/64 个 die 的 program 比读晚 25 µs。时间按 HBFSim 每个 R 请求的完成减发出时刻统计，整读波以最慢 R 为准。

| 事件和阻塞假设 | 读 p50 | p95 | p99 | 最慢页 |
| --- | ---: | ---: | ---: | ---: |
| 无写入 | 8.81 µs | 12.49 µs | 12.82 µs | 12.89 µs |
| program，仅同 plane 阻塞 | 8.84 µs | 12.51 µs | 12.84 µs | 108.45 µs |
| program，同 die 阻塞 | 10.18 µs | 110.87 µs | 112.16 µs | 112.48 µs |
| 擦除再 program，仅同 plane 阻塞 | 8.84 µs | 12.51 µs | 12.84 µs | 1,108.41 µs |
| 擦除再 program，同 die 阻塞 | 10.18 µs | 1,110.83 µs | 1,112.12 µs | 1,112.44 µs |
| 读取提前 25 µs，64 个同 die 写入或擦除 | 8.81 µs | 12.49 µs | 12.82 µs | 12.89 µs |

同 die 阻塞时，16 个写入 die 覆盖 25% 的读页。在仅同 plane 阻塞的模型里，超过两倍无写读波完成时间的读页约为 0.39%，但完整读波仍等最后一页。该结果是固定抵达相位和无 suspend 的 HBFSim 配置下的设备级干扰幅度。它能解释为什么平均写入速率较小仍可能出现长读尾时延。真实发生频次取决于读写到达、controller 调度、program/erase suspend 与回收工作负载。 [44 组读写冲突](results-write/summary.csv) · [HBFSim die-blocking 补丁](../../../hbf/patches/hbfsim/0001-die-blocking.patch)

## 复跑

用仓库现有虚拟环境和 pinned HBFSim 构建运行，输出目录需为新目录。源脚本用仓库的 LPA 布局和 OCP 物理映射，读时间直接取 HBFSim 事务完成时钟。合成高速页生成器在六个组合上逐 LPA、逐字节和仓库标准 token→page 实现核对。每个读取组合用不同的物理块区间，避免跨试验读缓存命中。

```sh
export HBF_REPO="$(git rev-parse --show-toplevel)"
cd "$HBF_REPO/evidence/hbf-experiments-2026-12-01/kv-study-conflicts"
export PYTHONPATH="$HBF_REPO"
export OPENBLAS_NUM_THREADS=1
timeout 600s "$HBF_REPO/.venv/bin/python" read_experiment.py repeat-read --extra-seeds
timeout 300s "$HBF_REPO/.venv/bin/python" read_experiment.py repeat-read-full --focus
timeout 240s "$HBF_REPO/.venv/bin/python" write_experiment.py repeat-write
timeout 240s "$HBF_REPO/.venv/bin/python" append_experiment.py repeat-append
```

重算检查覆盖 48 个读采样对照、3 个全层事件对照、44 个混写对照和 6 个追加方案。通过逐层或逐事务数据核对 19,925,232 页读和 506,016 页程序。仓库内与顺序写和回收、die 封锁及 read-first 有关的三项测试通过。 [汇总核对](verified.log) · [测试日志](pytest.log)
