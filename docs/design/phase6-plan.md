# 第 6 阶段计划：后端分工调整与 HBFSim 后端（R15–R17）

> 执行者：本地 agent。审查：云端 agent。
> 起点：在 `refactor/modular` 上取回 master 和本文件（具体命令见交给本地 agent 的提示词）。
> 依据：2026-11-30 与用户的讨论（代码审查合并之后），以及 OCP HBF v0.7.0 的相关条文（页码为 PDF 页脚印的页码）。
> 本阶段只做“最简单能用”的版本；更完整的做法写在第三节，以后迭代时再做。

## 一、已经定下的决定

| 主题 | 决定 |
|---|---|
| 后端分工 | **rounds 是主力**，所有参数扫描都用它。**HBFSim 是读路径的首选事件级计时核对**（单 stack 和多 stack），因为它原生建模 base die 的 TSV/SRAM、ECC、64 B 突发和多 stack，内存约 0.4 GB，比 MQSim 快约 5–15 倍。**MQSim 保留为保守端对照**，并继续承担它独有的两件事：设备实际执行的每块 `(R, W, E)` 计数（`T-HBFW4`）和设备内读优先调度（`write_order=read_first`）。HBFSim 的读优先只是主机侧在子批内重排，越不过已经排队的写，所以写路径（读优先、写读干扰）的事件级核对仍用 MQSim。三者的差距作为误差带报告。这条替代 [phase5-plan.md](phase5-plan.md) 第一节“HBFSim 的角色”和 PLAN.md 第四节的旧分工 |
| ONFI 半双工 | MQSim 按 ONFI 建模：命令、地址和数据共用一组窄总线，轮流使用（每条命令约 290 ns，加读忙查询和总线争用）。HBFSim 把命令和数据建成独立流水。规范只规定**主机到 base die** 是全双工 UCIe 总线（§4，第 15 页；§4.3，第 17 页）；**base die 到 core die** 只说经 TSV 连接，由 base die 控制器负责 NAND 命令管理和数据传输调度（§4.3–§4.4，第 18–19 页），没有规定半双工还是全双工、命令占多久。所以两者都是规范留白处的建模假设：MQSim 偏保守，HBFSim 偏乐观，rounds 在中间（稠密 128K：MQSim 1.32 ms、rounds 1.26 ms、HBFSim 1.20 ms） |
| 规范对读调度的要求 | 同一 bank 内读出严格按序；缓存未命中时等该 bank 上一次读完才开始读出；每 bank 至少两页缓存（§5.3.1，第 57 页）；普通读由 base die 攒起来统一调度（§5.3.2，第 57 页）。没有规定读和写谁优先，也没有编程/擦除挂起。三个后端都遵守前三条 |
| 刷新归谁管 | base die 维护每块页读计数，供主机判断刷新（§4.4，第 19 页）；读满 X 次由主机发起刷新，按原地址重放整块写入（§11.5，第 118 页；§5.7，第 62–63 页）。所以刷新决策属于主机侧（我们的前端和寿命模拟器），设备模拟器只需要能执行和计时刷新产生的读写 |
| HBFSim 的两个不足 | ① 没有每块读计数；② 写调度只有 FIFO。本阶段各用最简单的办法补上（R15.3、R16.4），完整做法见第三节 |
| 转换器 | HBFSim 转换器改成按列存储、发送时逐个子批拼文本（R15）。发给 HBFSim 的文本必须逐字节不变，用每批文本的 SHA 摘要验证。逐页对象 `.requests` 和逐页文本轨迹 `replay.trace` 保留 |
| 不做 | 给 HBFSim 补读干扰刷新的内部逻辑（刷新是主机的事，见上）；HBFSim 承担多天寿命模拟（仍由段级寿命模拟器做） |
| 实验参数 | SLO、context 档位、模型、装法列表、几何 × tR 范围由用户在做实验时再定（[handoff.md](../handoff.md) 8.4 节）。本阶段不跑大实验 |

## 二、里程碑

顺序：R15 → R16 → R17。每个里程碑完成后推送 `refactor/modular`。何时停下等审查沿用 [phase5-plan.md](phase5-plan.md) 第五节。

### R15 HBFSim 转换器按列存储，加每块计数

1. **按列存储。** `ConvertedBatch` 改为保存 numpy 列（`lpa`、`op`、`addr`、`bytes`、`cls`、`useful_bytes`、`burst_bytes`、`burst_runs`），不再为每页建 `ConvertedRequest`。`convert_trace` 和 `batches_to_converted` 直接生成列，子批按首次出现的顺序分组（和现在一致）。
2. **兼容接口。** 保留 `ConvertedBatch.requests`：访问时按列临时生成和现在完全相同的 `ConvertedRequest` 元组，现有测试和 `scripts/r9_hbfsim_compare.py` 不用改。`write_replay_trace` 改为按列写，格式不变。
3. **每块计数（不足 ①）。** raw-physical 模式下物理位置由我们决定，所以直接从转换后的列用 `np.bincount` 按物理块统计读和编程次数，写成运行目录里的 `block_counts.csv`（列：`stack, channel, die, plane, block, reads, programs`），总数写进 `statistics.json`。擦除次数用 HBFSim 自带的 wear snapshot：总数已有（`wear_erases`）；如果能从 HBFSim 源码确认 `block_erase_counts` 的下标顺序，再加每块的 `erases` 列，确认不了就只报总数并在 REPORT 里说明。
4. **发送路径。** `simulate_batches` 逐个子批从列拼 TX 文本，发完即丢；`has_writes`、写入前的 zone 重置检查、每子批读写页数改为对整列计算。
5. **验收：**
   - 改之前先记录每批发给 HBFSim 的文本摘要（`run_batch` 里已有 `_digest(body)`，可以写个临时脚本包一层记录 `(batch_id, digest)`）。覆盖：`tests/test_hbfsim.py` 和 `tests/test_multistack.py` 里跑 HBFSim 的用例、R9 的 15 点（[evidence/r9-phase2a-3way.csv](../../evidence/r9-phase2a-3way.csv)）、10 点写入干扰（[evidence/r9-write-interference-3way.csv](../../evidence/r9-write-interference-3way.csv)）。改之后逐批摘要完全相同；运行目录的 `batches.csv`、`layers.csv`、`steps.csv`、`meta.json`、`statistics.json`（除 `wall_seconds` 和新增的计数字段）逐字节相同。
   - 每块计数：用一条小的读写混合轨迹，同时跑 MQSim（`--hbf-write`，导出 `T-HBFW4` 的 `block_counts.csv`）和 HBFSim，两边坐标都由 `hbf/device/address.py` 从 LPA 推出后对齐，每块读次数和编程次数逐块相同。
   - 内存和时间：在约 300 万页的只读轨迹上记录改前、改后转换加发送的峰值内存和耗时；再在约 1,200 万页（拐点附近一个点的规模）上只跑改后版本，记录同样两项。写进 REPORT。

### R16 `hbf run` / `hbf check` 接入 HBFSim

1. **后端选择。** `hbf run` 和 `hbf check` 加 `--backend {rounds,mqsim,hbfsim}`，配置键 `[backend] name`。`--analysis-only` 保留为 `--backend rounds` 的别名。不给 `--backend` 时行为和现在完全一样（`hbf run` 不加 `--analysis-only` 时跑 MQSim，`hbf check` 跑 MQSim）。`hbf sweep` 本阶段不改，仍只跑 rounds。
2. **接法。** 选 `hbfsim` 时，`pipeline` 直接把地址轨迹交给 R15 的按列转换器（不经过 MQSim 的 `batches_from_trace`，避免逐页建 `Request` 对象），调用 `simulate_batches`；`report.md` 加“## HBFSim”一节，格式和 MQSim 那节对应（步、读页数、HBFSim ns、rounds 估算 ns、理想 ns）。`summarize_check` 改为按后端读对应的计时列（`mqsim_ns` 或 `hbfsim_ns`），`check.json` 里 MQSim 的键名保持不变。
3. **HBFSim 的默认设置。** 按 die 阻塞默认打开（`0001-die-blocking` 补丁，对应规范 §11.5 的保守端，也和 MQSim、M5 默认 `block_unit=die` 一致），可以用开关关掉；`match_core_bw` 和读字节口径沿用 R9 的 `matched` 设置。
4. **主机侧读优先（不足 ②）。** `--write-order read_first` 在 HBFSim 后端下的含义：每个子批内把读排在写前面再发送（稳定排序，读之间、写之间的相对顺序不变）。如果某个子批里有读命中同一子批中排在它前面的写入页（先写后读），这个子批保持原顺序，并在 `statistics.json` 里计数 `read_first_fallback_batches`。不给或给 `fifo` 时保持 HBFSim 原生 FIFO。先在 HBFSim 源码里确认同一批内 `issue_ns` 相同的事务按行顺序入队，否则这个做法不成立，需要停下来汇报。
5. **拒绝不适用的选项。** 选 `hbfsim` 时，只对 MQSim 有意义的选项要报错并写明原因，而不是悄悄忽略。至少包括 `--cache-read`、`--read-plane-ns`、`--coalesce-ns`、`--plane-rule`、`--hbf-write`（HBFSim 原生支持写）、ONFI 覆盖参数；其余以 `hbf/backends/mqsim/run.py` 和 device XML 实际用到的为准。HBFSim 几何映射不了的拓扑也要报清楚的错。
6. **验收：**
   - `hbf check --backend hbfsim` 跑 R9 的 15 点，HBFSim 每步时间和 [evidence/r9-phase2a-3way.csv](../../evidence/r9-phase2a-3way.csv) 的“HBFSim 1-stack 匹配”列一致（这些点只读，按 die 阻塞开关不影响）；不一致要查明原因。
   - 一个 `--gpu b200 --stacks 4` 的点能跑通。
   - 10 点写入干扰：HBFSim `fifo` / `read_first` 与 MQSim `fifo` / `read_first` 并列成表写进 REPORT，不设误差目标，解释差别。
   - 默认配置下 rounds 和 MQSim 的输出逐字节不变。
   - 测试：拒绝选项、读优先的排序和回退逻辑不需要 HBFSim 二进制；需要二进制的测试在没编译 HBFSim 时跳过（和现有测试一致）。

### R17 文档和拐点汇总脚本

1. **文档：**
   - PLAN.md：第二节模块表里 MQSim、HBFSim 两行，第四节“默认行为与多后端原则”里的后端分工，按本文第一节改。
   - 措辞：PLAN.md 开头和第 5 阶段一行、handoff.md 开头的“R10–R14 代码已全部完成”改为“第 5 阶段计划内的功能已实现并通过审查；实验方案定下来后按需补代码”。README.md 开头的“当前状态”同步更新。
   - README.md：后端一节写清三个后端的用途和差异、`--backend` 的用法、HBFSim 的编译（`scripts/hbfsim_build.sh`）。
   - handoff.md：5.9 节 HBFSim 的角色；2.1 节分支表（`claude/code-cleanup` 和 `claude/code-cleanup-fixes` 已于 11-30 合进 master；三个旧分支和 `claude/hbf-kv-terms` 已删除）。
   - REPORT.md：新增“R15–R16 HBFSim 后端”一节，放 R15、R16 的验收结果。
2. **拐点汇总脚本** `scripts/knee_summary.py`：读 `hbf sweep` 的输出目录，按除批大小以外的所有变化参数分组，SLO 作为必填参数（毫秒）。每组输出：
   - 拐点批大小 B*（`tpot_hbf_est_ns` 不超过 SLO 的最大批；全部满足或全部不满足时注明，不外推）；
   - B* 时的 TPOT、吞吐（tokens/s）；
   - B* 时的 KV 占用，以及它占 HBF 总容量（stack 数 × 每 stack 容量）的比例，即容量利用率；
   - B* 时的 HBF 带宽利用率（每步 HBF 读字节 ÷ (TPOT × HBF 总带宽)）。

   用一份手写的小 `summary.csv` 做单元测试，再用一个两三个点的小网格实际跑通一次。只做工具，不跑正式实验。

## 三、以后的版本（本阶段不做）

| 方向 | 做法 | 什么时候做 |
|---|---|---|
| HBFSim 写调度按 `gaps` | 按读的空闲间隙给写分配 `issue_ns`，与 M5 默认 `gaps`（主机把编程和擦除放进读的空闲间隙）一致，让 HBFSim 能核对默认写干扰口径 | 做第 3、4 项（寿命、写读干扰）时 |
| 刷新流量注入 HBFSim | 寿命模拟器输出刷新决策（哪个块、什么时候），转成读加写事务插进 HBFSim 轨迹，由 HBFSim 计时。规范要求主机穿插刷新时，刷新和读不能同时发往同一 die（§11.5，第 118 页），按 die 阻塞已经覆盖 | 同上 |
| 用每块读计数触发刷新 | 在 HBFSim 运行中按 R15 的计数到达 X 时生成刷新事务（主机逻辑），与寿命模拟器的刷新周期对照 | 同上 |
| HBFSim 设备内读优先 | 给 HBFSim 打第三个补丁，让调度器读优先。只有要核对设备内读优先时才需要 | 需要时 |
| HBM 流量经 HBFSim | 转换器传 `target=HBM` 的事务（权重、激活、放在 HBM 的 KV）和事务依赖 `deps`；`deps` 是变长字段，按列存储时另做编码（偏移加取值两个数组），或这类小规模轨迹继续走对象。对应 PLAN 的 T-MS1 | 需要事件级 HBM 计时时 |
| `hbf check` 默认后端改成 HBFSim；sweep 支持事件级后端 | 一行默认值改动，加 sweep 的后端键和汇总列。注意 HBFSim 路径现在把整条地址轨迹读进内存（约 190 B/页，840 万页约 1.6 GB），第 1 项网格的大点（上亿页）放不下，要先改成逐层生成、转换、发送 | HBFSim 后端用过一轮、确认稳定后 |
| MQSim 写入运行的子批重叠检查 | 开 `--hbf-write` 时 `hbf/backends/mqsim/run.py` 不再检查子批时间重叠（`allow_overlap = overlap or hbf_write`）。若某个写子批超过 `interval_ns`（默认 100 ms），下一批的读到达时写还在排队，设备内读优先可能让读越过同一页的写；MQSim 不模拟数据，不会报错。做法：出现重叠时检查重叠部分有没有同页先写后读，有就报错，并在 `statistics.json` 记重叠子批数。目前的实验碰不到 | 用 MQSim 跑写入耗时长的子批（例如大 tBERS、大量擦除）之前 |
| 升级 HBFSim 版本 | 升级前后用逐批摘要和 R9 的 15 点核对协议和结果 | 上游有需要的修复时 |
| 全 HBM 基线的开环模拟 | 事件模拟改用 HBM 计时，准入受 HBM 剩余容量限制 | 用户定为以后再做 |
| 拐点自动扫描 | 在拐点附近自动加密批大小或到达率 | 手动扫描不够用时 |
| 容量构成统计 | 寿命模型统计活跃 / 空闲缓存 / 空闲三部分容量 | 用真实负载跑寿命模拟时 |
