# 第 5 阶段计划（R10–R14）

> 执行者：本地 agent。审查：云端 agent，每个里程碑完成后审查一次。
> 起点：在 `refactor/modular` 上执行 `git merge --ff-only origin/master`（2026-11-29 起 master 是主线；此前用的是 `origin/claude/hbf-kv-terms`），取回本文件、新 README 和 [docs/research/aiconfigurator.md](../research/aiconfigurator.md)。
> 本阶段不包括调研报告 `docs/research/literature.md` 的修改：那份文档由另一个 agent 在分支 `research/hbf-literature` 上修正，本地 agent 不要改它。
> 依据：调度对比 [sched-compare.md](sched-compare.md) 的修订版、文献调研（分支 `research/hbf-literature`）、[aiconfigurator.md](../research/aiconfigurator.md)，以及 2026-11-29 与用户的讨论。

## 一、已经定下的决定

| 主题 | 决定 |
|---|---|
| 调度 | 保持现有简化调度。依据：拐点以下（≤ 0.75× 负载）且容量充足时，它与 ServeLoop 一致。方案 A（把分块 prefill 和抢占做进核心）、方案 B（导入 ServeLoop 的调度日志）都暂不做；以后要研究饱和或抢占时走方案 B，基础是 `scripts/sched_compare.py` 里已校准的 `HbfWearReplayer` |
| 多 stack | 加入 stack 维度，对比“每请求一个 stack”和“请求跨 stack 条带”两种放置，并模拟负载不均和每 stack 链路带宽上限（解析式）。HBM–HBF 动态分层以后需要时再做 |
| HBFSim 的角色 | （11-30 起由 [phase6-plan.md](phase6-plan.md) 第一节的后端分工替代：HBFSim 为读路径的首选事件级计时核对，写路径核对仍用 MQSim。）交叉核对后端。R10 打补丁放宽它的单 stack 几何限制后，用它核对多 stack。多 stack 的主力是 rounds 和我们的寿命模型，MQSim 做小规模核对。PLAN.md 里“HBFSim 承接多 stack，已定案”的说法按此修改 |
| 几何 | 规范自身不一致：表 3（第 16 页）和 §4.3（第 18 页）推出每 stack 256 个 bank，§4.6 和图 4（第 23 页，标注“for example”）推出 1,024 个。9 篇论文都用每 stack 16 个 die、每 die 25–96 个 plane（共 512–1,024 个 plane），没有用 256 的。决定：不加 256 bank 预设；扫描每 stack 的 plane 总数（512 / 1,024）、每 die 的 bank 数（16 / 64）和 tR |
| 阻塞方式 | 按 die 阻塞（依据规范 §11.5 第 118 页：主机穿插刷新时，“shall ensure that refresh commands and read commands are not issued to the same die at the same time”）和按 plane 阻塞（与论文一致）两种都报告，分别作为保守端和乐观端 |
| GPU 计时 | 接入 AIConfigurator 的实测算子表：直接读表，自己插值，不依赖它的 Python 包。roofline 保留为默认和后备。KV 在 HBF 时，decode 注意力不查表 |
| 前缀 | 改为按块管理，块大小可配（16–512 token），保留按整组管理作对照；明确完成请求的 KV 保留哪些 |
| HBF 的装法与权重 | 现有结果隐含的是“加装”：HBM 保持 B200 完整的 8 个 stack（约 180 GB、8 TB/s），HBF 另外挂上。论文里还有“替换”（拿一部分 HBM 位置换成 HBF，如 1 HBM + 7 HBF）和“全 HBF”（0 HBM）。替换后 HBM 的容量和带宽一起下降，70B 的权重会放不进 HBM，只能放到 HBF 上，和 KV 抢带宽，还会带来权重块的读干扰刷新。模拟器要支持这几种装法和“权重放 HBF”（R13.5、R14）；具体比哪几种配置，等讨论实验时再定 |
| 第 1 项的指标 | 每步读时延随批大小和上下文的变化；TPOT 目标内的有效容量利用率；满足 SLO 时的拐点位置。不在拐点以上取延迟数值 |
| 精度 | 不评测压缩和稀疏对精度的影响，引用原论文（KIVI、Quest 等） |

## 二、里程碑

顺序：**R10 → R11 → R12（先做 R12.0 精简和去重）→ R14；R13 与 R11、R12 并行（主要改 `ext/system`）；R14 在 R12、R13 之后**。每个里程碑完成后都推送；是否停下来等云端审查，按第五节的“何时停下”判断。代码部分全部完成后，再与用户讨论五项实验怎么跑（见第三节），本阶段不写实验方案、不跑大实验。

### R10 基础

1. **修 `ops.py:73` 的 prefill 计时。** 前缀或会话命中时，实际计算的是位置 a 到 S 的 token（a 是已缓存长度，S 是总上下文），因果平均速率应按 `resolve_prefill_tok_s(model, gpu, a + S)` 取，现在用的是 `S`。第 227 行是整段 prompt（a = 0），不用改。加测试：分块计算和整段计算的总时长相等（参照 `sched_compare.py` 里的 `verify_prefill_chunk_invariance`）。这是有意改变行为：同置 prefill 加前缀的场景输出会变，必要时重新生成黄金文件。
2. **两种阻塞方式都报告。** `interference.py` 已有 `block_unit="die" | "bank"`。要做的是：
   - 写读干扰相关的结果和 CLI 输出同时给出两种口径；
   - MQSim 里按 bank 独立调度的设置（“chip 当 plane”）作为按 plane 阻塞的对照；
   - HBFSim 用默认（按 plane）和打补丁后（按 die）两种跑；
   - 尾延迟指标 `max_step_extra_ns` 和均值一起报告。
3. **几何改为可配置。** 去掉写死的几何常数，约 15 个文件、50 处：`device/address.py`、`frontend/kv/placement.py`、`lifetime/{clock,interference,report,cli,geometry}.py`、`ext/kv_terms/kvspec.py`、`backends/hbfsim/convert.py` 等。新增预设：
   - `ocp`：现有默认，16 个 host 通道 × 4 die × 16 bank = 1,024 bank，保持不变；
   - `ocp-16x64`：16 die × 64 bank = 1,024 bank，每 die 64 个 bank，与 SPLASH 的分组一致；
   - `ocp-16x32`：16 die × 32 bank = 512 bank，与 FLINT、HBFlex 一致。

   后两种每个 host 通道对应 1 个 die，§4.6 的 die 位为空，bank 位按每 die 的 bank 数取。这是假设，写进 `params.md`。MQSim 可复用已有的 `hbf/configs/16x64.xml`。

   验收：
   - `ocp` 下所有黄金文件和 MQSim 结果逐字节不变；
   - 新预设通过 `addrtrace.validate()`；
   - 新预设下 rounds 和 MQSim 抽查一致；
   - 寿命模型的 `--partition die` 在新预设下按新的每 die bank 数划分。
4. **HBFSim。**
   - 打补丁（放在 `hbf/patches/hbfsim/`），放宽 `hbf_device.cpp` 第 11–16 行的检查（每通道 die 数 ≤ 4、通道数 × die 数 ≤ 16、每 die plane 数 ≤ 16），使一个 OCP stack 对应一个 HBFSim stack。先查清放宽后其他代码有没有隐含的上限，比如掩码位宽。
   - 修转换器：现在每个请求都按 `bytes=cfg.page_bytes` 发出，丢掉了部分页读取，要改为按 `useful_bytes` 和 `burst_bytes` 发。
   - 补做 R9 漏掉的两项检查：部分页读取；原始物理模式加 `fine-v1`。
   - 在新配置下重跑 R9 的三方计时对比。
5. **文档修正。**
   - PLAN.md：按第一节修改 HBFSim 的角色。
   - `params.md`：记录规范的几何不一致（表 3、§4.3 与 §4.6）和 §11.5 的阻塞规定。
   - `sched-compare.md`：
     - 批大小分布改为按时间加权，或同时给出两种口径；
     - 注明 1.0× 负载处在饱和拐点附近，延迟不稳定。云端试过只改时间步长（1 s、0.25 s、0.05 s），有前缀组 E2E P50 在 50–63 s 之间变化；
     - 注明紧容量组未对齐：我们的驻留量到了 119 GiB，ServeLoop 限制在 104 GiB，原因是我们准入时强制回收吃掉了预留空间。
   - REPORT.md：R7 三后端时延对比（62.28 / 57.95 / 91.87 ms）的条件不同（只读估算、分批同步提交、带写干扰），要注明不可直接比较，或者在相同条件下重跑。
   - README.md 和 REPORT.md：注明现有结果对应“加装”（HBM 保持 B200 完整的 8 个 stack，HBF 另外挂上），见第一节。

### R11 多 stack

1. **地址映射加 stack 维度。** 由主机在 stack 之间交错，stack 内部仍按 §4.6（规范只规定 stack 内的映射）。交错粒度可配：页、行或整请求。地址轨迹要能表示 stack，比如 LPA 范围扩大 N 倍，或者新增一列；同时更新 `addrtrace.validate()`。
2. **两种放置：** `stack_policy = per_request | striped`。`per_request` 可选按最空闲分配或按哈希分配（Mooncake 按对话）。寿命模型按 stack 划分擦除段；`striped` 时，每个 stack 的写入前沿都会收到每个请求的 1/N。
3. **计时：** 每个 stack 分别计算读轮数，每步耗时取最慢的 stack；加每 stack 链路带宽上限（UCIe 档位），可选一个共享链路上限（近似 HBF 挂在 HBM 后面的菊花链）。
4. **时钟：** `ext/system` 和 `lifetime/clock.py` 现在按“b × stacks、各 stack 负载相同”计算，要改为按每个 stack 的实际负载计算。
5. **验收：**
   - N = 1 时输出不变；
   - N 个 stack 均衡条带时，结果约等于一个 N × 1,024 bank 的单 stack；
   - MQSim 用 N = 2 或缩小规模核对（每个 1,024 plane 的进程约 4 GB，同一时间只跑一个）；
   - R10.4 完成后，用 HBFSim 核对 N 个 stack。
6. **小实验：** Mooncake 切片，N = 2 / 4 / 8，两种放置对比：TPOT 分布、各 stack 负载不均系数、写读干扰波及的请求比例、P/E。

### R12 放置与回收

0. **先精简和去重（R12.0，在 R12 其他条目之前做，每条单独提交）。**
   - **删除旧模式：**
     - `layer_major` 放置：包括 `--alloc layer_major`、寿命模型里的 `_wave`/`_end_wave`、解析模型的 `layout_rounds` 特例、`refresh=auto` 中为它选 `replay` 的分支，以及相关测试。REPORT 中用到它的旧表格注明“该模式已删除，结果为历史记录”。
     - `--plane-rule lockstep`（读命令要求同块号、同页号）。规范 §5.3.1 的读按 bank 独立；MQSim 的 `T-PLANE` 补丁不动，只是 Python 侧不再提供这个选项。
     - `256x4` 预设。通用的 `<channels>x<chips>` 解析保留。
     - 从未被调用的 `frontend/trace/requests.py::with_overrides`。
   - **保留，不要删：** `replay` 刷新（规范 §5.7 的原址重写，地址静态时的刷新方式，R6 已用 MQSim 核对）；`cwdp` 映射和 `16x64`、`64x16` 预设（MQSim 把 chip 当 plane、按 plane 阻塞的对照要用，见 `scripts/r5_write_interference.py`）。
   - **共享放置决策层：** 快照路径（`frontend/kv/placement.py`）、寿命路径（`lifetime/sim/`）和页级时间线（`frontend/timeline.py`）共用一个模块，决定请求放在哪个 stack、哪个分区，前缀存几份（`prefix_scope`），写到哪类写入前沿；三条路径只按各自的粒度执行。时间线补上多 stack，使多 stack 的寿命结果也能用 MQSim 逐页核对；如果暂时做不到，在文档和报错里写明它只支持单 stack。时间线、`frontend/refresh.py`、`lifetime/counts.py` 只供验证使用，移到 `hbf/verify/`。
   - **选项只定义一次：** 以 `SimOptions`（快照路径为 `BatchSpec`）为唯一定义，自动生成 `hbf lifetime` 的命令行参数和 `run.py` 的配置键映射。不常用的参数可以改为只在配置文件里设置。验收标准：加一个新选项，只需改一处定义加上逻辑本身。
   - **合并时钟里的重复代码：** `lifetime/clock.py` 的 `_per_stack_loads` 和 `ext/system/clock.py` 的 `_per_stack_rounds` 合成一个核心函数，两个时钟共用。
   - **验收：** 除删除的模式外，默认输出不变；全量测试通过；在汇报里给出删除和合并前后的代码行数。

1. **`dedicated` 作为正式对照。** 事件模拟已经支持 `dedicated`，要补上它在多 stack（R11）下的行为，并写进寿命实验的对照组（对应 SPLASH 和 FlashAccel 的请求独占段）。
2. **按寿命分组的写入前沿。** 在现有 `--separate-prefix` 和 `frontiers="class"` 的基础上，增加按请求开始时间或预计输出长度分桶的写入前沿（对应 HBFlex §5.4）。
3. **准入水位与延迟回收。**
   - 增加准入上限：驻留量加新请求超过“容量减预留”时排队，强制回收不得占用预留空间。这个开关可配，现有行为保留为一个选项。
   - 驱逐空闲前缀的水位和搬移有效页的水位分开设，比如 90% 和 95%。
4. **前缀按块管理。**
   - 块大小可配（16–512 token，Mooncake 默认 512），使用哈希链，按块做最近最少使用驱逐，支持部分命中；驱逐只是逻辑释放，物理空间由段回收腾出。
   - 整组模式保留作对照。
   - 完成请求的 KV 保留哪些，增加选项 `none | prompt | all`：默认 `all`，与 vLLM 前缀缓存一致；和 ServeLoop 对照时用 `prompt`。现在 `scripted(..., retain_s)` 会把完成请求的私有 KV 整体保留，改完后要按新选项处理。
   - 多 stack 下共享前缀放在哪里，增加选项 `prefix_scope = stack | global`：`stack` 为每个 stack 各存一份（R11 寿命路径的现行行为），`global` 为只存一份、其他 stack 上的请求跨 stack 读取（R11 快照路径的现行行为）。两条路径都要支持这两种，默认值统一，结果里报告前缀写入量和跨 stack 读取量。
5. **prefill 写入按实际到达过程建模。**
   - 时间线：同置时，把一次 prefill 的写入摊到它的计算时长上；分离时，按 KV 传输带宽（新参数）摊开。
   - 干扰解析模型（`interference.py` 的 `gaps` 等）改用同一个到达过程，并保留平均速率口径作对照。
6. **可选：** decode 刷写粒度可配，从一页扩大到一行或一个写入波（对应 DASH 和 FlashAccel）。

### R13 GPU 计时（AIConfigurator 查表）

方案细节见 [aiconfigurator.md](../research/aiconfigurator.md)。

1. 写 `scripts/aic_fetch.sh`：拉取固定提交到 `.build/aiconfigurator/<commit>`，提交号写进 `hbf/aic.commit`。抽出需要的表（GEMM 的 bf16 和 fp8、context attention、generation attention、comm），转成 npz，抽取时才用 pyarrow。
2. `ext/system` 增加 `timing = roofline | aic`，参数包括 GPU、框架和版本。在对数空间插值。
   - prefill：查 GEMM 表和 context attention 表；
   - decode 线性层：查 GEMM 表；
   - decode 注意力：KV 在 HBF 时用 HBF 后端的读时间加解析计算量；HBM 基线查 generation attention 表。
3. 验收：在临时环境里装 `aiconfigurator-core==0.12.0`，取 Llama-3.1-8B/70B 的实际尺寸，比较自写插值和它的引擎，误差 ≤ 5%。
4. 用查表时钟重算第 1 项的 HBM 基线 TPOT 和 HBF TPOT，报告与 roofline 的差别。
5. **封装配置。**
   - `ext/system` 里的 HBM 从“GPU 的总带宽、总容量”改为“HBM stack 数 × 每 stack 的容量和带宽”。B200 默认 8 个 stack，总量与现在一致，所以默认输出不变。
   - 增加每 GPU 的 HBF stack 数（复用 R11 的 stack 维度）和装法 `attach = cascade | replace | hbf_only`：
     - `cascade`：加装，HBF 走链路，受 R11 的共享链路上限约束；
     - `replace`：替换，HBM 和 HBF 的 stack 数之和固定（B200 为 8），HBF 直连 GPU；
     - `hbf_only`：全 HBF，HBM 容量为 0，decode 暂存等中间数据放在 base die 的 SRAM（容量作为参数）。
   - 容量检查：权重、激活值与工作空间、decode 暂存、指定放在 HBM 的张量，是否放得进 HBM。放不下时给出明确提示，建议改用 R14 的权重放 HBF。
   - **交叉核对：** 用 HBFSim + ServeLoop 自带的 HBM4、链路和多 stack 模型，跑几个小配置，与我们的时钟比较每步耗时和 HBM、HBF 的带宽占用。
     - 配置：Llama-3.1-8B 和 70B，BF16，稠密读；装法 `cascade` 和 `replace` 各一到两种 stack 组合；
     - 两边 KV 布局不同，只比较受带宽限制的稠密读情况，误差目标 ≤ 15%，超出时查明原因并写进 REPORT；
     - ServeLoop 和 HBFSim 固定提交号（沿用 `hbf/serveloop.commit`、`hbf/hbfsim.commit`），对比脚本放在 `scripts/`，结果存 `evidence/`。

### R14 权重放 HBF

替换和全 HBF 装法下，70B 等模型的权重放不进 HBM，必须支持权重放在 HBF 上。目前只做稠密模型。

1. **放置选项：** `weights = hbm | hbf | split`，默认 `hbm`（现有行为）。`split` 按层数或比例把一部分权重放到 HBF。
2. **前端：** 权重是运行开始前就驻留的只读区域（用 `addr.json` 的 `resident` 表示），按固定条带分布到所有 HBF stack 和 bank（参照 FLINT 的确定性条带）。每个 decode 步读一遍全部权重，每次 prefill 迭代也读一遍。
3. **计时：** rounds 和 MQSim 计入权重读取；`ext/system` 时钟里，这部分权重读时间从 HBM 移到 HBF。
4. **寿命：** 寿命模型加入常驻权重区域。每步按页累加块的读次数，读满 X 时刷新搬移，复用现有的读干扰刷新逻辑。权重和 KV 默认分开写入前沿和擦除段，不混装。
5. **容量：** 用 R13.5 的检查决定权重能否放进 HBM。
6. **验收：**
   - 默认 `hbm` 时输出逐字节不变；
   - 权重放 HBF、没有 KV 写入时，刷新频率与解析式一致：每块每步被读 ppb 次，约每 X / (ppb × 每秒步数) 秒刷新一次；
   - 换成 FLINT 的参数（X = 1e6、每块 1,024 页、每秒 50 个 token）后，和它图 14 的寿命量级对照，作为合理性检查；
   - 时序交叉核对：用 ServeLoop 的权重放置策略（如 `weights-hbf-kv-hbm`）加 HBFSim，跑 Llama-3.1-70B 权重放 HBF 的小配置，与我们的时钟比较每步耗时和 HBF 带宽占用，误差目标 ≤ 15%。读干扰刷新 HBFSim 没有，这部分只用上面的解析式和 FLINT 对照。
7. **以后再定：** MoE 模型只读被选中的专家，需要路由分布数据。

## 三、实验方案（代码改完后与用户讨论，本阶段不做）

R10–R14 完成后，再与用户讨论五项实验怎么跑。届时参考：

- 比较哪几种装法：加装（如 8 HBM + 8 HBF）、替换（如 4 + 4、1 + 7）、全 HBF；纯 HBM（8 HBM）作为基线；

- 调研报告第四部分列出的论文常用条件（模型、上下文、TPOT 目标、器件参数、P/E 上限、X 取值含 ∞、3 年和 5 年质保期）；
- 已定的第 1 项指标（第一节）；
- 前缀效果依赖数据集，可加 Mooncake toolagent 轨迹作对照（PLAN T-TR2）；
- `--prefix-reads once`（共享前缀每步只读一次）可作为降低带宽的手段；
- 第 3、4 项同时报告开环（固定到达率）和闭环（固定并发）两种口径；
- 是否需要张量并行和 Qwen3-235B 等大模型（见第四节），在讨论实验时一起决定。

## 四、以后需要时再做

- HBM–HBF 动态分层：HBM 当 HBF 的缓存，按访问迁移，包括迁移流量对寿命的影响。
- 方案 B：ServeLoop 调度导入器，把 `HbfWearReplayer` 正式化，并接入我们的放置流程。
- 方案 A：在核心里加分块 prefill 和抢占。
- 用 HBFSim 详细模拟链路和 HBM：转换器要能传 HBM 流量。
- 区域块重映射（对应 SPLASH 的 RBT）对照模式，量化规范静态映射的代价。
- 有 GPU 之后：token 级轨迹采集（`hbf/frontend/trace/capture/`）和计时校准。
- R4–R9 的系统性代码审查（云端，可选）。
- 张量并行下的单卡份额：每张 GPU 只存、只算 1/TP 的注意力头和权重，再加上每层两次 all-reduce 的通信时间（可查 AIConfigurator 的 comm 表）。只有要和论文的多卡大模型配置（70B 的 TP=8、235B 等）直接对比时才需要。MoE 模型（如 Qwen3-235B）还涉及专家并行，工作量更大，且 `models.json` 里还没有它的预设。

## 五、协作规则

沿用 [restructure.md](restructure.md) 第五节：

- 每个提交要么是纯搬移（输出逐字节不变），要么是有意改变行为（提交说明写清楚改了什么、为什么）；
- 默认配置的输出不变，除非本文件明确要求改；
- 每个里程碑跑一次全量测试；
- MQSim（1,024 plane，约 4 GB）同一时间只跑一个进程；
- 提交说明用英文，仓库文件里不写 AI 模型的名称；
- 拿不准的先问用户。

**何时停下等审查。** 每个里程碑完成后都推送一次，云端可以边审查边让本地继续。遇到下面任一情况必须停下，汇报后等待：
- 大范围重构，例如 R12.0：改动多个模块，必须先确认行为没变，再加新功能；
- 默认配置的输出发生变化，而本文件没有要求这样改；
- 全量测试失败，或交叉核对的误差超出目标且原因不明；
- 需要在规范的两种读法之间做选择，或者要删除本文件没有列出的功能。

其他情况属于低风险，例如新增选项而默认值不变：测试通过后直接继续下一项，最后统一汇报。目前的划分：R12 审查修正和 R12.0 做完后停一次；R13、R13.5、R14 连续做，全部完成后再停。
