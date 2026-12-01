# 交接文档

> 写于 2026-11-29，供接手本仓库的 agent 或协作者使用。内容汇总了 2026-11-24 到 11-29 用户与云端 agent 的全部讨论、决定、开发过程、结果和未完成事项。
>
> 第 0 节是五分钟速览，第 8 节是当前正在进行和待办的事，第 9 节是踩过的坑。其余章节按主题查阅即可。

---

## 0. 五分钟速览

**项目一句话**：用模拟器研究“把 LLM 推理的 KV cache 放到 HBF（High Bandwidth Flash，依据 OCP HBF 规范 v0.7.0）上”时，读带宽是否够用、寿命有多长、压缩能带来多少收益，以及现有 KV cache 方案直接搬上来会遇到哪些冲突。模拟器以打过补丁的 MQSim（MQSim-HBF）为核心，Python 写的中间层负责生成地址轨迹，另有一个快速的轮数模型和一个段级寿命模型。

**当前进度（2026-11-30）**：

- **第 5 阶段计划内的功能已实现并通过审查；实验方案定下来后按需补代码**（R10–R14 最后一轮修正任务原文和审查结果见 [8.1 节](#81-最后一轮修正已完成)）。master 已快进到包含全部内容的最新提交，以后以 master 为主线（2.1 节）。
- **11-30 更新**：代码审查（60 项精简加 F1–F7 修复，记录在 [code-review.md](code-review.md)）已合进 master；与用户讨论后调整了后端分工（rounds 为主力、HBFSim 为读路径的首选事件级核对、MQSim 为保守端对照并负责写路径核对），第 6 阶段 R15–R17（[design/phase6-plan.md](design/phase6-plan.md)：按列存储转换器与每块计数、`--backend hbfsim` 接入、文档更新与 `scripts/knee_summary.py`）已在 `refactor/modular` 完成。
- **12-01 更新**：用户本地在 `tmp/hbf-experiments-2026-12-01` 上做了 70B/405B 两波实验（审查意见见与用户的讨论：整批等待把四栈读带宽压到约 63%、TPOT 用 serial + staged 偏保守、寿命实验的负载超过单节点 prefill 能力）。云端据此在 `claude/gallant-maxwell-x9sgi0` 上：拣入用户的 HBFSim 事件时钟提交（`--hbfsim-event-timing`、`--hbfsim-speed-grade`、流式转换），并给 HBFSim 后端加了按完成补发（`--hbfsim-submit refill`，`hbf run`/`hbf check` 默认；库函数 `simulate_batches` 默认仍是 `fence`，旧脚本结果不变）。补发在 405B 128K batch 8 第 0 层上逐 ns 复现了用户存档的数值（整批等待 513,655.318 ns、补发 335,513.166 ns）。rounds 不用改：TPOT 用的 `est_ns` 本来就是整层连续读出，只有 `est_batches_ns` 按子批。
- 代码阶段之后有两件事：
  1. 整理文档：README、PLAN 已于 11-30 更新，`docs/local-runs.md` 已在代码审查里改正；REPORT 已于 11-30 拆分（8.3 节第 3 条）；
  2. **与用户讨论五项实验怎么跑**（讨论清单见 [8.4 节](#84-实验方案讨论清单代码完成后与用户讨论)）。用户明确要求：代码完成前不写实验方案、不跑大实验。

**接手后先做的三件事**：

1. 读本文第 2 节（分支与流程）和第 8 节（待办）。
2. 本文已由三个子代理分别核对过规范、仓库事实、结果与历史，发现的问题都已改正（[8.7 节](#87-本交接文档的核对记录)）。读到和仓库对不上的地方，以仓库和 REPORT 为准，并顺手改正本文。
3. 按 [8.3 节](#83-代码阶段结束后的文档整理) 整理文档，再和用户讨论实验（[8.4 节](#84-实验方案讨论清单代码完成后与用户讨论)）。

**阅读顺序**：本文 → [README.md](../README.md)（架构、机制来源、用法） → [docs/design/phase6-plan.md](design/phase6-plan.md)（11-30 的后端分工和以后的迭代） → [docs/design/phase5-plan.md](design/phase5-plan.md)（第 5 阶段计划与协作规则） → [REPORT.md](../REPORT.md)（按五项整理的当前结论） → [report-history.md](report-history.md)（各轮过程和完整表格，按需查） → [docs/research/literature.md](research/literature.md)（文献调研）。

---

## 1. 研究背景与目标

### 1.1 用户与课题

- 用户是研究生，课题是“HBM–HBF 异构存储用于 LLM 推理”，重点是 KV cache 放在 HBF 上。
- 依据的规范是 OCP HBF v0.7.0（用户上传过 PDF，第 4 节的页码均取自 PDF 页脚）。
- 用户目前**没有 GPU**，以后可能会有。输入数据计划用“自己的数据 + 公共数据集”两者都做。
- 用户的话：“现在也没有什么预期产出，只是先做着看吧。”

### 1.2 五项要测的问题

| # | 问题 | 现状 |
|---|---|---|
| 1 | HBF 带宽不足的表现 | 已有结果（第 2 阶段 A、R9、R11、R13.4）；最终实验待讨论 |
| 2 | KV cache 压缩后带宽能提高多少 | 已有结果（第 2 阶段 A）；实验拆分方式已提议（6.9 节） |
| 3 | KV cache 直接存在 HBF 上的寿命 | 已有解析、事件模拟、MQSim 缩小核对、Mooncake 真实轨迹结果（2B、R6、R7、R11、R12） |
| 4 | 压缩后的寿命收益 | 已有格式压缩与稀疏选页结果（2B、R7） |
| 5 | 现有 KV cache 方案用于 HBF 的效果与冲突 | 读路径和写路径都有结果（2A、2B、R5）；真实 GPU 导出等有 GPU 后再做 |

### 1.3 用户已确认的大方向（所有开发都按这些来）

下面大部分是 11-28 用户回答问题时确认的，后来一直有效。更早的方向性决定是 11-24 用户说的“咱们还是优先贴着规范走吧”。

- **产出**：“两者都要，结论优先”。先出结论，同时留下一个可复用的模拟器。
- **核心**：MQSim-HBF 是模拟器本体。Python 轮数模型保留，作为快速路径。**11-30 调整**：rounds 为主力，HBFSim 为读路径的首选事件级计时核对，MQSim 为保守端对照并负责写路径（读优先、写读干扰）的事件级核对（[phase6-plan.md](design/phase6-plan.md) 第一节）。
- **接口**：前端生成 MQSim 的输入；前后端之间唯一的接口是**地址轨迹**。
- **扩展**：GPU、TPOT 计时和第 3 阶段的各种压缩方法都做成内置扩展（`hbf/ext/`），默认关闭。README 写明删掉它们不影响模拟器。
- **兼容**：旧结果用 tag `baseline-pre-refactor` 冻结，不再兼容旧默认值；规范行为一律作为默认值。
- **MQSim 改动**：短期内只用少量补丁补齐 HBF 规则；完整的 HBF FTL 内置进 MQSim 是长期目标。
- **HBF-EventLab**：不接入，只借鉴机制（11-25 定）。
- **HBFSim + ServeLoop**：作为交叉核对后端，见 5.9 节；11-29 用户同意在 R13.5、R14 加它们的交叉核对。11-30 起 HBFSim 是读路径的首选事件级计时核对，并已接入 `hbf run` / `hbf check --backend hbfsim`（R15–R16）。
- **精度不评测**：不评测压缩和稀疏对模型精度的影响，引用原论文（KIVI、Quest 等）的结论（phase5-plan 第一节）。
- **几何和 tR 作扫描**：不加 256 bank 预设；扫描每 stack 512/1,024 个 plane、每 die 16/64 个 bank 和 tR，第 1 项结论要在几何 × tR 的范围内给出（phase5-plan 第一节）。

### 1.4 研究方向的讨论（11-29）

1. **压缩和稀疏的作用不同**：
   - 压缩让读和写都变少，同时影响带宽和寿命，但“每步要读的占比”不变：活跃量和容量同比缩小。
   - 稀疏注意力只读一部分，能改变这个占比，但写入不减。
   - 两者叠加时在页粒度上冲突：压缩后一页装更多 token，稀疏选中的 token 分散在不同页里，实际读的页不一定减少。
2. **用户认为压缩在 HBF 上真正有搞头的主要是稀疏注意力**，但 SPLASH 已经做了。SPLASH 的空白：
   - 用了规范之外的定制 base die：选择引擎、base die 内的 FTL、由 base die 自己管理的 SRAM、RBT 区域块表（规范本身只有可选的主机管理 SRAM 和主机控制的 zone 级重映射）；
   - 寿命只是解析估算；
   - 没有量化读干扰；
   - 主吞吐评测只用 RULER（精度另用 SCBench、LongBench v2、PG-19）；
   - 只看了 8+8 级联；
   - 只有 BF16。
3. **用户觉得方向偏细。** 结论是没有预期产出，先做着看。本项目相对文献的差异点：
   - 严格按规范建模：静态映射、无 GC、主机刷新、die 级约束；
   - **KV 读干扰的定量**：5 篇 KV-on-HBF 论文都没做；
   - **压缩带来的寿命收益**没有论文系统做过（SPLASH 只给出约 0.97 倍）；各论文的寿命结论差很大（SPLASH 10–60 年且未计读干扰、Exploring HBF 3 年 PEC 达 10 万–50 万、DASH 0.645 年），差别来自每 GPU 容量、上下文长度和吞吐；
   - 真实请求流下的寿命；
   - 多后端交叉核对。

---

## 2. 仓库、分支与协作流程

### 2.1 分支与标签

11-29 晚经用户同意，把 master 快进到了全部最新内容（快进时为 `17dcf75`），**以后 master 是主线**。

| 分支 / 标签 | 内容 | 状态 |
|---|---|---|
| `master` | **主线**，包含第 4、5 阶段全部内容及 11-30 代码审查精简与 F1–F7 修复（`d43a3ea`） | 最新主线 |
| `refactor/modular` | **本地 agent 的开发分支**：第 4 阶段 R0–R9、第 5 阶段 R10–R14 及第 6 阶段 R15–R17 都在这里开发 | R15–R17 于 11-30 审查通过（云端全量 715 passed、1 skipped、3 xfailed），已合进 master |
| `claude/code-cleanup`、`claude/code-cleanup-fixes` | 11-29/30 代码审查精简与 F1–F7 修复（见 [docs/code-review.md](code-review.md)） | **已于 2026-11-30 合进 master**，远端分支已由用户删除 |
| `claude/hbf-kv-terms`、`claude/hbf-kv-study`、`research/hbf-literature`、第 1 阶段旧分支 | 历史审查/阶段/文献分支 | 已全部并入 master 并**已删除** |
| `claude/gallant-maxwell-x9sgi0` | 11-30 起是云端会话的文档与审查分支：第 1 阶段旧分支删除后按同名从 master 重建，与旧内容无关 | 文档提交先推到这里，再合进 master |
| `research/hbf-kv` | 11-30 KV 压缩与选读的探索：对用户调研计划的评估、真实张量实验、检索结果整理 | **只在该分支，不合进 master**（用户 11-30 的要求） |
| tag `baseline-pre-refactor` | 重构前的冻结点，用于复现 REPORT 里的旧数字 | — |

### 2.2 角色分工

- **本地 agent**：在用户的机器上跑，负责实现代码、跑大实验，推送到 `refactor/modular`。用户的机器内存 7.6 GiB，MQSim 1,024 plane 一个进程约 4.2 GB，所以同一时间只能跑一个。
- **云端 agent**（接手者将承担这个角色）：
  - 写计划、审查本地 agent 的推送、写文档、做小规模验证；
  - 审查通过后把 `refactor/modular` 合进 master；
  - 给用户写下一段交给本地 agent 的提示词。
  - 新的云端会话通常会分配一个自己的工作分支。文档修改先提交到这个分支，再合进 master。
  - 如果会话只允许推送自己的分支：推到自己的分支后，请用户在 GitHub 上合并进 master，或者请用户明确同意推送 master。
  - **不推 `refactor/modular`**；不强推任何分支；除非用户要求，不开 PR。
- **文献调研 agent**：单独的 agent，用单独的提示词，不要混进本地 agent 的开发计划（用户明确要求过）。
- **用户**：在两边之间转发提示词和结果，决定合并、方向和实验。

### 2.3 一轮的标准流程

1. 本地 agent 按提示词开发，每个里程碑推送一次 `refactor/modular`。
2. 用户告诉云端“推上来了”。
3. 云端执行 `git fetch origin`，查看 `git log origin/master..origin/refactor/modular`，按 2.4 节审查。
4. 审查通过：
   - 把 `origin/refactor/modular` 合进 master。master 是它的祖先时直接快进，否则做普通合并。
   - 推送 master（只快进或普通合并，不强推）。
   - **推送前一定先 fetch**，看本地 agent 有没有新推送，不要覆盖。
5. 给用户写下一段提示词。开头固定是：

   ```text
   在 refactor/modular 上执行 git fetch origin && git merge --ff-only origin/master
   ```

   这样本地 agent 能拿到云端改的文档。

### 2.4 审查清单（每轮都做）

1. **全量测试**：`python -m pytest -q -x -p no:cacheprovider`，本地约 9 分钟、云端约 11 分钟，其中有 MQSim 测试，不要并行跑两份。对照本地 agent 记录的 `evidence/pytest/*.log`。
2. **默认输出不变**：除非计划明确要求，默认配置的输出必须逐字节不变（运行耗时除外）。方法见 10.2 节：
   - 寿命模拟：agentic、long32k × 1/4 stack；
   - GPU 计时：在一个旧版本的 worktree 和新版本上各跑一遍 `evaluate`，比较每步数值；
   - 地址轨迹：如有改动也要比较。
3. **抽查 REPORT 的说法和证据是否对得上**。以前发现过的问题：
   - 点数写错；
   - 归因没核实就写成结论；
   - 对比不公平（读法不同、工作量不同）；
   - 超出数据范围的点没注明是外推。
4. **能复现的结果在云端独立复现一次**。例如 R13.4 的 144 行 AIC 对比，就是云端自己拉表后逐字节复现的。
5. **检查新功能是否接进了主命令**：CLI 选项、配置键、三条路径（快照、寿命、时间线）是否一致。R14 就有“写了库函数但主命令用不上”的问题。
6. **代码量**：`find hbf -name '*.py' -not -path '*/__pycache__/*' | xargs cat | wc -l`，看有没有重复代码。

### 2.5 何时停下等审查（phase5-plan 第五节）

本地 agent 每个里程碑都推送。只有遇到下面任一情况才停下汇报等审查，其余低风险情况（例如新增选项、默认值不变）测试通过后直接继续，最后统一汇报：

- 大范围重构，例如 R12.0；
- 默认配置的输出发生变化，而计划没有要求这样改；
- 全量测试失败，或交叉核对的误差超出目标且原因不明；
- 需要在规范的两种读法之间做选择，或者要删除计划里没有列出的功能。

用户 11-29 的原话：“低风险的就不要停下来了。”

### 2.6 固定约束（一直有效）

- **语言**：回答用户用中文；提交说明用英文；README、REPORT、PLAN 和面向用户的 docs 用中文；代码注释用英文。
- **不写 AI 模型名**：仓库文件和提交里都不写。
- **隐私**：不在外部请求里带用户的邮箱等个人信息。
- **资源**：MQSim 1,024 plane 同一时间只跑一个进程。云端只做小规模验证，大实验交给用户本地。
- **规范标注**：每条依据规范的规则注明章节号；每个假设数值标明来源（[docs/research/params.md](research/params.md)）；器件产品参数（tR、tPROG、P/E 上限、读干扰阈值 X 等）以扫描范围给出结论。
- **启动子 agent**：只有用户明确要求时才启动。
- **实验方案**：代码阶段（R10–R14）完成前不写实验方案、不跑大实验。
- **数据**：数据集本体不入仓，`evidence/` 只放汇总 CSV。
- **提交**：每个提交要么是纯搬移（输出逐字节不变），要么是有意改变行为（提交说明写清楚），两者不混在一个提交里。
- **拿不准的先问用户。**
- **不要误删有意保留的功能**：R12.0 按用户要求删掉了 `layer_major`、Python 的 lockstep 读、`256x4` 预设和 `with_overrides`（这些只能检出旧提交或 tag 复现）；`replay` 刷新（对应 §5.7，R6 验证过）和 `cwdp`、`16x64`、`64x16`（chip 当 plane 的对照）是核实后**有意保留**的。

---

## 3. 时间线（2026-11-24 → 11-29）

| 日期 | 阶段 | 主要内容 | 主要文档 / 分支 |
|---|---|---|---|
| 11-24 | 第 0 阶段审查 | 按用户给的任务书审查 Stage-0：T0–T10 验收、GC 预算守卫（13,311 页）、张量接口 TensorSpec、T8 三拓扑和 T9 不拆层；master 上写项目介绍 README（含架构图） | REPORT T0–T10；`master` |
| 11-24 | 概念讨论 | 能否模拟压缩 KV、是否 plane 级、MQSim 把一个 chip 当一个 plane、SPLASH 与 FlashAccel 的 plane 并行方式、规范的 bank 读规则、base die 四个子系统、SPLASH 是否引用规范。用户定调：**先不看时延，从机制看（plane 利用率、读轮数）** | — |
| 11-24~25 | 第 1 阶段 | 每 plane 512 块；机制分析模式（读轮数、利用率、不均衡）；MQSim 补丁 T-PLANE（真实 die/plane 层级）、T-CMD（HBF 命令模型）、T-CACHE（cache read）；OCP 示例拓扑与 §4.6 静态映射；子 agent 规范审查 S1–S9；自动 prefill；从 HBF-EventLab 借鉴协议约束（MOCS、64 B 读、UCIe 链路）；实验排查和第 8 轮四个子 agent 审查（156 项通过） | `claude/gallant-maxwell-x9sgi0`；REPORT 第 1 阶段 |
| 11-27~28 | 第 2 阶段 A/B | 11-27 用户提出五项问题（11-26 只问过能否模拟寿命）。2A：numpy 引擎（M7）、读时间估计（M0，与 MQSim 差 4.7% 以内）、GPU 与系统模型（M1）、压缩格式（M3）。2B：多请求放置与写序检查（M2）、写入干扰（M5）、寿命解析（M4）。用户要求代码在云端改、大实验在本地跑 | `claude/hbf-kv-study`；PLAN.md；REPORT 第 2 阶段 A、B（一）；`docs/design/phase2a-*`、`phase2b-*` |
| 11-27~28 | 第 3 阶段 | 寿命事件模拟（子 agent 完成大部分）；按 KV 大小公式逐项压缩的设计 K1–K7。云端完成 K1（MLA、融合量化行）和 K2（kvspec 分组：hybrid、SSM、CLA、YOCO、Duo、Pyramid）；本地 agent 随后完成事件模拟收尾和 K3–K7 的代码（模型预设、token 流接入寿命、选择真实性、部分通道读、分组放置，后来在 R4.2 移进 `ext/kv_terms`），剩下的是 K3–K7 的独立实验（T-B5）。这一轮扩展正是用户觉得“展开得太快”的原因 | `claude/hbf-kv-terms`；`docs/design/phase3-*` |
| 11-28 | 第 4 阶段（重构） | 用户觉得“展开得太快、代码乱、旧默认值都要兼容”，要求模块化。云端写重构计划 R0–R9，子 agent 审查，本地 agent 执行：R1 正确性修复和 T-PERF（MQSim 提速约 3–4 倍）、R2 规范行为作默认、R3 分包和地址轨迹唯一接口、R4 扩展分离、R5 MQSim 写补丁 T-HBFW1–4、R6 寿命的 MQSim 核对与全尺寸外推、R7 Mooncake 轨迹、R9 HBFSim 第二后端、R8 文档（579 项通过）。另外评估了 HBFSim 能否直接用（结论见 5.9 节） | `docs/design/restructure.md`；`refactor/modular` |
| 11-29 上午 | 调度对比与调研 | 本地 agent 和 ServeLoop 做调度对比（`docs/design/sched-compare.md`）；README 重写（架构图、每个机制标注来源）；文献调研 agent 调研 9 篇论文；讨论多 stack、HBM 与 HBF 同时存在、拐点、论文的输入来源、GPU 计时用查表；写第 5 阶段计划 R10–R14 和 AIConfigurator 调研 | `docs/design/phase5-plan.md`；`docs/research/{literature,aiconfigurator}.md` |
| 11-29 全天 | 第 5 阶段 | 依次审查 R10、几何修正与 R11、R11 修正与 R12、R12 修正与 R12.0 精简、R13/R13.5/R14；讨论方向、规范要点、读写干扰；定下停止规则。晚上审查最后一轮、写交接文档；经用户同意把 master 快进为主线；派子代理核对交接文档 | REPORT R9–R14；本文 |

测试数随阶段的变化（每次另有 3 项预期失败）：58 → 138 → 156 → 350 → 508（R0 基线） → 579（R9） → 593（R10） → 645（R12.0） → R14 本地 684、云端 683 + 1 跳过 → 最后一轮本地 688、云端 687 + 1 跳过（跳过的是需要真实 AIC 表的测试） → 11-30 代码审查（精简加 F1–F7 修复）合并后云端 696 + 1 跳过 → 第 6 阶段 R15–R17 本地 716、云端 715 + 1 跳过。

日期大致按 UTC；本地 agent 的提交带 +0800 时区，换算后个别日期会差一天。

---

## 4. HBF 结构与 OCP v0.7.0 规范要点

页码都是 PDF 页脚印的页码；从第 2 页起，它和 PDF 的物理页序号相同。

### 4.1 结构术语

- **stack**：一个 HBF 堆栈。由一个 base die 和堆叠的 core die（NAND）组成。
- **base die 的四个子系统**（§4.4，第 18–19 页）：
  - UCIe Controller；
  - UCIe PHY；
  - Base Die Controller：命令处理、数据搬运、ECC、调度、读写擦状态、每块读计数器（用于提示主机刷新）等；
  - Admin/Debug：IEEE 1500、DA 端口、TSV 修复。
- **scratchpad SRAM**（§4.1 第 16 页、§11.3 第 116 页）：可选，完全由主机软件管理。命令只有 Flash IO、Scratchpad IO、CSR/ADMIN 三类（表 8），没有 NAND 到 SRAM 的拷贝命令。FlashAccel 的 8 MB SRAM 与此无关，它也没有引用规范。
- **host channel**：每个 stack **最多** 16 个 UCIe 主机通道（§4、§4.3）。
  - 跨通道的地址交织粒度**由主机配置**，为 64 B × 2ⁿ（图 3，第 22 页）。
  - 规范推荐用 4 KiB，即一个 NAND 页，可以达到峰值带宽（§4.6.1 第 23 页、§11.1.1 第 112 页、图 42 第 114 页）。项目取 4 KiB。
- **带宽档位**：表 4（第 16 页）的三档为 0.384 / 1.536 / 3.072 TB/s。
  - UCIe 每模块带宽为 48 / 94 / 188 GB/s（§5.1.2.1–5.1.2.3，第 29、32、35 页）。
  - 档位 1 最多 8 个模块，最大堆叠高度也是 8（§5.1.2.1）。
  - 表 4 和每模块带宽之间有约 2% 的出入，见 4.4 节。
- **core-die channel、die、bank**：
  - 第 23 页在图 4 之前列出每 die 16 个 bank、4 个 die，图 4（标注“for example”）中每个 host channel = 2 个 core-die channel × 2 个 die × 16 个 bank；
  - 每个 stack 共 16 × 4 die × 16 bank = **1,024 个 bank**，用户容量 512 GiB；
  - **bank 就相当于 plane**（§11.1.1 第 112 页写 “number of banks or planes in a die”）。
- **block、page**：page 为 4 KiB。块大小由产品决定，§11.5.1.8（第 120 页）提到每块 1、2 或 4 MiB，即 256、512 或 1,024 页。项目默认每块 256 页，可扫描。

### 4.2 规范的要求（项目默认按这些建模）

“强度”一列区分合法性要求（shall）、性能条件和典型值。

| 内容 | 强度 | 位置 |
|---|---|---|
| 地址映射：local address（以 64 B 为单位）的低 4 位是 bank，接下来 2 位是 die。如何映射到 bank、die、block 由 base die 决定，参数从配置寄存器读取；块号和页号公式见 §5.7。项目按“设备逻辑单元号的低位”理解，这是唯一自洽的读法；不考虑 zone 重映射时映射是静态的 | 规范描述，项目解读 | §4.6 第 22–23 页；§5.7 第 62–63 页 |
| 读：64 B 粒度（不支持 burst read 时每页 64 条命令）；每个 bank 内严格按顺序感测；每个 bank 至少 2 个缓存页；读侧没有“多 bank 要读相同页偏移才能并行”的要求 | 要求 | §5.3.1，第 56–57 页 |
| 写：4 KiB 粒度；块内顺序写、不能跳页（第 9 条，§11.5.2.6）；写第 0 页时自动擦除整块（第 5 条） | 要求 | §5.4.1，第 58 页；§11.5.2.6，第 122 页 |
| 读擦除状态的页（ECC 检测到全 1）返回 0x7 “Read from ErasePage”；读未写过有效数据的位置见 §11.5.1.7 | 要求 | 表 12（§5.5，第 60 页）；§11.5.1.7，第 120 页 |
| MOCS（每通道未完成命令额度）取离散值 1、256、512、1,024、2,048、4,096、8,192、16,384，其余保留；设备能力在 BUCCAP，主机选定值在 BUCC | 要求 | §5.9.2.1 第 70 页；§5.9.2.3 第 71 页 |
| **上电**保持期 85 °C 下 24 小时（断电保持由产品公布）；寿命“10 年或耐久指标到 100%，先到为准”；耐久度（P/E 上限）和读干扰阈值 X 由产品决定；MAXPEC/AVGPEC 字段 | 要求，参数由产品定 | §9 表 33，第 106 页 |
| HBM 和 HBF 分开管理（图 41 为 2 × 512 GiB HBF 加 4 × 36 GiB HBM 的示例） | 要求（shall） | §11.1.2，第 113 页 |
| 同一 die 内多个 bank 写入时用相同页号 | **性能条件**（for maximum performance），不遵守不报错 | §11.2.2，第 115 页 |
| **器件不做垃圾回收，不搬移有效数据**；磨损均衡由 base die（厂商自定）或主机按 zone 重映射来做。zone 是块的整数倍；重映射前 zone 内数据须已失效；重映射命令只改映射，不搬数据 | 要求 | §11.4 第 117–118 页；§11.4.1；§5.2.4.6 第 48 页 |
| 刷新：间隔由可靠性规格或产品决定（**典型** 24–48 小时）；读满 X 次由主机刷新；**如果刷新和业务交错进行**，刷新命令和读命令不能同时发往同一个 die（另一种做法是在维护时段集中刷新）；刷新方式是主机算出第 0 页地址，在原地址按顺序重放整块写入 | 要求（交错时的同 die 限制为 shall） | §11.5 第 118 页；§5.7 第 62–63 页；CECC 见 §11.5.1.5，第 120 页 |

**规范的期望和建议**（第 13 章是“应用示例”，不是硬性要求）：
- 主机按模型结构优化 KV 布局（§13.3.2，第 128 页，原文 “It is expected”）；
- 可以按通道把权重和 KV 分区，有等分和非等分两种可选分法（§13.3.3，第 129–130 页，原文 “may”“it is possible to choose”）。

### 4.3 规范没有规定、由项目自己决定的（README 里标【本项目】或【假设】）

- **写读阻塞的单位**：规范只要求交错刷新时刷新与读不同时在同一 die，没有提到一般写入和擦除。把**所有写入**都按 die 阻塞是本项目的保守选择；R10.2 同时提供按 plane 阻塞（乐观端）作对照。
- **没有 suspend**：全文没有写或擦除的挂起和恢复命令。传统 SSD 有写挂起来优先服务读，所以项目默认不挂起，`suspend` 模式只作对照。
- **刷新方式**：规范描述的是原地址重放（replay）；项目也支持把有效页搬到别处（relocate，日志式分配下的默认）。两种都会产生写入和擦除。
- **回收单元**：用“段”（superblock，所有 bank 的同一块号，默认 1 GiB）作分配和回收单位。主机侧回收是允许的；器件本身不做 GC。
- **磨损均衡**：默认 `wear=dynamic`，即主机选 PEC 最小的空闲段。另有 `--wear remap`，按段循环轮转，粗略近似 §11.4.1 的零代价 zone 重映射：没有映射表，也不搬冷数据。页级时间线只支持 dynamic 和 none。
- **bank 独立寻址**：规范给出了 bank 内按顺序感测和每个 bank 自己的缓存，但没有明说同一 die 内各 bank 能同时感测不同页偏移。项目按“各 bank 可独立寻址”建模，这是项目的解读。
- tR、tPROG、tBERS、每块页数、P/E 上限、X 都是假设值，只给扫描范围。

### 4.4 规范内部不一致或有歧义的地方

- **规模**：
  - 表 3（第 16 页）写每 cube 16 个 die、每通道 16 个 bank，算下来是 256 个 bank；
  - §4.3（第 18 页）写 “The Core die contains 16 NAND dies”；
  - 第 23 页的参数和图 4 的例子是 1,024 个 bank；BUCCAP.NCDU（§5.9.2.1）允许每通道 1–16 个 core die。
  - 项目默认取 1,024，另有 `ocp-16x64`、`ocp-16x32` 预设，都是 512 GiB。文献里的配置都是每 stack 512–1,024 个 plane，没有用 256 的。
- **§5.4.1 第 4 条**：字面是“在一个 host channel 分到的地址范围内不能跳过 4 KiB 地址”，也就是按通道。但第 9 条、§11.5.2.6（第 122 页，主机可以同时写多个随机块、块内顺序写）、§11.5.2.2 和表 13 都明文支持按块理解。项目取按块理解，已写进 README 的“规范解读”。遇到需要在两种读法之间选择时，必须停下来问用户。
- **带宽档位**：档位 1 为 8 × 48 GB/s = 0.384 TB/s，对得上；档位 2、3 按每模块带宽乘 16 是 1.504、3.008 TB/s，表 4 写的是 1.536、3.072 TB/s，差约 2%。
- **MAXPEC 的含义**：表 33 注 2 定义为设计上限（design specification）；§5.9.2.17（第 76 页）写成按 AXI 端口容量统计的“当前最大 PE 值”。P/E 上限建模时要注意。
- **保持期和刷新间隔**：表 33 的上电保持期是 24 小时，而典型刷新间隔的上限是 48 小时。
- **读 burst 是否必备**：§4.1（第 15 页）把 64 B–4 KiB 的读 burst 列为特性，但 §5.3.1 写的是 “if product support burst read”，由实现决定（BUCCAP.BCS）。

---

## 5. 模拟器架构

### 5.1 总体数据流

```
输入（三选一）              调度 / 时间线              中间层：地址安排                     后端（可选三种）
合成生成 ──┐          ┌─ 快照（单步，读带宽）─┐     格式 → 布局 → 放置 → 静态映射(§4.6)    ┌─ MQSim-HBF（保守端对照，每块计数）
access.csv ├─→ 前端 ──┤                       ├──→  ──────────────────────────────── ──→  ├─ 轮数模型（主力，含协议约束）
请求级轨迹 ┘          └─ 时间线（多步，寿命）─┘     地址轨迹 addr.npz/layers.npz/addr.json └─ HBFSim（读路径首选事件级核对）
                                                                │
                              寿命模型（段级事件模拟，调用轮数时钟）←┘
                              扩展 ext/system：GPU 计时（roofline / AIC 查表）、装法、权重放 HBF
                              扩展 ext/kv_terms：第 3 阶段逐项压缩（MLA、kvspec 分组）
```

README 第 2 节有 mermaid 架构图，第 3 节逐项标注了机制来源：【规范】【借鉴】【本项目】【假设】。

### 5.2 输入（三种）

1. **合成生成**：dense、uniform_pages、uniform_tokens、sink_recent 等选页模式；负载预设 chat、long32k、agentic、reasoning（`hbf/configs/workloads.json`）。
2. **token 级轨迹** `access.csv`：需要在真实 GPU 推理引擎上采集。只有依赖注意力分数的稀疏方法（Quest、H2O 等）才真正需要，要等有 GPU 以后（`hbf/frontend/trace/capture/` 还没做）。
3. **请求级轨迹** `requests.csv`：
   - 格式为 `arrival_s,prompt_tokens,output_tokens[,prefix_id[,prefix_tokens[,session_id]]]`，按表头名读取；
   - 已接入 Mooncake FAST'25 的 `conversation_trace.jsonl`（`scripts/download_mooncake.sh`，详见 [docs/traces.md](traces.md)）；
   - 请求级轨迹**不需要推理引擎**，数据集就是现成的。

### 5.3 调度（时间线）

- **我们的简化调度**（`hbf/lifetime/sim/engine.py`、`ops.py`）：
  - 固定槽位，FCFS 准入；
  - 不抢占，不做分块 prefill；
  - 默认分离式 prefill（disaggregated），也可选同置串行（colocated）；
  - 前缀组带 TTL。
- **和 vLLM 式调度的对比**（ServeLoop，`docs/design/sched-compare.md`）：
  - 在拐点以下（≤ 0.75× 负载）、容量充足时，简化调度够用；`X=1e6` 的寿命在 1.0× 负载下也够用。
  - 1.0× 负载下按时间加权的批大小中位数：无前缀组 64 对 64；有前缀组仍有分叉，为 62 对 31（均值 53.1 对 32.0）。
  - 0.5×、0.75× 负载无前缀、X=1e5 时，我方 P/E 偏高 10.8–11.9%，没达到 ≤ 5% 的标准。
  - 到拐点（1.0× = 1.04 req/s，Mooncake 1/3 分片前 1,200 条）时驻留只有约 150 GiB，只用了 512 GiB 的三成：带宽先耗尽，容量还剩大半。
  - ServeLoop `7d5d7a4` 有一个二次抢占的 bug（`engine.py:258-262`），对比时用 `FixedPreemptEngine` 修正，最小复现在 `scripts/sched_compare.py`；另打了前缀缓存提速补丁（调度结果逐轮一致，约快 193 倍）。以后用 ServeLoop 做实验都要注意，详见 sched-compare 第 2.3 节。
  - 紧容量那组两边没有对齐。它说明的是：紧容量时，预留空间（OP、准入水位）对磨损的影响很大。
- **方案 A**（在核心里加分块 prefill 和抢占）和**方案 B**（导入 ServeLoop 的调度结果，原型 `HbfWearReplayer`）目前都不做，以后需要时优先考虑 B。

### 5.4 中间层：地址安排的四层

1. **格式**：核心预设在 `frontend/kv/formats.py`（bf16、fp8、int4、int2、kivi4、kivi2、think、quest，int 和 KIVI 支持 `fused` 融合行）；mla、mla_fp8、loki、sparq 由扩展 `hbf/ext/kv_terms/formats.py` 注册。TensorSpec（`frontend/kv/tensors.py`）带 window、tier、role（data/aux/meta）、dequant_ops、attn_dims、logical_dims 等字段。
2. **布局**（`frontend/kv/layouts.py`）：
   - layer_contiguous；
   - vllm_interleaved：16 倍慢的冲突例子；
   - striped_contiguous：和 SPLASH 的相位一致；
   - striped_staggered。
3. **放置**（`frontend/kv/placement.py`、`policy.py`）：多请求的 packed（默认）、dedicated、vllm_pool；分区方式 none/channel/die；多 stack 的放置策略见 6.4 节。
4. **静态映射**（`device/address.py`）：§4.6 公式，是唯一实现。

逻辑地址 LPA 由前端确定，物理位置由静态映射算出来，后端按物理位置计时。

### 5.5 地址轨迹（前后端唯一接口）

- 文件：`addr.npz`（逐页）、`layers.npz`、`addr.json`（元数据，含 `resident` 常驻区间）。
- 列：`step, layer, subbatch, request, op(R/W/D), lpa, useful_bytes, burst_bytes, burst_runs, cls`。`cls` 的取值为 kv/prefill/flush/refresh/relocate/weight。
- `frontend/addrtrace.py` 的校验器检查 §5.4.1 写序和“不读未写页”。
- 新增字段时，MQSim、轮数模型和 HBFSim 三个后端要同步更新。

### 5.6 后端

| 后端 | 位置 | 用途 |
|---|---|---|
| 轮数模型 | `hbf/backends/rounds/` | **主力快速路径**：全部参数扫描、读轮数、利用率、MOCS/64 B/UCIe 协议约束、读时间估计（位于 HBFSim 与 MQSim 之间） |
| HBFSim | `hbf/backends/hbfsim/`，固定提交 `8ab183c`，补丁 `0001-die-blocking`、`0002-relax-geometry-limits` | **读路径的首选事件级计时核对**（单 stack 与多 stack，内存约 0.4 GB，比 MQSim 快 5–15 倍；写路径核对仍用 MQSim）；支持 R15 按列转换与每块 `(R, W, E)` 计数、R16 `--backend hbfsim` 与主机侧 `read_first`；12-01 加入按完成补发（`--hbfsim-submit`，`hbf run` 默认）和用户的原生多栈事件时钟（`--hbfsim-event-timing`） |
| MQSim-HBF | Python 驱动在 `hbf/backends/mqsim/`；上游源码在 `hbf/mqsim/`，固定提交 `51f0f2d` 记在 `hbf/mqsim.commit`（另有 `hbf/mqsim.sha256`）；补丁见 `hbf/patches/series` | **保守端对照**（ONFI 半双工），继续承担设备实际每块 `(R, W, E)` 计数（`T-HBFW4`）与设备内读优先调度（`write_order=read_first`）。1,024 plane 每进程约 4.2 GB |

**MQSim 补丁**：

| 类别 | 补丁 |
|---|---|
| 基础修正 | I1–I4（完成日志、物理时间线、解析修复、去掉 `cin.get`） |
| 命令时序 | T-ONFI |
| HBF 结构与命令 | T-PLANE（真实 die/plane 层级，最多 64 plane）、T-SUSP、T-CMD（HBF 命令模型）、T-CACHE（cache read） |
| 性能 | T-PERF（修掉 O(n²) 的 `list::remove`，提速约 3–4 倍：README 写约 3 倍，按每百万页 25 s → 6 s 算约 4 倍；结果逐字节不变） |
| 写入 | T-HBFW1–4（规范写规则、`HBF_WRITE_ORDER`、每块计数） |

### 5.7 寿命模型（`hbf/lifetime/`）

- **解析模型**和**段级事件模拟**两种。事件模拟用自适应时间量子，单元是段；包括：
  - 读计数，读满 X 触发刷新（relocate 或 replay）；
  - 保持期刷新；
  - 回收（evict 或 compact）、磨损均衡；
  - M5 写读干扰（gaps/fifo/suspend 等模式，阻塞单位可选 die 或 bank）；
  - 多 stack、写入前沿分组、准入与回收水位、前缀块缓存、prefill 写入到达过程；
  - 常驻权重区域（R14）。
- 时钟用轮数模型或 `ext/system` 的 Clock，每步耗时决定读次数和步频。
- **R6 的核对方式**：先用时间线前端生成缩小规模的页级轨迹，交给 MQSim 计数，和 Python 模型对照；然后用 Python 做全尺寸外推。

### 5.8 扩展（默认关闭）

- **`hbf/ext/system/`**：
  - GPU 计时：roofline，或 AIConfigurator 查表 `timing=aic`（R13）；
  - 重叠方式：serial、prefetch、ideal；
  - 装法：`attach = cascade | replace | hbf_only`，HBM 按“stack 数 × 每 stack 容量和带宽”建模（R13.5）；
  - HBM 容量检查；
  - 权重放置：`weights = hbm | hbf | split`（R14）。选项的配置节名是 `ext.system`，但 `WeightOptions` 和写入常驻权重的 `attach_weights` 在核心的 `hbf/frontend/weights.py`。
- **`hbf/ext/kv_terms/`**：第 3 阶段的逐项压缩（MLA、DSA 索引器、Loki、SparQ、kvspec 分组）。融合量化行是核心格式的参数。
- `tests/test_core_without_ext.py` 保证删掉扩展后核心照常运行。

### 5.9 外部工具及其角色

| 工具 | 是什么 | 在本项目中的角色 |
|---|---|---|
| HBFSim（FlashLabAE，MIT） | C++ 事件驱动模拟器：HBM4、多 stack、base die TSV/SRAM、ECC、64 B 突发、热、主机页级 FTL | **读路径的首选事件级计时核对后端**（单 stack 与多 stack，第 6 阶段 R15–R16 已改为按列存储并接入 `hbf run`/`hbf check --backend hbfsim`，默认开按 die 阻塞、支持主机侧 `read_first` 与 `block_counts.csv`）。内存约 0.4 GB，比 MQSim 快 5–15 倍；偏乐观端，与偏保守端 MQSim（ONFI 半双工）和中间的 rounds 共同构成误差带。刷新决策属于主机侧（§11.5），多天寿命模拟仍由段级寿命模拟器承担；页和 token 的对应仍由我们的前端完成 |
| ServeLoop（FlashLabAE，MIT，`7d5d7a4`） | vLLM 0.26 规则的调度器（连续批、分块 prefill、16 token 分页、抢占、前缀缓存）加放置策略 | 调度对比（sched-compare）；R13.5、R14 时序交叉核对。它的放置预设只有 all-hbm、weights-hbf-kv-hbm、weights-hbf-kv-hbf-cold，**没有热 KV 放 HBF 的预设**，所以 R13.5 用了自写驱动 |
| HBF-EventLab（上海交大） | OCP 离散事件模拟器 | 只借鉴了协议机制（MOCS、burst、触发顺序），并用它核对过协议模型（波数一致）。**不接入** |
| AIConfigurator（NVIDIA，Apache-2.0） | GPU 实测算子表（GEMM、context/generation attention、comm） | R13 查表计时。固定提交 `6cd6f96`，用 `scripts/aic_fetch.sh` 抽取成 npz，运行时只依赖 numpy |
| Mooncake 轨迹（Apache-2.0） | 真实线上请求级轨迹 | R7、R11、R12 的真实负载 |

**论文的实验输入**（11-29 讨论过，影响以后怎么跑实验）：

- 各论文 GPU 计算时间的来源（literature.md “实验输入从哪来”一表）：
  - **SPLASH 用 AIConfigurator 的 B200 实测表**，HyPAIC 扩展了 AIConfigurator，DASH 在 H100 上实测算子；
  - FlashAccel 用 LLMCompass，Exploring HBF 用 LLMSimulator，SlipStream 用 Accel-Sim；
  - 只有 FLINT 和 Potential Apps 用峰值乘 MFU 或 roofline。
- 访存模式大多由模型形状推出；用真实 GPU 采集的有：SPLASH 的稀疏选页、SlipStream（NVBit 采集访存页序）、FLINT 的 MoE 路由、HBFlex 的请求间隔。
- 我们选择查 AIConfigurator 的实测表，不用 LLMCompass。SPLASH 也用它，方便对齐。

### 5.10 代码规模

| 时间点 | `hbf/` Python 行数 | tests | scripts |
|---|---:|---:|---:|
| R12.0 后 | 17,269 | 9,082 | 4,367 |
| R14 后 | 19,929（+15%） | 10,462 | 5,777 |
| 最后一轮后（`d2ccc34`） | 20,217 | 10,666 | 5,776 |

R12.0 精简只减了 478 行（2.7%）。云端之前估计能减 10–15%，太乐观了。R12.0 的主要收获是放置决策和选项定义都只剩一处。R14 后又出现了重复代码。最后一轮把它们合并了，但新增的接线代码更多，`hbf/` 仍增至 20,217 行。

---

## 6. 重要讨论与结论（按主题）

### 6.1 plane 并行与读轮数

- 规范对 bank 读**没有“相同页偏移才能并行”的要求**。项目据此按各 bank 可独立寻址建模（项目解读，见 4.3 节）。SPLASH 也是这样做的（16 die × 64 plane，同步读轮内各 plane 独立寻址）。FlashAccel 用的是 lockstep megaplane（32 个 plane 读相同偏移）。
- 原版 MQSim 把一个 chip 当一个 plane。T-PLANE 补丁改成了真实的 die/plane 层级。
- 机制指标：
  - 读轮数 R = 各 plane 最大页数；
  - 理想轮数 R* = ⌈N/P⌉；
  - 利用率 N/(R·P)；
  - 不均衡 R/R*。
- 用户定调：先不看绝对时延，从机制看。

### 6.2 写放大、GC、读放大

- 器件不做 GC（§11.4），所以 KV 被淘汰后留下的失效页只能由主机整段回收，回收时要搬移有效页，这就是写放大。
- 回收单元是段；独占段（dedicated）在请求小于段时擦除放大很大：R12.1 中 4 stack、4K + 64 token、striped dedicated 的擦除放大为 7.878，但写放大是 1.0，没有搬移。
- 读放大：按页读，稀疏选中的 token 分散时，实际读的页比需要的多。

### 6.3 读写干扰（11-29 讨论）

1. **读干扰**是可靠性问题：同一块读满 X 次就要刷新。刷新是把整块从第 0 页起重写：规范描述的是原地址重放（§5.7），主机也可以写到别处。两种都会产生写入和擦除。
2. **写读阻塞**是性能问题：写入或擦除期间，同一位置的读要等。
3. **文献**：5 篇 KV-on-HBF 论文都没有量化读干扰，只有 FLINT 对只读权重做了（X 取 1e6）。项目模拟这些机制，就是要看它们的影响有多大。
4. **阻塞单位**：传统 SSD 一般整个 LUN 忙，但有 suspend；论文按 plane 算，是沿用模拟器“各 plane 独立”的简化。规范只要求刷新不和读在同一 die。见 4.3 节。
5. **已有结论**：
   - 只有 decode 刷写时，干扰 ≤ 0.1%；
   - prefill 写入或 X=1e5 的刷新：fifo 模式 +5–10%，gaps 模式 0.1–8%；
   - 不协调的随机擦除：tBERS 1 ms 时 +3–52%，10 ms 时 +100–1,750%，所以擦除需要在 die 之间协调。这是本项目的结论，规范 §11.5 只对交错刷新提出同类要求；
   - agentic 负载在 X=1e5 时，刷新写入是 KV 写入的 23 倍，成为第一磨损源。

### 6.4 多 stack

- 寿命模拟的 `--stack-policy` 取 `none | striped | per_request`，**默认 `none`**。
  - `none` 是旧的理想化做法：把负载按 stack 平分，只模拟一个 stack。所以 10.2 节的 `--stacks 4` 不是真正的多 stack 模拟。
  - `striped` 是跨 stack 条带。
  - `per_request` 是每个请求放一个 stack。选 stack 用 `--stack-assign least_loaded | hash`，默认 least_loaded；`--stack-hash-key session | prefix | request` 只在 hash 时生效。
  - 快照路径（`hbf run`）没有 `--stack-policy` 选项，固定按 striped。
- 跨 stack 条带改善时延和负载不均（R11.6，只在 0.5× 负载即拐点以下测过）。“不提高饱和吞吐”是讨论时的推断，没有实测；per_request 在 N=8 时负载不均 5.0–5.5 倍，饱和时吞吐可能更低。每个 stack 需要独立链路，共用一条 1,536 GB/s 链路会饱和。
- 按前缀 ID 哈希会让共享系统提示的流量涌进同一个 stack，磨损不均达到 5.43 倍。按会话哈希时，X=1e6 下 P/E 和 striped 基本持平；X=1e5 下高 7–13%，max/min 为 1.10–1.31。
- `prefix_scope = stack | global`：
  - global 表示共享前缀全局只存一份，跨 stack 读取；
  - R12.4（per_request least_loaded、4 stack、X=1e6）中 global 的 P/E 少 13.5%，但磨损不均从 1.145 升到 1.439；代价是 1,800 s 内约 240 TB 的跨 stack 读流量，而且那组没有启用共享链路上限。
- 页级时间线（`hbf/verify/timeline.py`）**只支持单 stack**，多 stack 配置会直接报错，所以多 stack 寿命结果目前没有逐页的 MQSim 核对。

### 6.5 装法与权重（11-29 用户提出）

- 以前的结果都隐含“加装”（cascade）：HBM 保持 B200 的 8 个 stack（180 GB、8 TB/s），HBF 另外挂上。
- 用户指出：真实系统可能**用 HBF 替换一部分 HBM**（如 4+4、1+7），或者全 HBF。这时 70B 的权重（BF16 约 140 GB）放不进 HBM，只能放到 HBF 上，和 KV 抢带宽，还要做权重块的读干扰刷新。由此加了 R13.5、R14。
- R14 的结果：
  - FLINT 参数下（X=1e6、每块 1,024 页、50 token/s），B=1 时单个热块写到 10 万次 P/E 约 23 天；同样 50 token/s 总吞吐、B=16 时约 362 天；
  - 23 天和 FLINT 报告的 MoE 热块 7–33 天同量级，但 FLINT 的 dense 模型是 1.0 年。我们算的是 dense 70B，刷新周期 19.6 s，比 FLINT dense 短很多，原因没查清（可能是每步每块读次数的口径不同），见 8.6 节；
  - 按理想磨损均衡算全盘平均，约 1.9 年（CSV 的 `dev_years_at_1e5`，不是模拟出来的权重轮换）。
- 张量并行（TP）先不做：每张 GPU 只存、只算 1/TP，还要加每层两次 all-reduce。只有要和论文的多卡大模型配置直接比时才需要；MoE（如 Qwen3-235B）还涉及专家并行。

### 6.6 调度简化

见 5.3 节。简化（固定槽位、不抢占）是项目自己的选择，不是规范要求；sched-compare 证明在拐点以下够用。

### 6.7 前缀缓存

- 前缀粒度：`--prefix-mode group | block`，**默认 group**（整组共享）。block 模式下按 `--prefix-block-tokens` 分块（16–512，默认 512）。
- 保留策略：`retain_kv = none | prompt | all`，云端提议默认 `all`，用户没有反对。
- 前缀效果很依赖数据集：Mooncake 对话轨迹的全部请求都共享 512 token 的通用系统提示（前缀块 0）；R11.6 所用前 3,600 条请求中，48.7% 是只带这个通用提示的单轮请求。前缀缓存不减少 decode 的读带宽，1.0× 负载下延迟大幅改善主要是拐点放大造成的。可以加 Mooncake toolagent 轨迹作对照（PLAN 的 T-TR2）；`scripts/download_mooncake.sh` 已经能下载 toolagent 轨迹。
- `--prefix-reads once`：共享前缀每步只读一次，可作为降低带宽的手段。只有寿命模拟有这个取值，它和 coalesced 等价；快照只有 coalesced 和 per_request。
- 两种读法：寿命模拟的默认值是 `per_request`（每个请求各读一遍），快照的默认值是 `coalesced`。

### 6.8 指标：拐点和活跃比例

- **拐点**：端到端时延在 0.75× 到 1.0× 负载之间突然变大。拐点以上的数值不稳定，只报告 SLO 下的拐点位置，不报告拐点以上的值。
- **活跃比例** = 带宽 × TPOT / 容量。
  - 单 stack、50 ms TPOT 时约 9.3%；SPLASH 为 26.7%、Exploring HBF 的 CONV+ 为 6.8%（这两个按 100 ms TPOT 算）。
  - 用户最初以为第 1 项要在拐点以上、容量不够的条件下测。依据 sched-compare：到拐点时驻留只用了容量的三成，带宽先耗尽，所以第 1 项应报告拐点位置和拐点以下的指标。
  - 用户问过这个指标是否有意义。结论：它是活跃工作集的上限，不代表每步都要读完全部容量。
- **第 1 项提议的指标**：
  - 主指标：TPOT SLO 下的最大并发和吞吐；
  - 解释性指标：活跃比例；
  - 真实负载下的容量构成：活跃 / 空闲缓存 / 空闲，需要给寿命模型加一点统计。

### 6.9 压缩 vs 稀疏（第 2 项怎么拆）

| 方法 | 绝对吞吐 | 活跃比例 |
|---|---|---|
| 压缩（倍数 c） | ×c | 不变；而且压缩同样帮助 HBM，会移动 HBF 和 HBM 的交叉点 |
| 稀疏注意力（读比例 s） | ×1/s | ×1/s |
| 分层、共享前缀只读一次 | 提高 | 改变 |

提议把第 2 项拆成三部分：

1. 只压缩：最大并发和吞吐、交叉点，并注明活跃比例不变；
2. 只稀疏：活跃比例、选页不均带来的读放大；
3. 两者叠加：页粒度冲突造成的损失。

### 6.10 GPU 计时

- roofline 假设 HBM 带宽效率 80%。R13 改为查 AIConfigurator 实测表后，HBM 上的 decode 注意力实际能用到 88–90% 的带宽。
- 因此长上下文下“8 stack HBF / 纯 HBM”的 TPOT 比值从 0.84–0.85 变成 0.95，HBF 的优势从约 15% 缩到约 5%。这是第 1 项结论需要注意的地方。
- 32K 大批量和 128K 的点超出了实测表的范围：B200 的 generation attention 表大约测到 batch × seq = 512K token，超出部分按最近实测点的带宽利用率外推。而且这些点的 KV 本身放不进 180 GB HBM，HBM 基线只是假设的对照。

### 6.11 文献

- 文献调研 9 篇：FlashAccel、SPLASH、Exploring HBF、FLINT、HBFlex、SlipStream、Potential Apps、HyPAIC、DASH。见 [docs/research/literature.md](research/literature.md)。
- 第四部分列出了五项实验建议对齐的条件：模型、上下文、TPOT 目标、器件参数、P/E 上限、X 取值（含 ∞）、3 年和 5 年质保期。
- **带宽不足在文献中的几种表现**（可考虑复现）：

| 表现 | 论文与数字 |
|---|---|
| 可读比例 | SPLASH 26%；Exploring HBF 95% 容量闲置 |
| plane 不均衡 | FlashAccel 1.52×；SPLASH 1.8–9.2×；HBFlex 5.97× |
| 时延与预取 | FlashAccel 关掉预取后吞吐降 55% |
| 写带宽 | Exploring HBF 写带宽为读的 1/100，KV 写占 TPOT 的 5–13.9%；FlashAccel 5.3% |
| 链路限制 | DASH 3.2 → 6.4 TB/s |

- **复现安排**：
  - 现在就能做：plane 不均衡（用 `ocp-16x64`）、按 SPLASH/Exploring 参数算可读比例、预取趋势；
  - R11/R13/R14 之后能做：Exploring HBF 主实验（1+7、权重放 HBF、KV 写入计入 TPOT）、DASH 链路；
  - 做不了：论文特有的硬件、MoE 权重预取。

---

## 7. 已有结果摘要

REPORT 里重构前的数字用旧默认配置（`64x16` 拓扑等）产出，要逐位复现需检出 tag。全部系统级和寿命结果都对应“加装”装法，除非另行说明。

**第 2 阶段 A（读路径）**：

- 单 stack 实际读带宽约 1 TB/s（另有 1.08–1.20 的开销系数），瓶颈在 bank。KV 大时 GPU 大部分时间在等（约 4 GiB 时超过 2/3，128K、B=16 时 99%），HBF 比 HBM 慢 1.1–6.4 倍，HBF 的价值在容量。
- 8 个 stack 在流式消费下和 HBM 相当；预取到 HBM 暂存会抵消这部分收益。
- 压缩：
  - 稠密读的收益跟字节比一致（kivi2 为 5.3 倍）；
  - 16 token 粒度的选页没有收益（kivi2 在 1% 预算下只有 0.62 倍），128 token 块能恢复到 2–2.8 倍；
  - Quest 的元数据在 1% 预算下开销是 4 倍。
- 冲突：vllm_interleaved 慢 16 倍；fcfs 主机顺序加 MOCS 256 慢 16 倍。
- MQSim 核对误差在 −4.7% 到 0 之间。

**第 2 阶段 B（写路径与寿命）**：

- 写序合法性：
  - packed、dedicated 始终合法；
  - layer_major 始终不合法（已在 R12.0 删除）；
  - vllm_pool 只有 2/12 个点合法；shuffled 全部不合法。
- 读并行损失 κ：packed ≤ 1.04；按层顺序刷写最高 11.3；die 分区在 B=8 时为 8 倍。
- 寿命（解析模型，8B、单 stack、并发 8）：
  - long32k 每天 416 次 P/E，P/E 上限 1e5 时约 241 天；
  - 收支平衡点的 X：chat 45K、long32k 87K、reasoning 524K、agentic 2.34M；
  - 块越大，agentic 越差（每块 1,024 页是 192 页的 4.5 倍）。
- 压缩：每百万 token 的 P/E 降 5.4 倍（kivi2），但满载时寿命天数只多 44%，因为收益大部分变成了吞吐。

**R5–R7**：

- MQSim 写补丁和 9 点写入干扰核对；
- 寿命的 MQSim 缩小核对与全尺寸外推；
- Mooncake 真实轨迹寿命（4 stack，X=1e5/1e6，P/E 上限 1e5，约 316–611 天，取决于前缀保留时间和是否稀疏；稀疏只测了 10% 一种比例）。单 stack 的结果另见 REPORT R7（稠密在 1.49 req/s 就饱和）。
- 第 2 阶段 B 的前提：REPORT 说 M4、M5 的数字“应视为初步结果”；dedicated 和 packed 的 κ 是 T-B7 之前跑的，需要重跑确认。

**R9/R10**：
- 第 2 阶段 A 的 15 点三方计时：HBFSim / MQSim 为 0.903–1.009，中位数 0.943；
- 写入干扰对比：按 die 阻塞时额外等待约 60 µs，按 plane 阻塞时为 0（REPORT R9 节）。

**R11**（多 stack，Mooncake 0.5× 负载）：

- striped 的 TPOT P90 随 N = 2 → 8 从 14.6 降到 5.0 ms；N=8 时 per_request 停在 15.0–16.4 ms。
- per_request 把写干扰的波及面降到 44–58%。
- 按会话哈希时，X=1e6 下 P/E 接近 striped（X=1e5 下高 7–13%）。

**R12**（都是小规模合成算例，单 stack 8 或 16 GiB、100–320 个请求，只在同组内比较）：

- 写入前沿按开始时间分组：每百万输出 token 的 P/E 从 1,117 降到 579；按输出长度分组为 771。
- 准入上限：搬移写入从 22.254 降到 0.012 GB/s。
- 两档水位分开设置：有效页搬移写入从 0.887 降到 0.669 GB/s（降 24.6%），P/E 降 6.9%。
- 前缀全局只存一份：P/E 降 13.5%。

**R13**：

- 插值和官方引擎对比：GEMM 和 context attention 误差 0%（因为照官方引擎的插值方法重写了一遍），generation attention 最大 2.84%。
- 第 1 项的变化见 6.10 节。

**R13.5**：

- HBFSim + ServeLoop 交叉核对：14 组最大误差 5.65%（目标 ≤ 15%）。全 HBM 的 6 组误差 3.0–5.6%；8 组混合配置（权重在 HBM、KV 在 HBF）误差 −0.08% 到 −0.89%。
- 初版报告的 8B 约 −11%、70B 约 −5%，是自写驱动的 bug：第 2 批（LM head）的 `issue_ns` 错误地传了第 1 批（4 层样本）的结束时间，凭空多出 4 层的等待，正好是 4/32 = 12.5% 和 4/80 = 5%。HBFSim 读 HBF 实际能到峰值的 99.1%。

**R14**：

- 和 ServeLoop 权重放置的时序对比误差 ≤ 1.7%。
- 刷新周期和解析式只差 0.18%。
- FLINT 量级对照见 6.5 节。
- 云端冒烟测试（未入 REPORT）：8B、agentic、单 stack、X=1e5、只模拟 0.3 小时（预热 0.1 小时），权重放 HBF 后 TPOT P90 从 84 ms 升到 99 ms，每天的 P/E 从 295 升到 320。

---

## 8. 当前进行中与待办

### 8.1 最后一轮修正（已完成）

下面是 11-29 晚交给本地 agent 的提示词原文，结果见 8.2 节：

```text
R13、R13.5、R14 已通过云端审查并合并：全量测试 683 项通过、1 项跳过（需真实 AIC 表，云端单独拉表后也通过）、3 项预期失败；默认设置下寿命模拟和 ext/system 输出与 R12.0 一致；云端独立拉取 AIC 表后，R13.4 的 144 行结果逐字节复现。先取回：在 refactor/modular 上执行 git fetch origin && git merge --ff-only origin/claude/hbf-kv-terms。

这一轮做完下面几项并推送，代码部分就结束。默认输出必须不变，测试通过就连续做，不用中途停，全部完成后统一汇报。

1. 新选项接入主命令（必须）
   a. hbf lifetime 目前只能设 --weights，不能选 attach、hbm_stacks、base_die_sram_mib、timing（以及 AIC 的 framework、version、tables_dir），寿命模拟因此跑不了替换和全 HBF 装法，也用不上查表计时。补上这些选项；timing=aic 时，prefill 速率也改用已注册的 gpu_aic。
   b. hbf run（以及 sweep 配置）没有 weights 选项：frontend/weights.py 的 attach_weights 只在测试里调用，weights_in_trace 也没有生产代码会设置。接入后 addr.json 带上常驻权重，rounds 和 MQSim 实际计入权重读取；meta 写入 weights_in_trace，hbf system 读取时不重复计算权重读时间。
   c. 按 R12.0 的做法，这些选项只定义一次（config_options 的 cli_option），system、lifetime、run 三个入口共用。

2. 核实 R13.5 交叉核对的误差原因
   REPORT 把 8B 混合配置约 -11% 的误差归因于 HBFSim 的映射表访问、ECC 解码和 224 B OOB。但这些是每页都有的开销，而 R14 的权重读在同一个模拟器里达到 HBF 峰值的 99.6%，说明这个归因不成立或不完整。按各组倒推，KV 读部分 HBFSim 稳定慢 11–16%，更像是自写驱动的问题（例如 64 页分块、逻辑页到 plane 的分布不均）。请核实（例如改变分块大小、统计各 plane 的读页数），修正 REPORT；如果确实是我们的时钟漏算了什么，写清楚漏了什么、对第 1 项有多大影响。

3. REPORT 小修
   - R13.3 写的是“b200_sxm 共 1,296 个点”，实际 CSV 含 b200、h100、h200 三种 GPU，改正；
   - R13.4 注明：B200 generation attention 表的实测范围约到 batch × seq = 512K token（如 B=8 × 64K），32K 的 B≥32 和 128K 的点都超出范围，AIC 按最近实测点的带宽利用率外推；这些 HBM 基线的 KV 本身放不进 180 GB HBM，是假设的对照。

4. 精简和清理
   - evaluate() 里共享链路下限的代码重复了三处；权重读的 round 数在 evaluate、Clock、frontend/weights.py 各算一遍。各合并成一处；
   - 旧的 hbm_fits / hbm_fits_hbf 与新的 check_hbm_capacity 是两套容量判断：输出列保持不变，计算只保留一处；
   - 删除 R12.0 漏删的 hbf/configs/256x4.xml、256x4-workload.xml，以及 hbf/device/config.py 里提到 256x4 的注释。

README 和 PLAN 由云端更新，这一轮不用改。
```

### 8.2 最后一轮的审查结果（11-29 晚，已通过）

- **测试**：全量 687 项通过、1 项跳过（需要真实 AIC 表）、3 项预期失败，与本地记录的 688 项一致。
- **默认输出**：
  - 寿命模拟（agentic、long32k × 1/4 stack）与 R14 逐项一致；
  - `ext/system` 的 144 组每步数值与 R14 完全一致。
- **第 1 项**：
  - `hbf lifetime`、`hbf run`、`hbf system` 的装法、计时、权重选项都由同一份定义生成，代码里不再有手写的 `--attach`、`--weights`、`--timing`。例外是寿命模拟的 `--shared-link-gb-s`：它是手写的跨所有 stack 的共享链路上限，和 SystemOptions 里 cascade 模式的同名选项含义不同，后者在寿命 CLI 里被跳过；
  - 云端实测 70B、`--attach replace --hbm-stacks 4 --timing aic` 能跑通：权重放 HBM 时提示 HBM 容量不足，`--weights hbf` 时容量检查通过；
  - 测试覆盖了 `hbf run --weights hbf` 的 `addr.json` 常驻区间、rounds 计入权重页、`hbf system` 不重复计算。
- **第 2 项**：原因是驱动 bug，修正后误差大幅下降，结论见第 7 节 R13.5。
- **第 3 项**：REPORT 的点数和外推说明已改正。
- **第 4 项**：
  - 重复代码已合并，但 `hbf/` 仍增加到 20,217 行，因为接线也加了代码；
  - `256x4` 的 xml 已删除。REPORT 设备配置表里的链接由云端改为指向 tag `baseline-pre-refactor`。
- **小问题（不影响结果）**：`tests/test_validation.py` 的 `test_t1_mapping` 改成了“xml 文件存在才检查”。如果以后误删了 `16x64.xml` 之类的文件，其中的 XML 一致性检查会静默跳过（映射模拟部分照常运行）。可以改为显式列出随仓库发布的拓扑预设。

### 8.3 代码阶段结束后的文档整理

这部分由云端负责：

1. ~~**README**~~（11-30 已完成：补上 R10–R14 的新功能、更新“已知简化”表和后端对比表）：
   - 补上 R10–R14 的新功能：多 stack、写入前沿分组、水位、前缀块缓存、prefill 到达过程、查表计时、三种装法、权重放 HBF；
   - 更新“已知简化”表；
   - 更新 PLAN 里的测试数（现在还写着 579）。
   - ~~CLI 帮助里引用了已经不存在的路径：`hbf/formats.py`、`hbf/kvspec.py`（`hbf/cli.py`、`hbf/lifetime/cli.py`），以及 `hbf/configs/gpus.json`（实际在 `hbf/ext/system/gpus.json`）。~~ 已在 `claude/code-cleanup` 分支改正（[code-review.md](code-review.md) 的 H 批，连同其他旧模块名一起），合进 master 后这一条就完成了。
2. ~~**PLAN.md**：更新“最后更新”行、第 5 阶段状态和任务表。~~ 11-30 已完成（第 6 阶段时一并更新）。
3. ~~**REPORT 拆分**：拆成“当前结论”（按五项组织，只放现行默认配置下的结论）和“历史记录”（各阶段过程、旧默认值下的数字、审查记录）。~~ 11-30 已完成：`REPORT.md` 是当前结论，原文移到 [report-history.md](report-history.md)，章节名不变。
4. ~~**`docs/local-runs.md`** 已过时：还写着 `claude/hbf-kv-study` 分支。改为 master 加 `refactor/modular` 的流程，以及现在的命令。~~ 分支流程和测试预期已在 `claude/code-cleanup` 改正（code-review.md 的 J1）；各任务的扫描网格还是第 2 阶段的，以后按需要更新。
5. **系统复查 R4–R9 的结果**：之前只做过抽查，没有完整审查。这是可选项，要不要做由用户决定。

### 8.4 实验方案讨论清单（代码完成后与用户讨论）

用户的原话：“等这个代码部分修改完了之后，咱们再讨论一下实验需要怎么跑。”需要讨论和决定的事项：

1. **比较哪几种装法**：
   - 纯 HBM（8 HBM）作为基线；
   - 加装（如 8 HBM + 8 HBF）；
   - 替换（如 4+4、1+7）；
   - 全 HBF。
2. **第 1 项的指标**：见 6.8 节（SLO 下的拐点、最大并发和吞吐、活跃比例、容量构成）。结论要在几何 × tR 的扫描范围内给出。代码方面，可能需要一个自动扫描拐点的脚本和容量构成统计。
2a. **精度**：已定不评测，引用原论文。
3. **第 2 项怎么拆**：只压缩 / 只稀疏 / 两者叠加，见 6.9 节。
4. **复现哪些论文的配置**：见 6.11 节；条件参照文献调研第四部分。
5. **第 3、4 项的口径**：同时报告开环（固定到达率）和闭环（固定并发）；P/E 上限、X 取值（含 ∞）、3 年和 5 年质保期。
6. **是否要张量并行和 Qwen3-235B 等大模型**（6.5 节）。
7. **是否加 Mooncake toolagent 轨迹**作前缀效果对照。
8. **`--prefill-write-model` 默认用哪种**：现在是 `average`，`arrival` 更真实。
9. **稀疏读的真实性**：合成选页没有热点集中，真实的稀疏注意力有热点页，影响读干扰。
10. **刷新怎么在 die 之间轮换调度**：§11.5 要求刷新不和读在同一 die。
11. **前缀读的计时简化**：时钟按每个请求的完整上下文计时，只在全局多 stack 路径里有合并读的计时。
12. **`--prefix-reads once`** 作为降低带宽的手段。
13. **是否系统复查 R4–R9 的结果**。

### 8.5 以后需要时再做（phase5-plan 第四节和 PLAN 任务表）

- HBM–HBF 动态分层：HBM 当 HBF 的缓存，包括迁移流量对寿命的影响。
- 方案 B：ServeLoop 调度导入器，把 `HbfWearReplayer` 正式化；方案 A：在核心里加分块 prefill 和抢占。
- 用 HBFSim 详细模拟链路和 HBM（做法见 [phase6-plan.md](design/phase6-plan.md) 第三节）。
- 第 6 阶段之后的迭代：HBFSim 的 `gaps` 写调度、刷新流量注入和读优先补丁，全 HBM 基线的开环模拟，拐点自动扫描，容量构成统计（phase6-plan 第三节；PLAN 任务 T-HS1–T-HS3、T-HBM0、T-KNEE、T-CAP）。
- 比 zone 更细的块级重映射（对应 SPLASH 的 RBT）对照模式，量化规范映射的代价。规范本身已有主机控制的 zone 级重映射（§11.4.1），项目目前也没有模拟。
- 有 GPU 之后：token 级轨迹采集（T-C1）、KIVI 和 StreamingLLM 的确定性适配器（T-C2）、计时校准。
- 张量并行的单卡份额；MoE 的专家路由。
- 更多请求级数据集（T-TR2：Azure、BurstGPT、Mooncake toolagent）。
- 事件模拟的 `vllm_pool` 和高并发 die 分区提速（T-B1v）。
- 第 3 阶段剩余的 K3–K7 独立实验（T-B5）。

### 8.6 已知限制和遗留问题

- **页级时间线只支持单 stack**，多 stack 寿命没有逐页 MQSim 核对（6.4 节）。
- **`hbf run --backend hbfsim` 不发放置写入**：带 `--alloc`、`--contexts`、`--generated` 等请求放置的运行，MQSim 会先按放置顺序写入（step −1），HBFSim 路径不写、把数据当作已驻留，只计读时间。读时延不受影响；要核对写入时序时用 MQSim，或以后补上（phase6-plan 第三节）。
- **时钟按每个请求的完整上下文计时**；合并的前缀读只在全局多 stack 路径里计时。
- **写读干扰的到达过程口径**（M5 arrival）在寿命模拟里是可选项，默认仍是平均速率。
- **AIC 查表**只覆盖 vllm 0.24.0 和 B200/H100/H200。权重放 HBF 的线性层仍用 roofline，因为 AIC 的 GEMM 表假设权重在 HBM。
- **REPORT 中重构前的数字**用旧默认配置，需要 tag 复现。
- **FLINT 对照的口径差异**：我们 dense 70B 的刷新周期比 FLINT dense 短很多，原因未查（6.5 节）。
- **TPOT 默认只用 rounds 的读时间**：`hbf run` 选 MQSim 或 HBFSim 时，事件级读时间只在报告里并排列出，不进入 TPOT（README 第 4 节有手动换算方法）；12-01 起 HBFSim 加 `--hbfsim-event-timing` 时 TPOT 改用 HBFSim 的逐层时间。
- **MQSim 仍按子批整批等待**：MQSim 的到达时刻在轨迹里预先排好（子批间隔 `interval_ns`），做不了按完成补发；和 HBFSim 补发结果比较时，MQSim 一侧要对照 `est_batches_ns`，HBFSim 一侧对照 `est_ns`。
- **快照路径里 `--write-order` 不起作用**：子批全读或全写且依次执行，读优先只在写干扰脚本里起作用（README 第 4 节）。
- **MQSim 写入运行不检查子批重叠**：开 `--hbf-write` 时，写子批超过 100 ms 的话，读可能越过同一页的写而不报错；目前的实验碰不到（phase6-plan 第三节）。

### 8.7 本交接文档的核对记录

11-29 晚派三个子代理分别核对本文，发现的问题都已改进正文：

- **规范**：页码和章节号全部正确。发现 2 处确定错误（4 KiB 交织其实可配置；第 13 章的分区只是建议）和约 12 处措辞问题。
- **仓库事实**：分支、提交号、路径、补丁、行数、链接都无误。发现 1 处确定错误（漏了 `wear=remap`）、1 处过时说法和约 10 处不严谨，主要是 `stack_policy` 默认值、前缀模式默认值和模块位置。
- **结果与历史**：数字都能对上出处。改正的是：
  - 口径：擦除放大和写放大混淆；sched-compare 的批大小一致只在无前缀组成立；FLINT 对照拿 dense 比 MoE；
  - 时间线：第 2、3 阶段的日期，以及遗漏的 K3–K7；
  - 重要遗漏：不评测精度、R12.0 有意保留的功能、ServeLoop 上游 bug、几何扫描决定、各论文的 GPU 计时来源。

---

## 9. 经验教训（给接手的 agent）

1. **上下文丢失后先查记录再下结论。**
   - 云端曾把“昨晚已决定接入 HBFSim”说成“刚发现它有这些功能”，被用户指出；云端查记录时还发现自己改了 PLAN 里的定案却没告诉用户，随后主动承认。
   - 拿不准时先查本文、`docs/design/` 和 git log。
2. **不要声称后台任务在运行，除非亲自确认过。** 云端曾说子 agent 在后台跑事件模拟，用户一问才发现早就停了。
3. **估计要保守。** R12.0 的精简估计 10–15%，实际只有 2.7%。
4. **推送前先 fetch。** 本地 agent 随时可能推送；用户担心过云端会覆盖本地的提交。
5. **对本地 agent 的报告要核实归因和公平性。** 以前查出过：
   - 对比两边读法不同；
   - 工作量不同（按时间比较而不是按完成相同工作量）；
   - 说法和 CSV 对不上；
   - 归因被同一模拟器的其他结果反驳；
   - 超出数据范围的点没注明。
6. **新功能要检查是否接进了主命令**，不要只看单元测试。
7. **用户关心的是“规范到底怎么要求”和“这是谁的选择”。** 回答时区分【规范】【借鉴】【本项目】【假设】，并给出规范页码。
8. **用户不希望把文献 agent 的提示词混进本地 agent 的计划**，也不希望代码没完成就写实验方案。
9. **低风险的改动不要停下来等审查。** 按 2.5 节的规则执行，减少轮次。

---

## 10. 常用命令

### 10.1 测试

```bash
python -m pytest -q -x -p no:cacheprovider
```

```bash
python -m pytest -q tests/test_golden.py tests/test_engine.py tests/test_quickstart.py
```

### 10.2 默认输出一致性检查

寿命模拟（在旧版本和新版本上各跑一遍，比较 `endurance_*.csv` 和 `report.md`，忽略运行耗时）：

```bash
for w in agentic long32k; do for n in 1 4; do python3 -m hbf lifetime --hours 0.5 --warmup-h 0.1 --workload $w --no-calibrate --stacks $n --rd-threshold 1e5 --output OUT/${w}_$n; done; done
```

GPU 计时：先用 `git worktree add <目录> <旧提交>` 建一个旧版本。参照 `scripts/r13_aic_compare.py` 的 `_analyze_one_layer_replicated` 生成每层的行，用默认的 `SystemOptions(overlap=...)` 调 `evaluate`，在两个版本上分别把 `result.steps` 存成 JSON 再比较。11-29 的检查覆盖了 3 种 GPU × 8B/70B × bf16/kivi2 × 8K/128K × 两种 stack 配置 × 3 种重叠方式，共 144 组。

### 10.3 AIConfigurator 表

需要一个装了 pyarrow 的环境；运行时不需要 pyarrow：

```bash
AIC_PYTHON=<装了 pyarrow 的 python> AIC_CACHE_DIR=<缓存目录> bash scripts/aic_fetch.sh
```

```bash
HBF_AIC_TABLES_DIR=<缓存目录>/tables python -m pytest -q tests/test_aic.py
```

### 10.4 常用子命令

- 统一入口 `python3 -m hbf {run,check,sweep,lifetime,system,interference}`，每个子命令都有 `--help`。
- 配置文件和 `--set` 覆盖见 README 第 7 节。
- ServeLoop 和 HBFSim 的构建见 `scripts/serveloop_build.sh`、`scripts/hbfsim_build.sh`，固定提交见 `hbf/serveloop.commit`、`hbf/hbfsim.commit`；MQSim 和 AIConfigurator 的固定提交在 `hbf/mqsim.commit`、`hbf/aic.commit`。

---

## 11. 文档索引

| 文档 | 内容 |
|---|---|
| [README.md](../README.md) | 研究问题、架构图、各机制及来源、已知简化、安装、快速开始、配置、地址轨迹格式、后端对比、数据集 |
| [PLAN.md](../PLAN.md) | 研究目标、阶段、模块状态、可认领任务、协作规则、主要接口 |
| [REPORT.md](../REPORT.md) | 按五项整理的当前结论、后端误差带、主要假设 |
| [docs/report-history.md](report-history.md) | 拆分前的 REPORT 全文：第 0 阶段到 R16 的过程、完整表格、旧默认值下的数字和审查记录（文中“REPORT 的 R9 节”等说法都指这里） |
| [docs/design/phase5-plan.md](design/phase5-plan.md) | 第 5 阶段 R10–R14 计划、实验讨论参考、以后再做、协作规则和停止规则 |
| [docs/design/phase6-plan.md](design/phase6-plan.md) | 第 6 阶段 R15–R17：11-30 的后端分工、HBFSim 后端接入，以及以后各版本的迭代方向 |
| [docs/code-review.md](code-review.md) | 11-29/30 代码审查：60 项精简、F1–F7 修复和验证记录 |
| [docs/design/restructure.md](design/restructure.md) | 第 4 阶段重构计划 R0–R9（已完成），含地址轨迹规范、扩展机制、T-PERF |
| [docs/design/sched-compare.md](design/sched-compare.md) | 我们的简化调度和 ServeLoop 的对比 |
| [docs/design/phase2a-decisions.md](design/phase2a-decisions.md)、[phase2b-design.md](design/phase2b-design.md)、[phase2b-decisions.md](design/phase2b-decisions.md)、[phase2b-sim-plan.md](design/phase2b-sim-plan.md) | 第 2 阶段的设计和决定 |
| [docs/design/phase3-kv-terms.md](design/phase3-kv-terms.md)、[phase3-decisions.md](design/phase3-decisions.md) | 第 3 阶段逐项压缩的设计（K1–K7）和决定 |
| [docs/research/literature.md](research/literature.md) | 9 篇论文调研：各论文的设计、模拟方法、参数、与我们的对照、五项实验建议条件 |
| [docs/research/aiconfigurator.md](research/aiconfigurator.md) | AIConfigurator 调研和接入方案 |
| [docs/research/params.md](research/params.md) | 器件参数假设和来源 |
| [docs/spec-unmodeled.md](spec-unmodeled.md) | 规范提到、但三个后端没有建模的行为（读重试、热节流、tR 波动、攒批计时器、临时封锁等）：规范原文、出处、我们的处理、对时间的影响和敏感度测试参考 |
| [docs/traces.md](traces.md) | 请求级和 token 级轨迹格式、Mooncake 获取方式 |
| [docs/cli-migration.md](cli-migration.md) | 旧命令行到新子命令的对照 |
| [docs/local-runs.md](local-runs.md) | 本地批量运行清单（分支流程和测试预期已更新；各任务的扫描网格仍是第 2 阶段的） |
| [docs/code-review.md](code-review.md) | 代码审查与精简记录（分支 `claude/code-cleanup`）：每项发现、改法、验证方法和结果，以及会改变输出、待决定的问题 |
