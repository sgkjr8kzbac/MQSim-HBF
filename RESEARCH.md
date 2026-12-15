# MQSim-HBF：LLM KV cache 放在 HBF 上的模拟平台

本项目研究把大语言模型推理的 KV cache 直接放在 **HBF（High Bandwidth Flash）** 上会怎样，器件行为以 **OCP HBF 规范 v0.7.0** 为准。它把推理时对 KV cache 的读写换算成对 HBF 的地址访问，再用闪存模型算出读要多久、写入和擦除让芯片磨损多快。

> **当前状态**：第 4 阶段重构（R0–R9）已完成；第 5 阶段（[docs/design/phase5-plan.md](docs/design/phase5-plan.md)，R10–R14）计划内的功能已实现并通过审查（含 11-30 代码审查修复），实验方案定下来后按需补代码；第 6 阶段（[docs/design/phase6-plan.md](docs/design/phase6-plan.md)，R15–R17）后端分工调整、HBFSim 按列转换与 `--backend hbfsim` 接入、拐点汇总脚本已完成。按五项整理的当前结论见 [REPORT.md](REPORT.md)，各轮过程和完整表格见 [docs/report-history.md](docs/report-history.md)，研究目标与进度见 [PLAN.md](PLAN.md)。重构前的旧默认行为可检出 tag `baseline-pre-refactor` 复现。
>
> **装法假设说明**：早期报告中的系统级与寿命基线默认采用**“加装”（cascade）**装法（保留完整 HBM，HBF 外挂专存 KV cache）。第 5 阶段 R13.5 / R14 已支持**替换（`replace`）**与**全 HBF（`hbf_only`）**装法、HBM 容量检查以及权重放 HBF（`--weights hbm|hbf|split`）。

---

## 1. 它回答哪些问题

| 研究问题 | 主要用到的部分 | 常用入口 |
|---|---|---|
| 1. HBF 读带宽够不够（与 HBM 的差距） | 快照路径：前端 → rounds 读时延（HBFSim / MQSim 抽查）→ `ext/system` 换算成 TPOT；可选装法（`--attach`）、多 stack（`--stacks`）和权重位置（`--weights`） | `hbf run`、`hbf sweep` 加 `scripts/knee_summary.py`（拐点与利用率）、`hbf check` |
| 2. 压缩能把带宽提升多少 | 同上，换 KV 格式（`kv.format`）或 `ext/kv_terms` 的方法 | `hbf sweep` |
| 3. KV 直接存在 HBF 上的寿命 | 时间线路径：请求流 → 调度 → 放置 → 寿命模型 | `hbf lifetime` |
| 4. 压缩带来的寿命提升 | 同上，换格式后对比 | `hbf lifetime --format bf16,kivi2` |
| 5. 现有 KV 系统与 HBF 的冲突 | 写读干扰（MQSim 写补丁、`interference.py`）、vLLM 式分页、前缀缓存、调度方式 | `hbf interference`、`hbf lifetime --alloc vllm_pool` |

---

## 2. 总体架构

```mermaid
flowchart LR
    subgraph IN["输入：访问从哪来"]
        SYN["合成访问模式"]
        TOK["token 级 access.csv"]
        REQ["请求级 requests.csv / Mooncake"]
    end

    subgraph FE["前端（扮演主机端软件）"]
        SCH["调度（时间线）<br/>什么时候读写什么"]
        ADDR["地址安排<br/>放在哪里<br/>格式 → 布局 → 放置 → 静态映射"]
    end

    AT[("地址轨迹<br/>前后端唯一接口")]

    subgraph BE["后端：只算时间"]
        RD["rounds<br/>主力解析模型，参数扫描"]
        HS["HBFSim<br/>读路径首选事件级核对（单/多 stack）"]
        MQ["MQSim-HBF<br/>保守端对照，每块计数与设备内读优先"]
    end

    LT["寿命模型<br/>段级事件模拟"]
    OUT["结果：读时延 / TPOT、P/E 次数、刷新量、写干扰"]

    SYN --> ADDR
    TOK --> ADDR
    REQ --> SCH --> ADDR
    ADDR --> AT
    AT --> MQ & RD & HS
    MQ & RD & HS --> OUT
    SCH -.->|"同一套规则，按段聚合"| LT
    RD -.->|"校准每步耗时"| LT
    MQ -.->|"核对每块计数（R6）"| LT
    LT --> OUT
```

几条设计原则：

- **前端决定“什么时候”和“放在哪”，后端只算时间。** 后端不重新安排数据位置。换调度来源、换压缩格式、换后端，彼此互不牵连。
- **前端就是主机端 FTL。** 按规范 §4.6，HBF 的地址是静态映射，设备内部没有 SSD 那样的 FTL。数据放在哪、什么时候回收和刷新，都由主机软件负责，在本项目里由前端的放置层承担。
- **默认即规范行为。** 不加开关时使用 `ocp` 拓扑（1,024 bank）、HBF 命令模型和规范地址顺序，所有轨迹都要通过规范合法性校验。
- **地址轨迹是唯一接口。** 前端只产出它，后端只消费它。
- **扩展默认关闭。** GPU 计时和第 3 阶段的高级 KV 方法放在 `hbf/ext/`，删掉整个目录，核心仍能工作。

### 两条路径

同一套地址安排，按研究问题组合成两条路径：

```mermaid
flowchart TB
    subgraph S["快照路径：读带宽（问题 1、2）"]
        S1["合成模式 / access.csv<br/>固定批大小与上下文"] --> S2["placement.py 生成某一步的快照<br/>B 个请求的页在哪"]
        S2 --> S3["pages.py：要读的 token → 去重后的页"]
        S3 --> S4["地址轨迹"] --> S5["rounds：每层读时延<br/>HBFSim / MQSim 抽查"]
        S5 --> S6["ext/system：TPOT（可选）"]
    end

    subgraph T["时间线路径：寿命与写干扰（问题 3、4、5）"]
        T1["请求级轨迹"] --> T2["timeline.py：逐页展开<br/>prefill 写、decode 刷写、释放、刷新、回收"]
        T2 --> T3["地址轨迹（缩小规模）"] --> T4["MQSim 核对：规则合法性、写干扰、每块计数"]
        T1 --> T5["lifetime/sim：同一套规则，按段统计<br/>全规模、几小时到几天"]
        T5 --> T6["每天 P/E 次数、刷新与写入之比"]
        T4 -.->|"R6：两种粒度结果一致"| T5
    end
```

---

## 3. 各部分的机制与来源

来源分四类：

- **【规范】**：OCP HBF v0.7.0 的条款，必须遵守；
- **【借鉴】**：其他系统或论文的成熟做法；
- **【本项目】**：本项目自己的建模选择。主要默认值在第 2B 阶段设计（[phase2b-design.md](docs/design/phase2b-design.md)）中提出，经确认后记录在 [phase2b-decisions.md](docs/design/phase2b-decisions.md)；
- **【假设】**：规范留给具体产品、取自文献的参数，出处见 [params.md](docs/research/params.md)。

### 3.1 输入

| 输入 | 提供的信息 | 来源 | 代码 |
|---|---|---|---|
| 合成访问模式 | 每步每个层和头读哪些 token：`dense`、`uniform_pages`、`uniform_tokens`、`sink_recent` 等 | 【本项目】，`sink_recent` 对应 StreamingLLM 一类的方法 | `frontend/trace/synthetic.py` |
| token 级轨迹 | 每行为第几步、哪层、哪个头、K 或 V、读哪段 token，可记录真实稀疏方法选出的 token | 【本项目】格式；需在 GPU 上采集，采集脚本待接入 | `frontend/trace/tokens.py` |
| 请求级轨迹 | 到达时间、prompt 与输出长度、512 token 块哈希（用于识别共享前缀） | 【借鉴】Mooncake FAST'25 公开轨迹 | `frontend/trace/requests.py` |

模拟器里没有 KV 的数值：模型形状加上格式位宽，就能算出每个 token 占多少字节、落在哪些页上。

### 3.2 调度（时间线）

调度回答“什么时候读写什么”。`verify/timeline.py`（逐页）和 `lifetime/sim/`（按段）使用同一套规则。

| 环节 | 做法 | 来源 |
|---|---|---|
| 到达 | 闭环（固定并发）、泊松分布或脚本（来自请求级轨迹） | 【本项目】 |
| 准入 | 固定槽位数，先来先服务；空间不够就排队，不抢占在跑的请求 | 【本项目】简化，与 vLLM 的差别见 [sched-compare.md](docs/design/sched-compare.md) |
| prefill | 默认分离式：KV 在别的节点算好，decode 开始前整体写入。可选同置式：整段串行计算，期间 decode 暂停，速率按 roofline 估算 | 【借鉴】PD 分离架构（Splitwise、DistServe、Mooncake）；roofline 见 params.md §6 |
| decode | 每个在跑请求每步生成 1 个 token；每步耗时由时钟给出：用 rounds 校准的读时延，或 `ext/system` 的 TPOT | 【本项目】 |
| 前缀共享 | 共享前缀只写一次、多请求引用；无人读后保留 TTL 秒，空间紧张时先被驱逐，再用时重算。默认按整组管理（`--prefix-mode group`）；`--prefix-mode block` 按块管理（块大小 `--prefix-block-tokens`，16–512 token）；请求完成后保留哪些 KV 由 `--retain-kv none\|prompt\|all` 决定 | 【借鉴】前缀缓存（vLLM APC 的块哈希链、SGLang RadixAttention）；按整组管理是【本项目】简化 |
| 多轮会话 | 会话历史可以保留，下一轮直接复用 | 【本项目】 |

### 3.3 地址安排：四层映射

```
token
  │ ① 格式：每个 token 占多少字节、拆成哪些张量（K、V、scale、元数据），放在 HBF 还是 HBM
  ▼
(层, 头, 张量, 块)        块 = 某个张量的一个 4 KiB page
  │ ② 布局：一个请求的块按什么顺序排成逻辑页
  ▼
单请求内的逻辑页
  │ ③ 放置：多个请求如何共享空间、按什么顺序写入
  ▼
LPA（主机地址）
  │ ④ 静态地址映射（固定公式，不可配置）
  ▼
(host 通道, die, bank, block, page)
```

例子：Llama-3.1-8B、bf16 下，一个头的 K 每个 token 占 128 × 2 B = 256 B，一页装 16 个 token。一个 token 的 KV 共 128 KiB，分散在 32 层 × 8 头 × K/V = 512 个页里。

| 层 | 做法 | 来源 | 代码 |
|---|---|---|---|
| ① 格式 | `bf16`、`fp8`、`int4`/`int2`、`kivi4`/`kivi2`、`think`、`quest`；扩展里还有 `mla`、`loki`、`sparq` | 【借鉴】KIVI（ICML 2024）、ThinK（ICLR 2025）、Quest（ICML 2024）、DeepSeek-V2 MLA 等 | `frontend/kv/formats.py`、`tensors.py` |
| ② 布局 | `layer_contiguous`（按层、张量、头分区连续存放）、`vllm_interleaved`（vLLM 式块表）、`striped_contiguous`（分区间留间隔，起点错开 bank）、`striped_staggered`（间隔取奇数，错开 host 通道） | 【借鉴】条带化来自 SPLASH，块表来自 vLLM；其余【本项目】 | `frontend/kv/layouts.py` |
| ③ 放置 | `packed`（默认，单一写入前沿，所有写入顺序追加）、`dedicated`（每个请求独占整段）、`hbm_decode`（decode 生成的 KV 留在 HBM）、`vllm_pool`（vLLM 式固定块池） | 只能顺序追加写来自【规范】§5.4.1；日志式追加写【借鉴】SSD 和日志结构文件系统；`vllm_pool`【借鉴】vLLM PagedAttention，按规范它不合法，用于研究问题 5 | `frontend/kv/placement.py`、`verify/timeline.py` |
| ③ 细节 | decode 新 token 先暂存在 HBM，凑满一页再写；共享前缀只写一次；可按寿命长短分开写入前沿（`--separate-prefix`、`frontiers="class"`；寿命模拟还可按开始时间或输出长度分组，`--lifetime-bucket start_time\|output_len`） | 【本项目】，暂存是因为闪存一页只能编程一次；按寿命分组【借鉴】HBFlex §5.4 | 同上 |
| ③ 多 stack | 寿命模拟：`--stack-policy striped`（每个请求跨 stack 条带）或 `per_request`（每个请求放一个 stack，`--stack-assign least_loaded\|hash`）；共享前缀每 stack 一份或全局一份（`--prefix-scope stack\|global`）。快照路径（`hbf run --stacks N`）按均衡条带计算，只模拟一个代表性的 stack | 【本项目】 | `frontend/kv/policy.py`、`placement.py` |
| ④ 静态映射 | 连续的 LPA 依次轮转到 host 通道、bank、die，高位决定块内偏移。规范 §11.4 规定器件不做垃圾回收、不搬移有效数据；磨损均衡只能重映射地址，可以由 base die 自己做（厂商自定），也可以由主机按 zone 做（zone 内数据须已失效），两种都只改变后续写入的物理位置。本项目不模拟这两种重映射，磨损均衡由主机选段（`wear=dynamic`）承担 | 【规范】§4.6、图 4、§11.4 | `device/address.py` |

布局为什么重要：由于第 ④ 层的轮转规则，一次 decode 要读的页在逻辑上越连续、越错开，越能分散到 1,024 个 bank 上并行读；挤在同一个 plane 上就要排好几轮。

### 3.4 地址轨迹与合法性校验

| 校验 | 来源 |
|---|---|
| LPA 不越界 | 【本项目】 |
| 不读未写入或已释放的页（表 12 错误 `0x7`） | 【规范】§5.4.3 |
| 块内严格顺序写；重写某块 page 0 前，该块所有页必须已释放（写 page 0 即擦除该块） | 【规范】§5.4.1 |

格式细节见第 8 节。

### 3.5 后端

三个后端消费同一份地址轨迹，按用途与建模位置分工（详见 [docs/design/phase6-plan.md](docs/design/phase6-plan.md)）：

- **`rounds`（主力）**：所有参数扫描（`hbf sweep`）都用它；计算轮数、利用率、MOCS/64 B/UCIe 主机协议约束和读时间估计，读时延位于 HBFSim 与 MQSim 之间。
- **`hbfsim`（读路径的首选事件级计时核对，单 stack 与多 stack）**：原生建模 base die 的 TSV/SRAM、ECC、64 B 突发和多 stack，内存约 0.4 GB，比 MQSim 快约 5–15 倍。按列存储转换器支持千万页级轨迹并导出 `block_counts.csv`（每块读/编程/擦除次数）；通过 `--backend hbfsim` 接入 `hbf run` / `hbf check`（默认打开按 die 阻塞补丁，可用 `--no-hbfsim-die-blocking` 关闭；`--write-order read_first` 在每个子批内做主机侧稳定读优先重排并在先写后读冲突时回退）。读请求默认按完成补发（`--hbfsim-submit refill`）：最多 `--hbfsim-inflight-pages` 页在途（默认每个 plane 2 页，对应规范 §5.3.1 第 7 条每 bank 两页缓存），每完成 `--hbfsim-refill-pages` 页（默认窗口的 1/8）就补发；同一步、同一层、同一类读完再开始下一段，含写的子批整批发出并等完。`--hbfsim-submit fence` 恢复逐子批整批等待（每批最多 `--batch-pages` 页，与 MQSim 和 rounds 的 `est_batches_ns` 同口径）。`hbf check --backend hbfsim` 按提交方式选对照：补发对 rounds 的整层估算 `est_ns`，整批等待对 `est_batches_ns`（`check.json` 的 `reference` 字段）。
- **`mqsim`（保守端对照）**：按 ONFI 半双工总线建模（命令、地址、数据共用窄总线轮流传输），继续承担它独有的两项能力——设备实际执行的每块 `(R, W, E)` 计数（`T-HBFW4`）与设备内读优先调度（`write_order=read_first`）。HBFSim 的读优先只在子批内部重排，越不过已经排队的写，所以写路径（读优先、写读干扰）的事件级核对仍用 MQSim。1,024 plane 每进程约 4.2 GB。

**三者差异**：OCP HBF v0.7.0 规定主机到 base die 为全双工 UCIe 总线（§4、§4.3），而 base die 到 core die 只说明经 TSV 由 base die 控制器调度（§4.3–§4.4），未规定半双工还是全双工。MQSim（ONFI 半双工）偏保守，HBFSim（命令与数据独立流水）偏乐观，rounds 在两者之间（例如稠密 128K：MQSim 1.32 ms、rounds 1.26 ms、HBFSim 1.20 ms）；实验报告把三者的差距作为误差带给出。

**选择后端与编译 HBFSim**：
- `hbf run` 可用 `--backend rounds`、`mqsim` 或 `hbfsim` 指定后端。`--analysis-only` 是 `--backend rounds` 的别名。
- `hbf check` 始终计算 `rounds` 估值，用 `--backend mqsim` 或 `--backend hbfsim` 选择对照后端。两条命令在配置文件和参数均未指定后端时默认使用 MQSim。
- HBFSim 需先编译一次：`bash scripts/hbfsim_build.sh`（拉取锁定提交 `hbf/hbfsim.commit`、打入 `hbf/patches/hbfsim/` 补丁并编译到 `.build/hbfsim/`，约 30 s）。只对 MQSim 有意义的选项（如 `--cache-read`、`--read-plane-ns`、`--coalesce-ns`、`--plane-rule`、`--hbf-write`、ONFI 覆盖）在 `--backend hbfsim` 下会显式报错拒绝。

```bash
bash scripts/hbfsim_build.sh
python3 -m hbf check --backend hbfsim --layers 2 --context 131072
```

需要用 HBFSim 的逐层设备时延计算 TPOT 时，加 `--hbfsim-event-timing`。该选项要求 `--model`，适用于采用静态地址布局的只读 decode 轨迹。它按 `--stacks` 生成原生多栈地址，每层的 KV 和 HBF 权重页送入同一个 HBFSim 会话，提交方式见上文 `hbfsim` 条目里的 `--hbfsim-submit`（默认按完成补发，四栈 `ocp-16x64` 时最多 8,192 页在途、每完成 1,024 页补发）。输出 `layers.csv` 和 `system_steps.csv`，`hbf system` 复算时也读取该设备时延。

`--hbfsim-speed-grade 1|2|3` 按 OCP HBF v0.7.0 表 4 设置 UCIe 主机接口。三档的单栈峰值分别为 0.384、1.536 和 3.072 TB/s，满配主机通道数分别为 8、16 和 16。`--aggregate-gb-s` 和 `--read-ns` 分别控制栈内 NAND 通道总带宽和页读时延。下面的 `ocp` 例子采用规范 §4.6 图 4 的地址映射，以及仓库默认的 1,024 GB/s 栈内带宽和 4,096 ns 页读时延。只切换到 Grade 3 时，介质参数仍按这组默认值取值。Grade 1 可用 `--topology ocp-8ch --hbfsim-speed-grade 1`，该预设的 bank 数和容量均为 `ocp` 的一半，默认栈内带宽为 512 GB/s。

省略 `--hbfsim-speed-grade` 时，最多 8 个主机通道默认 Grade 1，更多主机通道默认 Grade 2。扫 NAND 带宽时主机档位保持固定，运行配置会记录实际采用的档位。复现旧运行时，可从其 `meta.json` 的 `geometry.speed_grade` 取值显式传入。

评估 Grade 2 的更快介质情景时，可用 `--aggregate-gb-s 1536 --read-ns 2048`。这组取值给 1,024 个 bank 留出足够的理想阵列读速率，实际模拟吞吐仍由设备流水线和请求分批决定。使用 `--timing aic` 时，HBM 驻留权重的算子查 AIC 表，对应 HBF 权重的 GPU 计算采用解析估算。

```bash
python3 -m hbf run --backend hbfsim --hbfsim-event-timing --hbfsim-speed-grade 2 \
  --topology ocp \
  --model llama-3.1-70b --gpu b200 --timing aic --attach replace --hbm-stacks 4 \
  --stacks 4 --batch 4 --context 131072 --format bf16 --layout striped_contiguous \
  --weights split --weight-hbf-layers 36 --kv-consume staged --strict-hbm-fit
```

| 后端与机制 | 做法 | 来源 |
|---|---|---|
| **rounds** | 同一个 plane 上的读要排队，按需要几轮才读完来估算时间；包含主机协议约束（MOCS、64 B 读突发、UCIe 档位、发射顺序） | 【本项目】方法；协议约束来自【规范】§5.1.2.1 等 |
| **HBFSim** | 外部 C++ 事件模拟器，`raw-physical` 按列转换，默认按完成补发（可选逐子批整批等待）；原生建模 base die TSV/SRAM、ECC、64 B 突发与多 stack；导出 `block_counts.csv`；支持主机侧 `read_first`，设备侧修改见 [HBFSim 补丁清单](hbf/patches/hbfsim/series) | 【借鉴】FlashLabAE/HBFSim（MIT） |
| **MQSim-HBF** | CMU SAFARI 的 SSD 模拟器，ONFI 半双工逐命令事件模拟；共 14 个补丁，见 `hbf/patches/series` | 【借鉴】MQSim（FAST 2018） |
| `T-PLANE` | 扩展到每 die 64 个 plane；Python 侧的多 plane 读规则为 `independent`（任意块和页）；写和擦除始终要求同块号、同页号 | 写和擦除的同页约束来自【规范】§11.2.2；历史对照的 `lockstep` 仍保留在 C++ 补丁中 |
| `T-CMD` | 多 plane 读命令的开销为单 plane 命令加 (n−1)·δ，而不是按 ONFI 逐页累加；同一时间窗内到达的读合并成一条命令 | 【本项目】；δ 没有公开数据，是【假设】，按敏感性参数扫描 |
| `T-CACHE` | 读的感测和传输可以重叠（双缓冲） | 【规范】§5.3.1 |
| `T-HBFW1`–`T-HBFW4` | 静态地址映射（不再由 MQSim 的 FTL 重新映射）；page 0 自动擦除；设备内写入调度 `read_first` 或 `fifo`；关闭 MQSim 自带的垃圾回收；导出每块读、写、擦除计数 | 【规范】§4.6、§5.4.1、§11.5 |
| `T-PERF` | 修掉完成队列的 O(n²) 查找，结果逐位不变，速度约提升 3 倍 | 【本项目】 |

### 3.6 寿命模型

代码在 `hbf/lifetime/`。

| 机制 | 做法 | 来源 |
|---|---|---|
| 段 | 擦除的物理单位是每个 bank 里的一个 block（256 页 × 4 KiB = 1 MiB）。由于 ④ 的轮转规则，各 bank 上同块号的 block 会被一起写满，所以寿命模型把它们当作一个段统一管理：默认 1,024 bank，即 1 GiB；`--partition channel` 为 64 bank（64 MiB）、`die` 为 16 bank（16 MiB）。段越小回收越细，但单个请求的读并行度越低 | 【借鉴】SSD 的 superblock；按通道划分对应【规范】§13.2.2 专用通道模型 |
| 擦除计数 | 打开一个段等于写它每个 block 的 page 0，每个 block 的 P/E 加 1 | 【规范】§5.4.1 |
| 回收 | 空闲段低于水位（默认 2 + 一个最大请求所需的段数）时回收：选有效页最少的段（`greedy`）或用 cost-benefit 公式；空闲前缀直接丢弃（`evict`），其余有效页搬到写入前沿。可加准入水位（`--admission-cap`）和驱逐、压缩水位（`--evict-watermark`、`--compact-watermark`）。这是主机侧回收（主机读出再写回）：规范 §11.4 只规定器件不做回收，没有禁止主机做，代价是占用读写带宽和 P/E | 【借鉴】日志结构文件系统与 SSD 垃圾回收（LFS 的 cost-benefit） |
| 读干扰刷新 | 一个块被读满 X 次就把它的有效页搬走；X 由产品决定，默认扫描 1e5、1e6、1e7 | 计数与刷新责任来自【规范】§4.4、§11.5；X 是【假设】 |
| 保持期刷新 | 数据存放超过保持时间（默认 24 h）就重写 | 【规范】§9 表 33 保证上电保存 24 h（85 °C），§11.5 说一般每 24–48 h 刷新；实际产品可能更长，可扫描或关闭，见 params.md |
| 写读干扰 | 解析模型：主机把编程和擦除放进读的空闲间隙（`gaps`，默认），另有 `fifo`、`suspend` 等对照模式；**同时报告按 die 阻塞（保守端，§11.5）与按 bank/plane 阻塞（乐观端）的均值及单步最大尾延迟 `max_step_extra_ns`**；MQSim（`ocp` vs chip 当 plane）与 HBFSim（补丁开/关）均实测对照 | 【规范】§11.5 只要求刷新命令和读命令不同时发到同一个 die；把按 die 阻塞推广到所有编程和擦除，是【本项目】的保守推断（§11.2.2 要求同 die 各 bank 同页号写，写入本来就以 die 为单位）。按 plane 阻塞对齐论文；规范没有编程/擦除挂起，`suspend` 是产品特性 |
| 校准与外推 | R6：时间线逐页展开 → 缩小规模的 MQSim 核对（每块计数逐块一致，P/E 误差 ≤ 4.04%）→ Python 全规模外推 | 【本项目】 |

### 3.7 扩展（默认关闭）

| 扩展 | 作用 | 来源 |
|---|---|---|
| `ext/system` | GPU 计时：roofline（默认）或查 AIConfigurator 实测算子表（`--timing aic`，B200/H100/H200）；prefill 速率、decode TPOT、TPOT 时钟。HBM 按 stack 建模，三种装法（`--attach cascade\|replace\|hbf_only`、`--hbm-stacks`）并检查 HBM 容量；权重放置 `--weights hbm\|hbf\|split`。GPU 参数见 `ext/system/gpus.json` | 厂商数据表；MFU 取值见 params.md §6；AIConfigurator（NVIDIA，Apache-2.0） |
| `ext/kv_terms` | 第 3 阶段方法：MLA、Loki、SparQ 等格式，层和头的分组，选择真实性，按通道选择，分组放置与前缀别名 | 各方法原论文，见 [phase3-kv-terms.md](docs/design/phase3-kv-terms.md) |

扩展与核心通过同一个注册表（`hbf/registry.py`）接入，核心代码不直接导入 `hbf.ext`。删除 `hbf/ext/` 或设置 `HBF_NO_EXT=1` 后，MQSim 模拟、rounds 分析和核心寿命外推照常工作，由 `tests/test_core_without_ext.py` 守卫。

---

## 4. 已知简化与待定设计

| 项 | 现状 | 影响 | 状态 |
|---|---|---|---|
| 调度 | 没有分块 prefill、token 预算和抢占 | 拐点以下（≤ 0.75× 负载）且容量充足时与 ServeLoop 一致；近饱和或紧容量时失真 | 已定案：保持现有简化调度，见 [sched-compare.md](docs/design/sched-compare.md) |
| prefill 写入时间 | 时间线把整段 prompt 在一步内写完（偏突发）；写读干扰模型默认按平均速率摊开（偏平滑），`--prefill-write-model arrival` 按 KV 实际到达过程 | 写读干扰（问题 5） | R12 已加 `arrival`；默认用哪种待讨论（handoff 8.4 第 8 条） |
| 前缀粒度 | 默认按整组命中和驱逐；`--prefix-mode block` 按块（16–512 token），vLLM 按 16 token 块 | 前缀命中率、读干扰集中程度 | R12 已做 |
| 段大小 | 默认 1 GiB；紧容量下回收写放大高 | 紧容量寿命 | R12 已加准入水位、寿命分组前沿与 `dedicated` 对照 |
| 多 stack | R11 已加 stack 维度：`--stack-policy per_request \| striped`，每个 stack 单独计时、取最慢的 stack，可选每 stack UCIe 档位与共享链路上限；N = 1 时输出不变 | `per_request` 下共享前缀默认每个 stack 各存一份（`--prefix-scope global` 改为全局一份）；快照路径只按均衡条带计算 | R11 已做，审查修正已合入 |
| 规范解读 | §5.4.1 第 4 条“通道分配的地址范围内不能跳写”按“每个 NAND 块内顺序写”理解（[phase2b-decisions.md](docs/design/phase2b-decisions.md) 第 1 条） | 若按字面理解为整个通道范围顺序写，每个通道只能有一个写入前沿，`dedicated` 和分前沿都不合法 | 报告中两种读法都列出 |
| token 级真实轨迹 | 需 GPU 采集 | 基于打分的稀疏方法（Quest、H2O 等） | 等 GPU 环境 |
| 器件参数 | tR、tPROG、tBERS、每块页数、P/E 上限、X 由产品决定 | 所有绝对数值 | 结论按参数扫描范围给出 |
| HBFSim 后端 | 写调度只有 FIFO，加子批内的主机侧读优先；`hbf run --backend hbfsim` 不发请求放置的写入，数据视为已驻留 | 写读干扰和写入时序的事件级核对仍用 MQSim | 以后：`gaps` 写调度、刷新流量注入、读优先补丁（phase6-plan 第三节） |
| TPOT 用的读时间 | `hbf run` 选 MQSim 或 HBFSim 时，TPOT 默认仍按 rounds 的读时间（整层连续读出，`est_ns`）计算，事件级后端的读时间在 `report.md` 和 `steps.csv` 里并排列出；HBFSim 加 `--hbfsim-event-timing` 时 TPOT 改用 HBFSim 的逐层时间 | MQSim 和 `--hbfsim-submit fence` 按子批（最多 8,192 页）整批等待，与 `est_batches_ns` 同口径；HBFSim 默认按完成补发，与 `est_ns` 同口径。重叠方式为 `serial` 时可手动换算：TPOT ≈ rounds 的 TPOT +（`hbfsim_ns` 或 `mqsim_ns` − `hbf_read_est_ns`） | 12-01 加入按完成补发 |
| 快照路径的 `--write-order` | `hbf run` / `hbf check` 的每个子批全是读或全是写，子批依次执行（MQSim 间隔 `interval_ns` = 100 ms，HBFSim 等上一批完成），读到达时没有排队的写，`fifo` 与 `read_first` 结果相同 | 快照路径只测纯读时间。读优先的效果只在写干扰脚本（`scripts/r5_write_interference.py`、`scripts/r9_hbfsim_compare.py`）里体现；第 5 项写干扰的默认数字来自解析模型 `gaps` | 设计如此 |
| 全 HBM 基线 | 快照路径每个点都给出同条件下全 HBM 的 TPOT 和 HBM 是否装得下；没有按 HBM 容量限制准入的开环模拟 | 全 HBM 的拐点只能用闭环口径 | 以后（PLAN 任务 T-HBM0） |
| 拐点 | 手动扫批大小，`scripts/knee_summary.py` 取 SLO 内的最大批，不外推 | B* 的精度取决于网格密度 | 需要时再做自动加密（T-KNEE） |

第 5 阶段（[phase5-plan.md](docs/design/phase5-plan.md)，R10–R14）已处理前几项；以后的迭代见 [phase6-plan.md](docs/design/phase6-plan.md) 第三节和 PLAN 任务表。

---

## 5. 安装

- **系统与核心依赖**：Linux；Python 3.11+、`numpy>=1.24`。
- **MQSim 后端**：`g++`（C++11）、`make`、`git`、GNU time（`/usr/bin/time`）。仓库内含固定版本 MQSim 源码和 SHA-256 清单，构建无需联网；首次运行时自动在 `.build/` 校验、打补丁并编译，约 10–30 s。
- **HBFSim 后端（可选）**：`g++`（C++20，如 GCC 13+）、`cmake`（3.20+）、`ninja`（可选）。用 `scripts/hbfsim_build.sh` 拉取锁定提交并编译到 `.build/hbfsim/`，约 30 s。
- **测试**：`pytest`（`requirements-dev.txt`）。

```bash
python3 -m pip install .
```

```bash
python3 -m pip install -r requirements-dev.txt
```

```bash
bash scripts/hbfsim_build.sh
```

---

## 6. 快速开始

统一入口是 `python3 -m hbf <子命令>`，子命令有 `run`、`check`、`sweep`、`lifetime`、`system`、`interference`。旧入口对照见 [docs/cli-migration.md](docs/cli-migration.md)。

最小 MQSim 运行（产出 `addr.npz`、`layers.npz`、`addr.json` 和 `config.json`）：

```bash
python3 -m hbf run --layers 1 --heads 2 --context 512 --blocks-per-plane 32
```

rounds 估算加 MQSim 抽查，输出 `check.json`：

```bash
python3 -m hbf check --layers 1 --heads 2 --context 512 --blocks-per-plane 32 --mode uniform_pages --fraction 0.25
```

只跑 rounds（不编译 MQSim 或 HBFSim），比较独立 plane 和 16 plane 联动：

```bash
python3 -m hbf run --backend rounds --layers 4 --context 8192 --mode uniform_pages --fraction 0.05 --plane-group 1 --plane-group 16
```

用 `--set section.key=value` 覆盖配置：

```bash
python3 -m hbf run --set backend.name=rounds --set kv.model=llama-3.1-8b --set kv.layout=striped_contiguous --set kv.context=8192 --set kv.format=kivi2 --set placement.batch=8 --set ext.system.gpu=b200
```

启用主机协议约束（UCIe 档位 2、每通道 MOCS = 256、`fcfs` 发射顺序）：

```bash
python3 -m hbf run --analysis-only --layers 4 --context 8192 --mode sink_recent --layout striped_contiguous --mocs 256 --host-order fcfs --ucie-grade 2
```

寿命解析模型：

```bash
python3 -m hbf lifetime --analytic --no-calibrate --model llama-3.1-8b --format bf16,kivi2 --workload long32k --rd-threshold 1e6
```

每次运行末尾会打印输出目录（省略 `--output` 时写入 `runs/`），并保存完整的 `config.json` 和 `meta.json`。全部选项见 `python3 -m hbf <子命令> --help`。

测试：

```bash
python3 -m pytest -q -m 'not scale'
```

```bash
python3 -m pytest -q
```

常规回归会使用 MQSim 和 HBFSim，首次构建需准备编译工具和网络。第二条命令还包含规模测试。

> **内存提示**：1,024 plane（每 plane 512 块）的 MQSim 进程峰值内存约 4.2 GB，同一时间只运行一个。rounds 和 HBFSim（约 0.4 GB）可以并行。

---

## 7. 配置文件与子命令

一次运行可以用一个 TOML 或 JSON 文件描述，分 7 个节，再用 `--set section.key=value` 临时覆盖：

```toml
[device]
topology = "ocp"              # 32 core 通道 × 2 die × 16 bank = 1,024 bank
pages_per_block = 256         # 假设值，见 hbf/configs/parameters.json

[trace]
mode = "uniform_tokens"
select_tokens = 16
fraction = 0.05
seed = 1

[kv]
model = "llama-3.1-8b"
layout = "striped_contiguous"
context = 8192
format = "kivi2"

[placement]
batch = 8
alloc = "packed"

[backend]
name = "rounds"               # "rounds"、"mqsim" 或 "hbfsim"

[ext.system]
gpu = "b200"
attach = "cascade"
kv_consume = "staged"
overlap = "serial"
```

下表中的 `item2-compression.json` 是历史实验网格，使用其原有数据路径。使用级联和 HBM 暂存的六组扫描见 [当前示例](examples/sweep.json)。

| 子命令 | 用途 | 示例 |
|---|---|---|
| `hbf run` | 一次完整模拟或 rounds 分析 | `python3 -m hbf run examples/run.toml --set kv.format=fp8` |
| `hbf check` | 同一份地址轨迹同时跑 rounds 和事件级后端（默认 MQSim，`--backend hbfsim` 换成 HBFSim），输出 `check.json` | `python3 -m hbf check --backend hbfsim --layers 2 --context 4096` |
| `hbf sweep` | 按 JSON 网格扫描配置，汇总 `summary.csv` | `python3 -m hbf sweep evidence/grids/item2-compression.json --output runs/sweep` |
| `hbf lifetime` | 解析稳态（`--analytic`）或事件模拟（`--hours N`）寿命评估 | `python3 -m hbf lifetime --hours 24 --workload long32k` |
| `hbf system` | 对已有运行目录重算不同 GPU、重叠策略下的 TPOT（需要 `ext/system`） | `python3 -m hbf system RUN_DIR --overlap prefetch:1 --kv-release query` |
| `hbf interference` | 对已有运行目录计算写入与刷新干扰的解析近似 | `python3 -m hbf interference RUN_DIR --write-gb-s 2.5` |

第 1、2 项的拐点汇总：`python3 scripts/knee_summary.py SWEEP_DIR --slo 50`。它读 `hbf sweep` 的输出，按除批大小以外的参数分组，给出每组的拐点批大小 B*、TPOT、吞吐、KV 占用、容量利用率和 HBF 带宽利用率。

- `summary.csv` 中的 `tokens_per_s_hbf` 和 `tokens_per_s_hbm` 按总输出 token 数除以总耗时计算。逐步速率的算术平均另存为 `mean_step_tokens_per_s_hbf` 和 `mean_step_tokens_per_s_hbm`。拐点表对不同种子的实验等权平均。
- `kv_bytes` 统计 HBF 驻留 KV，跨层共享页只算一次。每步平均 HBF 读量 `hbf_read_bytes` 等于 KV 传输量与权重传输量之和，分别见 `hbf_kv_transfer_bytes` 和 `hbf_weight_transfer_bytes`。单栈模拟多栈时，KV 按总批量与模拟批量之比折算，权重按全部分片计算一次。
- `tested_batches` 包括容量超限和运行失败的批量。任一种子超限或失败，该批量就不参与选点。超限批量列在 `hbm_infeasible_batches`，其他失败列在 `failed_batches`。有达标点且存在其他失败时标记 `incomplete`。旧版精简结果若缺少恢复权重或跨层复用所需的数据，相关指标可能留空，需重新运行扫描。

寿命模拟的常用选项：

| 选项 | 含义 |
|---|---|
| `--alloc` | 放置策略：`packed`、`dedicated`、`hbm_decode`、`vllm_pool` |
| `--partition` | 段大小：`none`（1,024 bank）、`channel`（64）、`die`（16） |
| `--prefill` | `disaggregated`（默认）或 `colocated` |
| `--reclaim`、`--victim` | 回收方式（`evict`、`compact`）和选段规则（`greedy`、`cost_benefit`） |
| `--rd-threshold`、`--retention-h` | 读干扰阈值 X、保持期 |
| `--requests-csv`、`--requests-retain-s` | 请求级轨迹、前缀保留时间 |
| `--separate-prefix` | 共享前缀使用独立写入前沿 |
| `--stacks`、`--stack-policy`、`--stack-assign`、`--prefix-scope` | stack 数与多 stack 放置（`--stack-policy` 默认 `none`：按 stack 平分负载、只模拟一个 stack） |
| `--prefix-mode`、`--prefix-block-tokens`、`--retain-kv` | 前缀按整组或按块管理、块大小、完成后保留哪些 KV |
| `--prefill-write-model` | 写读干扰里 prefill 写入按平均速率（`average`，默认）或按到达过程（`arrival`） |
| `--lifetime-bucket`、`--admission-cap`、`--low-watermark`、`--evict-watermark`、`--compact-watermark` | 按寿命分组的写入前沿、准入与回收水位 |
| `--m5`、`--block-unit` | 写读干扰模型（默认 `gaps`）与阻塞单位（`die` 或 `bank`） |
| `--gpu`、`--timing`、`--attach`、`--hbm-stacks`、`--weights` | TPOT 时钟的 GPU、计时方式、装法和权重位置（需要 `ext/system`） |

寿命事件模拟的 `mean_scheduled_tpot_ms` 是解码时钟实际使用的平均步时，计入上一量子的干扰反馈。
`tpot_m5_ms` 则用各量子的干扰估算汇总。时间序列的 `scheduled_tpot_ms` 记录最近完成量子的时钟步时。

---

## 8. 地址轨迹格式（前后端唯一接口）

定义在 [hbf/frontend/addrtrace.py](hbf/frontend/addrtrace.py)，落盘为三个文件：

1. **`addr.npz`**：逐页操作记录，按 `(step, layer)` 组织。

   | 列 | 类型 | 说明 |
   |---|---|---|
   | `step`、`layer`、`subbatch` | `int64` | 所属步、层和提交子批；`step = -1` 表示 prefill 或初始化写入；各后端按这三列统一赋到达时刻 |
   | `request` | `int64` | 快照轨迹中的请求编号，从 0 开始。合并后的多请求读、共享前缀写和其他无单一归属的操作记为 -1 |
   | `op` | `U1` | `R` 读、`W` 写、`D` 逻辑释放（不发器件命令，只更新页存活状态；擦除不单列，写 page 0 时按 §5.4.1 自动触发） |
   | `lpa` | `int64` | 主机地址；物理位置由 [hbf/device/address.py](hbf/device/address.py) 唯一决定 |
   | `useful_bytes`、`burst_bytes`、`burst_runs` | `int64` | 有效字节、64 B 读突发字节和连续段数 |
   | `cls` | `U8` | 操作来源：`kv`、`prefill`、`flush`、`refresh`、`relocate` |

   同一 `(step, layer)` 内写排在读之前。
2. **`layers.npz`**：每个 `step × layer` 一行的旁表，包括没有 HBF 页的层。记录 `hbm_bytes`、`attended_tokens`、`attended_elements`、`hbf_elements`、`dequant_ops`、`tensor_tokens`；HBM 驻留张量和缓存命中只记在这里。
3. **`addr.json`**：元数据，包括器件配置摘要、布局与生成参数、协议选项，以及 `resident`（运行开始前已在 HBF 中的 LPA 区间）。

`addrtrace.validate()` 默认开启，校验规则见 3.4 节。

---

## 9. 后端对比

| 维度 | MQSim-HBF | rounds | HBFSim（`8ab183c` + 补丁） |
|---|---|---|---|
| 定位 | 保守端对照（ONFI 半双工）；设备实际执行的每块计数与设备内读优先；寿命计数的缩小规模核对（R6） | 主力：全部参数扫描、主机协议约束、寿命时钟校准 | 读路径的首选事件级计时核对（单 stack 与多 stack）；写路径核对仍用 MQSim；HBM4 详细模拟以后再接 |
| 速度与内存（读 1 GiB） | 约 5–15 s，约 4.2 GB | 约 0.7 s，轻量 | 约 1.0 s，约 0.4 GB |
| 读时序对照（稠密 128K，单 stack） | 1.321 ms（含 ONFI 命令与总线争用，按子批整批等待） | 按子批 1.259 ms（`est_batches_ns`），整层 1.136 ms（`est_ns`），下界 1.049 ms | 按子批整批等待 1.199 ms，15 个点为 MQSim 的 0.90–1.01 倍（中位数 0.943）；默认按完成补发 1.058 ms（下界的 99.1%） |
| 写规则与阻塞 | `T-HBFW1`–`T-HBFW4`，`read_first` / `fifo`；按 die 阻塞 | 配合 `interference.py` 近似 | 原生原始物理模式，FIFO；`--write-order read_first` 为子批内的主机侧读优先；`hbf run` 默认按 die 阻塞（`--no-hbfsim-die-blocking` 改按 plane） |
| 每块计数与读干扰 | 导出每块读、写、擦除计数，与前端逐块一致 | 前端统计每块最大读次数 | `block_counts.csv`：读和编程次数由轨迹统计，擦除取自器件；没有器件内读计数和刷新逻辑（规范里刷新由主机决定） |
| 多 stack、HBM4、热模型 | 不支持（核对时按 stack 拆开逐个跑） | 每 stack 独立计时取最慢，可选每 stack 链路与共享链路上限 | 原生支持；单 stack 几何上限已用补丁放宽 |

---

## 10. 请求数据集与外部轨迹

除内置负载预设（`chat`、`long32k`、`agentic`、`reasoning`）和合成模式外，支持两类外部轨迹，字段定义与许可见 [docs/traces.md](docs/traces.md)。

**请求级（Mooncake FAST'25）**：数据不入仓，用脚本下载到 `.build/traces/mooncake/` 并校验 SHA-256。`conversation_trace.jsonl` 共 12,031 条请求，约 3 MB，Apache-2.0。

```bash
bash scripts/download_mooncake.sh
```

统一 CSV 格式为 `arrival_s,prompt_tokens,output_tokens[,prefix_id]`（可选 `prefix_tokens` 列）。导入 Mooncake 时按 512 token 块哈希自动识别共享前缀组。可以直接驱动寿命模拟，并与合成稀疏模式组合：

```bash
python3 -m hbf lifetime --requests-csv .build/traces/mooncake/conversation_trace.jsonl --requests-retain-s 300 --stacks 4 --hours 24 --mode uniform_tokens --fraction 0.1 --rd-threshold 1e5
```

[R7 评估脚本](scripts/r7_mooncake_eval.py) 先按会话分配请求，再对同一分片开关前缀。比较写入量时请使用[固定分片的 24 小时结果](evidence/replay-2026-12-12/r7-4stack-24h.csv)。[旧表](evidence/r7-mooncake-eval.csv) 中两组的路由策略不同。[本轮其他对照及复现说明](evidence/replay-2026-12-12/README.md)。

**token 级（`access.csv`）**：表头为 `step,layer,kv_head,kind,op,token_start,token_end,bits`，用 `python3 -m hbf run --access-csv PATH` 导入。GPU 采集脚本预留在 `hbf/frontend/trace/capture/`。

---

## 11. 器件参数假设

OCP HBF v0.7.0 把 tR、tPROG、tBERS、每块页数、P/E 上限和读干扰阈值 X 留给具体产品。默认的 `hbf/configs/parameters.json` 取自 SPLASH 等文献：tR = 4,096 ns、tPROG = 100 µs、tBERS = 1 ms、每块 256 页、核心总带宽 1,024 GB/s，每项都在 `assumptions` 字段注明出处，详见 [docs/research/params.md](docs/research/params.md)。寿命结论都以参数扫描范围给出。

---

## 12. 目录结构

```
.
├── README.md / REPORT.md（当前结论） / PLAN.md
├── docs/
│   ├── report-history.md      REPORT 拆分前的全文：各轮过程、完整表格和审查记录
│   ├── traces.md              请求级、token 级轨迹格式
│   ├── cli-migration.md       旧入口到子命令的对照
│   ├── local-runs.md          本地批量实验清单
│   ├── design/                各阶段设计与决策（phase2b-design.md、restructure.md、phase5-plan.md、phase6-plan.md、sched-compare.md 等）
│   └── research/              参数出处（params.md）
├── hbf/
│   ├── __main__.py、cli.py    统一入口与子命令
│   ├── run.py、sweep.py       配置解析与参数扫描
│   ├── registry.py            插件注册表
│   ├── models.py              模型形状预设
│   ├── device/                config.py（参数与拓扑）、address.py（§4.6 静态映射）
│   ├── frontend/
│   │   ├── trace/             synthetic.py、tokens.py、requests.py（三种输入）
│   │   ├── kv/                tensors.py、formats.py、layouts.py、placement.py（格式、布局、放置）
│   │   ├── timeline.py        请求流逐页展开（调度）
│   │   ├── pages.py           token 访问 → 页访问
│   │   ├── refresh.py         刷新轨迹
│   │   └── addrtrace.py       地址轨迹与校验
│   ├── backends/
│   │   ├── mqsim/             build、schedule、run、parse
│   │   ├── rounds/            analysis、timing
│   │   └── hbfsim/            build、convert、run、parse
│   ├── lifetime/              geometry、clock、counts、analytic、interference、report、cli、sim/（段级事件模拟）
│   ├── ext/                   可选扩展（可整体删除）：system/、kv_terms/
│   ├── configs/               parameters.json、XML 模板、hbfsim-ocp.cfg、模型与负载预设
│   ├── patches/               MQSim 补丁（14 个，见 series）、hbfsim/ 补丁
│   ├── mqsim/                 固定版本的 MQSim 源码
│   └── hbfsim.commit          锁定的 HBFSim 提交
├── scripts/                   下载、实验复现与拐点汇总（knee_summary.py）脚本
├── tests/                     测试（含纯 Python 对照、无扩展核心测试）
└── evidence/                  实测 CSV、配置网格、测试日志
```

---

## 13. 致谢与许可

- **MQSim**：CMU SAFARI [MQSim](https://github.com/CMU-SAFARI/MQSim)，许可见 [hbf/mqsim/LICENSE](hbf/mqsim/LICENSE)。
- **HBFSim**：[FlashLabAE/HBFSim](https://github.com/FlashLabAE/HBFSim)，MIT 许可，按需拉取到 `.build/hbfsim/`，本仓库不分发其源码。
- **Mooncake 轨迹**：[kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) FAST'25 公开轨迹，Apache License 2.0，按需下载，不入仓。
