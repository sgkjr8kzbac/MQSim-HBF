# 代码审查与精简记录

2026-11-29 起，在分支 `claude/code-cleanup`（从 master `5429fc3` 切出）上进行。做法是先把发现的问题记在这里并提交，再逐项修改；每项改完都跑相关测试，每批改完再跑一次全量测试。改完的项在“状态”列标“已改”和所属批次，批次对应的提交见下表。会改变输出的 F1–F7 在 `claude/code-cleanup-fixes` 上修复。11-30 两个分支都已快进合并进 master。

原则：

- **只精简，不改结果。** 所有改动都不应改变任何数值输出、CSV 列或 `config.json`/`meta.json` 的内容和键顺序。会改变输出的问题只记录，不在这里改。
- **基线：** master `5429fc3` 上全量 pytest（单进程）687 passed、1 skipped、3 xfailed，用时 11 分钟。
- **方法：** `ruff`（F、B、SIM、UP、PERF、RUF 规则）、`vulture`（死代码）、`pylint --enable=duplicate-code`（重复代码块）；人工通读 `hbf/cli.py`、`hbf/run.py`、`hbf/lifetime/cli.py`、`ext/system/evaluate.py`、`ext/system/clock.py`；脚本核对过时的模块引用；51 组边界参数试 CLI；`cProfile` 剖析 lifetime 事件模拟。

## 概况

| 批次 | 内容 | 提交 |
|---|---|---|
| 记录 | 第一轮发现 | `f1446c4` |
| A | 未使用的导入、变量、常量、属性 | `23a41c2` |
| B、C、E | 去重、精简接口面、`evaluate()` 和 `aic.py` 的小精简 | `bda7b0c` |
| E（G4） | `Clock.step` 两个分支共用 `evaluate` 调用和间隙计算 | `d167284` |
| H | 过时的模块名和文件路径 | `991baa6` |
| I | 报错信息、两处小精简 | `a80a8b9` |
| K | lifetime 模拟的 `_written` 缓存（G5） | `561a17e` |
| L | 测试代码的小整理 | `36a9bbd` |
| I5 | `pipeline` 里的改名和重复判断 | `8e00da3` |
| M | `attach_weights` 按层缓存权重 LPA（G6） | `344b341` |
| 第二轮补充 | B8、B9：kvspec 与核心重复的窗口换算和区间反查 | `3c47034`、`06051d3` |
| N | G7、G8、G9：`--prefill` 不再白建批次、整页 chunk 辅助函数、`_emit_key` 拼接 | `9cff4ae`、`4521897`、`8a63e9a` |
| 第二轮补充 | B10、B11：重复的 UCIe 带宽表和 `BURST_BYTES` | `1bce82a`、`3a5a3e6` |
| J | 文档里的过时分支和状态 | `7d60224`、`c342171` |
| 第三轮 | G2：`build_timeline` 改写成类；G12、G13：lifetime 模拟器的初始化和准入；E5：`evaluate()` 的线性层时间；I6：`cli.configure` | `d2fa7ed`、`d5720db`、`f798a76`、`0e6d7eb`、`eaba56f` |

- **结果：** 共改 60 项（含 J1、J2 两处文档）；G3、G10、G11、G14、L4 记录但不改（理由见表）；F1–F7 七项会改变输出，本分支不改，需要决定。“已核实、不需要改的”一节列了看过但保留的地方。
- **代码量：** `hbf/` 净减少 151 行（+1129、−1280）。G2 把闭包改写成类，多了很多 `self.`，所以净减少的行数比前两轮之后少；但最长的函数从 786 行降到 318 行（`evaluate()`），超过 100 行的函数从 20 个降到 18 个，`build_timeline`、`Simulator.__init__`、`_admit`、`evaluate()`、`cli.configure` 都明显变短。`tests/` 净减少 4 行。
- **输出：** 除 H3 的两个路径文字外，所有数值、CSV、`config.json`、`meta.json` 与 master 逐字节相同。
- **性能：** lifetime 事件模拟约快 10%（G5），带 HBF 权重的多 stack 运行约快 7%（G6），`--prefill` 运行省掉了为每页建对象的开销（G7）。

## 第一轮发现

### A. 机械清理（不改行为）

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| A1 | 21 个模块（`__init__.py` 之外） | 33 个未使用的导入，如 `lifetime/sim/engine.py` 的 `heapq`、`ext/kv_terms/kvspec.py` 的 `random.Random` | 删除 | 已改（A 批） |
| A2 | `lifetime/cli.py` 的 `run`、`_simulation_run`；`cli.py` 的 `pipeline` | 函数内重复导入模块顶部已导入的 `write_table`（`pipeline` 里还改名成 `write_system_table`） | 删除函数内导入 | 已改（A 批） |
| A3 | `lifetime/cli.py:295`、`backends/rounds/analysis.py:331`、`frontend/kv/placement.py:596-597`、`lifetime/geometry.py:103`、`ext/system/evaluate.py:889` | 赋值后不用的局部变量（`topology`、`hosts`、`p_lo`、`f_lo`、`lo0`、循环变量 `row`） | 删除或改成 `_` | 已改（A 批） |
| A4 | `device/address.py:8`（`OCP_DIES_PER_HOST_CHANNEL`）、`frontend/addrtrace.py:25`（`VALID_CLASSES`）、`frontend/kv/placement.py:62-63`（`OCP_BANKS_PER_DIE`、`OCP_DIES_PER_HOST`） | 没有任何代码或测试使用的常量 | 删除 | 已改（A 批） |
| A5 | `frontend/kv/placement.py:397,421`（`_per_request_shape`、`_hbf_meta`）、`lifetime/sim/engine.py:99,246`（`weight_full_segs_count`）、`ext/kv_terms/kvspec.py:691`（`by_tensor`） | 只写不读的属性、没人调用的方法 | 删除。`registry.py` 的 `get_layout` 也没人调用，但它和 `get_format`、`get_clock` 等是一套接口，保留 | 已改（A 批） |
| A6 | `cli.py:97` | `topology_name(cfg)` 只是转调 `device.config.topology_name` | 直接导入使用 | 已改（A 批） |
| A7 | `cli.py` 的 `pipeline`（第四轮） | 写顺序检查那段的条件是 `isinstance(requests, BatchSpec)`，和前面的 `placed` 是同一个判断，所以其中 `layout.snapshot if placed else place_batch(...)` 的 `place_batch` 分支永远走不到，`if placed and binary is not None` 里的 `placed` 也多余 | 删掉死分支和 `place_batch` 导入，条件写成 `placed and (check_writes or binary is not None)` | 已改（第四轮） |

### B. 去重（不改行为）

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| B1 | `ext/kv_terms/kvspec.py:340-370` 与 `frontend/kv/placement.py:239-269` | `_peak_live_owners`、`_striped_gap` 两份逐字相同 | 扩展从核心导入（扩展可以依赖核心，反过来不行） | 已改（B 批） |
| B2 | `lifetime/cli.py` 的 `_parse_lifetime_argv` 与 `cli.py` 的 `_parse_config_and_flags` | “配置文件 + `--set` + 命令行参数”的解析写了两份 | 合成一个，放在 `run.py`（配置模块） | 已改（B 批） |
| B3 | `cli.py` 的 `pipeline`（`system_meta` 的 weights/timing/attach 三段）与 `run.py` 的 `_resolved_system_ext` | 非默认 `ext.system` 选项的序列化逻辑两份相同，改一处容易漏另一处 | 抽成一个函数，键的顺序保持不变 | 已改（B 批） |
| B4 | `cli.py` 的 `configure`（`has_sel_realism`）与 `pipeline`（`has_selection_realism`） | 同一个“选择真实度”判断条件写了两遍 | 抽成一个函数 | 已改（B 批） |
| B5 | `cli.py` 的 `pipeline` | 校验、收集地址轨迹的三个分支重复同样的 `TraceValidator`/`feed`/`write_trace`/`batches_from_trace`/`analyze_trace` | 合成一条路径，只在“流式不落盘”时不收集 chunk | 已改（B 批） |
| B6 | `cli.py` 的 `_main_run` 与 `lifetime/cli.py` 的 `main` | 默认运行目录名（UTC 时间 + 8 位 uuid）的生成写了两份 | 放进 B2 的同一处 | 已改（B 批） |
| B7 | `cli.py` 的 `configure` | 先把字典命名为 `given`，几行后又把函数命名为 `given`，前者被覆盖，读起来容易误会 | 字典改名 `device_flags` | 已改（B 批） |
| B8 | `ext/kv_terms/kvspec.py` 的 `_absolute` 与 `frontend/kv/placement.py` 的 `_clamp_window` | 把窗口（可为负的相对位置）换算成 `[0, context)` 内绝对区间的函数，两份函数体逐字相同（第二轮发现） | 扩展从核心导入 `_clamp_window` | 已改（第二轮） |
| B9 | `frontend/kv/layouts.py` 的 `StripedContiguous.decode` 与 `ext/kv_terms/kvspec.py` 的 `GroupedLayout.decode` | 按区间表反查 LPA 的 7 行逐字相同（pylint 报出） | 抽成 `layouts.decode_region`，两处调用 | 已改（第二轮） |
| B10 | `lifetime/clock.py` 的 `UCIE_PER_CHANNEL_GB_S` 与 `backends/rounds/analysis.py` 的 `UCIE_GRADES` | 同一张 OCP UCIe 等级每通道带宽表（48、94、188 GB/s）写了两份，一份 float、一份 int | `lifetime/clock.py` 从 `analysis.py` 导入 `UCIE_GRADES`（那里只用于浮点除法，用 int 结果相同；`analysis.py` 顶部只导入标准库，不会循环导入） | 已改（第二轮） |
| B11 | `frontend/pages.py` 与 `backends/rounds/analysis.py` 的 `BURST_BYTES = 64` | OCP 读突发 64 B 的常量定义了两份 | `analysis.py` 从 `frontend/pages.py` 导入（后端可以依赖前端，反过来不行） | 已改（第二轮） |

### C. 接口面

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| C1 | `hbf/lifetime/__init__.py`、`hbf/lifetime/sim/__init__.py`、`hbf/ext/system/__init__.py`、`hbf/ext/kv_terms/__init__.py` | 前三个分别再导出 26、25、23 个名字，其中 26、19、14 个没有任何代码、测试、脚本或文档使用；`ext/kv_terms` 有 9 个导入没用。导入任何 `hbf.lifetime.*` 子模块都会先加载整个包 | 只保留实际用到的名字，并写 `__all__`；`hbf.lifetime` 保留 `analytic`、`geometry_for`、`simulate`、`SimOptions` 作为对外入口 | 已改（C 批） |
| C2 | `run.py` 的 `RUN_KEY_MAP`、`LIFETIME_KEY_MAP` | 手写的 98 个条目里，97 个是 `"节.键": "键"` 的恒等映射，只有 `trace.plane_groups` → `plane_group` 改了名 | 按节列出键名生成，改名的那一个单独写 | 已改（C 批） |

### 已核实、不需要改的

- **ruff B023（循环里定义的闭包）**，共 18 处，在 `frontend/kv/placement.py:1235`、`verify/refresh.py:150`、`verify/timeline.py:715`：闭包都在同一轮循环里调用完，没有晚绑定问题。
- **只被测试使用的函数**（`analyze_accesses`、`host_lpas`、`trace_for_stack`、`read_trace`、`schedule_run`、`scripted`、`write_requests_csv`、`summarize_requests`、`weight_chunks`、`interference_arrival_process`、`verify/counts.py` 的三个函数等）：都是校验工具或测试入口，保留。
- **`frontend/weights.py` 的拆分报告字段**（`embed_hbf_frac` 等）：属于输出数据类，保留。
- **`frontend/kv/formats.py` 与 `ext/kv_terms/kvspec.py` 的 `parse_params`**：看着像，但后者允许字符串值、报错信息也不同，不合并。
- **同名不同义的模块常量**：`STEP_KEYS`（`sweep.py` 选列 vs `analysis.py` 输出列）、`PARTITIONS`（`lifetime/geometry.py` 是分区到 bank 数的映射，`placement.py` 是选项列表）、`METRICS`、`MODES`，含义不同，不合并。
- **三个 `clipped` 闭包**（`frontend/trace/synthetic.py`、`ext/kv_terms/selection.py`、`frontend/kv/placement.py`）：签名和裁剪窗口不同，不合并。

## 第二轮发现

### E. `ext/system/evaluate.py` 的 `evaluate()`（不改结果）

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| E1 | 每个 step 的循环里 | 全 HBM 基线的容量检查 `hbm_all_kv_cap` 与 step 无关，却每个 step 算一遍 | 提到循环外 | 已改（E 批） |
| E2 | 每层权重读时间、LM head 权重读时间两处 | `_weight_hbf_time_ns` 的 9 个参数逐个重复写了两遍，另有 7 个只为这两处调用准备的局部变量 | 用一个 `functools.partial` 绑定公共参数 | 已改（E 批） |
| E3 | 每层权重读时间 | 没有 HBF 权重时连写四个 `append(0.0)`，有时再写四个 `append` | 先把读时间和前半占比设为 0，只写一次 `append` | 已改（E 批） |
| E4 | LM head 权重读时间 | 两个分支末尾重复给 `w_lm_by_kind` 赋同样两项 | 分支只算 `lm_est`、`lm_bound`，之后统一赋值 | 已改（E 批） |
| E5 | `evaluate()` 里线性层时间的两段（第三轮） | 全 HBM 时各层线性层和 LM head 的时间（AIC 查表或 roofline，约 30 行），以及部分权重放 HBF 时只按 HBM 字节算的线性层时间（约 35 行），夹在 372 行的 `evaluate()` 中间 | 原样搬成 `_hbm_linear_ns`、`_hbf_split_linear_ns` 两个函数，回退记录通过回调传入；`evaluate()` 缩短到约 300 行 | 已改（第三轮） |

### G. 其他模块

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| G1 | `ext/system/aic.py` 的 `query_context_attention_ms`、`query_generation_attention_ms` | “按 lane 顺序找第一个有该键的网格”的循环写了两遍 | 抽成 `_first_lane_grid` | 已改（E 批） |
| G2 | `verify/timeline.py` 的 `build_timeline` | 一个函数 786 行，靠几十个嵌套闭包共享状态（含 8 个 `nonlocal` 计数器），相当于一个页级模拟器，难读、难测 | 改写成 `_Timeline` 类：共享状态成为属性，21 个嵌套函数成为方法，主循环拆成 `_step` 和 `run`；`build_timeline` 保留原签名，只构造对象并调用 `run()`。最长的方法现在是 99 行的 `__init__`（主要是参数检查和状态初始化），其余都在 75 行以内 | 已改（第三轮） |
| G6 | `frontend/weights.py` 的 `attach_weights` | 性能：每个 (step, 层) 都重新生成该层权重的 LPA 数组，多 stack 时还要再切出 stack 0 的部分；每个 step 读的是同样的页。70B、`--weights hbf --stacks 4`、4 个 step 的运行里这部分约占 18%（剖析值） | 按层缓存。这组运行从 17.5 s 降到 16.3 s，step 越多省得越多。空 chunk 时多个 step 会共用同一个数组，现有代码里 LM head 的数组本来就这样共用，且查过没有原地修改 `lpa` 的代码 | 已改（M 批） |
| G7 | `frontend/addrtrace.py` 的 `iter_trace`（`--prefill`） | 调用 `prefill_batches` 只为了它开头的基址对齐检查，却为布局的每一页建一个 `Request` 对象，随即 `del` 掉 | 把对齐检查抽成 `pages.check_prefill_base`，`iter_trace` 只调它。8B、32K、`--prefill` 的运行从 7.6 s 降到 6.7 s，所有输出逐字节相同；布局越大省得越多 | 已改（N 批） |
| G8 | `frontend/addrtrace.py`（2 处）、`frontend/weights.py`（3 处）、`verify/timeline.py`（1 处） | “整页记录”的 `LayerChunk`（有效字节和突发字节都是一页、每条一个突发段）手写了 6 遍，每遍 9 个数组字段 | 加 `addrtrace.page_chunk`，6 处共用 | 已改（N 批） |
| G9 | `frontend/addrtrace.py` 的 `_emit_key` | “只有一段就直接用，否则拼接”的同一行写了 7 遍（七个数组字段） | 合成一个生成式 | 已改（N 批） |
| G12 | `lifetime/sim/engine.py` 的 `Simulator.__init__`（214 行） | 大部分是逐个初始化状态数组，长但直白；其中 vLLM 空闲链表的初始化（约 18 行）和常驻权重放进各分区首段（约 50 行）两块自成一体，夹在中间不好读 | 抽成 `_init_vllm_pool`、`_place_resident_weights` 两个方法，调用位置不变 | 已改（第三轮） |
| G13 | `lifetime/sim/ops.py` 的 `_admit`（166 行） | “按块前缀”和普通两条准入路径各写一遍：预留空间（加保护、`_space`、`_vllm_ensure`、try/finally）约 7 行，占用请求槽并计时 prefill 约 10 行 | 抽成 `_reserve`、`_occupy_slot` 两个方法，两条路径共用 | 已改（第三轮） |
| G15 | `lifetime/sim/engine.py` 的 `summary`（144 行，第四轮） | 末尾常驻权重的统计列（约 20 行）和按运行批大小做的 HBM 容量检查（约 25 行）两段自成一体 | 抽成 `_weight_summary`、`_hbm_fit` 两个方法，返回要并入结果行的列 | 已改（第四轮） |
| G16 | `lifetime/analytic.py` 的 `analytic`（175 行，第四轮） | “一个请求（或会话）分成哪些数据块，各自的页数、读次数和寿命”这段约 35 行（会话与非会话两种），夹在批大小迭代和逐 X 求速率之间 | 原样抽成 `_request_chunks`，返回数据块和死页数 | 已改（第四轮） |
| G3 | `lifetime/sim/engine.py` 的 `summary` | 同一组 TPOT 样本为 p50、p90、p99 排序三次 | 收益很小（后两次是对已排序列表排序），不改 | 不改 |
| G10 | `lifetime/interference.py` 的 `hbf_gaps`（prefetch 分支）与 `ext/system/evaluate.py` 的 `timeline`（prefetch 分支） | 同一个读/算重叠的递推（`r_end`、`c_end`）写了两遍，一个输出各层 HBF 空闲间隙，一个输出等待时间 | 两边初值类型不同（`0` 与 `0.0`），合并时稍不注意就会改变 CSV 里数字的写法，收益只有十来行，不改 | 不改 |
| G11 | `lifetime/interference.py` 的 `_infer_geometry` | 由 MQSim 参数推算 die 数和每 die bank 数的规则与 `backends/rounds/analysis.py` 的 `plane_geometry` 相同 | 这里的输入是运行目录里 `parameters.json` 的字典而不是 `Config`，共用要多一层转换，不改 | 不改 |
| G14 | `ext/system/clock.py` 的 `Clock.step`（G4 之后仍有 133 行） | “按层几何”和“统一几何”两条分支还各有一套读轮数、共享链路下限、缓存键和 `StepTime` 组装 | 两边的缓存键（按层签名与标量签名）和舍入不同，合并就得把统一几何当成每层相同的按层几何来算，难以保证结果逐字节相同，不改 | 不改 |
| G4 | `ext/system/clock.py` 的 `Clock.step` | “按层几何”和“统一几何”两个分支各写一遍组装 `evaluate` 的元数据、调用 `evaluate`、计算各层空闲间隙（约 40 行重复） | 抽成 `_evaluate`、`_gaps` 两个方法 | 已改（E 批） |
| G5 | `lifetime/sim/storage.py` 的 `_written` | 性能：对 1 小时的 lifetime 事件模拟（8B、B200、chat、TPOT 时钟）做剖析，`geometry.written_pages` 被调用约 15.7 万次，占约 21% 的时间，主要是 `_written` 对单个请求的标量调用，NumPy 的固定开销远大于计算本身 | 像旁边的 `pages()` 一样按 `(c0, c1)` 缓存；命中率约 45%，这组运行从 6.9 s 降到 6.2 s（约 10%）。缓存满 65536 条就清空，长跑时内存有界 | 已改（K 批） |

### H. 过时的模块名和文件路径

重构（R12.0 之前）把模块搬进了 `frontend/`、`backends/`、`lifetime/`、`ext/` 等子包，但不少帮助文本、docstring 和报告正文还写着旧名。用脚本核对了 `hbf/` 里所有 `hbf.xxx`、`hbf/xxx.py` 形式的引用，下面这些指向已经不存在的模块或文件：

| 编号 | 位置 | 旧写法 | 改成 | 状态 |
|---|---|---|---|---|
| H1 | `cli.py` 的 `--format`、`--kv-spec`、`--gpu` 帮助；`lifetime/cli.py` 的 `--format`、`--kv-spec` 帮助 | `hbf/formats.py`、`hbf/kvspec.py`、`hbf/configs/gpus.json` | `hbf/frontend/kv/formats.py` 和 `hbf/ext/kv_terms/formats.py`、`hbf/ext/kv_terms/kvspec.py`、`hbf/ext/system/gpus.json` | 已改（H 批） |
| H2 | `hbf system`、`hbf interference` 的 argparse `prog` 和模块 docstring | `python -m hbf.system`、`python -m hbf.interference`（这两个模块已不存在，用法和报错信息都会误导） | `python -m hbf system`、`python -m hbf interference` | 已改（H 批） |
| H3 | `lifetime/report.py` 写进 `report.md` 的两句 | `hbf/interference.py`、`hbf/system.py` | `hbf/lifetime/interference.py`、`hbf/ext/system/evaluate.py` | 已改（H 批）。**这是本分支唯一改变输出的地方**：lifetime 的 `report.md` 里这两个路径变了，别的字节不变 |
| H4 | docstring 和注释：`sweep.py`（`hbf.endurance`、`hbf.endurance.METRICS`、`hbf.batch.check_write_order`）、`ext/kv_terms/kvspec.py`（`hbf.pages`、`hbf.endurance`）、`backends/rounds/analysis.py`（`hbf.timing`）、`lifetime/clock.py`（`hbf.system`）、`models.py`（`hbf/system.py`）；三个测试文件的模块 docstring | 旧模块名 | 现在的模块名 | 已改（H 批） |

设计文档（`docs/design/*.md`）里的旧名是当时的记录，不改。

### I. 报错信息及其他

用 51 组边界参数，第四轮又加了约 40 组（配置文件、`--set`、sweep 网格、各种 JSON 和长度分布写法）（batch/stacks 不整除、context 为 0 或 1、非法的格式参数、未知模型和 GPU、`--weights split` 缺参数、`--attach replace` 与 HBM stack 数不符、混合/SSM/MLA/MoE 模型、lifetime 的极小容量和 vLLM 池等）跑 `hbf run`、`hbf lifetime`，没有一组抛出未处理的 Python 异常，非法输入都给了报错。I1、I2 两处报错不说具体哪里错；I3–I7 是顺手做的小精简。

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| I1 | `frontend/trace/synthetic.py` 的 `generate` | `--fraction 1.5`、`--steps 0`、`--select-tokens 0`、`--count 0` 等十种情况都只报 “Invalid generator parameters” | 保留这个前缀，后面列出每个不合法的参数和取值范围 | 已改（I 批） |
| I2 | `frontend/trace/tokens.py` 的 `read_access`（`--access-csv`） | 表头不对、某行缺字段或数字写错时，不说期望的表头，也不说第几行；数字写错时只有 Python 的 `invalid literal for int()` | 报错带文件名、行号和期望的表头 | 已改（I 批） |
| I3 | `lifetime/cli.py` 的 `configure` | 设备参数的命令行标记列表和 `load_device_cfg` 的覆盖字典，从同一对参数（`--read-ns`、`--aggregate-gb-s`）各建了一遍 | 先建覆盖字典，标记列表由它生成；`config.json` 的 `device_flags` 不变 | 已改（I 批） |
| I4 | `run.py` 的 `resolved_run_config` | `isinstance(requests, BatchSpec)` 的三元表达式写了 10 次，`(generation or {})` 写了 4 次，`heads`、`batch` 是两层嵌套的三元表达式 | 先判定一次是请求放置还是 `--batch` 模拟，heads、batch 用一个 if 链求出，放置字段用一个小函数取默认值 | 已改（I 批） |
| I5 | `cli.py` 的 `pipeline` | `fmt = kv_format` 只是改名，`weights != "hbm"` 判断写了两次（另一次存成 `has_weights`） | 直接用 `kv_format`；`has_weights` 提前定义、两处共用 | 已改（I 批之后） |
| I6 | `cli.py` 的 `configure`（168 行，第三轮） | KV 格式解析（含 MLA 必须走扩展、没有扩展时按 GQA 比例解析）和 `--query-groups` 解析两段自成一体，夹在中间 | 抽成 `_resolve_kv_format`、`_resolve_query_groups`；报错信息不变 | 已改（第三轮） |
| I7 | `cli.py` 的 `pipeline`（第四轮） | 按请求放置、KV 分组、普通布局三种情况建布局并生成访问的约 20 行夹在 `pipeline` 开头 | 抽成 `_layout_and_accesses`；`pipeline` 后面另外 3 处重复的 `isinstance(requests, BatchSpec)` 改用已经算好的 `placed` | 已改（第四轮） |
| I8 | `frontend/trace/requests.py` 的 `import_mooncake_jsonl`（139 行，第四轮） | 按 `hash_ids` 给请求分前缀组和会话的约 35 行夹在读文件和组装记录之间 | 原样抽成纯函数 `_mooncake_prefix_keys`（输入每个请求的 `hash_ids`，输出前缀组键和会话键） | 已改（第四轮） |
| I9 | `frontend/trace/requests.py` 的 `read_requests_csv`（`--requests-csv`，第四轮） | 表头校验时把列名去掉首尾空格，但读每一行时用的是原始列名。表头写成 `arrival_s, prompt_tokens, output_tokens` 时校验能过，每一行却都以 “Invalid request trace CSV row” 被拒绝，报错让人摸不着头脑 | 读行时也按去空格的列名取值。只让原来报错的输入能用，原来能读的文件结果不变；加回归测试 `test_request_csv_header_with_spaces`（在旧代码上失败） | 已改（第四轮） |
| I10 | `models.py` 的 `_load`（`--model`、`--gpu` 的 JSON）和 `frontend/kv/tensors.py` 的 `parse_tensors`（`--tensors`，第四轮） | 检查了多余字段，却不检查缺少的必填字段，直接 `cls(**value)`：缺字段时抛出 Python 的 `TypeError`（“`__init__() missing ...`”）。`hbf run` 会捕获它，`hbf lifetime` 不捕获，于是 `--model '{"name":"m"}'` 直接打出异常堆栈；`--tensors` 写错字段名也是 `TypeError` | 在 `util.py` 加 `check_fields`，三处共用：多余和缺少的字段都报 `ValueError` 并列出字段名。合法输入不受影响 | 已改（第四轮） |
| I11 | `lifetime/sim/options.py` 的 `SimOptions` 校验（第四轮） | `--hours`、`--rd-threshold`、`--rd-hot`、`--quantum-s`、`--report-s` 非正或 `share` 越界时，都只报同一句 “x, hot, hours, quantum and report interval must be positive and share in (0, 1]”，不说是哪个 | 保留这句作前缀，后面列出不合法的参数、对应的命令行选项和取值，如 “hours (--hours) = -1.0” | 已改（第四轮） |
| I12 | `lifetime/cli.py` 的 `configure`（121 行，第四轮） | 开头“由 `--requests-csv` 轨迹或 `--workload` 预设构造负载”的约 25 行自成一体 | 抽成 `_workloads` | 已改（第四轮） |
| I13 | `ext/system/evaluate.py` 的 `main`（`hbf system`，第四轮） | 运行目录不存在、或缺 `meta.json` / `analysis_layers.csv` 时直接抛出 `FileNotFoundError` 堆栈 | 报 “… is not a finished run directory” 或缺哪个文件 | 已改（第四轮） |
| I14 | `lifetime/cli.py` 的 `_list`（`hbf lifetime` 的 `--model`、`--format` 等逗号列表，第四轮） | 按逗号直接拆分，于是带多个参数的格式（`--format kivi2:group=32,residual=128`）被拆成几段、第二段不是合法格式；模型 JSON 文本（`--model '{"preset": …, "kv_heads": 4}'`）也被拆坏。这两种写法在 `hbf lifetime` 里都没法用 | `key=value` 且不含 `:` 的片段归入前一项，以 `{` 开头的整体当作一个 JSON；纯数字列表和预设名列表照旧。加回归测试（在旧代码上失败） | 已改（第四轮） |

### L. 测试代码

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| L1 | `test_batch.py`、`test_endurance.py`、`test_kvspec.py`、`test_r14_weights.py`（2 个）、`test_timing.py` | 6 个未使用的导入 | 删除 | 已改（L 批） |
| L2 | `test_selection.py` 的 Loki 测试 | 算了 `selected_blocks`（期望选中的块数）却没用，下面的断言直接写死 205 | 断言改用算出的值，并先断言它等于 205 | 已改（L 批） |
| L3 | `test_plane.py` 的 `test_cache_read_priority_and_window` | 建了一个 `cfg` 没用（循环里另建了配置） | 删除 | 已改（L 批） |
| L4 | `test_aic.py` 的 `_make_rows` 与 `test_packaging.py` 的 `_rows` | 两个构造假层行的辅助函数结构相同，只是默认值不同 | 可以合进 `conftest.py`，收益小，不改 | 不改 |

### J. 文档里的过时信息（交接文档 8.3 节列过的一部分）

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| J1 | `docs/local-runs.md` | 准备和提交步骤还用早已合并的 `claude/hbf-kv-study` 分支；测试结果的预期写着 “N passed, 3 xfailed”，现在还有 1 个 skip | 改为 `refactor/modular` 快进到 `origin/master` 再运行、结果推回 `refactor/modular`（与 handoff 第 2 节一致）；预期改为 “N passed, 1 skipped, 3 xfailed”，并注明可用 `-m 'not scale'` 快速检查 | 已改（J 批） |
| J2 | `PLAN.md` | 开头说 R10–R14 “正在做最后一轮修正”，第 5 阶段一行还标着 “进行中” | 改为代码完成（`687 passed, 1 skipped, 3 xfailed`），实验方案待讨论。README 的新功能说明、PLAN 的任务表和 REPORT 拆分属于 8.3 节的其余工作，不在这里做 | 已改（J 批） |

### F. 可能的问题（会改变输出）

这几项在 `claude/code-cleanup` 上没有改，改在另一个分支 `claude/code-cleanup-fixes`（基于 `claude/code-cleanup`）上，每项先写一个能复现问题的测试，确认它在旧代码上失败，再修。这样 `claude/code-cleanup` 保持“不改输出”，可以直接合并；修 bug 的分支要不要合，由你决定。

修 bug 分支的验证：两个新测试先在旧代码上确认失败；合并第三轮之后（`9acb32a`）的全量 pytest 是 689 passed、1 skipped、3 xfailed（比基线多的 2 项就是这两个新测试）；21 组运行和 576 组权重对照与清理分支相同（这些情况都不满足 F1、F2 的触发条件）。F3–F7 修完、合并第四轮之后（`5d44469`）的全量 pytest 是 696 passed、1 skipped、3 xfailed，用时 10 分 41 秒：在清理分支 689 项的基础上，多出 F1–F7 各一个新测试。

| 编号 | 位置 | 现象 | 影响和改法 |
|---|---|---|---|
| F1 | `evaluate()` 里 `link_bytes_l` | 权重在轨迹里（`weights_in_trace`）时，共享链路下限按 `burst_bytes × stacks` 计算，其中的 KV 部分乘的是 stacks；权重不在轨迹里时，KV 乘的是 `scale = B / ceil(B/N)`。B 能被 N 整除时两者相等；不能整除时，前者把 KV 多算了一点 | 只在同时满足“设了 `--shared-link-gb-s`、`--weights hbf/split`、B 不能被 stacks 整除”时出现，结果偏保守。**已在 `claude/code-cleanup-fixes` 改为 `kv_burst_l × scale + 该层权重总字节`**，与权重不在轨迹里时一致；B 能整除或 `all_stacks` 时结果不变。新测试 `test_shared_link_floor_with_weights_in_trace_scales_kv_by_batch_share`（B=30、N=4）在旧代码上差 5000 ns/层，修后通过 |
| F2 | `lifetime/analytic.py` 的 `analytic` | 批大小用不动点迭代求（最多 40 轮）。若 40 轮内不收敛（例如在两个值之间来回跳），循环结束时 `b` 已更新为新值，而 `step`、`tpot` 仍是按上一轮的 `b` 算的，两者对不上 | 只在迭代不收敛时出现，没有遇到过。**已在 `claude/code-cleanup-fixes` 改为不收敛时按最后的 `b` 重算一次 `step`**，收敛的情况结果不变。新测试用一个批大小超过阈值时 TPOT 骤降的时钟，让 Poisson 负载的 `b` 在 1 和 10 之间来回跳，在旧代码上失败，修后通过 |
| F3 | `frontend/trace/requests.py` 的 Mooncake 前缀分组（第四轮发现） | “所有请求共享的根块”（系统提示词）用全部请求数 `n` 判断。只要有请求没有 `hash_ids`，根块的计数就永远小于 `n`，根块认不出来，所有请求都被分进同一个前缀组和同一个会话：合成轨迹（3000 个请求，10% 没有 `hash_ids`）只分出 1 组，同一轨迹去掉这 10% 后分出 353 组 | 只在轨迹里有空 `hash_ids` 的请求时出现。**已在 `claude/code-cleanup-fixes` 改为用有 `hash_ids` 的请求数作分母**（没有 `hash_ids` 的请求本来就不参与前缀分组，与 docstring 的意图一致）。新测试 `test_mooncake_requests_without_hash_ids_do_not_hide_the_shared_root` 在旧代码上失败，修后通过；没有空 `hash_ids` 的合成轨迹 21 种参数组合的结果不变，带空值的那份从 1 组变为 236 组 |
| F4 | `lifetime/analytic.py` 的 `analytic`，Poisson 和请求轨迹负载（第四轮发现） | 批大小取 `到达率 × 每个请求的服务时间`，不受 `max_batch` 限制。`Workload` 的说明和事件模拟都规定 Poisson 负载最多 `max_batch` 个同时解码，只有稳态公式没遵守。到达率超过系统服务能力时，TPOT 随批大小变大、批大小又随 TPOT 变大，迭代发散：用一份到达率约 50 个/秒的合成 Mooncake 轨迹跑 `--analytic`，只取 20 个请求，批大小也涨到 5700 万，峰值内存 13.9 GB 后被系统杀掉 | 只在过载（到达率超过 `max_batch` 个槽位能服务的速率）时出现。**已在 `claude/code-cleanup-fixes` 改为批大小封顶 `max_batch`，过载时请求速率取 `max_batch / 每个请求的服务时间`**（实际能服务的速率）。新测试 `test_analytic_poisson_batch_is_capped_at_max_batch` 在旧代码上得到批大小 40000（`max_batch` 是 32），修后通过；8 组未过载的稳态公式运行与修改前逐字节相同；原来内存爆掉的合成 Mooncake 用例现在立即算完，批大小 256 |
| F5 | `ext/system/evaluate.py` 的 `main`（`hbf system` 写回 `meta.json`，第四轮发现） | 默认把结果写回运行目录的 `meta.json`，其中几个推算出的报告值用了与输入选项相同的键名：`weight_hbf_frac`（`--weights hbf` 时推算为 1.0）、`hbm_stacks`（cascade 下推算为 GPU 自带的 HBM stack 数）、`base_die_sram_mib`（写的是所有 stack 的总量，而作为选项它表示每个 stack）。下一次 `hbf system` 把它们当输入选项读回：做过一次 `hbf system RUN --weights hbf` 之后，这个目录再跑 `hbf system RUN`（或换 `--gpu`、`--timing aic`）都报 “weight_hbf_frac must be a finite number in (0, 1), got 1.0” | 只在用 `hbf system` 改了权重、封装或 SRAM 并写回原目录之后出现。**已在 `claude/code-cleanup-fixes` 改为选项键只写输入选项的值，推算值改用 `effective_hbm_stacks`、`base_die_sram_total_mib`、`weight_hbf_share` 这些不冲突的键名**。新测试 `test_system_cli_rerun_in_place_reads_back_its_own_meta`（先 `--weights hbf` 写回，再原样重跑、换 GPU、改 SRAM 再重跑）在旧代码上失败，修后通过。`test_packaging.py` 里有一条断言要求写回的 `hbm_stacks` 等于推算值 4（`--attach replace` 时 8 − 4），这正是旧行为，改为断言 `effective_hbm_stacks == 4`、`hbm_stacks` 为用户没给时的 `None` |
| F6 | `lifetime/cli.py` 的 `make_clock` 调 `calibrate`（第四轮发现） | 校准只收到模型名 `model.name`，内部再按名字重新加载模型。用 `{"preset": "llama-3.1-8b", "kv_heads": 4}` 这类“预设加覆盖字段”的模型 JSON 时，名字仍是预设名，于是校准用的是原始预设（`kv_heads` 8），还和原始预设共用缓存 | 只在开着校准（不加 `--no-calibrate`）、且模型 JSON 用 `preset` 覆盖了字段时出现，结果会悄悄出错。**已在 `claude/code-cleanup-fixes` 改为模型与预设完全相同时照旧传名字（缓存键不变），否则传完整的模型 JSON**。新测试 `test_calibration_gets_the_overridden_model_not_its_preset` 在旧代码上失败，修后通过；开着校准的预设模型运行与修改前逐字节相同 |
| F7 | `sweep.py` 的 `to_argv`，`"tool": "endurance"` 网格（第四轮发现） | 网格里的列表值一律展开成重复的同名选项（`--pe-limit 1e4 --pe-limit 1e5 --pe-limit 1e6`），而 `hbf lifetime` 的这类选项接收一个逗号列表，argparse 只保留最后一次：`"pe_limit": [1e4, 1e5, 1e6]` 的 sweep 结果只有 1e6 一列，前两个值被悄悄丢掉（写成字符串 `"1e4,1e5,1e6"` 才对）。用 TOML 配置跑 `hbf lifetime` 时，`run.py` 已经会把列表拼成逗号列表 | 只在 lifetime 类型的 sweep 网格里给逗号列表选项写 JSON 列表时出现。**已在 `claude/code-cleanup-fixes` 改为 lifetime 类型的网格把标量列表拼成一个逗号列表**；analysis 类型照旧展开成重复选项（`plane_group` 需要）。新测试 `test_endurance_sweep_list_values_become_one_comma_list` 在旧代码上失败，修后通过；两组 analysis 类型 sweep 的 `summary.csv` 与修改前逐字节相同 |

### D. 审查覆盖范围

- **逐行读过：** `cli.py`、`run.py`、`lifetime/cli.py`、`ext/system/evaluate.py`（`evaluate` 及其辅助函数）、`ext/system/clock.py`、`lifetime/analytic.py`、`frontend/weights.py` 的 `attach_weights`、`frontend/addrtrace.py` 的 `iter_trace`、`frontend/trace/requests.py` 的 Mooncake 导入、`frontend/kv/placement.py` 的窗口辅助函数、`Segments` 的分配部分和 `check_write_order`。
- **只看了结构或局部：** `lifetime/sim/engine.py`（`summary` 和剖析中的热点）、`ext/system/aic.py`（注意力查表）、`verify/timeline.py`（结构）、`backends/hbfsim/run.py`、`ext/kv_terms/kvspec.py`（与核心重复的部分）。
- **只做了工具检查（ruff、vulture、pylint 重复检测、旧模块名脚本）：** 其余模块。

## 验证方法

- 每项改完跑相关测试文件；A 批、G4 之后和最后各跑一次全量 pytest（在单独的 git 工作树里跑，不影响继续修改）。
- 每批改完跑同一套 21 组运行（16 组 `hbf run --analysis-only`，含 `--model`、kivi2、`--weights split/hbf`、`--timing aic`、`--attach replace`、`--check-writes`、前缀、混合模型、`--kv-spec duo`、K5 选择、协议参数、密度，以及配置文件加 `--set`；3 组 `hbf lifetime`，含配置文件），与 master 基线逐文件比较（忽略 `argv`、输出路径和墙钟时间），要求逐字节相同。比较脚本和运行清单在会话的临时目录里，没有提交。
- 动到 `ext/system` 时，跑一遍默认 `SystemOptions` 的 144 组对照（3 种 GPU × 8B/70B × bf16/kivi2 × 8K/128K × 两组 batch/stacks × 3 种 overlap），要求结果相同。
- E 批改的是“权重放 HBF 但不在轨迹里”的分支，默认选项走不到，另加 576 组对照：2 种 GPU × 8B/70B × 8K/128K × 两组 batch/stacks（含不能整除的 30/4）× 3 种附加元数据（无、`ucie_grade`、`hbf_layer_ns=0`）× 3 种权重放法 × 4 种 overlap/kv_consume/共享链路组合。

## 验证记录

- **A 批：** 21 组运行与 master 基线逐字节相同。
- **B、C 批：** 21 组运行逐字节相同；两组 sweep 网格（共 20 个点，走 `pipeline` 不落盘的流式分支）的 `summary.csv` 逐字节相同；`RUN_KEY_MAP`、`LIFETIME_KEY_MAP` 新旧字典相等。
- **E 批（含 G1）：** 144 组默认选项对照、576 组权重对照都与改前相同；21 组运行逐字节相同（c8 确认走的是 AIC 查表）；`test_aic.py` 在有 AIC 表时 8 项通过。
- **G4：** 6 组走 TPOT 时钟的 lifetime 运行（含 `--kv-spec hybrid` 的按层几何、`--weights hbf/split`、`--stack-policy striped/per_request`、`--ucie-grade`、`--shared-link-gb-s`、`--overlap prefetch:1`），改前（批 A 的工作树）和改后逐字节相同。
- **H 批：** 21 组运行里，3 组 lifetime 的 `report.md` 只差 H3 那一个路径；6 组 TPOT 时钟运行同样只差这一处；其余文件逐字节相同。`hbf system --help`、`hbf interference --help` 显示新的 `prog`。
- **I 批：** 21 组运行逐字节相同；另外 3 组不带 `--model` 的批量运行（两组请求放置、一组 `--batch` 模拟加 `--access-csv`）的 `config.json` 与改前相同；lifetime 的默认和 `--topology ocp-16x64 --read-ns 3000 --aggregate-gb-s 1024` 两组 `config.json` 相同。
- **K 批（G5）：** 21 组运行、6 组 TPOT 时钟运行逐字节相同；把缓存上限临时设成 8（频繁清空）跑 0.3 小时，结果与不清空时逐字节相同。
- **M 批（G6）：** 上面那组 70B 运行改前、改后所有输出文件逐字节相同（`addr.npz` 3.9 GB，用 `cmp` 比较）；21 组运行逐字节相同。
- **N 批（G7、G8）：** 21 组运行逐字节相同；8B、32K 和 8B、8K 加 `--weights split` 的两组 `--prefill` 运行，所有输出与改前逐字节相同；直接调用 `build_timeline` 的 4 组配置（chat 工作负载 × packed、dedicated、replay 刷新、不对齐），生成的全部数组连同 dtype 与改前相同。
- **B10：** 6 组 TPOT 时钟运行（其中一组 `--ucie-grade 1`）逐字节相同；576 组权重对照（含 `ucie_grade` 元数据）与改前相同。
- **G2：** 52 组 `build_timeline` 配置改前、改后完全一致，比较的是元数据、chunk 数、全部数组（连同 dtype 和形状）的哈希，以及统计结果的完整 repr。配置是 4 种负载（closed chat、短会话 agentic、带前缀和保留期的 chat、Poisson chat）× 13 种选项：dedicated、replay 刷新、读干扰刷新、不对齐且不做磨损均衡、保留期刷新、colocated 和 disaggregated 两种 prefill 计时、前缀单独写入前沿、两种寿命分组、relocate 回收加 evict 刷新、全局前缀作用域加合并前缀读；`test_r6_lifetime`、`test_r7_requests`、`test_r12_placement` 全部通过。
- **G12：** 6 组 lifetime 运行（`vllm_pool` 三组，其中一组走报错路径；`--weights split` 加 die 分区；`--weights hbf` 加两个 stack；`--weights hbf` 加 dedicated）和 6 组 TPOT 时钟运行，改前、改后逐字节相同；`test_endurance`、`test_engine`、`test_r14_weights` 通过。
- **G13：** 7 组覆盖两条准入路径的 lifetime 运行（按块前缀：packed、vllm_pool、前缀单独写入前沿加权重拆分；普通路径：组前缀、agentic 会话、组前缀加 vllm_pool、两个 stack 加全局前缀）改前、改后逐字节相同，G12 的 6 组也仍然相同。
- **E5：** 默认选项 144 组、权重 576 组、AIC 432 组（3 种 GPU × 8B/70B/Qwen3-32B × 8K/64K × 两组 batch/stacks × 全 HBM/权重全放 HBF/拆分一半 × cascade/replace × 两种 overlap，其中 288 组带回退记录）共 1152 组 `evaluate()` 结果与改前相同；21 组运行逐字节相同。
- **I6：** 21 组运行逐字节相同；DeepSeek-V2-Lite（MLA）和 8B 加 `--format mla` 两组运行与改前逐字节相同；`--query-groups` 的三种非法输入报错信息不变。
- **A7、I7：** 21 组运行逐字节相同；`test_batch`、`test_r12_placement`、`test_kvspec`、`test_hbf_write`、`test_quickstart`（含请求放置在 MQSim 上的路径）通过。
- **I8：** 两份合成 Mooncake 轨迹（3000 个请求，带共享根块、逐轮变长并分叉的会话；一份有 10% 请求没有 `hash_ids`）× 3 种前缀模式 × 7 组参数（`min_prefix_count`、`block_tokens`、`max_requests`、时间窗口、`shift_start`）导出的记录与改前完全相同；`test_r7_requests`、`test_multistack` 中的导入测试通过。
- **G15：** G12、G13 的 13 组运行和 6 组 TPOT 时钟运行逐字节相同；另加一组 `--attach replace --hbm-stacks 7`（走非默认封装的 HBM 容量检查）与改前逐字节相同。
- **G16：** 8 组稳态公式运行（三种负载 × 两种格式 × 两个读干扰阈值；会话加 dedicated 和两种块大小；hbm_decode 加保留期；前缀加合并前缀读；Poisson 加 4 stack；hybrid 加 TPOT 时钟；CLA 加 fifo 干扰；不对齐加 die 分区加 suspend）改前、改后逐字节相同；21 组运行逐字节相同；`test_endurance` 通过。
- **I12：** 4 组 lifetime 运行（统一 CSV 请求轨迹的稳态公式和事件模拟、带长度分布覆盖的 chat、带会话参数和 Poisson 到达的 agentic）改前、改后逐字节相同。用合成 Mooncake 轨迹的两组在改前、改后都因 F4 内存爆掉，没能对照。
- **README 里的命令：** 能在本地跑的 5 条（`hbf run` 三条、带 `--set` 的一条、`hbf lifetime --analytic` 一条）都正常；`hbf check` 需要 MQSim、另一条需要外部 Mooncake 轨迹，没有跑。
- **A 批全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同。
- **到 G4 为止（`d167284`，含 A、B、C、E、G4）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同。
- **到 G5 为止（`561a17e`）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同，用时 10 分 32 秒。其中三个 `test_t9_dense_matrix`（已标 `scale`）共占 344 s；日常修改时可按 README 用 `-m 'not scale'` 跳过它们。
- **到 G9 为止（`8a63e9a`）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同。
- **第三轮结束时（`eaba56f`，含全部代码改动）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同。
- **第四轮结束时（`619eced`）的全量 pytest：** 689 passed、1 skipped、3 xfailed，用时 10 分 50 秒。比基线多的 2 项是 I9、I14 新加的测试，其余与基线相同。
- **G2（`d2fa7ed`）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同。
- **第二轮结束时（`3a5a3e6`）的全量 pytest：** 687 passed、1 skipped、3 xfailed，与基线相同，用时 10 分 32 秒。
- **B11：** 21 组运行（含 `--read-burst` 等协议参数）、6 组 TPOT 时钟运行逐字节相同。
- **不涉及 MQSim 的 13 个测试文件**（system、sweep、batch、kvspec、selection、formats、imports、core_without_ext、packaging、engine、endurance、timing、interference）：387 passed。
