# 代码审查与精简记录

2026-11-29 起，在分支 `claude/code-cleanup`（从 master `5429fc3` 切出）上进行。做法是先把发现的问题记在这里并提交，再逐项修改；每项改完都跑相关测试，每批改完再跑一次全量测试。改完的项在“状态”列标“已改”，并写上提交号。

原则：

- **只精简，不改结果。** 所有改动都不应改变任何数值输出、CSV 列或 `config.json`/`meta.json` 的内容和键顺序。会改变输出的问题只记录，不在这里改。
- **基线：** master `5429fc3` 上全量 pytest（单进程）687 passed、1 skipped、3 xfailed，用时 11 分钟。
- **工具：** `ruff`（F、B、SIM、UP、PERF、RUF 规则）、`vulture`（死代码）、`pylint --enable=duplicate-code`（重复代码块）。之后再人工通读 `hbf/cli.py`、`hbf/run.py`、`hbf/lifetime/cli.py`。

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

### B. 去重（不改行为）

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| B1 | `ext/kv_terms/kvspec.py:340-370` 与 `frontend/kv/placement.py:239-269` | `_peak_live_owners`、`_striped_gap` 两份逐字相同 | 扩展从核心导入（扩展可以依赖核心，反过来不行） | |
| B2 | `lifetime/cli.py` 的 `_parse_lifetime_argv` 与 `cli.py` 的 `_parse_config_and_flags` | “配置文件 + `--set` + 命令行参数”的解析写了两份 | 合成一个，放在 `run.py`（配置模块） | |
| B3 | `cli.py` 的 `pipeline`（`system_meta` 的 weights/timing/attach 三段）与 `run.py` 的 `_resolved_system_ext` | 非默认 `ext.system` 选项的序列化逻辑两份相同，改一处容易漏另一处 | 抽成一个函数，键的顺序保持不变 | |
| B4 | `cli.py` 的 `configure`（`has_sel_realism`）与 `pipeline`（`has_selection_realism`） | 同一个“选择真实度”判断条件写了两遍 | 抽成一个函数 | |
| B5 | `cli.py` 的 `pipeline` | 校验、收集地址轨迹的三个分支重复同样的 `TraceValidator`/`feed`/`write_trace`/`batches_from_trace`/`analyze_trace` | 合成一条路径，只在“流式不落盘”时不收集 chunk | |
| B6 | `cli.py` 的 `_main_run` 与 `lifetime/cli.py` 的 `main` | 默认运行目录名（UTC 时间 + 8 位 uuid）的生成写了两份 | 放进 B2 的同一处 | |
| B7 | `cli.py` 的 `configure` | 先把字典命名为 `given`，几行后又把函数命名为 `given`，前者被覆盖，读起来容易误会 | 字典改名 `device_flags` | |

### C. 接口面

| 编号 | 位置 | 问题 | 改法 | 状态 |
|---|---|---|---|---|
| C1 | `hbf/lifetime/__init__.py`、`hbf/lifetime/sim/__init__.py`、`hbf/ext/system/__init__.py` | 分别再导出 26、25、23 个名字，其中 26、19、14 个没有任何代码、测试、脚本或文档使用。导入任何 `hbf.lifetime.*` 子模块都会先加载整个包 | 只保留实际用到的名字，并写 `__all__`；`hbf.lifetime` 保留 `analytic`、`geometry_for`、`simulate`、`SimOptions` 作为对外入口 | |
| C2 | `run.py` 的 `RUN_KEY_MAP`、`LIFETIME_KEY_MAP` | 手写的 98 个条目里，97 个是 `"节.键": "键"` 的恒等映射，只有 `trace.plane_groups` → `plane_group` 改了名 | 按节列出键名生成，改名的那一个单独写 | |

### 已核实、不需要改的

- **ruff B023（循环里定义的闭包）**，共 18 处，在 `frontend/kv/placement.py:1235`、`verify/refresh.py:150`、`verify/timeline.py:715`：闭包都在同一轮循环里调用完，没有晚绑定问题。
- **只被测试使用的函数**（`analyze_accesses`、`host_lpas`、`trace_for_stack`、`read_trace`、`schedule_run`、`scripted`、`write_requests_csv`、`summarize_requests`、`weight_chunks`、`interference_arrival_process`、`verify/counts.py` 的三个函数等）：都是校验工具或测试入口，保留。
- **`frontend/weights.py` 的拆分报告字段**（`embed_hbf_frac` 等）：属于输出数据类，保留。
- **`frontend/kv/formats.py` 与 `ext/kv_terms/kvspec.py` 的 `parse_params`**：看着像，但后者允许字符串值、报错信息也不同，不合并。
- **三个 `clipped` 闭包**（`frontend/trace/synthetic.py`、`ext/kv_terms/selection.py`、`frontend/kv/placement.py`）：签名和裁剪窗口不同，不合并。

### D. 待审查

下面几个大模块还没有人工通读，第二轮再看：`ext/system/evaluate.py`（1284 行）、`frontend/kv/placement.py`（1261 行）、`ext/kv_terms/kvspec.py`（1066 行）、`ext/system/aic.py`（1017 行）、`lifetime/sim/engine.py`（942 行）、`frontend/trace/requests.py`（915 行）、`verify/timeline.py`（875 行）。

## 验证方法

- 每项改完跑相关测试文件，每批（A、B、C）改完跑全量 pytest。
- B3、B5 动到 `pipeline`。改前、改后各跑几组 `hbf run`（含 `--model`、`--weights split`、`--timing aic`、`--attach replace`），比较 `config.json`、`meta.json` 和 CSV，要求逐字节相同。
- 动到 `ext/system` 时，跑一遍默认 `SystemOptions` 的 144 组对照（3 种 GPU × 8B/70B × bf16/kivi2 × 8K/128K × 两组 batch/stacks × 3 种 overlap），要求结果相同。
