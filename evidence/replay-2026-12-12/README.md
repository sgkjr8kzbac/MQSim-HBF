# 实验脚本修复后的重放结果

2026 年 12 月 12 日。本目录记录基于 `5f4dc11` 修复模拟器和实验脚本后重跑的结果。上一级目录存放历史表。新旧表的差异可能同时来自模拟器和脚本变更。

## 结果目录

本目录包含 15 张结果表。调度对照的参数和汇总指标见 [sched-compare.json](sched-compare.json)。

| 文件 | 使用范围 |
|---|---|
| [r6-mqsim-verify.csv](r6-mqsim-verify.csv) | 三个缩尺例的 MQSim 逐块验证。12 组长期外推单列在 [r6-extrapolation.csv](r6-extrapolation.csv) |
| [r7-4stack-24h.csv](r7-4stack-24h.csv) | 四栈分片下第 0 栈的五种配置、两档阈值。24 小时含 1 小时预热。共享关闭时沿用原始请求分片。单栈与合成负载另见 [r7-single-stack.csv](r7-single-stack.csv) |
| [r9-phase2a-3way.csv](r9-phase2a-3way.csv) 和 [r9-write-interference-3way.csv](r9-write-interference-3way.csv) | 15 组读取和 10 组写干扰。速度等级由当前主机通道数推导，384 和 3,072 GB/s 两点均使用 Grade 2 |
| [r11-multistack-eval.csv](r11-multistack-eval.csv) | 多栈调度 25 组。每组 1,800 s，预热 360 s |
| [r12-placement-eval.csv](r12-placement-eval.csv) | 放置和回收 22 组。累计写入、跨栈读取和完成量应按 measured_s 折算 |
| [r13-5-serveloop-crosscheck.csv](r13-5-serveloop-crosscheck.csv) | 14 组匹配封装。全 HBM 对照的栈数与计时、利用率分母一致 |
| [r14-weights-crosscheck.csv](r14-weights-crosscheck.csv) 和 [r14-flint-sanity.csv](r14-flint-sanity.csv) | 权重时延与刷新校验。FLINT 使用固定节拍，B=16 的实际平均批量为 16 |
| [sched-compare.csv](sched-compare.csv) | 1,200 条请求的调度对照。两端输入长度和时间对齐。开启前缀时内部使用整组缓存，ServeLoop 使用块缓存 |
| [405b-boundaries.csv](405b-boundaries.csv) | 405B TP8，128K，BF16，8+4 独立链路。用 layers_sampled 区分 4 层抽样和 126 层重放。另附 1K、4+4 权重溢出测试和 512 GB/s 带宽测试 |
| [endurance.csv](endurance.csv) | 405B TP8，4+4，36 层权重放 HBF，每栈可用 476 GiB。固定 100 ms 步长。原速采用 1、4 和 24 轮请求，2 倍和 4 倍到达率各跑 1 轮，末尾排空 240 s。INT2 采用 group=128、fused=1，作为候选配置 |
| [dsa-capacity.csv](dsa-capacity.csv) | V3 配置外挂 DSA，EP16 只分片路由专家，其余 BF16 权重复制。全局 top-2048 在 128K 中均匀无放回选取。仅读量期望值与每卡容量，未计额外索引器权重、跨卡通信和时延 |

**容量与写入量口径。** HBF 的 2,048 GiB 为四栈标称容量，本次历史重放预留 7%，可寻址 1,904.64 GiB。驻留地址跨度还含页间对齐。寿命脚本的 host_tb 是本轮宿主 KV 写入。host_tb_per_day 用含排空的观察时长折算，host_tb_per_arrival_day 仅用请求到达时长。nand_tb 包括介质刷新等额外写入。短窗口最热段 P/E 对单次擦除敏感，不能直接推断真实服役年数。

## 复现

如需逐项复现本目录的历史容量设置，请在提交 `8addaa1` 下运行以下命令。后续版本默认使用全部建模容量（`op_ratio=0`），四栈 `ocp-16x64` 共 2,048 GiB，寿命实验默认每栈 512 GiB。

使用 Python 3.12、仓库依赖和固定版本的模拟后端。对应 ServeLoop 7d5d7a4b767d、HBFSim 8ab183cc5117，B200 AIC 表来自 6cd6f9686ab7 的 vLLM 0.24.0。Mooncake FAST’25 conversation 文件 SHA-256 为 `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df`。

从仓库根目录运行。R6、R9、R11、R13.5、R14 和调度器默认在 evidence 下写同名 CSV，请在单独副本中运行以保留历史文件。R6 完整入口还会执行外推。

```bash
export PYTHONPATH="$PWD"
bash scripts/download_mooncake.sh conversation
bash scripts/serveloop_build.sh
bash scripts/hbfsim_build.sh
mkdir -p runs/recheck
for scenario in prefix_300s prefix_60s no_prefix prefix_300s_uniform10 prefix_300s_sink10
do
    python scripts/r7_mooncake_eval.py --scenario "mooncake_4stack_$scenario" --out "runs/recheck/r7-$scenario.csv"
done
python scripts/r6_lifetime_verify.py
python scripts/r9_hbfsim_compare.py
python scripts/r11_multistack_eval.py
python scripts/r12_placement_eval.py --out runs/recheck/r12.csv
python scripts/dsa_capacity.py --out runs/recheck/dsa-capacity.csv
python scripts/r13_5_serveloop_crosscheck.py
python scripts/r14_weights_crosscheck.py
python scripts/sched_compare.py
```

本分支包含基于归档提交 `4ec184e0504f848e180d49065ce9251578bba06f` 修订的 405B 驱动和依赖。从当前模拟器仓库根目录运行，先准备 B200 AIC 表。

```bash
export ARC="$PWD/evidence/hbf-experiments-2026-12-02"
export HBF_REPO="$PWD" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1
python "$ARC/replay_boundaries.py" --full --workers 4 --scratch "$PWD/runs/recheck/pack" --out runs/recheck/405b-boundaries.csv
for cycles in 1 4 24
do
    base="$PWD/runs/recheck/life-$cycles"
    for fmt in bf16 fp8 int4 int2
    do
        python "$ARC/kv-study-endurance/run.py" --output "$base/$fmt" --rates 1 --formats "$fmt" --repeat "$cycles"
    done
    python "$ARC/kv-study-endurance/audit.py" --base "$base" --expect bf16 fp8 int4 int2
done
# Additional single-cycle arrival scales
for fmt in bf16 fp8 int4 int2
do
    python "$ARC/kv-study-endurance/run.py" --output "$PWD/runs/recheck/load/$fmt" --rates 2,4 --formats "$fmt"
done
python "$ARC/kv-study-endurance/audit.py" --base "$PWD/runs/recheck/load" --expect bf16 fp8 int4 int2
```
