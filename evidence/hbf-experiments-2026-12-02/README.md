# HBF 实验复跑与扩展

基线为 `origin/master` 的 `1577bf0`。设备计时使用 HBFSim 原生事件。GB/s、TB/s 按十进制，容量按 GiB、TiB。

| 节 | 内容 | 开跑前预估墙钟时间 | 实际耗时 |
|---|---|---:|---:|
| A | 构建、接口迁移、405B 复现门槛 | 1–2 小时 | 9.7 分钟 |
| B1 | rounds、上游计时、段级寿命回归 | 1–3 小时 | 12.4 分钟 |
| B2 | 70B 三档事件计时 | 0.5–1.5 小时 | 17.9 分钟 |
| B3 | 70B Fig. 3 和后端抽查 | 1–3 小时 | 暂停前 85.6 分钟，续跑 7.7 分钟 |
| 1 | 同节点寿命长回放 | 15 分钟 | 1.8 分钟 |
| 2 | C1 tR 与降带宽方式 | 20 分钟 | 2.2 分钟 |
| 3 | C3 405B 按档位配齐介质 | 20 分钟 | 3.3 分钟 |
| 4 | 按 query 选页与公平 HBM 对照 | 20 分钟 | 待跑 |
| 5 | B6 TPOT 放宽后的容量 | 20 分钟 | 待跑 |
| 5a | 16K / 32K 短上下文边界 | 15 分钟 | 待跑 |
| 5b | Mooncake 变步长部署对比 | 45 分钟 | 待跑 |
| 6 | C4 连续八层读写 | 1–2 小时 | 待跑 |
| 7 | C6 读重试与 tR 波动 | 15 分钟 | 待跑 |
| 8 | C2 / B7 在途窗口与阈值 | 10 分钟 | 待跑 |
| 9 | 可选补测与回归 | 按实际剩余时间 | 待跑 |

| 原计划 | 状态 | 原因 |
| --- | --- | --- |
| B4 | 已由 P1–P4 覆盖 | P1 已给出主要边界及 pilot 核对，取消剩余全层网格。64K 的 512 / 768 档移至第 9 项。 |
| B5 | 已由 P1–P4 覆盖 | P2 已给出格式和窗口边界，B16 对照移至第 9 项。 |
| B6 | 改为第 5 项 | 容量主网格缩至 384 / 1024 GB/s，两档可选补测移至第 9 项。 |
| B7 | 已由 P1–P4 覆盖 | 补发口径复用 A3 和 P1。取消原提交方式总表，阈值改为第 8 项，少量 fence 点移至第 9 项。 |
| B8 | 已由 P1–P4 覆盖 | P4 已复现两档串行混合与集中写回。 |
| B9 | 已由 P1–P4 覆盖 | P4 已配对 51 个读点，写入回归移至第 9 项。 |
| C5 PD 固定步长 | 已由 P1–P4 覆盖 | P3 固定步长对照重现相同磨损率，变步长部署对比改为第 5b 项。 |
| C3 70B | 取消 | 405B 优先，70B 移至第 9 项。 |
| C7 | 取消 | 仅在第 9 项有余量时审查热模型来源。 |

按编号顺序执行。稠密与固定窗口用四层 pilot，按 query 选页增加全层核对。原 B4 队列已停止，已完成测点保留于原运行目录。原任务的墙钟上限为 36 小时。

## A 准备和门槛

- **A1 通过。** 固定版本 HBFSim 构建成功。四个测试文件共 36 项通过，复测耗时 4.02 秒。[测试日志](preflight/tests.log)
- **A2 通过。** 实验入口默认补发，可显式切回整批等待。补发按各读段检查启动加传输下界，三种系统口径均记录 HBM 容量与 staging。70B 回放和 405B 拟合探针已完成小规模运行核对。
- **A3 通过。** 405B、128K、B8、BF16、Grade 2，全 126 层。每次在四栈上合计读 23,519,232 页。四个补发组合与旧 CSV 中的有效物理带宽、读时延和 serial-staged TPOT 精确一致。1024 GB/s fence 组同样精确一致。两项 TPOT 与云端近似值最多相差 0.00512%。[原始汇总](preflight/reproduction.csv) · [误差](preflight/errors.csv)

| 单栈 NAND 上限 (GB/s) | 提交 | 单栈实际读 (GB/s) | HBF 读 (ms) | serial-staged (ms) | prefetch1-staged (ms) | serial-stream (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 384 | refill | 379.39204 | 63.47970 | 115.95513 | 78.15355 | 94.81584 |
| 512 | refill | 503.84178 | 47.80011 | 100.27554 | 70.25095 | 79.13624 |
| 768 | refill | 749.79148 | 32.12052 | 84.59595 | 62.37332 | 63.45665 |
| 1024 | refill | 989.42070 | 24.34121 | 76.81663 | 58.48299 | 55.67734 |
| 1024 | fence | 649.91099 | 37.05691 | 89.53234 | 64.89796 | 68.39304 |

从仓库根目录运行，Python 环境需有 pytest 和 NumPy，运行前准备 B200 的 AIC 表并设置 `HBF_AIC_TABLES_DIR`。

```sh
bash scripts/hbfsim_build.sh
python -m pytest -q -p no:cacheprovider tests/test_hbfsim_refill.py tests/test_hbfsim_cli.py tests/test_hbfsim_stream.py tests/test_hbfsim_system.py
export PYTHONPATH="$PWD"
export HBF_RESULTS_DIR="$(mktemp -d)"
d=evidence/hbf-experiments-2026-12-02
for rate in 384 512 768 1024; do
  python "$d/kv-study-405b/performance/performance.py" "$rate" 128 8 bf16
done
python "$d/kv-study-405b/performance/performance.py" 1024 128 8 bf16 --submit fence
python "$d/preflight/check.py" "$HBF_RESULTS_DIR" "$(mktemp -d)"
```

## B1 回归

| 检查 | 复跑结果 |
|---|---|
| 8B rounds，36 点 | 一致 |
| 70B rounds，27 点，B200 AIC 三档复算 | 一致 |
| 上游 15 个单 bank 解析点 | 一致 |
| 上游三档 UCIe × 三档 tR 读带宽 | 一致 |
| 段级寿命 28 组 | 一致，包括旧表的 3 年和 5 年 P/E 外推 |

[回归产物](regression/results/) · [寿命差异表](regression/results/endurance-differences.csv)

```sh
bash "$d/regression/run.sh" /path/to/new/regression-run
bash "$d/regression/endurance.sh" /path/to/new/endurance-run /path/to/conversation_trace.jsonl /path/to/toolagent_trace.jsonl
python "$d/regression/check_life.py" /path/to/new/endurance-run /path/to/new/summary
```

## B2 70B 三档 UCIe

Llama 3.1 70B、128K、B4、4 HBM + 4 HBF。沿用旧实验单 GPU 设置，权重前 36 层在 HBF。Grade 1 对齐旧配置的 8 通道 × 8 die × 16 plane，其余两档为 16 通道 × 4 die × 16 plane。每档新 fence 的 HBF 读耗时和 serial-staged TPOT 均精确复现旧值。三档的 prefetch1-staged 均通过 HBM 检查，双缓冲占 7.19 GiB。

| UCIe 档位 | 每栈实际物理读旧 → 新 (GB/s) | HBF 读旧 → 新 (ms) | 旧 serial-staged TPOT (ms) | 新 serial-staged (ms) | 新 prefetch1-staged (ms) | 新 serial-stream (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 316.38 → 382.64 | 184.43 → 152.50 | 263.43 | 231.49 | 154.32 | 177.81 |
| 2 | 650.65 → 1013.58 | 89.68 → 57.57 | 168.68 | 136.56 | 89.56 | 82.88 |
| 3 | 651.75 → 1013.63 | 89.53 → 57.57 | 168.52 | 136.56 | 89.56 | 82.87 |

补发下把子批上限从 8,192 调到 65,536 页，第 0、36 层的读时延始终为 951.985、529.493 µs。快介质对照用 tR 2.048 µs 和 1,536 GB/s 的栈内通道，两层分别达到 1,520.05、1,518.89 GB/s/栈。把预留从 7% 调到 0% 时，两层计时完全一致。[三档对照](hbfsim-event-timing/results/comparison.csv) · [子批检查](hbfsim-event-timing/results/batch-summary.csv) · [快介质对照](hbfsim-event-timing/results/config-summary.csv)

```sh
bash "$d/hbfsim-event-timing/run.sh" /path/to/new/b2-run
python "$d/hbfsim-event-timing/summarize.py" /path/to/new/b2-run /path/to/new/summary
```

## 优先子集（P1–P4）

### P1 问题 1 · HBF 带宽

405B TP8，每卡 Grade 2、4 HBM + 4 HBF，36 层权重放 HBF。补发使用四栈合计 8,192 页上限、1,024 页阈值。边界用四个代表层测量并计入 TP8 通信。

混合方案依次列 batch、TPOT（ms）、节点吞吐（token/s，括号内为相对原版 B200 的变化），以及 HBF 读时间、HBF 等待占 TPOT 比例、prefetch1 的 HBM 是否放得下、HBF 逻辑容量已用比例。已用容量包含驻留 KV 和 HBF 权重。原版 B200 列为 8 HBM 容量上限的 batch、TPOT（ms）、节点吞吐（token/s），容量按每卡 180 GB 减权重再除以每请求 KV，省略激活。

| 上下文 / GB/s/栈 / KV | serial-staged | prefetch1-staged | serial-stream | 原版 B200 全 HBM |
| --- | --- | --- | --- | --- |
| 128K / 384 / BF16 | B6 · 99.66 · 60.2 (-75.2%)<br>52.47 ms / 52.6% · 是 · 3.91% | B13 · 99.15 · 131.1 (-46.0%)<br>91.00 ms / 32.4% · 是 · 6.80% | B8 · 94.82 · 84.4 (-65.3%)<br>63.48 ms / 65.9% · 是 · 4.74% | B9 · 37.04 · 243.0 |
| 128K / 512 / BF16 | B7 · 93.37 · 75.0 (-69.1%)<br>43.67 ms / 46.8% · 是 · 4.32% | B16 · 96.29 · 166.2 (-31.6%)<br>80.83 ms / 22.0% · 是 · 8.04% | B12 · 97.04 · 123.7 (-49.1%)<br>64.32 ms / 64.8% · 是 · 6.39% | B9 · 37.04 · 243.0 |
| 128K / 768 / BF16 | B10 · 96.17 · 104.0 (-57.2%)<br>37.63 ms / 39.1% · 是 · 5.56% | B21 · 99.57 · 210.9 (-13.2%)<br>67.90 ms / 10.3% · 是 · 10.11% | B20 · 98.98 · 202.1 (-16.8%)<br>65.15 ms / 63.4% · 是 · 9.70% | B9 · 37.04 · 243.0 |
| 128K / 1024 / BF16 | B12 · 97.04 · 123.7 (-49.1%)<br>32.60 ms / 33.6% · 是 · 6.39% | B23 · 98.07 · 234.5 (-3.5%)<br>55.31 ms / 3.5% · 是 · 10.94% | B28 · 99.43 · 281.6 (+15.9%)<br>65.63 ms / 62.6% · 是 · 13.01% | B9 · 37.04 · 243.0 |
| 64K / 384 / BF16 | B11 · 96.61 · 113.9 (-75.8%)<br>49.72 ms / 51.5% · 是 · 3.70% | B26 · 99.35 · 261.7 (-44.5%)<br>91.00 ms / 31.4% · 是 · 6.80% | B16 · 96.26 · 166.2 (-64.7%)<br>63.48 ms / 64.9% · 是 · 4.74% | B18 · 38.19 · 471.4 |
| 64K / 1024 / BF16 | B24 · 98.12 · 244.6 (-48.1%)<br>32.60 ms / 33.2% · 是 · 6.39% | B47 · 99.82 · 470.8 (-0.1%)<br>56.34 ms / 2.8% · 是 · 11.15% | B55 · 99.95 · 550.3 (+16.7%)<br>64.60 ms / 61.3% · 是 · 12.80% | B18 · 38.19 · 471.4 |

128K、B8 核对点加通信后，8 HBM 为 35.09 ms，4 HBM 为 63.20 ms。4 HBM 的全 HBM 结果仅作带宽对照，容量超限。

1024 GB/s、128K 的 pilot / 全 126 层为 serial-staged B12 97.03594 / 97.03594 ms、prefetch1-staged B23 98.06731 / 98.06731 ms、serial-stream B28 99.42876 / 99.42876 ms。最大相对差 0.000000%。

问题 1。128K、1024 GB/s 下，三种口径的节点吞吐相对原版 B200 分别变化 -49.1% / -3.5% / +15.9%，HBF 占用最高 13.01%。

[边界与下一整数](priority/P1/boundaries.csv) · [全 HBM 对照](priority/P1/all-hbm.csv) · [原始测点](priority/P1/receipts/)

墙钟耗时 9.0 分钟。

从仓库根目录运行 bash 加脚本路径，参数为 P1 和新运行目录。[复现脚本](priority/run.sh)

### P2 问题 2 · KV 压缩与近期窗口

405B TP8，每卡 Grade 2、4 HBM + 4 HBF，36 层权重放 HBF。补发使用四栈合计 8,192 页上限、1,024 页阈值。边界用四个代表层测量并计入 TP8 通信。

混合方案依次列 batch、TPOT（ms）、节点吞吐（token/s，括号内为相对原版 B200 的变化），以及 HBF 读时间、HBF 等待占 TPOT 比例、prefetch1 的 HBM 是否放得下、HBF 逻辑容量已用比例。已用容量包含驻留 KV 和 HBF 权重。原版 B200 列为 8 HBM 容量上限的 batch、TPOT（ms）、节点吞吐（token/s），容量按每卡 180 GB 减权重再除以每请求 KV，省略激活。

INT4 使用 group=128、fused=1。AIC 的 INT4 decode attention 回退至 roofline。25% 使用固定近期窗口加 sink 页，全部 BF16 KV 保持驻留，全 HBM BF16 对照使用稠密注意力。

| 上下文 / GB/s/栈 / KV | serial-staged | prefetch1-staged | serial-stream | 原版 B200 全 HBM |
| --- | --- | --- | --- | --- |
| 128K / 384 / FP8 | B11 · 96.61 · 113.9 (-74.9%)<br>49.72 ms / 51.5% · 是 · 3.70% | B26 · 99.35 · 261.7 (-42.2%)<br>91.00 ms / 31.4% · 是 · 6.80% | B16 · 96.26 · 166.2 (-63.3%)<br>63.48 ms / 62.1% · 是 · 4.74% | B18 · 39.74 · 452.9 |
| 128K / 1024 / FP8 | B24 · 98.12 · 244.6 (-46.0%)<br>32.60 ms / 33.2% · 是 · 6.39% | B47 · 99.82 · 470.8 (+4.0%)<br>56.34 ms / 2.8% · 是 · 11.15% | B55 · 99.95 · 550.3 (+21.5%)<br>64.60 ms / 51.8% · 是 · 12.80% | B18 · 39.74 · 452.9 |
| 128K / 384 / INT4 | B21 · 98.96 · 212.2 (-74.3%)<br>50.34 ms / 50.9% · 是 · 3.75% | B48 · 98.54 · 487.1 (-40.9%)<br>89.95 ms / 30.2% · 是 · 6.73% | B31 · 98.81 · 313.7 (-62.0%)<br>65.03 ms / 51.4% · 是 · 4.87% | B34 · 41.23 · 824.7 |
| 128K / 1024 / INT4 | B45 · 99.17 · 453.8 (-45.0%)<br>32.64 ms / 32.9% · 是 · 6.39% | B84 · 99.77 · 841.9 (+2.1%)<br>54.08 ms / 2.1% · 是 · 10.71% | B94 · 99.57 · 944.0 (+14.5%)<br>59.59 ms / 16.6% · 是 · 11.82% | B34 · 41.23 · 824.7 |
| 128K / 1024 / BF16 / 近期 25% | B34 · 99.25 · 342.6 (+41.0%)<br>42.54 ms / 42.9% · 是 · 15.49% | B74 · 99.32 · 745.1 (+206.6%)<br>83.84 ms / 13.9% · 是 · 32.02% | B55 · 99.57 · 552.4 (+127.3%)<br>64.22 ms / 62.8% · 是 · 24.17% | B9 · 37.04 · 243.0 |

P1 的 BF16 pilot 与全层最大相对差 0.000000%。

问题 2。1024 GB/s 下 BF16 / FP8 / INT4 相对各自全 HBM 基线的吞吐变化为 serial-staged -49.1% / -46.0% / -45.0%，prefetch1-staged -3.5% / +4.0% / +2.1%，serial-stream +15.9% / +21.5% / +14.5%。

[边界与下一整数](priority/P2/boundaries.csv) · [全 HBM 对照](priority/P2/all-hbm.csv) · [原始测点](priority/P2/receipts/)

墙钟耗时 5.3 分钟。

从仓库根目录运行优先实验脚本，参数为 P2 和运行目录。P3 使用同一目录中的 P1、P2 测点。[复现脚本](priority/run.sh)

### P3 问题 3、4 · Mooncake 重放与寿命

屋顶线用完整 405B 的 FLOP/token 和 8 卡 B200 的合计有效 FLOP/s，compute_eff=0.5，平均 prompt 12,035 token。节点 prefill 能力为 10,448 token/s，1× Mooncake 为 40,937 token/s。r=0.255228，半档 0.127614。该估算省略同节点 decode 与 prefill 的 GPU 资源争用。

sum_context 是节点全部正在 decode 的请求上下文之和。乘每 token 每 TP rank 的逻辑 KV 字节得每卡驻留量。用 1024 GB/s 稠密 pilot 拟合 TPOT(ms) = a + b × 每卡 KV(GiB) + c × batch。p50、p99 与最大值取活跃采样。超时占比按相邻采样间隔加权，分母包含空闲时段。

| KV | 部署或 TPOT 口径 | 均值 (ms) | p50 (ms) | p99 (ms) | 最大值 (ms) | >100 ms 时间 / 磨损 | 拟合最大残差 / 100k P/E 寿命 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | serial-staged | 104.01 | 105.31 | 123.76 | 126.24 | 67.2% | 1.870 ms |
| BF16 | prefetch1-staged | 75.35 | 76.11 | 86.40 | 87.57 | 0.0% | 1.952 ms |
| BF16 | serial-stream | 73.59 | 74.39 | 83.68 | 84.89 | 0.0% | 1.870 ms |
| FP8 | serial-staged | 77.18 | 77.99 | 88.40 | 89.51 | 0.0% | 2.128 ms |
| FP8 | prefetch1-staged | 61.10 | 61.63 | 67.67 | 68.44 | 0.0% | 2.149 ms |
| FP8 | serial-stream | 61.97 | 62.47 | 68.56 | 69.58 | 0.0% | 2.128 ms |
| INT4 | serial-staged | 64.15 | 64.77 | 72.00 | 73.11 | 0.0% | 1.197 ms |
| INT4 | prefetch1-staged | 54.03 | 54.43 | 59.07 | 59.85 | 0.0% | 1.172 ms |
| INT4 | serial-stream | 56.04 | 56.53 | 61.67 | 62.84 | 0.0% | 1.197 ms |
| BF16 | 同节点 0.12761× · 100.00 ms | — | — | — | — | 18.54 P/E/天 | 14.77 年 |
| FP8 | 同节点 0.12761× · 100.00 ms | — | — | — | — | 12.36 P/E/天 | 22.16 年 |
| INT4 | 同节点 0.12761× · 100.00 ms | — | — | — | — | 9.27 P/E/天 | 29.55 年 |
| BF16 | 同节点 0.25523× · 100.00 ms | — | — | — | — | 36.77 P/E/天 | 7.45 年 |
| FP8 | 同节点 0.25523× · 100.00 ms | — | — | — | — | 18.39 P/E/天 | 14.90 年 |
| INT4 | 同节点 0.25523× · 100.00 ms | — | — | — | — | 12.26 P/E/天 | 22.35 年 |
| BF16 | PD prefetch1-staged-mean · 75.35 ms | — | — | — | — | 114.38 P/E/天 | 2.40 年 |
| FP8 | PD prefetch1-staged-mean · 61.10 ms | — | — | — | — | 68.63 P/E/天 | 3.99 年 |
| INT4 | PD prefetch1-staged-mean · 54.03 ms | — | — | — | — | 45.75 P/E/天 | 5.99 年 |
| BF16 | PD prefetch1-staged-p99 · 86.40 ms | — | — | — | — | 114.38 P/E/天 | 2.40 年 |
| FP8 | PD prefetch1-staged-p99 · 67.67 ms | — | — | — | — | 68.63 P/E/天 | 3.99 年 |
| INT4 | PD prefetch1-staged-p99 · 59.07 ms | — | — | — | — | 45.75 P/E/天 | 5.99 年 |
| BF16 | PD serial-stream-mean · 73.59 ms | — | — | — | — | 114.38 P/E/天 | 2.40 年 |
| FP8 | PD serial-stream-mean · 61.97 ms | — | — | — | — | 68.63 P/E/天 | 3.99 年 |
| INT4 | PD serial-stream-mean · 56.04 ms | — | — | — | — | 45.75 P/E/天 | 5.99 年 |
| BF16 | PD serial-stream-p99 · 83.68 ms | — | — | — | — | 114.38 P/E/天 | 2.40 年 |
| FP8 | PD serial-stream-p99 · 68.56 ms | — | — | — | — | 68.63 P/E/天 | 3.99 年 |
| INT4 | PD serial-stream-p99 · 61.67 ms | — | — | — | — | 45.75 P/E/天 | 5.99 年 |

旧单遍 1× 的 BF16 / FP8 / INT4 为 114.4 / 68.6 / 45.8 P/E/天，对应 2.40 / 3.99 / 5.99 年。旧报告的 2.29 / 4.35 / 7.50 年来自 24 遍长回放。新同节点实验用旧脚本单遍重放。PD 以固定均值或 p99 步长近似随负载变化的步长。

问题 3、4。原始到达率的 BF16 在三种口径下超过 100 ms 的时间分别占 67.2% / 0.0% / 0.0%。按节点 prefill 能力缩流后，各格式的磨损和预计寿命见表。

P1 的 BF16 pilot 最大相对差为 0.000000%。拟合系数、训练区间和超出区间的活跃时间占比见分析数据。

可选 PD 固定步长完成 12/12 组。

[prefill 计算、TPOT 拟合与残差](priority/P3/analysis.json) · [BF16 逐点 TPOT](priority/P3/decode-timeseries-bf16.csv) · [FP8 逐点 TPOT](priority/P3/decode-timeseries-fp8.csv) · [INT4 逐点 TPOT](priority/P3/decode-timeseries-int4.csv)

[磨损数据](priority/P3/wear.csv)

墙钟耗时 0.9 分钟。

从仓库根目录运行优先实验脚本，参数为 P3 和运行目录。P3 使用同一目录中的 P1、P2 测点。[复现脚本](priority/run.sh)

#### 第 1 项 同节点寿命长回放

同节点寿命补充将 0.2552281× 重复 6 遍、0.1276140× 重复 3 遍，两组均约 23.2 模拟小时。P3 的低到达率单遍中，最热块约只擦 2–3 次，离散计数会推高按天外推的 max_pec_per_day。0.255× 是 GPU 全部时间用于 prefill 的供给上限。固定步长沿用 P3 的 100 ms。

| 到达率 | KV | 模拟小时 | 平均 P/E/天 | 最热 P/E/天 | 最热擦除次数 | 100k 平均年数 | 100k 最热年数 | P3 单遍最热年数 | 旧 1× 长回放最热年数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.255228× | BF16 | 23.16 | 32.86 | 33.16 | 32 | 8.34 | 8.26 | 7.45 | 2.29 |
| 0.255228× | FP8 | 23.16 | 18.24 | 18.65 | 18 | 15.02 | 14.69 | 14.90 | 4.35 |
| 0.255228× | INT4 | 23.16 | 11.43 | 12.43 | 12 | 23.97 | 22.04 | 22.35 | 7.50 |
| 0.127614× | BF16 | 23.16 | 17.97 | 18.65 | 18 | 15.25 | 14.69 | 14.77 | 2.29 |
| 0.127614× | FP8 | 23.16 | 10.65 | 11.40 | 11 | 25.71 | 24.04 | 22.16 | 4.35 |
| 0.127614× | INT4 | 23.16 | 7.25 | 7.25 | 7 | 37.80 | 37.78 | 29.55 | 7.50 |

[同节点长回放逐项数据](revised/1/wear.csv)

从仓库根目录用已验证的 Mooncake trace 调用寿命脚本。

```sh
python "$d/kv-study-endurance/run.py" --trace "$TRACE" --output /path/to/new/r --rates 0.2552281 --repeat 6
python "$d/kv-study-endurance/run.py" --trace "$TRACE" --output /path/to/new/half-r --rates 0.1276140 --repeat 3
```

墙钟耗时 1.8 分钟。

### P4 问题 5 · 地址布局与读写冲突

读回放沿用旧工作集、布局及地址顺序。表列 128K B8 固定种子。矩阵为三层设备抽样，重点组回放全 126 层。

| 128K B8 方案 | 触发物理页 (%) | 读轮放大 (倍) | 旧 fence (µs/层) | 新 fence (µs/层) | refill (µs/层) |
| --- | --- | --- | --- | --- | --- |
| dense-layer_contiguous-lpa | 100.00 | 1.00 | 206.281 | 206.281 | 135.773 |
| dense-striped_contiguous-lpa | 100.00 | 1.00 | 206.281 | 206.281 | 136.253 |
| dense-vllm_interleaved-lpa | 100.00 | 2.00 | 337.017 | 337.017 | 266.824 |
| page_random-striped_contiguous-lpa | 4.99 | 3.73 | 32.618 | 32.618 | 32.618 |
| page_random-striped_contiguous-plane_rr | 4.99 | 3.73 | 32.795 | 32.795 | 32.795 |
| page_random-striped_staggered-lpa | 4.99 | 3.77 | 31.079 | 31.079 | 31.079 |
| page_random-vllm_interleaved-lpa | 4.99 | 4.96 | 40.527 | 40.527 | 40.527 |
| token_random-striped_contiguous-lpa | 55.93 | 2.00 | 159.211 | 159.211 | 112.089 |
| token_random-vllm_interleaved-lpa | 55.93 | 3.83 | 292.354 | 292.354 | 199.332 |
| page_cap-striped_contiguous-lpa（全层） | 4.99 | 1.00 | 12.430 | 12.430 | 12.430 |
| page_random-striped_contiguous-lpa（全层） | 4.99 | 3.73 | 31.705 | 31.705 | 31.705 |
| token_random-striped_contiguous-lpa（全层） | 55.93 | 2.00 | 159.295 | 159.295 | 114.456 |

问题 5。完成 51 个配对点，读轮数、触发页比例等机制指标和 fence 计时与旧值一致。不同布局和选页策略的实际补发读时延见表。

[读矩阵逐点对照](priority/P4/read-comparison.csv)

可选 B8 完成 4/4 份串行口径结果（512、1024 GB/s 与 B8、B12 集中写回）。串行口径在各层之间留有 GPU 计算间隙。

已生成的串行对照数值与旧存档一致。

墙钟耗时 2.7 分钟。

从仓库根目录运行优先实验脚本，参数为 P4 和运行目录。P3 使用同一目录中的 P1、P2 测点。[复现脚本](priority/run.sh)

## B3 70B 复刻 Exploring HBF Fig. 3

32K、BF16、4 HBM + 4 HBF。保留旧实验的单卡并行设置。边界逐点全层验证，采用各模式自己的 HBM 容量检查。

| NAND (GB/s/栈) | 旧 serial-staged B | serial-staged B · GiB 剩余 | prefetch1-staged B · GiB 剩余 | serial-stream B · GiB 剩余 |
| --- | ---: | ---: | ---: | ---: |
| 384 | 2 | 3 · 1815.26 | 6 · 1783.26 | 4 · 1803.26 |
| 512 | 3 | 5 · 1795.26 | 10 · 1743.26 | 8 · 1763.26 |
| 768 | 5 | 7 · 1775.26 | 15 · 1695.26 | 15 · 1695.26 |
| 1024 | 6 | 9 · 1755.26 | 18 · 1663.26 | 21 · 1635.26 |

| 旧点 | 旧读 (ms) | 新读 (ms) | 旧 TPOT (ms) | serial-staged (ms) | prefetch1-staged (ms) | serial-stream (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense-1024-b6 | 48.50 | 31.38 | 93.60 | 76.48 | 58.46 | 56.35 |
| dense-1024-b7 | 52.63 | 34.01 | 101.19 | 82.56 | 61.57 | 59.08 |
| dense-384-b2 | 65.73 | 54.63 | 97.50 | 86.41 | 75.50 | 79.69 |
| dense-384-b3 | 74.23 | 61.63 | 109.50 | 96.90 | 80.67 | 86.83 |
| dense-512-b3 | 58.96 | 46.36 | 94.23 | 81.63 | 68.22 | 71.56 |
| dense-512-b4 | 65.70 | 51.60 | 104.43 | 90.33 | 72.53 | 76.91 |
| dense-768-b5 | 53.69 | 38.08 | 95.33 | 79.72 | 62.30 | 62.94 |
| dense-768-b6 | 58.68 | 41.57 | 103.78 | 86.67 | 65.80 | 66.54 |
| recent0750-1024-b7 | 49.21 | 33.94 | 91.91 | 76.63 | 58.24 | 59.00 |
| recent0950-1024-b7 | 52.20 | 33.94 | 99.59 | 81.33 | 60.89 | 59.00 |

同地址单栈抽查对 MQSim 和 HBFSim 都用 fence。原始四栈第 0 层的 refill 为 624.67 µs，rounds 的整层估算为 665.88 µs。

[八个单栈抽查子批](exploring-fig3-70b/results/comparison.csv) · [整层估算](exploring-fig3-70b/results/full-layer.csv)

[全量测点](exploring-fig3-70b/results/cases.csv) · [边界与下一整数](exploring-fig3-70b/results/boundaries.csv)

```sh
bash "$d/exploring-fig3-70b/run.sh" /path/to/new/b3-run
python "$d/exploring-fig3-70b/summarize.py" /path/to/new/b3-run /path/to/new/summary
```

## 第 2 项 C1 tR 与降带宽方式

405B TP8，每卡 4 HBM + 4 HBF，36 层权重在 HBF。节点吞吐等于 batch 除以含 TP8 通信的 TPOT。容量按完整 KV 加 HBF 权重，原版 B200 用 8 HBM。

| 配置 | 口径 | 最大 B | TPOT / 下一 B (ms) | 节点吞吐 (token/s) | 原版 B200 B / ms / token/s | 对 B200 | HBF 读 (ms) / 等待比 | prefetch HBM | HBF 占用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.048 µs / 2048 | serial-staged | 13 | 98.35 / 102.86 | 132.2 | 9 / 37.04 / 243.0 | -45.6% | 31.34 / 31.9% | 放得下 | 129.6 GiB / 6.80% |
| 2.048 µs / 2048 | prefetch1-staged | 24 | 98.54 / 100.96 | 243.5 | 9 / 37.04 / 243.0 | +0.2% | 52.06 / 1.3% | 放得下 | 216.2 GiB / 11.35% |
| 2.048 µs / 2048 | serial-stream | 31 | 99.03 / 100.91 | 313.0 | 9 / 37.04 / 243.0 | +28.8% | 65.25 / 62.1% | 放得下 | 271.3 GiB / 14.25% |
| 8.192 µs / 512 | serial-staged | 7 | 94.10 / 101.00 | 74.4 | 9 / 37.04 / 243.0 | -69.4% | 44.39 / 47.2% | 放得下 | 82.3 GiB / 4.32% |
| 8.192 µs / 512 | prefetch1-staged | 16 | 96.61 / 100.74 | 165.6 | 9 / 37.04 / 243.0 | -31.8% | 81.56 / 22.3% | 放得下 | 153.2 GiB / 8.04% |
| 8.192 µs / 512 | serial-stream | 12 | 97.77 / 101.83 | 122.7 | 9 / 37.04 / 243.0 | -49.5% | 65.04 / 65.0% | 放得下 | 121.7 GiB / 6.39% |

[边界、下一整数与容量](revised/2/boundaries.csv)

| 配置 | 边界实测 (GB/s/栈) | 配置先到顶 | UCIe / TSV / ECC 有效上限 (GB/s/栈) |
| --- | --- | --- | --- |
| 2.048 µs / 2048 | 1113.41 | UCIe / TSV | 1536 / 1536 / 2048 |
| 8.192 µs / 512 | 502.43 | NAND 通道 / 阵列 | 1536 / 1536 / 1536 |

瓶颈按配置上限与实测读带宽判定。TSV 有效上限扣除每页 OOB 和命令地址开销。固定 101.25 GB/s/die 的 ECC 才对应约 1.62 TB/s 原始带宽，现有配置生成器会随通道原始带宽抬升 ECC。

2.048 µs 档的 Grade 2 UCIe 与共享 TSV 的配置有效上限均为 1,536 GB/s/栈。观察到的带宽低于两者，整层计时只能确认 NAND 的 2,048 GB/s 上限在它们之上。两条链路各自的饱和程度仍未分辨。

512 GB/s 的两种限速方法都用 B16。随机选页在设备侧采用逐请求均匀抽取的 K/V 配对页。

| 配置 | 选页 | HBF 读 (ms) | 实际读 (GB/s/栈) | serial-staged (ms) | prefetch1-staged (ms) | serial-stream (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 4.096 µs / 512 | dense | 80.830 | 507.03 | 155.890 | 96.290 | 113.612 |
| 4.096 µs / 512 | sink_recent | 31.540 | 498.21 | 74.897 | 59.170 | 64.322 |
| 4.096 µs / 512 | uniform_pages | 20.074 | 464.03 | 54.971 | 不适用 | 52.855 |
| 8.192 µs / 512 | dense | 81.556 | 502.43 | 156.616 | 96.607 | 114.338 |
| 8.192 µs / 512 | sink_recent | 47.766 | 359.11 | 91.122 | 64.039 | 80.547 |
| 8.192 µs / 512 | uniform_pages | 25.898 | 388.84 | 60.796 | 不适用 | 58.680 |

[B16 同档对照](revised/2/same-bandwidth.csv)

从仓库根目录运行优先实验脚本，参数为 2 和新的运行目录。[复现入口](revised/run.sh)

墙钟耗时 2.2 分钟。

## 第 3 项 C3 405B 按档位配齐介质

405B TP8，每卡 4 HBM + 4 HBF，36 层权重在 HBF。节点吞吐等于 batch 除以含 TP8 通信的 TPOT。容量按完整 KV 加 HBF 权重，原版 B200 用 8 HBM。

| 配置 | 口径 | 最大 B | TPOT / 下一 B (ms) | 节点吞吐 (token/s) | 原版 B200 B / ms / token/s | 对 B200 | HBF 读 (ms) / 等待比 | prefetch HBM | HBF 占用 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grade 2 / 2.731 µs | serial-staged | 15 | 98.24 / 102.37 | 152.7 | 9 / 37.04 / 243.0 | -37.2% | 25.93 / 26.4% | 放得下 | 145.3 GiB / 7.63% |
| Grade 2 / 2.731 µs | prefetch1-staged | 24 | 97.63 / 100.28 | 245.8 | 9 / 37.04 / 243.0 | +1.2% | 38.32 / 0.4% | 放得下 | 216.2 GiB / 11.35% |
| Grade 2 / 2.731 µs | serial-stream | 43 | 99.18 / 100.61 | 433.6 | 9 / 37.04 / 243.0 | +78.4% | 64.46 / 59.8% | 放得下 | 365.8 GiB / 19.21% |
| Grade 3 / 1.365 µs | serial-staged | 14 | 99.69 / 104.07 | 140.4 | 9 / 37.04 / 243.0 | -42.2% | 30.05 / 30.1% | 放得下 | 137.5 GiB / 7.22% |
| Grade 3 / 1.365 µs | prefetch1-staged | 24 | 97.72 / 100.37 | 245.6 | 9 / 37.04 / 243.0 | +1.1% | 47.14 / 0.5% | 放得下 | 216.2 GiB / 11.35% |
| Grade 3 / 1.365 µs | serial-stream | 34 | 98.47 / 100.24 | 345.3 | 9 / 37.04 / 243.0 | +42.1% | 64.24 / 61.1% | 放得下 | 295.0 GiB / 15.49% |
| Grade 1 / 4.096 µs | serial-staged | 6 | 99.67 / 107.68 | 60.2 | 9 / 37.04 / 243.0 | -75.2% | 52.47 / 52.6% | 放得下 | 74.2 GiB / 7.79% |
| Grade 1 / 4.096 µs | prefetch1-staged | 13 | 99.15 / 104.75 | 131.1 | 9 / 37.04 / 243.0 | -46.0% | 91.01 / 32.4% | 放得下 | 129.3 GiB / 13.58% |
| Grade 1 / 4.096 µs | serial-stream | 8 | 94.82 / 101.08 | 84.4 | 9 / 37.04 / 243.0 | -65.3% | 63.48 / 65.9% | 放得下 | 90.0 GiB / 9.45% |

[边界、下一整数与容量](revised/3/boundaries.csv)

| 配置 | 边界实测 (GB/s/栈) | 配置先到顶 | UCIe / TSV / ECC 有效上限 (GB/s/栈) |
| --- | --- | --- | --- |
| Grade 2 / 2.731 µs | 1520.04 | NAND 通道 / 阵列 / UCIe / TSV / ECC | 1536 / 1536 / 1536 |
| Grade 3 / 1.365 µs | 1229.84 | TSV | 3072 / 1536 / 3072 |
| Grade 1 / 4.096 µs | 380.74 | NAND 通道 / UCIe | 384 / 1536 / 3072 |

瓶颈按配置上限与实测读带宽判定。TSV 有效上限扣除每页 OOB 和命令地址开销。固定 101.25 GB/s/die 的 ECC 才对应约 1.62 TB/s 原始带宽，现有配置生成器会随通道原始带宽抬升 ECC。

Grade 3 的本次配置将 ECC 设为 202.50 GB/s/die，有效 ECC 上限约 3072 GB/s/栈，因此先到顶的是 TSV。

相对原版 B200 的吞吐变化为 Grade 2 / 2.731 µs serial-staged -37.2% / prefetch1-staged +1.2% / serial-stream +78.4%。Grade 3 / 1.365 µs serial-staged -42.2% / prefetch1-staged +1.1% / serial-stream +42.1%。Grade 1 / 4.096 µs serial-staged -75.2% / prefetch1-staged -46.0% / serial-stream -65.3%。

从仓库根目录运行优先实验脚本，参数为 3 和新的运行目录。[复现入口](revised/run.sh)

墙钟耗时 3.3 分钟。
