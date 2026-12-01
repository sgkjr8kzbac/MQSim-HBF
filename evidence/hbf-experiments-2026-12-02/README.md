# HBF 实验复跑与扩展

基线为 `origin/master` 的 `1577bf0`。设备计时使用 HBFSim 原生事件。GB/s、TB/s 按十进制，容量按 GiB、TiB。

| 节 | 内容 | 开跑前预估墙钟时间 | 实际耗时 |
|---|---|---:|---:|
| A | 构建、接口迁移、405B 复现门槛 | 1–2 小时 | 9.7 分钟 |
| B1 | rounds、上游计时、段级寿命回归 | 1–3 小时 | 12.4 分钟 |
| B2 | 70B 三档事件计时 | 0.5–1.5 小时 | 17.9 分钟 |
| B3 | 70B Fig. 3 和后端抽查 | 1–3 小时 | 已运行 85.6 分钟，部分完成 |
| B4 | 405B BF16 主网格 | 2–5 小时 | 待跑 |
| B5 | KV 格式和近期窗口 | 1–3 小时 | 待跑 |
| B6 | TPOT 与容量 | 2–4 小时 | 待跑 |
| B7 | 补发与阈值扫描 | 0.5–2 小时 | 待跑 |
| B8 | 读写混合回归 | 0.5–1.5 小时 | 待跑 |
| B9 | KV 布局与冲突 | 0.5–2 小时 | 待跑 |
| C1 | tR 和降带宽方式 | 1–3 小时 | 待跑 |
| C2 | 在途页数 | 0.25–1 小时 | 待跑 |
| C3 | 按档位配齐介质 | 1–3 小时 | 待跑 |
| C4 | 连续多层读写 | 1–3 小时 | 待跑 |
| C5 | 部署口径下的寿命 | 1–3 小时 | 待跑 |
| C6 | 重读与 tR 波动 | 0.5–1.5 小时 | 待跑 |
| C7 | 热节流可行性 | 0.25–1 小时 | 待跑 |

估时以旧回放量和本机约 7.6 GiB 内存为基础，包含结果核对。执行按 A、B、C 顺序推进，墙钟上限 36 小时。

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

## B3 70B 复刻 Exploring HBF Fig. 3

**部分完成，暂停于 1024 GB/s、batch 22 的全层回放。** 12 月 1 日 12:35（北京时间）结束该进程。保存了 32 个全层结果，包含旧版八个稠密点、两个近期窗口点及新边界点。1024 GB/s 已完成至 batch 21 的上探与 serial-staged 边界。剩余两种口径的边界和同地址 MQSim 对照待补。暂停前用时 85.6 分钟。

| NAND 上限 (GB/s/栈) | TPOT 口径 | 最大达标 batch | 达标 TPOT (ms) | 下一个 batch TPOT (ms) | 空余 HBF (GiB) |
|---:|---|---:|---:|---:|---:|
| 384 | serial-staged | 3 | 96.899 | 107.345 | 1815.26 |
| 384 | prefetch1-staged | 6 | 95.501 | 100.623 | 1783.26 |
| 384 | serial-stream | 4 | 93.923 | 100.474 | 1803.26 |
| 512 | serial-staged | 5 | 98.486 | 107.184 | 1795.26 |
| 512 | prefetch1-staged | 10 | 97.826 | 102.314 | 1743.26 |
| 512 | serial-stream | 8 | 97.694 | 103.293 | 1763.26 |
| 768 | serial-staged | 7 | 93.620 | 100.529 | 1775.26 |
| 768 | prefetch1-staged | 15 | 97.449 | 100.782 | 1695.26 |
| 768 | serial-stream | 15 | 98.981 | 102.402 | 1695.26 |
| 1024 | serial-staged | 9 | 94.933 | 100.731 | 1755.26 |

[逐点新旧对照及全层回放结果](exploring-fig3-70b/partial/cases.csv) · [前三档边界](exploring-fig3-70b/partial/boundaries.csv)

```sh
bash "$d/exploring-fig3-70b/run.sh" /path/to/new/b3-run
python "$d/exploring-fig3-70b/summarize.py" /path/to/b3-run/results /path/to/new/summary --partial
```

B4–B9、C1–C7 待完成。
