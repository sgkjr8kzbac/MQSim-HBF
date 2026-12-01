# 性能组复现

模型、设备和读时钟配置在各结果的 experiment.json 和 hbfsim.cfg 中记录。运行时保存了仓库基线提交和复现所需的本地补丁。寿命、冲突和论文审核有各自的报告与脚本。

- 使用已安装本项目及依赖的 Python 环境。通过 HBF_PYTHON 可指定解释器。
- 仓库基线 ec77f2565fab0f1d20c1774fd33a2317557b0ed6，实验所需的 HBFSim 事件接入代码随本分支发布。
- HBFSim 编译链接到上游 8ab183cc511770649c084eb58b048aabfc60afbc 和本仓库补丁，二进制哈希 f9344c42f613ff04c5452c89c0466e4727eec349e36db0cf8e464e5aed642ade。
- AIConfigurator 实测表为 6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39，B200-SXM vLLM 0.24.0。NCCL 用 FP16 元素数索引。嵌套的 result 是不含外加 TP 通信的 hbf.ext.system 输出，顶层 tpot_ms 计入 TP8 通信。
- 每个完整读案例通常需要 2 至 5 分钟，取决于读取页数。建议复制此目录的 .py、.sh 和 .tsv 到新目录运行，脚本会保护已有案例。仓库路径和解释器可通过 HBF_REPO 与 HBF_PYTHON 指定。用不同工作目录复现时同步调整下列路径。

在新工作目录下执行。下界计算会穷举到单独 NAND 时间超过 100 ms 并在此处给出其余整数 batch 的单调排除。boundary.py 逐个运行尚需核实的候选，验证边界和紧随的整数。前三条完整回放命令可按可用内存并行。

```bash
export HBF_REPO="$(git rev-parse --show-toplevel)"
export HBF_PYTHON="$HBF_REPO/.venv/bin/python"
# 进入保留相同实验目录结构的新副本，再执行下面的命令。
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$HBF_REPO"
timeout -k 8s 1800s xargs -a anchors.tsv -P 4 -n 1 -d '\n' bash -c 'bash replay.sh $1' _
bash replay.sh 384 128 16 bf16
timeout -k 5s 120s "$HBF_PYTHON" lower_bounds.py
timeout -k 10s 2400s "$HBF_PYTHON" boundary.py --workers 2 --target dense
timeout -k 10s 2400s "$HBF_PYTHON" boundary.py --workers 2 --target compress --context 128
timeout -k 5s 120s "$HBF_PYTHON" summarize.py
timeout -k 5s 120s "$HBF_PYTHON" verify_bundle.py
```

用带 matplotlib 的 Python 执行 plot.py 后生成 PDF 与 PNG。报告生成脚本位于性能目录上级，使用同级寿命、冲突目录的汇总 CSV。

## 核对口径

- 初次回放日志中的 TPOT 保留当时的通信索引。复核时按 FP16 元素数重计，最后的 performance.csv、slo-knees.csv 和顶层 JSON 使用校正后的通信项。
- 记录实际介质页和读放大。量化仅在完整 dense 工作量一致时给出 BF16 等效带宽。选择性读保留同样的 BF16 容量，读入一部分 KV。
- 剩余容量使用包含布局空洞及对齐的保守地址上界。报告的全节点 token/s 为固定 batch 的稳态吞吐。
- 论文配置和本地设备不相同。数值报告使用本地配置，论文用于实验控制、指标和机制上的交叉对照。
