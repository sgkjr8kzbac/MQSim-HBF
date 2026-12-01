# HBF 实验材料

- [实验总览](README.md) 汇总 70B 和 405B 的配置、读带宽、容量、补发与混合读写。
- [405B 性能报告](kv-study-405b/report.md) · [参数与复现](kv-study-405b/reproduce.md) · [论文对照](kv-study-405b/literature.md)
- [TPOT 和容量曲线](kv-study-405b/tpot-sweep/capacity-vs-tpot.pdf) · [完成补发对照](kv-study-405b/sliding-read/reproduce.md) · [混合读写](kv-study-405b/sliding-read/mixed/summary-1024.csv)
- [寿命报告](kv-study-endurance/report.md) · [KV 布局与读写冲突](kv-study-conflicts/report.md) · [70B 复刻](exploring-fig3-70b.kCTIDW/report.md)

各实验目录保存报告、曲线和可用的设备配置、模型参数、摘要、逐层或逐子批计时。完整页轨迹、块磨损转储、构建产物及依赖缓存由脚本在需要时生成。已上传的混合读写和完成补发代码位于实验目录。后端接入和回归测试随分支源码发布。

## 准备复现环境

在仓库根目录执行。运行 HBFSim 需要 C++ 构建环境，AIConfigurator 表和 Mooncake 输入由仓库脚本获取。图表脚本需要 Matplotlib。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e . matplotlib
bash scripts/hbfsim_build.sh
AIC_PYTHON="$VIRTUAL_ENV/bin/python" AIC_GPUS=b200_sxm bash scripts/aic_fetch.sh
bash scripts/download_mooncake.sh all
```

建议将实验复制到临时目录再回放，保留已发布的结果文件。以仓库根目录为工作目录运行使用 HBFSim 的 Python 脚本，并在从临时目录启动的脚本中设置 HBF_REPO。各实验的复现说明列出具体调用方式。 [HBFSim 构建脚本](../../scripts/hbfsim_build.sh) · [AIC 表下载与提取](../../scripts/aic_fetch.sh) · [Mooncake 输入下载](../../scripts/download_mooncake.sh)
