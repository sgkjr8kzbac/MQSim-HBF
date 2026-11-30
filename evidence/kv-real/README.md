# KV 压缩与选读探索的原始输出（11-30）

对应 [docs/research/hbf-kv-survey-review.md](../../docs/research/hbf-kv-survey-review.md) 和 [docs/research/multiple-description.md](../../docs/research/multiple-description.md)。只放在研究分支 `research/hbf-kv` 上，不合进 master。

## rounds 后端（Llama-3.1-8B，一个请求）

| 文件 | 生成命令 | 对应章节 |
|---|---|---|
| `quant_sparse_io.txt` | `python3 scripts/kv_quant_sparse_io.py --output DIR` | 评估 3.1、3.3 |
| `mdc_io_compare.txt` | `python3 scripts/mdc_io_compare.py --output DIR` | 多描述笔记第 5 节 |

## 真实张量（Qwen2.5-1.5B，PG-19）

张量由 `scripts/kv_capture.py` 抓取：

| 文件后缀 | 上下文 | 书 | 解码 NLL | 生成命令 |
|---|---:|---|---:|---|
| `_8192` | 8,192 | *Reminiscences of Pioneer Days in St. Paul* | 3.03 | `--context 8192` |
| `_32768` | 32,768 | *On the Portraits of English Authors on Gardening* | 2.41 | `--context 32768` |

两次都用 `--book 0`。每次取 16 个解码 query，预填 query 每 32 个位置取一个。张量文件分别约 0.5 GB 和 2 GB，没有入库，重跑 `scripts/kv_capture.py` 可以重建，CPU 上分别约 1 分钟和 22 分钟。

| 文件 | 生成命令 | 对应章节 |
|---|---|---|
| `selection_*.txt` | `python3 scripts/kv_selection_study.py kv.npz --paging` | 评估 3.2、3.4 |
| `layout_copies_*.txt` | `python3 scripts/kv_layout_copies.py kv.npz` | 评估 3.5 |
| `packing_*.txt` | `python3 scripts/kv_packing_compare.py kv.npz` | 评估 3.6 |
| `summary_*.txt` | `python3 scripts/kv_summary_compare.py kv.npz` | 评估 3.7 |

抓取与分析需要 torch、transformers、numpy、pyarrow，不在模拟器的依赖里。
