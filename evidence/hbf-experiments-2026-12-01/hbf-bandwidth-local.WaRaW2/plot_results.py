import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
with (root / "bandwidth" / "summary.csv").open(newline="") as stream:
    sweep = list(csv.DictReader(stream))
with (root / "mitigation" / "summary.csv").open(newline="") as stream:
    mitigation = list(csv.DictReader(stream))

assert len(sweep) == 36 and all(row["status"] == "ok" for row in sweep)
assert len(mitigation) == 4 and all(row["status"] == "ok" for row in mitigation)
styles = {256: ("#A44336", "o"), 512: ("#287C77", "s"), 1024: ("#315D9D", "^")}
metrics = [
    ("est_ns", 1e6, "HBF read time (ms)"),
    ("tpot_hbf_est_ns", 1e6, "TPOT (ms)"),
    ("tokens_per_s_hbf", 1, "Decode throughput (tok/s)"),
]
batches = [4, 8, 16, 32]
fig, panels = plt.subplots(3, 3, figsize=(11, 9), sharex=True, layout="constrained")
fig.suptitle("B200 with 4 HBM + 4 HBF | Llama 3.1 8B, dense BF16", fontsize=15)
for col, context in enumerate((8192, 32768, 131072)):
    panels[0, col].set_title(f"{context // 1024}K context", fontweight="bold")
    for i, (key, conversion, label) in enumerate(metrics):
        ax = panels[i, col]
        for bandwidth, (color, marker) in styles.items():
            group = sorted(
                (row for row in sweep if int(row["kv.context"]) == context
                 and int(row["device.aggregate_gb_s"]) == bandwidth),
                key=lambda row: int(row["placement.batch"]),
            )
            assert [int(row["placement.batch"]) for row in group] == batches
            ax.plot(batches, [float(row[key]) / conversion for row in group],
                    marker=marker, color=color, label=f"{bandwidth} GB/s per HBF stack")
        if i == 1:
            for slo, style in ((50, "--"), (100, ":")):
                ax.axhline(slo, color="#6B7280", linewidth=1, linestyle=style)
                if col == 2:
                    ax.annotate(f"{slo} ms SLO", xy=(0.99, slo),
                                xycoords=("axes fraction", "data"),
                                ha="right", va="bottom", fontsize=7, color="#555B67")
        if col == 0:
            ax.set_ylabel(label)
        if i == 2:
            ax.set_xlabel("GPU batch")
        ax.set_xticks(batches)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
panels[0, 0].legend(loc="upper left", fontsize=7)
fig.savefig(root / "bandwidth-sweep.png", dpi=175)
fig.savefig(root / "bandwidth-sweep.pdf")
plt.close(fig)

labels = ["Dense BF16", "Dense INT4", "Sparse BF16", "Sparse INT4"]
styles_m = ["#A44336", "#315D9D", "#287C77", "#4E6D43"]
fig, panels = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
fig.suptitle("KV traffic mitigation | Batch 4, 128K context, 256 GB/s per HBF stack", fontsize=13)
for (ax, key, fmt, title) in (
    (panels[0], "pages", "{:.2f} M", "HBF pages per stack"),
    (panels[1], "tpot_hbf_est_ns", "{:.1f} ms", "TPOT"),
):
    values = [float(row[key]) / 1e6 for row in mitigation]
    bars = ax.bar(labels, values, color=styles_m)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3, fontsize=9)
    if key == "tpot_hbf_est_ns":
        ax.axhline(50, color="#6B7280", linewidth=1, linestyle="--", label="50 ms SLO")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel("ms")
    else:
        ax.set_ylabel("Million pages")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.22)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "kv-mitigation.png", dpi=175)
fig.savefig(root / "kv-mitigation.pdf")
