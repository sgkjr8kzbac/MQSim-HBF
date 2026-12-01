"""Plot final HBFSim event results from the self-checking CSV aggregations."""
import csv

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from performance import SUBBATCH, WORK


def load_rows(name):
    with (WORK / name).open(newline="") as src:
        return list(csv.DictReader(src))


def select(rows, ctx, rate, batch, fmt, recent=1.0):
    return next(r for r in rows if int(r["context_k"]) == ctx and int(r["nand_gb_s_per_stack"]) == rate and
                int(r["batch"]) == batch and r["format"] == fmt and float(r["recent_fraction"]) == recent and
                int(r["subbatch_pages"]) == SUBBATCH)


def plot():
    perf = load_rows("performance.csv")
    knees = load_rows("slo-knees.csv")
    rates = (384, 512, 768, 1024)
    set_blue, set_green, set_orange, set_purple = "#24567e", "#227d6a", "#ba6532", "#725282"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.26, "axes.axisbelow": True, "figure.dpi": 140,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6))
    fig.suptitle("Llama 3.1 405B TP8   |   4 HBM + 4 HBF per GPU", x=.07, y=.983, ha="left",
                 fontsize=20, fontweight="bold")
    fig.text(.07, .927, "126-layer HBFSim decode replays · fixed 512 GiB/stack · B200 AIC GEMMs + NCCL",
             ha="left", color="#46576a", fontsize=11)
    ax = axes[0, 0]
    for ctx, batch, color, marker in ((64, 16, set_green, "s"), (128, 8, set_blue, "o")):
        points = [select(perf, ctx, r, batch, "bf16") for r in rates]
        ax.plot(rates, [float(r["tpot_ms"]) for r in points], lw=2, marker=marker, color=color,
                label=f"{ctx}K tokens · batch {batch}")
    ax.axhline(100, lw=1.1, ls="--", color="#526074", label="100 ms SLO")
    ax.set(xlabel="NAND limit per stack (GB/s)", ylabel="TPOT (ms)", title="Bandwidth sweep at fixed batch")
    ax.set_xticks(rates)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    for ctx, color, marker in ((64, set_green, "s"), (128, set_blue, "o")):
        points = sorted([r for r in knees if r["format"] == "bf16" and int(r["context_k"]) == ctx and
                         r["verified_upper"] == "True"], key=lambda r: int(r["nand_gb_s_per_stack"]))
        x = [int(r["nand_gb_s_per_stack"]) for r in points]
        y = [int(r["max_tested_pass_batch"]) for r in points]
        ax.plot(x, y, lw=2, marker=marker, color=color, label=f"{ctx}K tokens")
        for px, py, r in zip(x, y, points):
            ax.annotate(f'{float(r["hbf_unallocated_pct"]):.0f}% free', (px, py), xytext=(0, 8),
                        textcoords="offset points", ha="center", color=color, fontsize=8)
    ax.set(xlabel="NAND limit per stack (GB/s)", ylabel="Maximum decode batch", title="Batch size at 100 ms TPOT")
    ax.set_xticks(rates)
    ax.set_ylim(0, 23)
    ax.legend(frameon=False, loc="lower right")

    labels = ["BF16", "FP8", "Packed INT4", "Read 25%"]
    fmt_rows = [select(perf, 128, 1024, 16, fmt, keep) for fmt, keep in
                (("bf16", 1), ("fp8", 1), ("int4", 1), ("bf16", .25))]
    ax = axes[1, 0]
    time_groups = (("hbf_kv_ms", "HBF KV", set_blue), ("hbf_weight_ms", "HBF weights", "#a5bdce"),
                   ("gpu_hbm_ms", "GPU/HBM", set_green), ("tp_nccl_ms", "TP NCCL", "#c7bcab"))
    bottom = [0] * len(labels)
    for key, title, color in time_groups:
        height = [float(r[key]) for r in fmt_rows]
        ax.bar(labels, height, bottom=bottom, color=color, width=.63, label=title)
        bottom = [a + b for a, b in zip(bottom, height)]
    for i, top in enumerate(bottom):
        ax.text(i, top + 2, f"{top:.1f}", ha="center", color="#202a36")
    ax.axhline(100, lw=1.1, ls="--", color="#526074")
    ax.set(ylabel="TPOT (ms)", title="128K tokens · batch 16 · 1024 GB/s")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    ax.set_ylim(0, max(bottom) + 26)

    ax = axes[1, 1]
    physical = [float(r["kv_media_gb_s_per_stack"]) / 1e3 for r in fmt_rows[:3]]
    equivalent = [float(r["bf16_equivalent_kv_gb_s_per_stack"]) / 1e3 for r in fmt_rows[:3]]
    indic = range(3)
    ax.bar([i - .19 for i in indic], physical, .36, color=set_blue, label="Physical KV")
    ax.bar([i + .19 for i in indic], equivalent, .36, color=set_orange, label="BF16-equivalent KV")
    for i, val in enumerate(equivalent):
        ax.text(i + .19, val + .06, f"{val:.2f}", ha="center", fontsize=9, color="#333c46")
    ax.set_xticks(list(indic), labels[:3])
    ax.set(ylabel="KV bandwidth per stack (TB/s)", title="Physical and effective KV bandwidth")
    ax.set_ylim(0, max(equivalent) * 1.22)
    ax.legend(frameon=False, loc="upper left")

    for ax in axes.flat:
        ax.grid(axis="y")
    fig.subplots_adjust(left=.075, right=.975, top=.85, bottom=.09, hspace=.55, wspace=.28)
    fig.text(.075, .024, "NAND and physical bandwidth use decimal units. Sparse-read case retains BF16 storage and is excluded from the equivalent-bandwidth plot.",
             color="#46576a", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(WORK.parent / f"performance.{suffix}", bbox_inches="tight", pad_inches=.22)


if __name__ == "__main__":
    plot()
