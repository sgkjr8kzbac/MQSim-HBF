"""Plot occupied HBF capacity versus TPOT budget for the 405B dense decode model."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

out = Path(__file__).resolve().parent
with (out / "batch-grid.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(10.2, 5.5), layout="constrained", dpi=160)
for rate, color in ((384, "#b65d32"), (512, "#725282"), (768, "#19826b"), (1024, "#1f5884")):
    pts = sorted((r for r in rows if int(r["nand_gb_s_per_stack"]) == rate), key=lambda r: float(r["tpot_ms"]))
    ax.plot([float(r["tpot_ms"]) / 1000 for r in pts], [float(r["hbf_used_pct"]) for r in pts],
            color=color, lw=2.3, label=f"{rate} GB/s per stack")
    known = [r for r in pts if r["full_replay_tpot_ms"]]
    ax.scatter([float(r["full_replay_tpot_ms"]) / 1000 for r in known], [float(r["hbf_used_pct"]) for r in known],
               color=color, s=15, zorder=3, linewidths=0.5, edgecolor="white")
ax.axvline(.1, lw=1, linestyle="--", color="#515966")
ax.text(.125, 98, "100 ms", color="#515966", fontsize=9, ha="left", va="top")
ax.set_title("HBF capacity occupied as the TPOT budget increases\n128K context · Llama 3.1 405B TP8 · BF16 KV · 4 HBF per GPU",
             loc="left", pad=16, fontsize=13, linespacing=1.55, weight="bold")
ax.set_xlabel("TPOT budget (seconds per output token)")
ax.set_ylabel("Allocated share of usable HBF per GPU")
ax.set_xlim(.05, 3.2)
ax.set_ylim(0, 102)
ax.set_xticks((.1, .3, .5, .75, 1, 1.5, 2, 2.5, 3))
ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.set_yticks((0, 10, 25, 50, 75, 90, 100))
ax.grid(axis="y", alpha=.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", title="NAND read cap", fontsize=9)
fig.text(.5, -.012, "Dots: full model HBFSim replays. Lines: from separately timed HBFSim sub-batches plus the B200 system model.",
         ha="center", fontsize=8, color="#515966")
for suffix in ("png", "pdf"):
    fig.savefig(out / f"capacity-vs-tpot.{suffix}", bbox_inches="tight", pad_inches=.13)
