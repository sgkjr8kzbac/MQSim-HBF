"""Plot the paired four-rate replay results."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "comparison.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
rates = [int(r["nand_gb_s_per_stack"]) for r in rows]
palette = {"fence": "#626d7b", "refill": "#206e80"}
fig, (left, right) = plt.subplots(1, 2, figsize=(11.7, 4.9), dpi=150)
fig.suptitle("Refill reads on completion at the same 8,192-page in-flight cap",
             y=.974, fontsize=16, weight="bold")
fig.text(.5, .894, "Llama 3.1 405B · 128K context · batch 8 · 4 HBF per GPU · all 126 layers",
         ha="center", color="#435164", fontsize=10)
for method, label in (("fence", "Drain all 8,192"), ("refill", "Refill after 1,024 completions")):
    style = dict(marker="o" if method == "fence" else "s", color=palette[method], lw=2)
    left.plot(rates, [float(r[method + "_gb_s_per_stack"]) for r in rows], label=label, **style)
    right.plot(rates, [float(r[method + "_tpot_ms"]) for r in rows], **style)
left.plot(rates, rates, color="#9b8170", lw=1.3, ls="--", label="Configured NAND ceiling", zorder=1)
right.axhline(100, color="#9b8170", lw=1.3, ls="--")
right.text(1024, 101, "100 ms target", ha="right", va="bottom", fontsize=8, color="#665448")
left.set(title="Device read bandwidth", ylabel="Delivered bandwidth per stack (GB/s)", ylim=(260, 1080))
right.set(title="Decode time per output token", ylabel="TPOT (ms)", ylim=(71, 135))
for ax in (left, right):
    ax.set(xticks=rates, xlabel="NAND bandwidth cap per stack (GB/s)")
    ax.grid(axis="y", alpha=.26)
    ax.spines[["top", "right"]].set_visible(False)
left.legend(frameon=False, loc="upper left", fontsize=8)
fig.subplots_adjust(left=.083, right=.982, bottom=.15, top=.80, wspace=.29)
for suffix in ("png", "pdf"):
    fig.savefig(root / f"sliding-window-comparison.{suffix}", bbox_inches="tight", pad_inches=.20)
