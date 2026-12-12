"""Consolidate endurance runs and render figures from saved simulator output."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
FORMATS = ("bf16", "fp8", "int4", "int2")
COLORS = ("#2d4c65", "#16846f", "#ce753f", "#76529d")
CASES = ("main", "day-bf16", "day-fp8", "day-int4", "day-int2", "sparse", "prefix", "lower-x",
         "no-wear-level", "pressure-reserved", "toolagent")
FIELDS = (
    "format", "arrival_scale", "observation_s", "requests_total", "tokens_total",
    "host_tb_per_day", "host_tb_per_arrival_day", "input_tokens_total", "token_bytes", "kv_padded_bytes_per_token", "peak_running", "peak_queued",
    "peak_resident_gib", "host_tb", "nand_tb", "host_mb_per_output_token", "nand_mb_per_output_token",
    "kv_write_gb_s", "program_gb_s", "prefill_gb_s", "decode_gb_s", "refresh_rd_gb_s",
    "weight_refresh_gb_s", "compaction_gb_s", "padding_gb_s", "refresh_events_rd", "compaction_events",
    "wa", "erase_wa", "avg_pec_per_day", "pe_p95_day", "pe_p99_day", "max_pec_per_day",
    "years_mean_pe@1e+05", "years_hottest_pe@1e+04", "years_hottest_pe@1e+05",
    "years_hottest_pe@1e+06", "years_uniform_volume@1e+05", "stack_pec_max_over_min",
)
def number(row, col):
    return float(row[col])


def named_row(data, group, label, rate=1):
    return next(row for row in data if row["case"] == group and row["format"] == label
                and number(row, "arrival_scale") == rate)


def write_summary(data):
    output_fields = ("case", *FIELDS, "pec_mean_after_3y", "pec_hottest_after_3y",
                     "pec_mean_after_5y", "pec_hottest_after_5y")
    with (BASE / "endurance-all.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_fields, extrasaction="ignore")
        writer.writeheader()
        for row in data:
            row.update(
                pec_mean_after_3y=number(row, "avg_pec_per_day") * 3 * 365,
                pec_hottest_after_3y=number(row, "max_pec_per_day") * 3 * 365,
                pec_mean_after_5y=number(row, "avg_pec_per_day") * 5 * 365,
                pec_hottest_after_5y=number(row, "max_pec_per_day") * 5 * 365,
            )
            writer.writerow(row)


def plot(data):
    fig, axs = plt.subplots(1, 3, figsize=(14.1, 4.4), layout="constrained")
    rates = (1, 2, 4)
    x = np.arange(len(rates))

    ax = axs[0]
    for i, (label, color) in enumerate(zip(FORMATS, COLORS)):
        rows = [named_row(data, "main", label, rate) for rate in rates]
        ax.bar(x + (i - (len(FORMATS) - 1) / 2) * .23, [row["pec_hottest_after_3y"] / 1e3 for row in rows],
               width=.21, color=color, label=label.upper())
    ax.axhline(100, color="#666", lw=1.2, ls="--", label="100k P/E")
    ax.set_xticks(x, ["1×", "2×", "4×"])
    ax.set_xlabel("Arrival-rate multiplier")
    ax.set_ylabel("Projected hottest block P/E (thousands)")
    ax.set_title("A   Three years at each load")
    ax.legend(frameon=False, ncol=2, loc="upper left")

    ax = axs[1]
    y = np.arange(len(FORMATS))
    components = (
        ("prefill_gb_s", "Prefill KV", "#2d4c65"), ("decode_gb_s", "Decode KV", "#4893bb"),
        ("weight_refresh_gb_s", "Weight refresh", "#bf7734"), ("padding_gb_s", "Alignment padding", "#75a398"),
    )
    rows = [named_row(data, "main", label) for label in FORMATS]
    bottom = np.zeros(len(rows))
    for col, desc, color in components:
        val = np.array([number(row, col) * number(row, "observation_s") / 1000 for row in rows])
        ax.bar(y, val, bottom=bottom, label=desc, color=color, width=.58)
        bottom += val
    for i, total in enumerate(bottom):
        ax.annotate(f"{total:.2f}", xy=(i, total + .12), ha="center", fontsize=9)
    ax.set_ylim(0, max(bottom) * 1.32)
    ax.set_xticks(y, [label.upper() for label in FORMATS])
    ax.set_ylabel("Physical programming per GPU (TB)")
    ax.set_title("B   Same 12,031 requests at 1×")
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    ax = axs[2]
    for label, color in zip(FORMATS, COLORS):
        folder = BASE / f"day-{label}" / f"{label}-1x"
        if not (folder / "timeseries.csv").exists():
            return
        with (folder / "timeseries.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        t = [number(row, "t_s") / 3600 for row in rows]
        avg = [number(row, "avg_pec") for row in rows]
        peak = [number(row, "max_pec") for row in rows]
        ax.plot(t, avg, color=color, label=label.upper(), lw=1.8)
        ax.plot(t, peak, color=color, ls="--", alpha=.85, lw=1.4)
    ax.set_xlabel("Simulated time (hours)")
    ax.set_ylabel("Accumulated P/E cycles")
    ax.set_title("C   Mean and hottest-block wear")
    ax.legend(frameon=False)
    ax.text(.03, .91, "Solid mean · dashed hottest", transform=ax.transAxes, fontsize=9)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ddd", lw=.6)
        ax.set_axisbelow(True)
    fig.suptitle("Llama 3.1 405B TP8 · Mooncake conversation · four HBF stacks per GPU", x=.5)
    for extension in ("pdf", "png"):
        fig.savefig(BASE / f"endurance.{extension}", dpi=210)


def main():
    data = []
    for case in CASES:
        path = BASE / case / "summary.csv"
        if not path.exists():
            continue
        with path.open() as stream:
            data.extend(dict(case=case, **row) for row in csv.DictReader(stream))
    write_summary(data)
    plot(data)


if __name__ == "__main__":
    main()
