"""Validate complete HBFSim points, write the Fig. 3 comparison and plot it."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RATES = (384, 512, 768, 1024)
SLO = 100
GIB = 2**30
PAGE = 4096


def read_json(path):
    return json.loads(path.read_text())


def point(directory):
    doc = read_json(directory / "experiment.json")
    result = doc["result"]
    stats = read_json(directory / "statistics.json")
    geometry = stats["geometry"]
    assert geometry["stacks"] == 4 and geometry["speed_grade"] == 2
    assert geometry["channels_per_stack"] == 16 and geometry["dies_per_channel"] == 1
    assert geometry["planes_per_die"] == 64 and geometry["page_bytes"] == PAGE
    assert geometry["blocks_per_plane"] == 512 and geometry["pages_per_block"] == 256
    assert stats["total_write_pages"] == 0
    layers = list(csv.DictReader((directory / "layers.csv").open()))
    assert {int(row["layer"]) for row in layers} == set(range(80))
    assert sum(int(row["read_pages"]) for row in layers) == doc["hbf_read_pages"]
    device_ns = sum(float(row["hbfsim_ns"]) for row in layers)
    assert isclose(device_ns, result["hbf_read_est_ns"], abs_tol=1)
    assert isclose(device_ns + result["gpu_ns"], result["tpot_hbf_est_ns"], abs_tol=1)
    assert doc["aic"]["aic_commit"] and doc["hbm_required_gb"] <= 90
    batch = doc["system"]["batch"]
    core_bw = doc["device"]["aggregate_gb_s"]
    return {
        "case": directory.name, "core_gb_s_per_stack": core_bw, "batch": batch,
        "requested_recent_fraction": doc["requested_recent_fraction"],
        "tpot_ms": result["tpot_hbf_est_ns"] / 1e6,
        "hbf_ms": device_ns / 1e6,
        "gpu_hbm_ms": result["gpu_ns"] / 1e6, "tokens_per_s": result["tokens_per_s_hbf"],
        "actual_read_gb_s_per_stack": doc["hbf_read_pages"] * PAGE / device_ns / 4,
        "hbf_read_pages": doc["hbf_read_pages"],
        "kv_read_pages": doc["kv_read_pages"], "weight_read_pages": doc["weight_read_pages"],
        "hbm_required_gb": doc["hbm_required_gb"],
        "hbf_logical_gib": doc["hbf_usable_pages"] * PAGE / GIB,
        "hbf_data_gib": doc["hbf_resident_pages"] * PAGE / GIB,
        "hbf_unallocated_gib": (doc["hbf_usable_pages"] - doc["hbf_high_page"]) * PAGE / GIB,
        "hbf_unallocated_pct": 100 * (doc["hbf_usable_pages"] - doc["hbf_high_page"]) / doc["hbf_usable_pages"],
    }, doc


def write_csv(name, rows):
    with (ROOT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    dense = [point(directory) for directory in ROOT.glob("dense-*") if directory.is_dir()]
    dense.sort(key=lambda entry: (entry[0]["core_gb_s_per_stack"], entry[0]["batch"]))
    sparse = [point(directory) for directory in ROOT.glob("recent*") if directory.is_dir()]
    sparse.sort(key=lambda entry: -entry[0]["requested_recent_fraction"])
    bounds = {(int(row["nand_gb_s_per_stack"]), int(row["batch"])): row
              for row in csv.DictReader((ROOT / "dense-lower-bounds.csv").open())}
    paired, formatted = [], []
    for rate in RATES:
        tested = [row for row, _ in dense if row["core_gb_s_per_stack"] == rate]
        assert len(tested) >= 2
        under = max((row for row in tested if row["tpot_ms"] <= SLO), key=lambda row: row["batch"])
        over = next(row for row in tested if row["batch"] == under["batch"] + 1)
        assert over["tpot_ms"] > SLO
        for row in tested:
            bound = bounds[rate, row["batch"]]
            assert row["hbf_ms"] >= float(bound["hbf_lower_ms"])
            assert isclose(row["gpu_hbm_ms"], float(bound["gpu_and_hbm_ms"]), abs_tol=1e-6)
        assert all(
            row["hbm_fit"] == "False" or float(row["tpot_lower_ms"]) > SLO
            for (bw, n), row in bounds.items() if bw == rate and n > over["batch"]
        ), rate
        paired.append((under, over))
        formatted.append({
            "nand_gb_s_per_stack": rate,
            "max_batch_within_100ms": under["batch"],
            "max_batch_tpot_ms": under["tpot_ms"],
            "next_batch": over["batch"],
            "next_batch_tpot_ms": over["tpot_ms"],
            "actual_read_gb_s_per_stack": under["actual_read_gb_s_per_stack"],
            "tokens_per_s": under["tokens_per_s"],
            "hbf_unallocated_gib_at_max_batch": under["hbf_unallocated_gib"],
            "hbf_unallocated_pct_at_max_batch": under["hbf_unallocated_pct"],
            "hbf_unallocated_gib_at_next_batch": over["hbf_unallocated_gib"],
        })
    base = min((over for _, over in paired), key=lambda row: row["tpot_ms"])
    assert len(sparse) == 2
    mitigations = []
    for row in [base, *(row for row, _ in sparse)]:
        for field in ("batch", "core_gb_s_per_stack", "weight_read_pages", "hbf_unallocated_gib", "hbf_data_gib"):
            assert row[field] == base[field], field
        mitigations.append(row | {
            "kv_pages_saved": base["kv_read_pages"] - row["kv_read_pages"],
            "kv_pages_saved_pct": 100 * (1 - row["kv_read_pages"] / base["kv_read_pages"]),
            "tpot_saved_ms": base["tpot_ms"] - row["tpot_ms"],
        })
    confs = ({k: v for line in (ROOT / row["case"] / "hbfsim.cfg").read_text().splitlines()
              if "=" in line for k, v in [line.split("=", 1)] if k != "hbf-channel-bw"}
             for row, _ in [*dense, *sparse])
    first = next(confs)
    assert all(config == first for config in confs)
    for item in formatted:
        print(item)
    for item in mitigations:
        print(item)
    write_csv("dense-points.csv", [row for row, _ in dense])
    write_csv("slo-knees.csv", formatted)
    write_csv("kv-mitigation.csv", mitigations)
    return paired, mitigations


def plot(paired, mitigation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    blue, warm, gray = "#28698b", "#a94d2f", "#384152"
    for i, (under, over) in enumerate(paired):
        a, b = under["tpot_ms"], over["tpot_ms"]
        left.plot([i, i], [a, b], color="#b7c0c7", linewidth=2, zorder=1)
        left.scatter(i, a, c=blue, s=47, zorder=3)
        left.scatter(i, b, c=warm, s=47, zorder=3)
        left.annotate(f"B={under['batch']}", (i, a), xytext=(0, -15),
                      textcoords="offset points", ha="center", color=blue, fontsize=9)
        left.annotate(f"B={over['batch']}", (i, b), xytext=(0, 7),
                      textcoords="offset points", ha="center", color=warm, fontsize=9)
    left.set(xticks=list(range(len(RATES))), xticklabels=RATES, ylim=(88, 116), xlim=(-0.4, 3.4),
             xlabel="NAND read bandwidth cap per stack (GB/s)", ylabel="TPOT (ms)",
             title="Dense decode at the 100 ms batch boundary")
    xs = range(len(mitigation))
    hbf = [r["hbf_ms"] for r in mitigation]
    gpu = [r["gpu_hbm_ms"] for r in mitigation]
    right.bar(xs, gpu, width=0.55, color="#86a5ba", label="GPU + HBM")
    right.bar(xs, hbf, bottom=gpu, width=0.55, color=blue, label="HBF read")
    for i, row in enumerate(mitigation):
        right.text(i, row["tpot_ms"] + 2.2, f"{row['tpot_ms']:.2f}", color=gray,
                   ha="center", fontsize=9)
    right.set(xticks=list(xs), xticklabels=[f"{r['kv_pages_saved_pct']:.0f}%" for r in mitigation],
              ylim=(0, 130), xlabel="Fewer physical KV pages read", ylabel="TPOT (ms)",
              title=f"KV read reduction at batch {mitigation[0]['batch']}")
    right.legend(loc="upper right", frameon=False, ncols=2, fontsize=8)
    for axis in (left, right):
        axis.axhline(SLO, color=warm, linestyle="--", linewidth=1)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.16, zorder=0)
    fig.suptitle("Llama 3.1 70B  ·  32K context  ·  4 HBM + 4 HBF  ·  HBFSim + AIC", fontsize=12)
    fig.savefig(ROOT / "fig3-mechanism.png", dpi=180)
    fig.savefig(ROOT / "fig3-mechanism.pdf")


if __name__ == "__main__":
    plot(*summarize())
