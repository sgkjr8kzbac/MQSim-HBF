"""Verify published timing and page records independently from the graph/report code."""
import csv
import hashlib
import json
import math
from pathlib import Path

from performance import WORK, communication


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def normalize_communication(path, exp):
    calibrated = communication(exp["batch"])
    if exp.get("tp_nccl_count_unit") == "half-elements":
        assert math.isclose(exp["tp_communication_ms"], calibrated, abs_tol=1e-10)
        return
    exp["pre_audit_tp_communication_ms"] = exp["tp_communication_ms"]
    exp["tp_communication_ms"] = calibrated
    exp["tp_nccl_count_unit"] = "half-elements"
    exp["tpot_ms"] = exp["result"]["tpot_hbf_est_ns"] / 1e6 + calibrated
    exp["tokens_per_s"] = exp["batch"] * 1000 / exp["tpot_ms"]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(exp, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def verify():
    summary = csv_rows(WORK / "performance.csv")
    knees = csv_rows(WORK / "slo-knees.csv")
    total_media_pages = 0
    for row in summary:
        directory = WORK / row["raw_dir"]
        path = directory / "experiment.json"
        exp = json.loads(path.read_text())
        stats = json.loads((directory / "statistics.json").read_text())
        layers = csv_rows(directory / "layers.csv")
        batches = csv_rows(directory / "batches.csv")
        assert len(layers) == exp["model"]["layers"] == 126
        assert {int(layer["layer"]) for layer in layers} == set(range(126))
        assert all(int(batch["read_pages"]) <= exp["device"]["batch_pages"] for batch in batches)
        assert all(batch["read_pages"] == batch["media_page_reads"] and int(batch["write_pages"]) == 0
                   for batch in batches)
        pages = sum(int(x["read_pages"]) for x in batches)
        assert pages == sum(int(x["read_pages"]) for x in layers) == int(row["hbf_read_pages"])
        assert pages == stats["total_read_pages"] == stats["total_media_page_reads"]
        assert stats["total_read_buffer_hits"] == stats["total_page_programs"] == stats["total_block_erases"] == 0
        assert stats["cls_counts"] == {"kv": int(row["kv_read_pages"]), "weight": int(row["weight_read_pages"])}
        hbf_ms = sum(float(x["hbfsim_ns"]) for x in batches) / 1e6
        assert abs(hbf_ms - float(row["hbf_ms"])) < 1e-6
        assert math.isclose(pages * 4096 / (4 * hbf_ms * 1e6), float(row["nand_media_gb_s_per_stack"]))
        assert exp["hbm_capacity_with_staging"]["hbm_fits"]
        normalize_communication(path, exp)
        assert math.isclose(float(row["tpot_ms"]), exp["tpot_ms"], abs_tol=1e-8)
        total_media_pages += pages

    dense = [r for r in knees if r["format"] == "bf16"]
    quant = [r for r in knees if r["format"] != "bf16" and r["context_k"] == "128"]
    assert len(dense) == 8 and len(quant) == 2
    for line in dense + quant:
        assert line["verified_upper"] == "True" and not line["higher_unverified"]
        assert float(line["max_tpot_ms"]) <= 100 < float(line["next_tpot_ms"])
    labels = {(r["context_k"], r["nand_gb_s_per_stack"], r["batch"], r["format"], r["recent_fraction"]) for r in summary}
    for ctx, batch in ((64, 16), (128, 8)):
        assert all((str(ctx), str(rate), str(batch), "bf16", "1.0") in labels for rate in (384,512,768,1024))
    node = [r for r in summary if r["context_k"] == "128" and r["batch"] == "16"]
    assert len(node) == 7
    w = {r["weight_read_pages"] for r in node}
    assert len(w) == 1
    for rate in ("384","1024"):
        points = {r["format"]: int(r["kv_read_pages"]) for r in node
                  if r["nand_gb_s_per_stack"] == rate and r["recent_fraction"] == "1.0"}
        assert points["bf16"] == points["fp8"] * 2 and 3.7 < points["bf16"] / points["int4"] < 3.8
    print(f"{len(summary)} complete 126-layer runs; {total_media_pages:,} exact HBFSim media pages; "
          f"{len(dense) + len(quant)} confirmed integer SLO knees.")

    paths = [WORK / "performance.csv", WORK / "slo-knees.csv", WORK / "slo-lower-bounds.csv",
             WORK.parent.parent / "kv-study-endurance/endurance-all.csv",
             WORK.parent.parent / "kv-study-conflicts/results-read-full/summary.csv",
             WORK.parent.parent / "kv-study-conflicts/results-write/summary.csv",
             WORK.parent.parent / "kv-study-conflicts/results-append/summary.csv"]
    payload = []
    for path in paths:
        with path.open("rb") as f:
            payload.append(hashlib.file_digest(f, "sha256").hexdigest() + "  " + str(path))
    (WORK.parent / "data.sha256").write_text("\n".join(payload) + "\n")


if __name__ == "__main__":
    verify()
