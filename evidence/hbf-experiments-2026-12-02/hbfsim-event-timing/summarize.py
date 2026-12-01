"""Check the original 70B fence and summarize three UCIe grades."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    old = "origin/tmp/hbf-experiments-2026-12-01"
    prefix = "evidence/hbf-experiments-2026-12-01/hbfsim-event-timing.jRAZJE"
    text = subprocess.check_output(["git", "show", f"{old}:{prefix}/70b-grade-summary.csv"], text=True)
    reference = {int(r["grade"]): r for r in csv.DictReader(text.splitlines())}
    args.output.mkdir(parents=True)
    rows = []
    for path in sorted(args.run.glob("dense-*/experiment.json")):
        if "-16x4-g1-" in path.parent.name:
            continue
        x = json.loads(path.read_text())
        grade = x["speed_grade"]
        old_row = reference[grade]
        result = x["result"]
        pages = x["hbf_read_pages"]
        assert (x["kv_read_pages"], x["weight_read_pages"]) == (int(old_row["kv_pages"]), int(old_row["weight_pages"]))
        dev_ns = result["hbf_read_est_ns"]
        new = x["tpot_band_ms"]
        rows.append({"grade": grade, "UCIe_GB_s_per_stack": old_row["ucie_gb_s_per_stack"],
                     "submit": x["submit"],
                     "read_GB_s_per_stack": pages * x["device"]["page_bytes"] / x["device"]["stacks"] / dev_ns,
                     "HBF_ms": dev_ns / 1e6, "old_HBF_ms": float(old_row["hbfsim_ms"]),
                     "old_serial_staged_ms": float(old_row["tpot_ms"]), **new,
                     "prefetch1_hbm_fits": x["hbm_fit_by_mode"]["prefetch1-staged"]["hbf_fits_hbm"],
                     "prefetch1_hbm_staging_gb": x["hbm_fit_by_mode"]["prefetch1-staged"]["hbm_staging_gb"]})
        shutil.copyfile(path, args.output / f"grade{grade}-{x['submit']}.json")
    assert len(rows) == 6
    rows.sort(key=lambda r: (r["grade"], r["submit"]))
    with (args.output / "comparison.csv").open("x", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    for key, name in (("batch-diagnostic", "batch-summary"), ("geometry-op-audit", "config-summary")):
        data = (args.run / key / f"{name}.csv").read_text()
        (args.output / f"{name}.csv").write_text(data)


if __name__ == "__main__":
    main()
