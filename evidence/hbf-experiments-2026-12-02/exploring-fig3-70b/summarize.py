"""Collect Fig. 3 comparisons, measured SLO corners and backend samples."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


MODES = ("serial-staged", "prefetch1-staged", "serial-stream")
OLD = "origin/tmp/hbf-experiments-2026-12-01"
PREFIX = "evidence/hbf-experiments-2026-12-01/exploring-fig3-70b.kCTIDW"


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    old_paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", OLD, PREFIX],
                                        text=True).splitlines()
    old_cases = {Path(path).parent.name: path for path in old_paths
                 if path.endswith("/experiment.json") and "pilot" not in path}
    rows = []
    for path in sorted(args.run.glob("*/experiment.json")):
        if path.parent.name.startswith("pilot"):
            continue
        x = json.loads(path.read_text())
        case = x["case"]
        row = {"case": case, "rate": x["device"]["aggregate_gb_s"], "batch": x["system"]["batch"]}
        if case in old_cases:
            ref = json.loads(subprocess.check_output(["git", "show", f"{OLD}:{old_cases[case]}"]))
            row["old_serial_staged_ms"] = ref["result"]["tpot_hbf_est_ns"] / 1e6
            row["old_read_ms"] = ref["result"]["hbf_read_est_ns"] / 1e6
        row.update(x["tpot_band_ms"])
        row.update(read_ms=x["result"]["hbf_read_est_ns"] / 1e6,
                   pages=x["hbf_read_pages"], free_gib=(x["hbf_usable_pages"] - x["hbf_high_page"])
                   * x["device"]["page_bytes"] / 2**30)
        row.update({f"{k}_fits": v["hbf_fits_hbm"] for k, v in x["hbm_fit_by_mode"].items()})
        rows.append(row)
        dst = args.output / case
        dst.mkdir()
        for name in ("experiment.json", "hbfsim.cfg", "layers.csv"):
            (dst / name).write_text((path.parent / name).read_text())
    table(args.output / "cases.csv", rows)
    boundaries = [row for path in sorted(args.run.glob("boundary-*.csv"))
                  for row in csv.DictReader(path.read_text().splitlines())]
    if args.partial:
        assert 0 < len(boundaries) <= 12
    else:
        assert len(boundaries) == 12
    table(args.output / "boundaries.csv", boundaries)
    backend = args.run / "backend-comparison"
    if backend.is_dir():
        for name in ("comparison.csv", "full-layer.csv"):
            if (backend / name).exists():
                (args.output / name).write_text((backend / name).read_text())


if __name__ == "__main__":
    main()
