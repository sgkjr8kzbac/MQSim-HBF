"""Check full 405B replays against the original sliding-window reference."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


OLD = "origin/tmp/hbf-experiments-2026-12-01"
REFERENCE = "evidence/hbf-experiments-2026-12-01/kv-study-405b/sliding-read/comparison.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference_csv = subprocess.check_output(["git", "show", f"{OLD}:{REFERENCE}"], text=True)
    reference = {int(row["nand_gb_s_per_stack"]): row
                 for row in csv.DictReader(reference_csv.splitlines())}
    results = []
    errors = []
    for submit, rates in (("refill", reference), ("fence", [1024])):
        for rate in rates:
            suffix = "-fence" if submit == "fence" else ""
            path = args.runs / f"128k-{rate}-b8-bf16{suffix}" / "experiment.json"
            x = json.loads(path.read_text())
            assert not x["pilot"] and x["submit"] == submit and x["hbf_read_pages"] == 23519232
            device_ms = x["device_ms_for_replayed_layers"]
            bw = x["hbf_read_pages"] * x["device"]["page_bytes"] / (device_ms * 1e6 * x["device"]["stacks"])
            band = x["tpot_band_ms"]
            observed = {"gb_s_per_stack": bw, "hbf_ms": device_ms, "tpot_ms": band["serial-staged"]}
            for key, value in observed.items():
                target = float(reference[rate][f"{submit}_{key}"])
                errors.append((rate, submit, key, abs(value / target - 1)))
            if submit == "refill" and rate == 1024:
                for mode, target in {"prefetch1-staged": 58.48, "serial-stream": 55.68}.items():
                    errors.append((rate, submit, mode, abs(band[mode] / target - 1)))
            results.append({"GB/s cap": rate, "submit": submit, "GB/s/stack": bw, "HBF ms": device_ms,
                            **band, "wall_s": x["wall_s"]})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "reproduction.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    with (args.output / "errors.csv").open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("rate", "submit", "metric", "relative_error"))
        writer.writerows(errors)
    for rate, submit, key, relative in errors:
        tolerance = 0.002 if key in ("prefetch1-staged", "serial-stream") else 0.0001
        assert relative < tolerance, (rate, submit, key, relative, tolerance)


if __name__ == "__main__":
    main()
