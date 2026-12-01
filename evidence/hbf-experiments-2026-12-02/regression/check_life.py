"""Compare new endurance metrics against the archived CSV by case identity."""
import argparse
import csv
import math
from pathlib import Path
import subprocess


def load_reference():
    path = "evidence/hbf-experiments-2026-12-01/kv-study-endurance/endurance-all.csv"
    ref = f"origin/tmp/hbf-experiments-2026-12-01:{path}"
    text = subprocess.check_output(["git", "show", ref], text=True)
    return list(csv.DictReader(text.splitlines()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = load_reference()
    new = {}
    for path in sorted(args.run.glob("*/summary.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                new[path.parent.name, row["format"], float(row["arrival_scale"])] = row
    differences = []
    results = []
    for old in reference:
        identity = old["case"], old["format"], float(old["arrival_scale"])
        curr = new[identity]
        for horizon in (3, 5):
            for base, metric in (("mean", "avg_pec_per_day"), ("hottest", "max_pec_per_day")):
                curr[f"pec_{base}_after_{horizon}y"] = str(float(curr[metric]) * horizon * 365)
        results.append({key: curr.get(key, old["case"] if key == "case" else "") for key in old})
        for key in old.keys() - {"case"}:
            before, after = old[key], curr.get(key, "")
            if before == after:
                continue
            try:
                a, b = float(before), float(after)
                if math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) or math.isnan(a) and math.isnan(b):
                    continue
            except ValueError:
                pass
            differences.append(dict(zip(("case", "format", "arrival_scale"), identity))
                               | {"metric": key, "old": before, "new": after})
    assert len(new) == len(reference) == 28
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows, columns in [
        ("endurance-all.csv", results, list(reference[0])),
        ("endurance-differences.csv", differences, ["case", "format", "arrival_scale", "metric", "old", "new"]),
    ]:
        with (args.output / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(reference)} cases, {len(differences)} differing cells")


if __name__ == "__main__":
    main()
