"""Bracket each 100 ms TPOT threshold with pilot and full event replays."""
import argparse
import csv
import json

from performance import WORK, case_name, run

MODES = ("serial-staged", "prefetch1-staged", "serial-stream")


def boundary(measure, mode):
    def fits(row):
        return row["hbm_fit_by_mode"][mode]["hbf_fits_hbm"] and row["tpot_band_ms"][mode] <= 100

    def bracket(probe, low, high):
        while high - low > 1:
            middle = (low + high) // 2
            if fits(probe(middle)):
                low = middle
            else:
                high = middle
        return low

    high = 1
    while fits(measure(high, True)):
        high *= 2
    pilot = bracket(lambda batch: measure(batch, True), 0, high)
    candidate = pilot
    while candidate and not fits(measure(candidate, False)):
        candidate -= 1
    while fits(measure(candidate + 1, False)):
        candidate += 1
    return pilot, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("context", type=int)
    parser.add_argument("format")
    parser.add_argument("--submit", choices=("refill", "fence"), default="refill")
    args = parser.parse_args()
    suffix = "-fence" if args.submit == "fence" else ""

    def measure(batch, pilot):
        name = case_name(args.rate, args.context, batch, args.format, pilot=pilot) + suffix
        path = WORK / name / "experiment.json"
        if not path.exists():
            run(args.rate, args.context, batch, args.format, pilot=pilot, submit=args.submit)
        return json.loads(path.read_text())

    records = []
    for mode in MODES:
        pilot, batch = boundary(measure, mode)
        record = {"mode": mode, "pilot_batch": pilot, "batch": batch}
        nxt = measure(batch + 1, False)
        record.update(next_ms=nxt["tpot_band_ms"][mode], next_hbm_fits=nxt["hbm_fit_by_mode"][mode]["hbf_fits_hbm"])
        if batch:
            p, full = measure(batch, True), measure(batch, False)
            record.update(tpot_ms=full["tpot_band_ms"][mode], pilot_ms_at_batch=p["tpot_band_ms"][mode],
                          hbf_used_pct=100 * full["hbf_high_page"] / full["hbf_usable_pages"],
                          hbf_used_gib=full["hbf_high_page"] * full["device"]["page_bytes"] / 2**30)
        records.append(record)
    out = WORK / f"boundary-{args.context}k-{args.rate}-{args.format}{suffix}.csv"
    with out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in records for key in row)))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
