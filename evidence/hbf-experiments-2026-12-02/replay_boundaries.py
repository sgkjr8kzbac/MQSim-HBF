"""Recheck 405B TP8 at 128K on 8+4 independent links, at both sides of the 100 ms limit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "revised"))
from supplement_packaging import PkgSpec, probe_pkg

BOUNDARIES = {"serial-staged": 15, "prefetch1-staged": 26, "serial-stream": 35}


def probe(task):
    batch, rate, pilot, scratch = task
    spec = PkgSpec("cascade 8+4", "cascade", 8, 4, 0, rate_gb_s=rate)
    if batch == 1:
        spec = PkgSpec("split 4+4", "replace", 4, 4, 36, context_k=1, rate_gb_s=rate)
    return probe_pkg(spec, batch, scratch, pilot=pilot)


def rows(points):
    baseline = next(p for p in points if p["batch"] == 9 and p["rate_gb_s"] == 1024)
    if not baseline["baseline_fits"] or baseline["aic_fallbacks"]:
        raise ValueError("Unusable 8-HBM reference")
    reference_tps = 9000 / baseline["all_hbm8_ms"]
    for p in points:
        for mode, tpot in p["tpot_band_ms"].items():
            fit = p["hbm_fit_by_mode"][mode]
            tps = 1000 * p["batch"] / tpot
            yield dict(
                case=p["case"], mode=mode, layers_sampled=4 if p["pilot"] else 126,
                context_k=p["context_k"], batch=p["batch"], hbm_stacks=p["hbm_stacks"],
                hbf_stacks=p["hbf_stacks"], rate_gb_s=p["rate_gb_s"],
                measured_gb_s_stack=p["actual_hbf_gb_s_stack"], weight_hbf_layers=p["weight_hbf_layers"],
                tpot_ms=tpot, node_tok_s=tps, hbm_required_gb=fit["hbm_required_gb"],
                hbm_fits=fit["hbf_fits_hbm"], feasible_at_100ms=fit["hbf_fits_hbm"] and tpot <= 100,
                hbf_wait_pct=100*p["hbf_wait_ms_by_mode"][mode]/tpot,
                resident_span_gib=p["occupied_gib"], pct_of_nominal=100*p["occupied_gib"]/2048,
                pct_of_usable=p["occupied_pct"], aic_fallbacks=" | ".join(p["aic_fallbacks"]),
                stock_8hbm_b9_ms=baseline["all_hbm8_ms"] if p["context_k"] == 128 else "",
                vs_stock_b9_pct=100*(tps/reference_tps - 1) if p["context_k"] == 128 else "",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--full", action="store_true", help="also replay all layers at the six adjacent points")
    args = parser.parse_args()
    jobs = [(b, 1024, True, args.scratch) for b in (1, 9, 15, 16, 21, 26, 27, 35, 36, 43)]
    jobs.append((9, 512, True, args.scratch))
    if args.full:
        jobs.extend((b, 1024, False, args.scratch) for lo in BOUNDARIES.values() for b in (lo, lo+1))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(rows(list(pool.map(probe, jobs))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        if row["batch"] in (BOUNDARIES[row["mode"]], BOUNDARIES[row["mode"]] + 1):
            print(row["mode"], row["layers_sampled"], row["batch"], row["tpot_ms"], row["feasible_at_100ms"])


if __name__ == "__main__":
    main()
