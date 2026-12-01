"""Run measured integer SLO boundaries, using only mathematical exclusions for untested higher batches."""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time

from performance import WORK, calibrated_tpot_ms, case_name


def scan(rate, ctx, fmt, lower_rows, planned):
    possible = [int(r["batch"]) for r in lower_rows if float(r["tpot_lower_ms"]) <= 100.0]
    upper = max(possible, default=0)

    def measure(batch):
        name = case_name(rate, ctx, batch, fmt)
        case = WORK / name
        output = case / "experiment.json"
        # Fixed-batch points are being run by another bounded queue.
        if name in planned and not output.exists():
            deadline = time.monotonic() + 1700
            while not output.exists() and time.monotonic() < deadline:
                time.sleep(5)
        if not output.exists():
            if case.exists():
                raise RuntimeError(f"Incomplete existing output {case}")
            with (WORK / f"{name}.log").open("w") as log:
                subprocess.run(["bash", str(WORK / "replay.sh"), str(rate), str(ctx), str(batch), fmt],
                               cwd=WORK, stdout=log, stderr=subprocess.STDOUT, timeout=925, check=True)
        return calibrated_tpot_ms(json.loads(output.read_text()))

    for batch in range(upper, 0, -1):
        if batch not in possible:
            continue
        tpot = measure(batch)
        if tpot <= 100.0:
            next_tpot = measure(batch + 1)
            assert next_tpot > 100.0
            print(f"max {ctx}K {rate} GB/s {fmt} B={batch} TPOT={tpot:.3f}ms B+1={next_tpot:.3f}ms", flush=True)
            return
    print(f"no feasible batch {ctx}K {rate} GB/s {fmt}, B1={measure(1):.3f}ms", flush=True)


def run(workers, target, context):
    with (WORK / "slo-lower-bounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    planned = set()
    for line in (WORK / "anchors.tsv").read_text().splitlines():
        rate, ctx, batch, fmt, *options = line.split()
        if not options:
            planned.add(case_name(int(rate), int(ctx), int(batch), fmt))
    groups = []
    for (ctx, rate, fmt), values in groupby(rows, lambda x: (x["context_k"], x["nand_gb_s"], x["format"])):
        if (context is None or int(ctx) == context) and ((target == "dense") == (fmt == "bf16")):
            groups.append((int(rate), int(ctx), fmt, list(values), planned))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(scan, *group) for group in groups]
        for future in futures:
            future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--target", choices=("dense", "compress"), required=True)
    parser.add_argument("--context", type=int, choices=(64, 128))
    args = parser.parse_args()
    run(args.workers, args.target, args.context)
