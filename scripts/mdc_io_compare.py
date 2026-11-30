"""Compare the HBF read cost of single- and two-level KV storage schemes (rounds backend).

Usage:
    python3 scripts/mdc_io_compare.py --output OUT_DIR [--model llama-3.1-8b] [--context 131072]
        [--fraction 0.05] [--batch 1] [--cases A,B,C]

Runs ``hbf run --analysis-only`` once per scheme and prints stored bytes, pages read, rounds,
balance loss, read time and TPOT. Only the I/O side is modelled: accuracy is not. The schemes
are described in docs/research/multiple-description.md section 5:

    A  dense BF16 K/V (baseline)
    B  sparse BF16: selected 16-token blocks only, no selection metadata (ideal selector)
    B2 Quest: sparse BF16 plus page summaries read whole every step (6.25% of K/V)
    C  Loki rank 32: a 32-dim K description read for every token, the rest for selected tokens;
       same I/O as reading one of 4 rotated K channel groups
    D  4-bit full-dim K label read for every token, plus a full BF16 K/V copy (stored 1.125x)
    E  int8 K/V stored as two 4-bit bit-planes: high planes for every token, low planes for
       selected tokens (layered precision, ReadKV-like)
    F  int4 K/V read densely (stored = read)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tensors(*items):
    return json.dumps([{"name": name, "bits": bits, "dims": dims} for name, bits, dims in items])


def cases(head_dim):
    d = head_dim
    sparse = ["--mode", "uniform_tokens", "--select-tokens", "16"]
    return {
        "A": ("dense bf16", ["--mode", "dense"]),
        "B": ("sparse bf16, ideal selector", sparse),
        "B2": ("quest summaries + sparse", ["--format", "quest"] + sparse),
        "C": ("loki r32 (= 1 of 4 rotated groups)", ["--format", "loki:rank=32"] + sparse),
        "D": ("4-bit K label + full bf16 K/V",
              ["--tensors", tensors(("K_lab", 4, d), ("K", 16, d), ("V", 16, d)),
               "--full-tensors", "K_lab"] + sparse),
        "E": ("int8 as 2 bit-planes, high all",
              ["--tensors", tensors(("K_hi", 4, d), ("V_hi", 4, d), ("K_lo", 4, d), ("V_lo", 4, d)),
               "--full-tensors", "K_hi,V_hi"] + sparse),
        "F": ("int4 dense", ["--tensors", tensors(("K", 4, d), ("V", 4, d)), "--mode", "dense"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="directory for one run directory per case")
    parser.add_argument("--model", default="llama-3.1-8b")
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--fraction", default="0.05", help="share of 16-token blocks selected (sparse cases)")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--head-dim", type=int, default=128, help="must match the model (default 128)")
    parser.add_argument("--cases", default="A,B,B2,C,D,E,F")
    args = parser.parse_args(argv)

    table = cases(args.head_dim)
    chosen = [name.strip() for name in args.cases.split(",") if name.strip()]
    unknown = sorted(set(chosen) - set(table))
    if unknown:
        parser.error(f"unknown cases {unknown}; choose from {sorted(table)}")
    base = [sys.executable, "-m", "hbf", "run", "--analysis-only", "--model", args.model,
            "--context", str(args.context), "--layout", "striped_contiguous", "--batch", str(args.batch)]
    rows = []
    dense_pages = None
    for name in chosen:
        label, extra = table[name]
        out = os.path.join(args.output, name)
        argv_case = base + extra + ["--output", out]
        if "--mode" in extra and extra[extra.index("--mode") + 1] != "dense":
            argv_case += ["--fraction", args.fraction]
        result = subprocess.run(argv_case, cwd=REPO, capture_output=True, text=True)
        if result.returncode:
            sys.exit(f"case {name} failed:\n{result.stderr}")
        with open(os.path.join(out, "analysis_steps.csv")) as stream:
            analysis = next(csv.DictReader(stream))
        with open(os.path.join(out, "system_steps.csv")) as stream:
            system = next(csv.DictReader(stream))
        with open(os.path.join(out, "meta.json")) as stream:
            specs = json.load(stream)["tensors"]
        stored = sum(spec["bits"] * spec["dims"] / 8 for spec in specs if spec["tier"] == "hbf")
        pages = int(analysis["pages"])
        if name == "A":
            dense_pages = pages
        rows.append((name, label, stored / (2 * args.head_dim * 2), pages, int(analysis["rounds"]),
                     float(analysis["balance_loss"]), float(analysis["t_imbalance_ns"]) / 1e6,
                     float(system["hbf_read_est_ns"]) / 1e6, float(system["tpot_hbf_est_ns"]) / 1e6))

    print(f"model={args.model} context={args.context} fraction={args.fraction} batch={args.batch}")
    header = ("case", "scheme", "stored/bf16", "pages", "pages/dense", "rounds", "balance_loss",
              "imbalance_ms", "read_ms", "tpot_ms")
    print(" | ".join(header))
    for name, label, stored, pages, rounds, loss, imbalance, read, tpot in rows:
        share = f"{pages / dense_pages:.3f}" if dense_pages else "-"
        print(f"{name} | {label} | {stored:.3f} | {pages} | {share} | {rounds} | {loss:.2f} | "
              f"{imbalance:.2f} | {read:.2f} | {tpot:.2f}")


if __name__ == "__main__":
    main()
