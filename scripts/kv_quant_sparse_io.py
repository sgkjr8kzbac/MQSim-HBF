"""Read cost of 4-bit KV combined with page-level sparse reads (rounds backend).

Usage:
    python3 scripts/kv_quant_sparse_io.py --output OUT_DIR [--model llama-3.1-8b] [--contexts 32768,131072]

Reproduces docs/research/hbf-kv-survey-review.md sections 3.1 and 3.3 (one request,
``striped_contiguous``). Cases S0-S7 select 10% of the tokens; E1-E3 compare operating points with
the same number of data page senses. The centroid summary is a meta tensor read whole every step:
16 B per token for one BF16 key per 16 tokens, 4 B per token for one key per 64 tokens. int4
tensors carry no quantization parameters (per-group scales would add about 25%).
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
    return json.dumps([dict(name=n, bits=b, dims=d, **({"role": r} if r else {})) for n, b, d, r in items])


BF16 = [("K", 16, 128, None), ("V", 16, 128, None)]
INT4 = [("K", 4, 128, None), ("V", 4, 128, None)]
CENT16 = ("K_cent", 16, 8, "meta")       # 16 B per token
CENT4 = ("K_cent", 16, 2, "meta")        # 4 B per token
CASES = [
    ("S0", "bf16 dense", tensors(*BF16), "dense", 16, None),
    ("S1", "int4 dense", tensors(*INT4), "dense", 16, None),
    ("S2", "bf16, 16-token unit, centroid 16 B", tensors(*BF16, CENT16), "uniform_tokens", 16, 0.1),
    ("S3", "int4, 64-token unit, centroid 4 B", tensors(*INT4, CENT4), "uniform_tokens", 64, 0.1),
    ("S4", "int4, 16-token unit, centroid 16 B", tensors(*INT4, CENT16), "uniform_tokens", 16, 0.1),
    ("S5", "int4, 64-token unit, centroid 16 B", tensors(*INT4, CENT16), "uniform_tokens", 64, 0.1),
    ("S6", "bf16, 16-token unit, no summary", tensors(*BF16), "uniform_tokens", 16, 0.1),
    ("S7", "int4, 64-token unit, no summary", tensors(*INT4), "uniform_tokens", 64, 0.1),
    ("E1", "equal senses: bf16, 16-token pages, 10%", tensors(*BF16, CENT16), "uniform_tokens", 16, 0.1),
    ("E2", "equal senses: int4, 64-token pages, 40%", tensors(*INT4, CENT4), "uniform_tokens", 64, 0.4),
    ("E3", "int4, 64-token pages, 10%", tensors(*INT4, CENT4), "uniform_tokens", 64, 0.1),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="llama-3.1-8b")
    parser.add_argument("--contexts", default="32768,131072")
    args = parser.parse_args(argv)
    for ctx in (int(x) for x in args.contexts.split(",")):
        print(f"\n{args.model}, context {ctx}, one request")
        print("case | scheme | pages | summary share | rounds | read ms | TPOT ms")
        for case, label, spec, mode, unit, frac in CASES:
            out = os.path.join(args.output, f"{ctx}_{case}")
            argv_case = [sys.executable, "-m", "hbf", "run", "--analysis-only", "--model", args.model,
                         "--context", str(ctx), "--layout", "striped_contiguous", "--tensors", spec,
                         "--mode", mode, "--output", out]
            if frac is not None:
                argv_case += ["--fraction", str(frac), "--select-tokens", str(unit)]
            result = subprocess.run(argv_case, cwd=REPO, capture_output=True, text=True)
            if result.returncode:
                sys.exit(f"case {case} failed:\n{result.stderr}")
            with open(os.path.join(out, "analysis_steps.csv")) as stream:
                analysis = next(csv.DictReader(stream))
            with open(os.path.join(out, "system_steps.csv")) as stream:
                system = next(csv.DictReader(stream))
            with open(os.path.join(out, "meta.json")) as stream:
                meta = json.load(stream)
            layers, heads = meta["shape"]["layers"], meta["shape"]["kv_heads"]
            summary = sum(layers * heads * -(-ctx // (4096 * 8 // (t["bits"] * t["dims"])))
                          for t in meta["tensors"] if t.get("role") == "meta")
            pages = int(analysis["pages"])
            print(f"{case} | {label} | {pages} | {summary / pages:.1%} | {analysis['rounds']} | "
                  f"{float(system['hbf_read_est_ns']) / 1e6:.2f} | {float(system['tpot_hbf_est_ns']) / 1e6:.2f}")


if __name__ == "__main__":
    main()
