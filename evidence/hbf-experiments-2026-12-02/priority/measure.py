"""Search 100 ms boundaries with four-layer HBFSim probes, and confirm selected cases."""
import argparse
import json
import math
from pathlib import Path
import sys

PERFORMANCE = Path(__file__).resolve().parent.parent / "kv-study-405b/performance"
sys.path.insert(0, str(PERFORMANCE))
import performance as perf

MODES = ("serial-staged", "prefetch1-staged", "serial-stream")


def probe(rate, context, batch, fmt, keep=1.0, *, pilot=True):
    path = perf.WORK / perf.case_name(rate, context, batch, fmt, keep, pilot) / "experiment.json"
    if not path.exists():
        perf.run(rate, context, batch, fmt, keep, pilot=pilot, priority_metrics=True)
    return perf.read_experiment(path, perf.load("ocp-16x64", stacks=4))


def hbm_limit(context, fmt):
    kv = perf.parse_format(perf.FORMATS[fmt], perf.MODEL.head_dim, perf.MODEL.q_heads)
    bytes_per_request = (sum(spec.token_bytes for spec in kv.tensors)
                         * perf.MODEL.layers * perf.MODEL.kv_heads * context * 1024)
    return math.floor((180e9 - perf.MODEL.weights_bytes) / bytes_per_request)


def search(rate, context, fmt, keep, full, baseline):
    key = f"{context}k-{rate}-{fmt}-{keep:g}"
    factor = {"bf16": 1.0, "fp8": .5, "int4": .266}[fmt]
    estimate = [max(1, round(b * 128 / context / factor)) for b in {
        384: (6, 12, 8), 512: (7, 15, 12), 768: (10, 21, 20), 1024: (12, 23, 27)
    }[rate]]
    if keep != 1:
        estimate = [b * 2 for b in estimate]
    observed = {}

    def measure(batch):
        if batch not in observed:
            observed[batch] = probe(rate, context, batch, fmt, keep)
        return observed[batch]

    boundaries = {}
    for mode, guess in zip(MODES, estimate):
        def fits(batch):
            row = measure(batch)
            return (row["tpot_band_ms"][mode] <= 100
                    and row["hbm_fit_by_mode"][mode]["hbf_fits_hbm"])

        if fmt == "bf16" and keep == 1:
            while guess > 0 and not fits(guess):
                guess -= 1
            while fits(guess + 1):
                guess += 1
        else:
            low, high = (guess, guess + 1) if fits(guess) else (0, guess)
            while fits(high):
                low, high = high, high + max(1, high // 4)
            while high - low > 1:
                midpoint = (low + high) // 2
                if fits(midpoint):
                    low = midpoint
                else:
                    high = midpoint
            guess = low
        boundaries[mode] = {"batch": guess, "point": measure(guess)["case"] if guess else None,
                            "next": measure(guess + 1)["case"]}
        print(key, mode, boundaries[mode], flush=True)
        (perf.WORK / f"boundary-{key}.json").write_text(json.dumps(boundaries, indent=2) + "\n")

    if baseline:
        probe(rate, context, hbm_limit(context, fmt), fmt)
        if fmt == "bf16" and context == 128:
            probe(rate, context, 8, fmt)
    if full:
        for batch in sorted({row["batch"] for row in boundaries.values()} - {0}):
            probe(rate, context, batch, fmt, keep, pilot=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=int)
    parser.add_argument("context", type=int)
    parser.add_argument("format", choices=perf.FORMATS)
    parser.add_argument("--keep", type=float, default=1.0)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    search(args.rate, args.context, args.format, args.keep, args.full, args.baseline)
