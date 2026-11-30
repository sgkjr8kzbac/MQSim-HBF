"""Multiple descriptions as multiple page layouts, on real K/V/q (output of scripts/kv_capture.py).

Usage:
    python3 scripts/kv_layout_copies.py kv.npz [--sink 256] [--recent 512] [--budget 0.1]

Every copy holds all cold tokens in 16-token pages, grouped differently:
    position     pages by token position
    position+8   pages by position, shifted by half a page (the page-boundary analogue of two
                 staggered quantizers)
    key-packed   pages by key similarity within 1,024-token write windows
With several copies the selector may read pages from any copy; a lazy greedy picks the page that
covers the most not-yet-covered mass (true mass for the oracle, centroid estimate otherwise). Every
extra copy costs one more copy of capacity and writes, and one more K-centroid summary scan
(cold / 256 senses per KV head). The single-copy rows with a raised budget give that scan to data
pages instead (cold / 512 extra K+V page pairs per extra copy), so rows can be compared at equal
total senses. Recall = share of the cold attention mass covered.
"""
from __future__ import annotations

import argparse
import heapq
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_selection_study import bisect_order, softmax  # noqa: E402

COMBOS = (("position",), ("key-packed",), ("position", "position+8"), ("position", "key-packed"),
          ("position", "position+8", "key-packed"))


def greedy_cover(pages, gain, budget, true_tok, cold):
    covered = np.zeros(cold, bool)
    heap = [(-gain(i, covered), i) for i in range(len(pages))]
    heapq.heapify(heap)
    taken = 0
    while taken < budget and heap:
        _, i = heapq.heappop(heap)
        now = gain(i, covered)
        if heap and now < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-now, i))
            continue
        covered[pages[i]] = True
        taken += 1
    return true_tok[covered].sum()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("--sink", type=int, default=256)
    parser.add_argument("--recent", type=int, default=512)
    parser.add_argument("--budget", type=float, default=0.1, help="share of cold pages selected")
    parser.add_argument("--window", type=int, default=1024)
    args = parser.parse_args(argv)

    z = np.load(args.input)
    K, Qd = z["K"], z["Qd"].astype(np.float64)
    layers, heads, n_ctx, d = K.shape
    group, steps = Qd.shape[1] // heads, Qd.shape[2]
    lo, hi, n = args.sink, n_ctx - args.recent, 16
    cold = hi - lo
    if cold % (2 * n):
        raise SystemExit("cold tokens must be a multiple of 32")
    scale = 1 / np.sqrt(d)
    budget = round(args.budget * cold / n)
    res, hot = {}, []
    for l in range(layers):
        for h in range(heads):
            kall = K[l, h].astype(np.float64)
            k = kall[lo:hi]
            qg = Qd[l, h * group:(h + 1) * group]
            p = softmax((qg @ kall.T) * scale).mean(0)
            hot.append(1 - p[:, lo:hi].sum(-1).mean())
            mu = kall.mean(0)
            full = cold - cold % args.window
            packed = np.concatenate([w0 + bisect_order(k[w0:w0 + args.window] - mu, n)
                                     for w0 in range(0, full, args.window)] + [np.arange(full, cold)])
            ends = np.concatenate([np.arange(n // 2), np.arange(cold - n // 2, cold)])
            layouts = {"position": np.arange(cold).reshape(-1, n),
                       "position+8": np.concatenate([np.arange(n // 2, cold - n // 2).reshape(-1, n), ends[None]]),
                       "key-packed": packed.reshape(-1, n)}
            est = {name: softmax((qg @ k[pg].mean(1).T) * scale).mean(0) for name, pg in layouts.items()}
            for m in range(steps):
                true_tok = p[m, lo:hi] / p[m, lo:hi].sum()
                for combo in COMBOS:
                    pages = [pg for c in combo for pg in layouts[c]]
                    per_tok = np.concatenate([est[c][m] for c in combo]) / n
                    gains = {"oracle": lambda i, cov: true_tok[pages[i]][~cov[pages[i]]].sum(),
                             "centroid": lambda i, cov: per_tok[i] * (~cov[pages[i]]).sum()}
                    for kind, gain in gains.items():
                        for extra in ((0, 1, 2) if len(combo) == 1 else (0,)):
                            got = greedy_cover(pages, gain, budget + round(extra * cold / 512), true_tok, cold)
                            res.setdefault((kind, combo, extra), []).append(got)
    print(f"{z['title']}, context {n_ctx}: hot-zone share of attention mass {np.mean(hot):.3f}; "
          f"16-token pages, {args.budget:.0%} of cold pages")
    for kind in ("centroid", "oracle"):
        for combo in COMBOS:
            for extra in ((0, 1, 2) if len(combo) == 1 else (0,)):
                note = f"  (budget + summary scan of {extra} more copy)" if extra else ""
                print(f"  {kind:8s} {' + '.join(combo):40s} {np.mean(res[(kind, combo, extra)]):.3f}{note}")


if __name__ == "__main__":
    main()
