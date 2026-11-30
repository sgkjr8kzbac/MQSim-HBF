"""Write-time packing of tokens into pages, on real K/V/q (output of scripts/kv_capture.py).

Usage:
    python3 scripts/kv_packing_compare.py kv.npz [--sink 256] [--recent 512] [--window 1024] [--budget 0.1]

Within each write window (tokens still staged in HBM), tokens are grouped into 16- or 64-token
pages by balanced recursive bisection on one of these features:
    position              no reordering
    key                   the centered key
    query-weighted key    the key times Sq^{1/2} (Sq = second moment of the history queries)
    co-selection bitmap   SPLASH-style (emulated): for each history query, whether the token is in
                          the top 10% of the window; the bitmaps are reduced to 16 dims by PCA
    co-selection weights  log attention weights of the history queries, reduced to 16 dims
    key + co-selection    both, standardized and concatenated
History queries are the prefill queries in the ``--recent`` tokens after the window, i.e. the
queries that would see the window while it sits in the HBM hot zone. Evaluation uses the decode
queries at the end of the context. This emulates SPLASH's co-selection packing; it is not their
implementation (their history comes from real decode-time selections).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_selection_study import bisect_order, page_sum, recall, softmax  # noqa: E402

NAMES = ("position", "key", "query-weighted key", "co-selection bitmap", "co-selection weights",
         "key + co-selection")


def pca(x, r):
    y = x - x.mean(0)
    return y @ np.linalg.svd(y, full_matrices=False)[2][:r].T


def standardize(x):
    return (x - x.mean(0)) / (x.std(0).mean() + 1e-12)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("--sink", type=int, default=256)
    parser.add_argument("--recent", type=int, default=512)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--budget", type=float, default=0.1)
    args = parser.parse_args(argv)

    z = np.load(args.input)
    K, Qd, Qc = z["K"], z["Qd"].astype(np.float64), z["Qc"].astype(np.float64)
    layers, heads, n_ctx, d = K.shape
    group = Qd.shape[1] // heads
    qpos = np.arange(Qc.shape[2]) * (n_ctx // Qc.shape[2])
    lo, hi, win = args.sink, n_ctx - args.recent, args.window
    cold = hi - lo
    scale = 1 / np.sqrt(d)
    res = {}
    for l in range(layers):
        for h in range(heads):
            kall = K[l, h].astype(np.float64)
            k = kall[lo:hi]
            qg = Qd[l, h * group:(h + 1) * group]
            p = softmax((qg @ kall.T) * scale)[..., lo:hi].mean(0)
            pn = p / p.sum(-1, keepdims=True)
            qh = Qc[l, h * group:(h + 1) * group]
            mu = kall.mean(0)
            sq = qh.reshape(-1, d)
            sq = sq.T @ sq / len(sq) + 1e-6 * np.eye(d)
            w, u = np.linalg.eigh(sq)
            root = u @ np.diag(np.sqrt(np.maximum(w, 1e-9))) @ u.T
            full = cold - cold % win
            chunks = {name: [] for name in NAMES}
            for w0 in range(0, full, win):
                a0, a1 = lo + w0, lo + w0 + win
                hist = (qpos >= a1) & (qpos < a1 + args.recent)
                if not hist.any():
                    raise SystemExit("no history queries after a window; lower --cal-stride when capturing")
                qhist = qh[:, hist].reshape(-1, d)
                logits = (qhist @ kall.T) * scale
                pos = np.repeat(qpos[hist][None], group, 0).reshape(-1)
                logits[np.arange(n_ctx)[None, :] >= pos[:, None]] = -np.inf
                att = softmax(logits)[:, a0:a1]
                top = att >= np.quantile(att, 0.9, axis=1, keepdims=True)
                kw = k[w0:w0 + win] - mu
                feats = {"position": None, "key": kw, "query-weighted key": kw @ root,
                         "co-selection bitmap": pca(top.T.astype(float), 16),
                         "co-selection weights": pca(np.log(att.T + 1e-12), 16)}
                feats["key + co-selection"] = np.hstack([standardize(pca(kw, 16)),
                                                         standardize(feats["co-selection bitmap"])])
                for name, f in feats.items():
                    chunks[name].append((w0, f))
            for n in (16, 64):
                for name, parts in chunks.items():
                    perm = np.concatenate([w0 + (np.arange(win) if f is None else bisect_order(f, n))
                                           for w0, f in parts] + [np.arange(full, cold)])
                    true = page_sum(pn[:, perm], n)
                    b = max(1, round(args.budget * true.shape[-1]))
                    est = softmax((qg @ k[perm].reshape(-1, n, d).mean(1).T) * scale).mean(0)
                    res.setdefault((n, name, "oracle"), []).append(recall(true, true, b).mean())
                    res.setdefault((n, name, "centroid"), []).append(recall(est, true, b).mean())
    print(f"{z['title']}, context {n_ctx}: {win}-token write windows, history = prefill queries in the "
          f"{args.recent} tokens after each window; {args.budget:.0%} budget")
    for n in (16, 64):
        print(f"  {n} tokens per page                 oracle  centroid")
        for name in NAMES:
            print(f"    {name:28s} {np.mean(res[(n, name, 'oracle')]):.3f}   {np.mean(res[(n, name, 'centroid')]):.3f}")


if __name__ == "__main__":
    main()
