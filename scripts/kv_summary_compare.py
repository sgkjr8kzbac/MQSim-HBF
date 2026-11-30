"""Page summaries at equal bytes, on real K/V/q (output of scripts/kv_capture.py).

Usage:
    python3 scripts/kv_summary_compare.py kv.npz [--sink 256] [--recent 512] [--budget 0.1]

Selection runs over the cold tokens as in scripts/kv_selection_study.py: a summary estimates each
page's attention mass, the top pages by estimate are read, and recall is the share of the cold
attention mass inside them. Summaries (bytes per token and KV head; K only):

    centroid          one mean key per page (16-bit)
    sub-centroids     one mean key per s-token sub-block, page mass = sum over sub-blocks
    centroid + shared basis r
                      page centroid plus r coefficients per token on one PCA basis per head
                      (the basis is shared, so its bytes are not counted)
    LOCKS r           page centroid plus a page-local rank-r basis (SVD of the page's centered keys)
                      plus r coefficients per token; logits are reconstructed inside the page and
                      the page is scored by their log-sum-exp (16-bit, or basis and coefficients
                      in 8-bit with one scale per page, scales not counted)
    Quest             per-page min and max keys
    4-bit K           every key in 4 bits per channel
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_selection_study import page_sum, quant4_per_channel, recall, softmax  # noqa: E402


def q8(x, axes):
    scale = np.abs(x).max(axis=axes, keepdims=True) / 127 + 1e-12
    return np.round(x / scale) * scale


def summaries(n, d):
    """(name, bytes per token, kind, parameter) for n-token pages."""
    out = [("centroid", 2 * d / n, "centroid", None)]
    for s in (16, 8, 4):
        if s < n:
            out.append((f"sub-centroids of {s} tokens", 2 * d / s, "sub", s))
    for r in ((8, 24) if n == 16 else (6, 14, 30)):
        out.append((f"centroid + shared basis r={r}", 2 * d / n + 2 * r, "shared", r))
    for r in ((1, 2, 3) if n == 16 else (2, 4, 8, 10)):
        out.append((f"LOCKS r={r}, 16-bit", 2 * (d + d * r + n * r) / n, "locks16", r))
    for r in ((1, 2, 4, 6) if n == 16 else (4, 8, 16)):
        out.append((f"LOCKS r={r}, 8-bit basis", (2 * d + d * r + n * r) / n, "locks8", r))
    out.append(("Quest min/max", 4 * d / n, "quest", None))
    out.append(("4-bit K", d / 2, "int4", None))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("--sink", type=int, default=256)
    parser.add_argument("--recent", type=int, default=512)
    parser.add_argument("--budget", type=float, default=0.1)
    args = parser.parse_args(argv)

    z = np.load(args.input)
    K, Qd = z["K"], z["Qd"].astype(np.float64)
    layers, heads, n_ctx, d = K.shape
    group = Qd.shape[1] // heads
    lo, hi = args.sink, n_ctx - args.recent
    scale = 1 / np.sqrt(d)
    res, res_eq = {}, {}
    for l in range(layers):
        for h in range(heads):
            kall = K[l, h].astype(np.float64)
            k = kall[lo:hi]
            qg = Qd[l, h * group:(h + 1) * group]                      # [G, steps, d]
            p = softmax((qg @ kall.T) * scale)[..., lo:hi].mean(0)
            pn = p / p.sum(-1, keepdims=True)
            mu = kall.mean(0)
            basis = np.linalg.eigh(np.cov((kall - mu).T))[1][:, ::-1]
            k4 = quant4_per_channel(k - mu) + mu
            for n in (16, 64):
                true = page_sum(pn, n)
                b = max(1, round(args.budget * true.shape[-1]))
                kp = k.reshape(-1, n, d)
                cen = kp.mean(1)                                           # [P, d]
                resid = kp - cen[:, None]                                  # [P, n, d]
                _, _, vt = np.linalg.svd(resid, full_matrices=False)       # page-local bases
                q_cen = np.einsum("gmd,pd->gmp", qg, cen)                  # [G, steps, P]

                def tokens(logits):                                        # token logits [G, steps, T]
                    return page_sum(softmax(logits * scale).mean(0), n)

                for name, cost, kind, r in summaries(n, d):
                    if kind == "centroid":
                        est = softmax(q_cen * scale).mean(0)
                    elif kind == "sub":
                        sub = k.reshape(-1, r, d).mean(1)
                        est = page_sum(softmax((qg @ sub.T) * scale).mean(0), n // r)
                    elif kind == "shared":
                        br = basis[:, :r]
                        coef = np.einsum("pnd,dr->pnr", resid, br)
                        lg = q_cen[..., None] + np.einsum("gmr,pnr->gmpn", qg @ br, coef)
                        est = tokens(lg.reshape(*lg.shape[:2], -1))
                    elif kind in ("locks16", "locks8"):
                        vr = vt[:, :r]                                     # [P, r, d]
                        coef = np.einsum("pnd,prd->pnr", resid, vr)
                        if kind == "locks8":
                            vr, coef = q8(vr, (1, 2)), q8(coef, (1, 2))
                        lg = q_cen[..., None] + np.einsum("gmpr,pnr->gmpn", np.einsum("gmd,prd->gmpr", qg, vr), coef)
                        est = tokens(lg.reshape(*lg.shape[:2], -1))
                    elif kind == "quest":
                        ub = np.maximum(qg[..., None, :] * kp.min(1), qg[..., None, :] * kp.max(1)).sum(-1)
                        est = softmax(ub * scale).mean(0)
                    else:
                        est = tokens(qg @ k4.T)
                    res.setdefault((n, name, cost), []).append(recall(est, true, b).mean())
                    # equal HBF reads: the summary's extra bytes over the centroid come out of the data budget
                    data = 2 * d * (2 if n == 16 else 0.5)               # K+V bytes per token: BF16 or 4-bit
                    share = args.budget + (2 * d / n - cost) / data
                    eq = round(share * true.shape[-1])
                    if eq >= 1:
                        res_eq.setdefault((n, name, cost), []).append((share, recall(est, true, eq).mean()))
                res.setdefault((n, "exact page mass", float("inf")), []).append(recall(true, true, b).mean())
    print(f"{z['title']}, context {n_ctx}: {args.budget:.0%} of cold pages; recall (min over layer-heads)")
    for n in (16, 64):
        print(f"  {n}-token pages")
        rows = sorted(((cost, name, vals) for (size, name, cost), vals in res.items() if size == n))
        for cost, name, vals in rows:
            label = "—" if cost == float("inf") else f"{cost:5.1f} B"
            print(f"    {label:>8s}  {name:34s} {np.mean(vals):.3f}  ({np.min(vals):.3f})")
    print("\nSummaries read from HBF every step: same total bytes read as the centroid at the base budget "
          "(16-token pages hold BF16 K/V, 64-token pages hold 4-bit K/V)")
    for n in (16, 64):
        print(f"  {n}-token pages")
        for (size, name, cost), vals in sorted(res_eq.items(), key=lambda x: (x[0][0], x[0][2])):
            if size == n:
                share = vals[0][0]
                print(f"    {cost:5.1f} B  {name:34s} budget {share:6.1%}  recall {np.mean([v for _, v in vals]):.3f}")


if __name__ == "__main__":
    main()
