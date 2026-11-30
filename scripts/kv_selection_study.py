"""Page-level selection quality and bank balance on real K/V/q (output of scripts/kv_capture.py).

Usage:
    python3 scripts/kv_selection_study.py kv.npz [--sink 256] [--recent 512] [--paging]

The first ``--sink`` and last ``--recent`` tokens are the hot zone kept in HBM (as in SPLASH);
selection runs over the cold tokens between them. The target of one KV head is the mean attention
of its query heads (GQA). Recall = share of the cold attention mass inside the selected pages,
averaged over layers, KV heads and decode queries. Only selection is measured: quantization error
in the attention output is not. Sections (see docs/research/hbf-kv-survey-review.md):

    A  tokens per page (16/64/256) x summary (oracle page mass, page centroid, Quest min/max)
       x budget (share of cold tokens)
    B  equal-byte scoring sketches on 16-token pages at a 10% budget: centroid, PCA prefix,
       query-weighted PCA prefix, rotated channel groups (multiple descriptions), raw channels,
       1-bit signs, Quest, 4-bit K
    C  bank load (max / mean) of real and random selections, one copy or two copies (two choices)
    C' recall lost when a per-bank cap skips pages whose K or V bank is full
    D  (--paging) pages packed by key similarity within each write window versus by position
"""
from __future__ import annotations

import argparse

import numpy as np


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def hadamard(n, rng):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n) * rng.choice([-1.0, 1.0], size=n)[:, None]


def page_sum(p, n):
    return p.reshape(*p.shape[:-1], -1, n).sum(-1)


def recall(est, true, b):
    idx = np.argpartition(-est, b - 1, -1)[..., :b]
    return np.take_along_axis(true, idx, -1).sum(-1)


def quant4_per_channel(x):
    lo, hi = x.min(0), x.max(0)
    step = np.maximum(hi - lo, 1e-6) / 15
    return np.round((x - lo) / step) * step + lo


def bisect_order(x, leaf, iters=8):
    """Balanced recursive bisection along the top principal axis (power iteration)."""
    out = []
    stack = [np.arange(len(x))]
    while stack:
        ids = stack.pop()
        if len(ids) <= leaf:
            out.append(ids)
            continue
        y = x[ids] - x[ids].mean(0)
        v = y[np.argmax((y ** 2).sum(1))]
        for _ in range(iters):
            v = y.T @ (y @ v)
            v /= np.linalg.norm(v) + 1e-12
        order = ids[np.argsort(y @ v)]
        half = len(order) // 2
        stack += [order[half:], order[:half]]
    return np.concatenate(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("--sink", type=int, default=256)
    parser.add_argument("--recent", type=int, default=512)
    parser.add_argument("--budgets", default="0.05,0.1,0.2,0.4")
    parser.add_argument("--banks", default="16,64", help="bank counts for section C (scaled-down stacks)")
    parser.add_argument("--paging", action="store_true", help="also run section D (slower)")
    parser.add_argument("--window", type=int, default=1024, help="write window for section D")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    z = np.load(args.input)
    K, Qd, Qc = z["K"], z["Qd"].astype(np.float64), z["Qc"].astype(np.float64)
    layers, heads, n_ctx, d = K.shape
    group, steps = Qd.shape[1] // heads, Qd.shape[2]
    lo, hi = args.sink, n_ctx - args.recent
    cold = hi - lo
    if cold % 256:
        raise SystemExit(f"cold tokens ({cold}) must be a multiple of 256; adjust --sink/--recent")
    budgets = [float(x) for x in args.budgets.split(",")]
    rng = np.random.default_rng(args.seed)
    had = hadamard(d, rng)
    scale = 1 / np.sqrt(d)
    print(f"{z['title']}: {layers} layers, {heads} KV heads x {group} query heads, d {d}, context {n_ctx}, "
          f"{steps} decode queries, cold tokens [{lo}, {hi})")

    res_a, res_b, res_d, selections = {}, {}, {}, []
    pages16 = cold // 16
    b16 = round(0.1 * pages16)
    for l in range(layers):
        for h in range(heads):
            kall = K[l, h].astype(np.float64)
            k = kall[lo:hi]
            qg = Qd[l, h * group:(h + 1) * group]                       # [G, steps, d]
            qc = Qc[l, h * group:(h + 1) * group].reshape(-1, d)
            p = softmax((qg @ kall.T) * scale)[..., lo:hi].mean(0)       # [steps, cold]
            pn = p / p.sum(-1, keepdims=True)

            # A: tokens per page x summary x budget
            for n in (16, 64, 256):
                true = page_sum(pn, n)
                kp = k.reshape(-1, n, d)
                est_c = softmax((qg @ kp.mean(1).T) * scale).mean(0)
                kmin, kmax = kp.min(1), kp.max(1)
                ub = np.maximum(qg[..., None, :] * kmin, qg[..., None, :] * kmax).sum(-1) * scale
                est_q = softmax(ub).mean(0)
                for f in budgets:
                    b = max(1, round(f * true.shape[-1]))
                    for name, est in (("oracle", true), ("centroid", est_c), ("quest", est_q)):
                        res_a.setdefault((n, f, name), []).append(recall(est, true, b).mean())

            # B: equal-byte sketches on 16- and 64-token pages, 10% budget
            true16 = page_sum(pn, 16)
            mu = kall.mean(0)
            kc = k - mu

            def est_tokens(logits):                              # token-level estimated mass
                return softmax(logits).mean(0)

            cov = np.cov((kall - mu).T)
            basis = np.linalg.eigh(cov)[1][:, ::-1]
            sq = qc.T @ qc / len(qc) + 1e-6 * np.eye(d)
            w, u = np.linalg.eigh(sq)
            root = u @ np.diag(np.sqrt(np.maximum(w, 1e-9))) @ u.T
            inv_root = u @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ u.T
            qbasis = np.linalg.eigh(root @ cov @ root)[1][:, ::-1]
            order = np.argsort(-((qc ** 2).mean(0) * kall.var(0)))
            kr, qr = kc @ had, qg @ had
            sketches = {}
            for r, cost in ((8, 16), (32, 64)):
                sketches[f"PCA prefix r={r} ({cost} B)"] = est_tokens((qg @ basis[:, :r]) @ (kc @ basis[:, :r]).T * scale)
                sketches[f"query-weighted PCA r={r} ({cost} B)"] = est_tokens(
                    ((qg @ inv_root) @ qbasis[:, :r]) @ ((kc @ root) @ qbasis[:, :r]).T * scale)
                sketches[f"raw channels r={r} ({cost} B)"] = est_tokens(
                    (qg[..., order[:r]] @ kc[:, order[:r]].T) * scale)
                part = (qr[..., :r] @ kr[:, :r].T) * scale
                sketches[f"rotated 1 of {d // r} groups, scaled ({cost} B)"] = est_tokens(part * d / r)
                sketches[f"rotated 1 of {d // r} groups, unscaled ({cost} B)"] = est_tokens(part)
            norm = np.linalg.norm(kr, axis=1)
            sketches["1-bit signs + norm (18 B)"] = est_tokens(
                (qr @ np.sign(kr).T) * (norm / np.sqrt(d)) * np.sqrt(np.pi / 2) * scale)
            sketches["4-bit K per channel (64 B)"] = est_tokens((qg @ quant4_per_channel(kc).T) * scale)
            block16 = softmax((qg @ k.reshape(-1, 16, d).mean(1).T) * scale).mean(0)   # [steps, cold/16]
            for n in (16, 64):
                true = page_sum(pn, n)
                b = round(0.1 * true.shape[-1])
                kp = k.reshape(-1, n, d)
                ub = np.maximum(qg[..., None, :] * kp.min(1), qg[..., None, :] * kp.max(1)).sum(-1) * scale
                cands = {f"page centroid ({256 // n} B)": softmax((qg @ kp.mean(1).T) * scale).mean(0),
                         f"Quest min/max ({512 // n} B)": softmax(ub).mean(0)}
                if n > 16:
                    cands["centroids of 16-token blocks (16 B)"] = page_sum(block16, n // 16)
                cands.update({name: page_sum(est, n) for name, est in sketches.items()})
                cands["exact page mass"] = true
                for name, est in cands.items():
                    res_b.setdefault((n, name), []).append(recall(est, true, b).mean())
            selections.append((l, h, true16, block16))

            # D: key-packed pages within write windows
            if args.paging:
                full = cold - cold % args.window
                for n in (16, 64):
                    perm = np.concatenate([w0 + bisect_order(kc[w0:w0 + args.window], n)
                                           for w0 in range(0, full, args.window)] + [np.arange(full, cold)])
                    for name, idx in (("position", np.arange(cold)), ("key-packed", perm)):
                        true = page_sum(pn[:, idx], n)
                        b = max(1, round(0.1 * true.shape[-1]))
                        est = softmax((qg @ k[idx].reshape(-1, n, d).mean(1).T) * scale).mean(0)
                        res_d.setdefault((n, name, "oracle"), []).append(recall(true, true, b).mean())
                        res_d.setdefault((n, name, "centroid"), []).append(recall(est, true, b).mean())

    print("\nA. Cold-mass recall: tokens per page x summary x budget")
    print("  tok/page  budget  oracle  centroid  quest")
    for n in (16, 64, 256):
        for f in budgets:
            print(f"  {n:8d}  {f:6.0%}  " + "  ".join(f"{np.mean(res_a[(n, f, m)]):.3f}" for m in ("oracle", "centroid", "quest")))
    for n in (16, 64):
        print(f"\nB. Scoring sketches (bytes per token), {n}-token pages, 10% budget: recall (min over layer-heads)")
        for (size, name), vals in res_b.items():
            if size == n:
                print(f"  {name:44s} {np.mean(vals):.3f}  ({np.min(vals):.3f})")

    print("\nC. Bank load per layer (max / mean); K and V regions striped with SPLASH offsets")
    banks = [int(x) for x in args.banks.split(",")]
    for nb in banks:
        offsets = {(h, t): h * nb // (2 * heads) + t * nb // 2 for h in range(heads) for t in range(2)}
        stats = {}
        for l in range(layers):
            rows = [s for s in selections if s[0] == l]
            for m in range(steps):
                real = [((h, t), np.argsort(-est[m])[:b16]) for (_, h, _, est) in rows for t in range(2)]
                rand = [((h, t), rng.choice(pages16, b16, replace=False)) for h in range(heads) for t in range(2)]
                for name, regions in (("real", real), ("random", rand)):
                    for two in (False, True):
                        load = np.zeros(nb, int)
                        for region, pages in regions:
                            for pg in pages:
                                a = (offsets[region] + pg) % nb
                                if two:
                                    alt = (a + nb // 2 + 1) % nb
                                    a = a if load[a] <= load[alt] else alt
                                load[a] += 1
                        key = name + (" two copies" if two else " one copy")
                        stats.setdefault(key, []).append(load.max() / load.mean())
        print(f"  {nb:3d} banks, mean load {2 * heads * b16 / nb:5.1f}: " +
              ", ".join(f"{k} {np.mean(v):.2f}" for k, v in stats.items()))

    print("\nC'. Per-bank cap on the centroid selector: recall lost (mean, p95)")
    for nb in banks:
        offsets = {(h, t): h * nb // (2 * heads) + t * nb // 2 for h in range(heads) for t in range(2)}
        mean_load = 2 * heads * b16 / nb
        for factor in (1.0, 1.5, 2.0):
            cap = int(np.ceil(factor * mean_load))
            loss = []
            for l in range(layers):
                rows = [s for s in selections if s[0] == l]
                for m in range(steps):
                    load = np.zeros(nb, int)
                    ranks = {h: np.argsort(-est[m]) for (_, h, _, est) in rows}
                    trues = {h: true[m] for (_, h, true, _) in rows}
                    full = {h: trues[h][ranks[h][:b16]].sum() for h in ranks}
                    got, taken, ptr = dict.fromkeys(ranks, 0.0), dict.fromkeys(ranks, 0), dict.fromkeys(ranks, 0)
                    while any(taken[h] < b16 and ptr[h] < pages16 for h in ranks):
                        for h in ranks:                     # heads take turns, best page first
                            while taken[h] < b16 and ptr[h] < pages16:
                                pg = ranks[h][ptr[h]]
                                ptr[h] += 1
                                ka, va = (offsets[(h, 0)] + pg) % nb, (offsets[(h, 1)] + pg) % nb
                                if load[ka] < cap and load[va] < cap:
                                    load[ka] += 1
                                    load[va] += 1
                                    taken[h] += 1
                                    got[h] += trues[h][pg]
                                    break
                    loss.append(np.mean([full[h] - got[h] for h in ranks]))
            print(f"  {nb:3d} banks, cap {cap} pages/bank ({factor:.1f}x mean): "
                  f"{np.mean(loss):.4f}, {np.percentile(loss, 95):.4f}")

    if args.paging:
        print(f"\nD. Pages packed by key within {args.window}-token write windows, 10% budget")
        for n in (16, 64):
            for name in ("position", "key-packed"):
                print(f"  {n:3d} tok/page  {name:10s}  oracle {np.mean(res_d[(n, name, 'oracle')]):.3f}  "
                      f"centroid {np.mean(res_d[(n, name, 'centroid')]):.3f}")


if __name__ == "__main__":
    main()
