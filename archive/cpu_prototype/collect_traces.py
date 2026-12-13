#!/usr/bin/env python3
"""Run traced CAGRA-like searches for all queries + the fixed-itopk baseline sweep."""
import argparse
import time
import numpy as np
import pandas as pd
from search import CagraLikeSearch, TRACE_COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.npz")
    ap.add_argument("--graph", default="data/graph.npy")
    ap.add_argument("--itopk", type=int, default=128, help="buffer size for the traced (adaptive) runs")
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max_iters", type=int, default=1000)
    ap.add_argument("--fixed_itopk", default="10,12,14,16,20,24,28,32,40,48,64,96,128")
    ap.add_argument("--limit", type=int, default=None, help="balanced subset for a smoke test")
    ap.add_argument("--out", default="data/traces.npz")
    ap.add_argument("--fixed_out", default="data/fixed_sweep.csv")
    a = ap.parse_args()

    D = np.load(a.data)
    X, Q, gt, is_ood, metric = D["base"], D["queries"], D["gt_ids"], D["is_ood"], str(D["metric"])
    G = np.load(a.graph)

    if a.limit:
        h = a.limit // 2
        sel = np.concatenate([np.flatnonzero(~is_ood)[:h], np.flatnonzero(is_ood)[:h]])
    else:
        sel = np.arange(len(Q))

    traced = CagraLikeSearch(X, G, metric, itopk=a.itopk, width=a.width, k=a.k, max_iters=a.max_iters)
    fixed_Ls = [int(x) for x in a.fixed_itopk.split(",")]
    fixed = {L: CagraLikeSearch(X, G, metric, itopk=L, width=a.width, k=a.k, max_iters=a.max_iters)
             for L in fixed_Ls}

    rows, topks, qids, fx = [], [], [], []
    t0 = time.time()
    for qi, orig in enumerate(sel):
        _, r, tk = traced.search(Q[orig], orig, gt[orig], trace=True)
        rows += r
        topks += tk
        qids += [qi] * len(r)
        for L, s in fixed.items():
            f, _, _ = s.search(Q[orig], orig, gt[orig], trace=False)
            fx.append(dict(qid=qi, is_ood=bool(is_ood[orig]), itopk=L, recall=f["recall"],
                           n_dist=f["n_dist"], iters=f["iters"]))
        if (qi + 1) % 200 == 0:
            print(f"  {qi + 1}/{len(sel)} queries  {time.time() - t0:.0f}s", flush=True)

    R = np.array(rows, dtype=np.float64)
    out = {c: R[:, i] for i, c in enumerate(TRACE_COLS)}
    for c in ["it", "n_dist", "n_unexp", "n_unexp_topk", "n_new"]:
        out[c] = out[c].astype(np.int64)
    np.savez_compressed(a.out, qid=np.array(qids, dtype=np.int64), topk=np.stack(topks), **out,
                        q_is_ood=is_ood[sel], q_orig=sel, L=a.itopk, width=a.width,
                        degree=G.shape[1], k=a.k, metric=np.array(metric))
    pd.DataFrame(fx).to_csv(a.fixed_out, index=False)

    last = np.r_[np.flatnonzero(np.diff(out["it"]) <= 0), len(R) - 1]
    for name, m in [("ID", ~is_ood[sel]), ("OOD", is_ood[sel])]:
        print(f"[{name}] traced itopk={a.itopk}: final recall={out['recall'][last][m].mean():.4f} "
              f"iters={out['it'][last][m].mean():.1f} n_dist={out['n_dist'][last][m].mean():.0f}")
    print(f"saved {a.out} ({len(R)} rows) and {a.fixed_out}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
