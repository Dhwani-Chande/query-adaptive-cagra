#!/usr/bin/env python3
"""Experiment 1 (can difficulty be predicted?) and Experiment 2 (does adaptive stopping save work
at matched recall?) from CPU traces."""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-6
SIG3 = ["I_k", "turnover", "F_topk"]  # the three proposed signals (A, B, C)
ALL = ["I_k", "I_best", "turnover", "F_topk", "F_all", "gap", "new_win", "it", "log_ndist"]


def build_features(T, w, L, starts):
    qid = T["qid"]
    n = len(qid)
    idx = np.arange(n)
    prev = np.maximum(idx - w, starts[qid])  # state w iterations ago (same query)
    k = T["topk"].shape[1]
    dk, db = T["d_k"], T["d_best"]
    f = pd.DataFrame(index=idx)
    # A: distance improvement over the last w iterations (k-th best and best)
    f["I_k"] = (dk[prev] - dk) / (np.abs(dk[prev]) + EPS)
    f["I_best"] = (db[prev] - db) / (np.abs(db[prev]) + EPS)
    # B: turnover of the current top-k vs w iterations ago
    tk = T["topk"]
    ov = np.zeros(n, dtype=np.int32)
    for s in range(0, n, 100_000):
        e = min(n, s + 100_000)
        ov[s:e] = (tk[s:e, :, None] == tk[prev[s:e]][:, None, :]).any(-1).sum(-1)
    f["turnover"] = 1.0 - ov / k
    # C: unexplored frontier
    f["F_topk"] = T["n_unexp_topk"] / k          # unexpanded nodes already inside top-k
    f["F_all"] = T["n_unexp"] / L                 # unexpanded fraction of whole buffer
    bud = T["best_unexp_d"]
    gap_raw = np.where(np.isfinite(bud), (bud - dk) / (np.abs(dk) + EPS), np.inf)
    f["gap"] = np.clip(gap_raw, -10, 10)          # >0 means best frontier node is worse than k-th result
    cs = np.cumsum(T["n_new"].astype(np.int64))
    f["new_win"] = (cs - cs[prev]) / L            # buffer insertions in the window
    f["it"] = T["it"].astype(float)
    f["log_ndist"] = np.log1p(T["n_dist"].astype(float))
    return f, gap_raw


def first_stop(mask, qs, starts, ends):
    """Row where each query stops: first row with mask=True, else its last row (natural termination)."""
    s, e = starts[qs], ends[qs]
    pos = np.flatnonzero(mask)
    if len(pos) == 0:
        return e - 1
    j = np.searchsorted(pos, s)
    cand = pos[np.minimum(j, len(pos) - 1)]
    ok = (j < len(pos)) & (cand < e)
    return np.where(ok, cand, e - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="data/traces.npz")
    ap.add_argument("--fixed", default="data/fixed_sweep.csv")
    ap.add_argument("--window", type=int, default=3, help="w, in iterations")
    ap.add_argument("--warmup", type=int, default=5, help="first iteration where we may stop")
    ap.add_argument("--check_every", type=int, default=2, help="decision interval in iterations")
    ap.add_argument("--min_gain", type=float, default=0.1, help="label=1 if continuing gains >= this recall")
    ap.add_argument("--train_on", default="mixed", choices=["mixed", "id"])
    ap.add_argument("--targets", default="0.95,0.97,0.98,0.99")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    Z = np.load(a.traces)
    T = {k: Z[k] for k in Z.files}
    L = int(T["L"])
    qid, it, rec, nd = T["qid"], T["it"], T["recall"], T["n_dist"]
    is_ood_q = T["q_is_ood"].astype(bool)
    nq = len(is_ood_q)
    starts = np.searchsorted(qid, np.arange(nq), side="left")
    ends = np.searchsorted(qid, np.arange(nq), side="right")

    F, gap_raw = build_features(T, a.window, L, starts)
    R_final = rec[ends - 1]
    gain = R_final[qid] - rec
    y = (gain >= a.min_gain - 1e-9).astype(int)
    elig = (it >= a.warmup) & ((it - a.warmup) % a.check_every == 0)

    # split by query, stratified by ID/OOD
    rng = np.random.default_rng(a.seed)
    test_q = np.zeros(nq, bool)
    for flag in (False, True):
        ids = np.flatnonzero(is_ood_q == flag)
        rng.shuffle(ids)
        test_q[ids[: len(ids) // 2]] = True
    row_test, row_ood = test_q[qid], is_ood_q[qid]
    train = elig & ~row_test
    if a.train_on == "id":
        train &= ~row_ood

    print(f"rows={len(qid)} checkpoints={elig.sum()} train rows={train.sum()} "
          f"| positive rate train={y[train].mean():.3f}")
    print(f"final recall @ itopk={L}: ID={R_final[~is_ood_q].mean():.4f} OOD={R_final[is_ood_q].mean():.4f}")

    models = {
        "score3_logreg": (SIG3, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        "all_logreg": (ALL, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        "all_hgb": (ALL, HistGradientBoostingClassifier(max_depth=4, max_iter=300, learning_rate=0.05)),
    }
    probs = {}
    for name, (cols, m) in models.items():
        m.fit(F.loc[train, cols].values, y[train])
        probs[name] = m.predict_proba(F[cols].values)[:, 1]
    lr = models["score3_logreg"][1][-1]
    print("score3 weights (standardized) alpha,beta,gamma =", np.round(lr.coef_[0], 3),
          "bias =", np.round(lr.intercept_[0], 3))

    # ---------------- Experiment 1 ----------------
    subsets_rows = {"ID": elig & row_test & ~row_ood, "OOD": elig & row_test & row_ood,
                    "mixed": elig & row_test}
    e1 = []
    for sname, msk in subsets_rows.items():
        yy = y[msk]
        if yy.min() == yy.max():
            continue
        for name, p in probs.items():
            e1.append(dict(subset=sname, predictor=name, auc=roc_auc_score(yy, p[msk]),
                           ap=average_precision_score(yy, p[msk]), pos_rate=yy.mean()))
        for c in ALL:
            e1.append(dict(subset=sname, predictor="feat:" + c,
                           auc=roc_auc_score(yy, F.loc[msk, c].values), ap=np.nan, pos_rate=yy.mean()))
    E1 = pd.DataFrame(e1)
    E1.to_csv(f"{a.out}/exp1_prediction.csv", index=False)
    print("\n=== Experiment 1: predicting 'more search helps' (test queries) ===")
    print(E1.pivot(index="predictor", columns="subset", values="auc").round(3).to_string())
    print("(feature AUC < 0.5 means the feature is inversely related; |AUC-0.5| is what matters)")

    # ---------------- Experiment 2 ----------------
    tq = np.flatnonzero(test_q)
    subsets = {"ID": tq[~is_ood_q[tq]], "OOD": tq[is_ood_q[tq]], "mixed": tq}
    curves = []

    def add(method, param, mask):
        for sname, qs in subsets.items():
            r = first_stop(mask, qs, starts, ends)
            curves.append(dict(method=method, param=float(param), subset=sname,
                               recall=rec[r].mean(), n_dist=nd[r].mean(),
                               iters=it[r].mean(), iters_p95=np.percentile(it[r], 95),
                               iters_max=it[r].max()))

    for cap in np.unique(np.linspace(0, it.max(), 50).astype(int)):
        add(f"fixed_cap@itopk{L}", cap, it == cap)
    # thresholds from quantiles -> dense curves for every method (a coarse grid made DABS look worse)
    test_rows = row_test & np.isfinite(gap_raw)
    gq = np.quantile(gap_raw[test_rows], np.linspace(0, 1, 161))
    for g in np.unique(np.r_[0.0, gq[gq >= 0]]):
        add("dabs_style", g, gap_raw > g)
    for tau in np.arange(0.5, 1.01, 0.1):  # stop as soon as recall >= tau (or the query's final recall)
        add("oracle", tau, elig & (rec >= np.minimum(tau, R_final[qid]) - 1e-9))
    for name, p in probs.items():
        for tau in np.unique(np.quantile(p[elig & row_test], np.linspace(0, 1, 161))):
            add(name, tau, elig & (p < tau))

    FX = pd.read_csv(a.fixed)
    agg = {}
    for sname, qs in subsets.items():
        sub = FX[FX.qid.isin(qs)]
        agg[sname] = sub.groupby("itopk")[["recall", "n_dist", "iters"]].mean()
        for Lv, g in sub.groupby("itopk"):
            curves.append(dict(method="fixed_itopk", param=float(Lv), subset=sname,
                               recall=g.recall.mean(), n_dist=g.n_dist.mean(), iters=g.iters.mean(),
                               iters_p95=np.percentile(g.iters, 95), iters_max=g.iters.max()))
    # Router baseline: knows the TRUE ID/OOD label and uses a separate fixed itopk per class.
    # Upper bound for "detect OOD, then pick a bigger itopk". If this matches the learned stopper,
    # the gain comes from ID/OOD routing, not per-query difficulty.
    n_i, n_o = len(subsets["ID"]), len(subsets["OOD"])
    gi, go = agg["ID"], agg["OOD"]
    for Li in gi.index:
        for Lo in go.index:
            w = lambda c: (n_i * gi.loc[Li, c] + n_o * go.loc[Lo, c]) / (n_i + n_o)
            curves.append(dict(method="router_itopk(true label)", param=Li * 1000 + Lo, subset="mixed",
                               recall=w("recall"), n_dist=w("n_dist"), iters=w("iters")))
    C = pd.DataFrame(curves)
    C.to_csv(f"{a.out}/exp2_curves.csv", index=False)

    def cost_at(g, t, key):
        """Min cost to reach mean recall t, linearly interpolated on the Pareto frontier."""
        g = g.sort_values(key)
        r = np.maximum.accumulate(g.recall.values)
        c = g[key].values
        if r[-1] < t:
            return np.nan
        i = int(np.argmax(r >= t))
        if i == 0 or r[i] == r[i - 1]:
            return c[i]
        return c[i - 1] + (t - r[i - 1]) * (c[i] - c[i - 1]) / (r[i] - r[i - 1])

    targets = [float(x) for x in a.targets.split(",")]
    rows = []
    for (m, s), g in C.groupby(["method", "subset"]):
        for t in targets:
            rows.append(dict(method=m, subset=s, target=t,
                             n_dist=cost_at(g, t, "n_dist"), iters=cost_at(g, t, "iters")))
    M = pd.DataFrame(rows)
    base = M[M.method == "fixed_itopk"][["subset", "target", "n_dist", "iters"]].rename(
        columns={"n_dist": "base_n_dist", "iters": "base_iters"})
    M = M.merge(base, on=["subset", "target"], how="left")
    M["dist_saving_%"] = 100 * (1 - M.n_dist / M.base_n_dist)
    M["iter_saving_%"] = 100 * (1 - M.iters / M.base_iters)
    M.to_csv(f"{a.out}/exp2_matched_recall.csv", index=False)
    print("\n=== Experiment 2: cost at matched recall (test queries; baseline = best fixed itopk) ===")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        M = M.sort_values(["subset", "target", "n_dist"])
        print(M[["subset", "target", "method", "n_dist", "iters",
                 "dist_saving_%", "iter_saving_%"]].round(
            {"n_dist": 1, "iters": 1, "dist_saving_%": 1, "iter_saving_%": 1}).to_string(index=False))

    # plots
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for col, sname in enumerate(subsets):
        for row, xkey in enumerate(["n_dist", "iters"]):
            ax = axes[row, col]
            for m, g in C[C.subset == sname].groupby("method"):
                g = g.sort_values(xkey)
                style = "o" if m in ("oracle", "fixed_itopk") else ("." if m.startswith("router") else "-")
                ax.plot(g[xkey], g.recall, style, label=m, markersize=4)
            ax.set_xlabel("mean distance computations" if xkey == "n_dist" else "mean iterations")
            ax.set_ylabel("recall@10")
            ax.set_title(sname)
            ax.set_ylim(max(0.5, C.recall.min()), 1.0)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{a.out}/exp2_tradeoff.png", dpi=130)
    print(f"\nsaved {a.out}/exp1_prediction.csv, exp2_curves.csv, exp2_matched_recall.csv, exp2_tradeoff.png")


if __name__ == "__main__":
    main()
