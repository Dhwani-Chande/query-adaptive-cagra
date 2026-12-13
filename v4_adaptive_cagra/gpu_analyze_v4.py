#!/usr/bin/env python3
"""Tables for gpu_bench_v4.py: QPS speedup vs best fixed itopk at matched recall (ablation),
plus how long hard queries waited in the pooled variants."""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gpu_analyze import cost_at

DRIVE = os.environ.get("DRIVE_DIR", "/content/drive/MyDrive/VectorDB/gpu_results")
ORDER = ["fixed", "two_pass_base", "two_pass_feat", "two_pass_fused",
         "two_pass_fused_pool2k", "two_pass_fused_pool8k", "oracle"]


def label(r):
    if r.method == "fixed":
        return f"L={int(r.L)}"
    s = f"{int(r.L1)}->{int(r.L2)}"
    if r.method != "oracle":
        s += f" frac={r.frac:g} rerun={r.rerun_rate:.2f}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="bench_v4.csv")
    ap.add_argument("--targets", default="0.95,0.97,0.98")
    a = ap.parse_args()
    path = a.bench if os.path.isabs(a.bench) else f"{DRIVE}/{a.bench}"
    C = pd.read_csv(path)
    C["ms_per_q"] = 1000.0 / C.qps
    targets = [float(x) for x in a.targets.split(",")]

    auc_path = f"{DRIVE}/selector_auc_v4{'_smoke' if 'smoke' in path else ''}.csv"
    if os.path.exists(auc_path):
        A = pd.read_csv(auc_path)
        print("=== selector AUC by feature set (out7 = old, pre4 = query-only, all10 = new) ===")
        print(A.pivot_table(index=["L1", "L2", "features"], columns="subset", values="auc").round(3).to_string())

    rows = []
    for (w, B, m), g in C.groupby(["workload", "B", "method"]):
        for t in targets:
            c = cost_at(g, t)
            ok = g[g.recall >= t]
            best = ok.loc[ok.ms_per_q.idxmin()] if len(ok) else None
            rows.append(dict(workload=w, B=B, target=t, method=m, qps=1000.0 / c if c == c else np.nan,
                             wait_p95_ms=best.hard_wait_p95_ms if best is not None else np.nan,
                             config=label(best) if best is not None else ""))
    M = pd.DataFrame(rows)
    base = M[M.method == "fixed"][["workload", "B", "target", "qps"]].rename(columns={"qps": "fixed_qps"})
    M = M.merge(base, on=["workload", "B", "target"], how="left")
    M["speedup"] = M.qps / M.fixed_qps
    out = path.replace(".csv", "_matched.csv")
    M.to_csv(out, index=False)

    cols = [m for m in ORDER if m in set(M.method)]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for w in sorted(M.workload.unique()):
            sub = M[M.workload == w]
            print(f"\n=== {w}: QPS speedup vs best fixed itopk at matched recall ===")
            pv = sub.pivot_table(index=["B", "target"], columns="method", values="speedup")[cols]
            pv.insert(0, "fixed_qps", sub[sub.method == "fixed"].set_index(["B", "target"]).qps)
            print(pv.round(3).to_string())
            pool_cols = [c for c in cols if "pool" in c]
            if pool_cols:
                print(f"--- {w}: p95 wait of hard queries between pass 1 and pass 2 (ms), pooled variants ---")
                print(sub.pivot_table(index=["B", "target"], columns="method",
                                      values="wait_p95_ms")[pool_cols].round(1).to_string())
        if "sm_mhz_mean" in C.columns:
            print("\n--- mean SM clock (MHz) per method, to check runs were comparable ---")
            print(C.pivot_table(index=["workload", "B"], columns="method", values="sm_mhz_mean")[cols].round(0).to_string())
    print(f"\nfull table with chosen configs: {out}")

    ws, Bs = sorted(C.workload.unique()), sorted(C.B.unique())
    fig, axes = plt.subplots(len(ws), len(Bs), figsize=(5 * len(Bs), 4 * len(ws)), squeeze=False)
    for i, w in enumerate(ws):
        for j, B in enumerate(Bs):
            ax = axes[i, j]
            for m in cols:
                g = C[(C.workload == w) & (C.B == B) & (C.method == m)].sort_values("qps")
                if len(g):
                    ax.plot(g.qps, g.recall, "-o" if m == "fixed" else ".", ms=4, label=m)
            ax.set_xscale("log")
            ax.set_ylim(0.9, 1.0)
            ax.set_title(f"{w}, batch={B}")
            ax.set_xlabel("QPS")
            ax.set_ylabel("recall@10")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    plt.tight_layout()
    png = path.replace(".csv", "_tradeoff.png")
    plt.savefig(png, dpi=120)
    print("saved", png)


if __name__ == "__main__":
    main()
