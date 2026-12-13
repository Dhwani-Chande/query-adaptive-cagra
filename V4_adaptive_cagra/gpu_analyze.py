#!/usr/bin/env python3
"""Throughput at matched recall from bench.csv, per workload and batch size."""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DRIVE = os.environ.get("DRIVE_DIR", "/content/drive/MyDrive/VectorDB/gpu_results")


def cost_at(g, t):
    """Min ms/query reaching mean recall t, interpolated on the Pareto frontier."""
    g = g.sort_values("ms_per_q")
    r = np.maximum.accumulate(g.recall.values)
    c = g.ms_per_q.values
    if r[-1] < t:
        return np.nan
    i = int(np.argmax(r >= t))
    if i == 0 or r[i] == r[i - 1]:
        return c[i]
    return c[i - 1] + (t - r[i - 1]) * (c[i] - c[i - 1]) / (r[i] - r[i - 1])


def label(row):
    m = row.method
    if m == "fixed":
        return f"L={int(row.L)}"
    if m.startswith("two_pass"):
        s = f"{int(row.L1)}->{int(row.L2)}"
        return s + (f" rerun={row.rerun_rate:.2f}" if m == "two_pass" else "")
    return f"ID={int(row.Lid)} OOD={int(row.Lood)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="bench_v2.csv")
    ap.add_argument("--targets", default="0.95,0.97,0.98,0.99")
    a = ap.parse_args()
    path = a.bench if os.path.isabs(a.bench) else f"{DRIVE}/{a.bench}"
    C = pd.read_csv(path)
    C["ms_per_q"] = 1000.0 / C.qps
    targets = [float(x) for x in a.targets.split(",")]

    rows = []
    for (w, B, m), g in C.groupby(["workload", "B", "method"]):
        for t in targets:
            c = cost_at(g, t)
            ok = g[g.recall >= t]
            best = ok.loc[ok.ms_per_q.idxmin()] if len(ok) else None
            rows.append(dict(workload=w, B=B, target=t, method=m,
                             qps=1000.0 / c if c == c else np.nan,
                             p95_ms=best.lat_p95_ms if best is not None else np.nan,
                             config=label(best) if best is not None else ""))
    M = pd.DataFrame(rows)
    base = M[M.method == "fixed"][["workload", "B", "target", "qps", "p95_ms"]].rename(
        columns={"qps": "fixed_qps", "p95_ms": "fixed_p95"})
    M = M.merge(base, on=["workload", "B", "target"], how="left")
    M["speedup"] = M.qps / M.fixed_qps
    M["p95_ratio"] = M.p95_ms / M.fixed_p95
    out = path.replace(".csv", "_matched.csv")
    M.to_csv(out, index=False)

    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 30):
        for w in ["ID", "OOD", "mixed"]:
            sub = M[M.workload == w]
            if sub.empty:
                continue
            print(f"\n=== {w}: speedup in QPS vs best fixed itopk at matched recall (fixed_qps = baseline) ===")
            pv = sub.pivot_table(index=["B", "target"], columns="method", values="speedup")
            pv.insert(0, "fixed_qps", sub[sub.method == "fixed"].set_index(["B", "target"]).qps)
            print(pv.round(3).to_string())
            print(f"--- {w}: p95 batch latency relative to fixed (lower is better) ---")
            print(sub.pivot_table(index=["B", "target"], columns="method", values="p95_ratio").round(3).to_string())
        print(f"\nfull table with chosen configs: {out}")
        if "sm_mhz_mean" in C.columns and C.sm_mhz_mean.notna().any():
            print("\n--- GPU conditions per method (mean over runs): SM clock MHz, max temp C, fraction of samples slowed ---")
            g = C.groupby(["workload", "B", "method"])[["sm_mhz_mean", "sm_mhz_min", "temp_c_max", "throttled_frac"]]
            print(g.mean().round(1).to_string())

    ws = [w for w in ["ID", "OOD", "mixed"] if w in set(C.workload)]
    Bs = sorted(C.B.unique())
    fig, axes = plt.subplots(len(ws), len(Bs), figsize=(4.5 * len(Bs), 3.8 * len(ws)), squeeze=False)
    for i, w in enumerate(ws):
        for j, B in enumerate(Bs):
            ax = axes[i, j]
            for m, g in C[(C.workload == w) & (C.B == B)].groupby("method"):
                g = g.sort_values("qps")
                if m == "fixed":
                    ax.plot(g.qps, g.recall, "-o", ms=3, label=m)
                else:
                    ax.plot(g.qps, g.recall, ".", ms=5, label=m)
            ax.set_xscale("log")
            ax.set_ylim(0.85, 1.0)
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