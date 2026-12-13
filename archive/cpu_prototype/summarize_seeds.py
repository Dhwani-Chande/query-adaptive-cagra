#!/usr/bin/env python3
"""Aggregate Experiment 2 across train/test split seeds: is learned-vs-DABS a real gap or noise?"""
import glob
import pandas as pd

dirs = ["results_L128"] + sorted(glob.glob("results_L128_s*"))
frames = []
for d in dirs:
    m = pd.read_csv(f"{d}/exp2_matched_recall.csv")
    m["run"] = d
    frames.append(m)
A = pd.concat(frames)
keep = ["all_hgb", "dabs_style", "router_itopk(true label)", "fixed_itopk", "oracle"]
A = A[A.method.isin(keep) & A.subset.isin(["mixed", "OOD"])]

print(f"runs: {dirs}\n")
S = A.groupby(["subset", "target", "method"])[["n_dist", "iters"]].agg(["mean", "std"]).round(1)
with pd.option_context("display.width", 200, "display.max_rows", 200):
    print(S.to_string())

P = A.pivot_table(index=["run", "subset", "target"], columns="method", values=["n_dist", "iters"])
for key in ["n_dist", "iters"]:
    for other in ["dabs_style", "router_itopk(true label)"]:
        if other not in P[key]:
            continue
        diff = 100 * (1 - P[key]["all_hgb"] / P[key][other])
        t = diff.unstack("run")
        t["mean"] = t.mean(axis=1)
        t["min"] = t.drop(columns="mean").min(axis=1)
        print(f"\n% saving of all_hgb vs {other} on {key} (positive = learned is cheaper):")
        print(t.round(1).to_string())
