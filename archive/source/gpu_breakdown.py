#!/usr/bin/env python3
"""Where does two-pass time go? Per-batch time of each stage on the mixed workload.

Stages are timed with a sync between them, so the total is slightly higher than in gpu_bench.py.
That is fine: the point is the relative size of each stage, and whether pass 2 cost scales with
the fraction of queries re-run."""
import time
import numpy as np
import cupy as cp
import pandas as pd
from cuvs.neighbors import cagra
from gpu_common import LOCAL, DRIVE, K, load_queries
from gpu_bench import Searcher, gpu_features, prepare_selectors, warmup_all, K_FEAT, sync

L1, L2 = 32, 256
BATCHES = {32: 4096, 128: 10000, 1024: 10000}
FRACS = [0.1, 0.2, 0.3]


def tm(fn):
    sync()
    t0 = time.perf_counter()
    r = fn()
    sync()
    return r, 1000 * (time.perf_counter() - t0)


def main():
    Q, gt, is_ood = load_queries()
    gt = gt[:, :K]
    S = Searcher(cagra.load(f"{LOCAL}/cagra.idx"))
    Qd = cp.asarray(Q)

    rng = np.random.default_rng(0)  # same split as gpu_bench.py
    test = np.zeros(len(Q), bool)
    for flag in (False, True):
        ids = np.flatnonzero(is_ood == flag)
        rng.shuffle(ids)
        test[ids[: len(ids) // 2]] = True
    info, _ = prepare_selectors(S, Qd, gt, is_ood, test, [(L1, L2)])
    inf = info[(L1, L2)]
    warmup_all(S, Qd, {L1, L2}, info)

    tid, tood = np.flatnonzero(test & ~is_ood), np.flatnonzero(test & is_ood)
    _ = rng.permutation(tid), rng.permutation(tood)  # keep rng in step with gpu_bench
    order = rng.permutation(np.r_[tid, tood])

    rows = []
    for B, cap in BATCHES.items():
        Qs = cp.ascontiguousarray(Qd[cp.asarray(order[:cap])])
        batches = [Qs[s:s + B] for s in range(0, Qs.shape[0], B)]
        # references: plain searches on the full batch
        ref = {}
        for name, L, k in [("fixed_L1_k10", L1, K), ("pass1_L1_k32", L1, K_FEAT), ("fixed_L2_full", L2, K)]:
            ref[name] = np.mean([tm(lambda: S(Qb, L, k))[1] for Qb in batches])
        for fr in FRACS:
            thr = float(np.quantile(inf["train_scores"], 1 - fr))
            acc = dict(pass1=[], select=[], gather=[], pass2=[], merge=[])
            n_rerun = 0
            for Qb in batches:
                (d1, n1), t1 = tm(lambda: S(Qb, L1, K_FEAT))
                idx, t2 = tm(lambda: cp.flatnonzero(
                    (((gpu_features(d1, Qb) - inf["mu"]) / inf["sd"]) @ inf["w"] + inf["b"]) > thr))
                m = int(idx.size)
                n_rerun += m
                t3 = t4 = 0.0
                if m:
                    Qsel, t3 = tm(lambda: cp.ascontiguousarray(Qb[idx]))
                    (_, n2), t4 = tm(lambda: S(Qsel, L2, K))
                def merge():
                    n = n1[:, :K].copy()
                    if m:
                        n[idx] = n2
                    return n
                _, t5 = tm(merge)
                for k_, v in zip(acc, (t1, t2, t3, t4, t5)):
                    acc[k_].append(v)
            rerun_rate = n_rerun / Qs.shape[0]
            row = dict(B=B, frac=fr, rerun_rate=round(rerun_rate, 3),
                       **{f"{k_}_ms": np.mean(v) for k_, v in acc.items()}, **{f"{k_}_ms": v for k_, v in ref.items()})
            row["total_ms"] = sum(np.mean(v) for v in acc.values())
            row["pass2_if_proportional_ms"] = ref["fixed_L2_full"] * rerun_rate
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(f"{DRIVE}/breakdown.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("mean ms per batch (mixed workload, two-pass 32 -> 256)")
        print(R.round(3).to_string(index=False))
    print(f"saved {DRIVE}/breakdown.csv")


if __name__ == "__main__":
    main()
