#!/usr/bin/env python3
"""Phase 2b: fix the two measured overheads of two-pass search and improve the selector.

Ablation (each step adds one change on top of the previous):
  two_pass_base          7 output-distance features, CuPy selector (same as gpu_bench.py)
  two_pass_feat          + 3 centroid features (query vs. k-means centers of the base) -> better selector
  two_pass_fused         + whole selector in ONE custom CUDA kernel (instead of ~15 small CuPy launches)
  two_pass_fused_pool2k  + hard queries pooled across batches and re-run together
  two_pass_fused_pool8k    (flush when 1024 are pooled, or after 2048 / 8192 new arrivals: the "timeout")
Baselines: fixed itopk sweep, oracle (re-runs exactly the queries that improve).

For pooled runs we also record how long hard queries waited between pass 1 and pass 2.
Re-uses Searcher / timing / GPU monitor from gpu_bench.py (keep it in the same folder).
"""
import argparse
import os
import time
import zlib
import numpy as np
import cupy as cp
import cupyx
import pandas as pd
from cuvs.neighbors import cagra
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from gpu_common import LOCAL, DRIVE, K, DIM, N_BASE, load_queries, recall_at_k, read_rows
from gpu_bench import Searcher, sync, run_all, step_fixed, step_two_pass, mask_selector, timed, GpuMonitor, K_FEAT

N_CENT = 256
FEAT_NAMES = ["d_1", "d_10", "d_32", "gap_10_1", "gap_32_10", "d_std", "q_norm",
              "cent_top1", "cent_top4_mean", "cent_gap"]
FEATURE_SETS = {"out7": list(range(7)),           # what gpu_bench.py used
                "pre4": [6, 7, 8, 9],              # query-only: could route BEFORE any search
                "all10": list(range(10))}
COLS = ["key", "workload", "B", "method", "L", "L1", "L2", "frac", "window_q",
        "recall", "qps", "lat_mean_ms", "lat_p95_ms", "hard_wait_mean_ms", "hard_wait_p95_ms",
        "rerun_rate", "n_q", "sm_mhz_mean", "sm_mhz_min", "temp_c_max", "throttled_frac"]


# ---------------------------------------------------------------- centroids
def kmeans_gpu(X, k=N_CENT, iters=15, sample=100_000, seed=0):
    rs = np.random.default_rng(seed)
    Xs = X[cp.asarray(rs.choice(X.shape[0], sample, replace=False))]
    C = Xs[cp.asarray(rs.choice(sample, k, replace=False))].copy()
    for _ in range(iters):
        a = (2 * (Xs @ C.T) - (C * C).sum(1)[None, :]).argmax(axis=1)  # nearest center (L2)
        newC = cp.zeros_like(C)
        cupyx.scatter_add(newC, a, Xs)
        cnt = cp.bincount(a, minlength=k).astype(cp.float32)
        keep = cnt == 0
        newC = newC / cp.maximum(cnt, 1)[:, None]
        newC[keep] = C[keep]
        C = newC
    return C


def load_centroids():
    path = f"{DRIVE}/centroids_{N_CENT}.npy"
    if os.path.exists(path):
        return cp.asarray(np.load(path))
    print("k-means on base vectors ...")
    X = cp.asarray(read_rows(f"{LOCAL}/base.fbin", 0, N_BASE))
    C = kmeans_gpu(X)
    np.save(path, cp.asnumpy(C))
    del X
    cp.get_default_memory_pool().free_all_blocks()
    return C


# ---------------------------------------------------------------- features
def feats_py(d, Qb, C=None):
    """Reference (CuPy) features. 7 output-distance features, plus 3 centroid features if C is given."""
    d = d.astype(cp.float32)
    f = [d[:, 0], d[:, K - 1], d[:, K_FEAT - 1], d[:, K - 1] - d[:, 0], d[:, K_FEAT - 1] - d[:, K - 1],
         d.std(axis=1), cp.sqrt((Qb * Qb).sum(axis=1))]
    if C is not None:
        t4 = -cp.sort(-(Qb @ C.T), axis=1)[:, :4]
        m4 = t4.mean(axis=1)
        f += [t4[:, 0], m4, t4[:, 0] - m4]
    return cp.stack(f, axis=1)


_FUSED_SRC = r'''
extern "C" __global__
void score_kernel(const float* d, const int kf, const float* q, const int dim,
                  const float* cs, const int nc,
                  const float* mu, const float* sd, const float* w, const float b, const int nf,
                  const float thr, float* score, unsigned char* flag, const int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const float* di = d + (long long)i * kf;
    float m = 0.f, m2 = 0.f;
    for (int j = 0; j < kf; j++) { float v = di[j]; m += v; m2 += v * v; }
    m /= kf;
    float var = m2 / kf - m * m;
    const float* qi = q + (long long)i * dim;
    float qn = 0.f;
    for (int j = 0; j < dim; j++) qn += qi[j] * qi[j];
    float f[10];
    f[0] = di[0]; f[1] = di[9]; f[2] = di[kf - 1];
    f[3] = di[9] - di[0]; f[4] = di[kf - 1] - di[9];
    f[5] = var > 0.f ? sqrtf(var) : 0.f;
    f[6] = sqrtf(qn);
    if (nc > 0) {
        const float* ci = cs + (long long)i * nc;
        float t0 = -1e30f, t1 = -1e30f, t2 = -1e30f, t3 = -1e30f;
        for (int j = 0; j < nc; j++) {
            float v = ci[j];
            if (v > t3) {
                if (v > t0) { t3 = t2; t2 = t1; t1 = t0; t0 = v; }
                else if (v > t1) { t3 = t2; t2 = t1; t1 = v; }
                else if (v > t2) { t3 = t2; t2 = v; }
                else { t3 = v; }
            }
        }
        float m4 = 0.25f * (t0 + t1 + t2 + t3);
        f[7] = t0; f[8] = m4; f[9] = t0 - m4;
    }
    float z = b;
    for (int j = 0; j < nf; j++) z += (f[j] - mu[j]) / sd[j] * w[j];
    score[i] = z;
    flag[i] = z > thr ? 1 : 0;
}
'''
_fused = cp.RawKernel(_FUSED_SRC, "score_kernel")


def fused_scores(d1, Qb, mdl, C, thr):
    n = Qb.shape[0]
    d = cp.ascontiguousarray(d1, dtype=cp.float32)
    q = cp.ascontiguousarray(Qb, dtype=cp.float32)
    cs = q @ C.T  # one cuBLAS GEMM
    score = cp.empty(n, dtype=cp.float32)
    flag = cp.empty(n, dtype=cp.uint8)
    _fused(((n + 127) // 128,), (128,),
           (d, np.int32(K_FEAT), q, np.int32(DIM), cs, np.int32(C.shape[0]),
            mdl["mu"], mdl["sd"], mdl["w"], np.float32(mdl["b"]), np.int32(10),
            np.float32(thr), score, flag, np.int32(n)))
    return score, flag


def threshold(mdl, frac):
    if frac <= 0:
        return np.inf
    if frac >= 1:
        return -np.inf
    return float(np.quantile(mdl["train_scores"], 1 - frac))


class PySelector:
    def __init__(self, mdl, thr, C):
        self.m, self.thr, self.C = mdl, thr, C

    def __call__(self, d1, Qb, s):
        F = feats_py(d1, Qb, self.C)
        z = ((F - self.m["mu"]) / self.m["sd"]) @ self.m["w"] + self.m["b"]
        return cp.flatnonzero(z > self.thr)


class FusedSelector:
    def __init__(self, mdl, thr, C):
        self.m, self.thr, self.C = mdl, thr, C

    def __call__(self, d1, Qb, s):
        _, flag = fused_scores(d1, Qb, self.m, self.C, self.thr)
        return cp.flatnonzero(flag)


# ---------------------------------------------------------------- selector training
def train_selectors(S, Qd, gt, is_ood, test, pairs, C):
    train = ~test
    p1, p2, info, rows = {}, {}, {}, []
    for L1, L2 in pairs:
        if L1 not in p1:
            d1, n1 = run_all(S, Qd, L1, K_FEAT)
            p1[L1] = (cp.asnumpy(feats_py(d1, Qd, C)), recall_at_k(cp.asnumpy(n1), gt))
        if L2 not in p2:
            _, n2 = run_all(S, Qd, L2, K)
            p2[L2] = recall_at_k(cp.asnumpy(n2), gt)
        F, r1 = p1[L1]
        r2 = p2[L2]
        y = (r2 - r1 >= 0.1 - 1e-9).astype(int)
        models = {}
        for name, cols in FEATURE_SETS.items():
            sc = StandardScaler().fit(F[train][:, cols])
            lr = LogisticRegression(max_iter=3000).fit(sc.transform(F[train][:, cols]), y[train])
            score = lr.decision_function(sc.transform(F[:, cols]))
            for sub, m in [("ID", test & ~is_ood), ("OOD", test & is_ood), ("mixed", test)]:
                auc = roc_auc_score(y[m], score[m]) if 0 < y[m].mean() < 1 else np.nan
                rows.append(dict(L1=L1, L2=L2, features=name, subset=sub, auc=auc))
            models[name] = dict(mu=cp.asarray(sc.mean_, cp.float32), sd=cp.asarray(sc.scale_, cp.float32),
                                w=cp.asarray(lr.coef_[0], cp.float32), b=float(lr.intercept_[0]),
                                train_scores=score[train])
        info[(L1, L2)] = dict(models=models, oracle_mask=(r2 > r1))
    return info, pd.DataFrame(rows)


# ---------------------------------------------------------------- pooled two-pass
def timed_pooled(S, Qs, B, L1, L2, sel, pool_max, window_q, repeats, mon):
    """Pass 1 per batch; selected queries go to a pool that is re-run (in chunks of pool_max) when it
    reaches pool_max, or when window_q new queries have arrived since the first pooled one, or at the end.
    Returns the median-time run: neighbors, total seconds, per-hard-query waits (s), number re-run."""
    n = Qs.shape[0]
    d, _ = S(Qs[:min(B, n)], L1, K_FEAT)  # warm-up
    sel(d, Qs[:min(B, n)], 0)
    sync()
    mon.reset()
    runs = []
    for _ in range(repeats):
        Out = None
        pool, pool_t, pool_n, first_s, waits, reruns = [], [], 0, None, [], 0
        sync()
        t0 = time.perf_counter()
        for s in range(0, n, B):
            Qb = Qs[s:s + B]
            nb = Qb.shape[0]
            d1, n1 = S(Qb, L1, K_FEAT)
            if Out is None:
                Out = cp.empty((n, K), dtype=n1.dtype)
            Out[s:s + nb] = n1[:, :K]
            idx = sel(d1, Qb, s)
            m = int(idx.size)  # host sync (needed to size the pool)
            if m:
                pool.append(idx + s)
                pool_t.append((time.perf_counter(), m))
                pool_n += m
                reruns += m
                if first_s is None:
                    first_s = s
            end = s + nb
            if pool_n and (pool_n >= pool_max or end - first_s >= window_q or end >= n):
                allidx = cp.concatenate(pool)
                for c in range(0, pool_n, pool_max):
                    sub = allidx[c:c + pool_max]
                    _, n2 = S(cp.ascontiguousarray(Qs[sub]), L2, K)
                    Out[sub] = n2
                sync()
                now = time.perf_counter()
                for t, mm in pool_t:
                    waits.extend([now - t] * mm)
                pool, pool_t, pool_n, first_s = [], [], 0, None
                mon.sample()
        sync()
        total = time.perf_counter() - t0
        runs.append((total, cp.asnumpy(Out[:, :K]), np.array(waits), reruns))
    runs.sort(key=lambda x: x[0])
    return runs[len(runs) // 2]  # (total_seconds, neighbors, waits, reruns)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--workloads", default="mixed,OOD")
    ap.add_argument("--batches", default="32,128,1024")
    a = ap.parse_args()

    if a.smoke:
        pairs, fracs, fixed_L = [(32, 256)], [0.1, 0.3], [32, 64, 128, 192, 256]
        batches, windows = [1024], [2048]
        workloads_sel = ["mixed"]
        cap = {1024: 4096}
        out_csv = f"{DRIVE}/bench_v4_smoke.csv"
    else:
        pairs = [(32, 256), (48, 256)]
        fracs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
        fixed_L = [32, 48, 64, 96, 128, 160, 192, 256]
        batches = [int(b) for b in a.batches.split(",")]
        windows = [2048, 8192]
        workloads_sel = a.workloads.split(",")
        cap = {32: 4096, 128: 10000, 1024: 10000}
        out_csv = f"{DRIVE}/bench_v4.csv"
    POOL_MAX = 1024
    mon = GpuMonitor()

    Q, gt, is_ood = load_queries()
    gt = gt[:, :K]
    S = Searcher(cagra.load(f"{LOCAL}/cagra.idx"))
    Qd = cp.asarray(Q)
    C = load_centroids()

    rng = np.random.default_rng(0)  # same split and query order as gpu_bench.py
    test = np.zeros(len(Q), bool)
    for flag in (False, True):
        ids = np.flatnonzero(is_ood == flag)
        rng.shuffle(ids)
        test[ids[: len(ids) // 2]] = True

    print("training selectors ...")
    info, auc = train_selectors(S, Qd, gt, is_ood, test, pairs, C)
    auc.to_csv(f"{DRIVE}/selector_auc_v4{'_smoke' if a.smoke else ''}.csv", index=False)
    print(auc.pivot_table(index=["L1", "L2", "features"], columns="subset", values="auc").round(4).to_string())

    # correctness check: fused kernel must give the same scores as the CuPy reference
    mdl = info[pairs[0]]["models"]["all10"]
    Qb = cp.ascontiguousarray(Qd[:1024])
    d1, _ = S(Qb, pairs[0][0], K_FEAT)
    z_ref = ((feats_py(d1, Qb, C) - mdl["mu"]) / mdl["sd"]) @ mdl["w"] + mdl["b"]
    z_k, _ = fused_scores(d1, Qb, mdl, C, 0.0)
    print(f"fused kernel check: max |score diff| = {float(cp.abs(z_ref - z_k).max()):.2e} (should be < 1e-3)")

    print("warming up ...")
    sizes = [1, 2, 3, 5, 8, 13, 16, 32, 64, 100, 128, 256, 333, 512, 1024]
    for L in sorted(set(fixed_L) | {p[0] for p in pairs} | {p[1] for p in pairs}):
        for k in (K, K_FEAT):
            if k <= L:
                for b in sizes:
                    S(Qd[:b], L, k)
    for b in sizes:
        d, _ = S(Qd[:b], pairs[0][0], K_FEAT)
        PySelector(mdl, 0.0, C)(d, Qd[:b], 0)
        FusedSelector(mdl, 0.0, C)(d, Qd[:b], 0)
    sync()

    tid, tood = np.flatnonzero(test & ~is_ood), np.flatnonzero(test & is_ood)
    workloads = {"ID": rng.permutation(tid), "OOD": rng.permutation(tood),
                 "mixed": rng.permutation(np.r_[tid, tood])}

    done = set(pd.read_csv(out_csv)["key"]) if os.path.exists(out_csv) else set()
    print(f"\nbenchmark -> {out_csv} ({len(done)} runs already done)")
    for wname in workloads_sel:
        order = workloads[wname]
        for B in batches:
            o = order[: cap[B]]
            Qs = cp.ascontiguousarray(Qd[cp.asarray(o)])
            cfg = [(f"fixed|{L}", dict(method="fixed", L=L), "batch", step_fixed(S, L)) for L in fixed_L]
            for L1, L2 in pairs:
                ms = info[(L1, L2)]["models"]
                for fr in fracs:
                    base = dict(L1=L1, L2=L2, frac=fr)
                    t7, t10 = threshold(ms["out7"], fr), threshold(ms["all10"], fr)
                    cfg += [
                        (f"base|{L1}|{L2}|{fr}", dict(method="two_pass_base", **base), "batch",
                         step_two_pass(S, L1, L2, PySelector(ms["out7"], t7, None))),
                        (f"feat|{L1}|{L2}|{fr}", dict(method="two_pass_feat", **base), "batch",
                         step_two_pass(S, L1, L2, PySelector(ms["all10"], t10, C))),
                        (f"fused|{L1}|{L2}|{fr}", dict(method="two_pass_fused", **base), "batch",
                         step_two_pass(S, L1, L2, FusedSelector(ms["all10"], t10, C))),
                    ]
                    for wq in windows:
                        cfg.append((f"pool{wq}|{L1}|{L2}|{fr}",
                                    dict(method=f"two_pass_fused_pool{wq // 1024}k", window_q=wq, **base),
                                    "pool", (L1, L2, FusedSelector(ms["all10"], t10, C), wq)))
                cfg.append((f"oracle|{L1}|{L2}", dict(method="oracle", L1=L1, L2=L2), "batch",
                            step_two_pass(S, L1, L2, mask_selector(info[(L1, L2)]["oracle_mask"][o]))))
            ordr = np.random.default_rng(zlib.crc32(f"v4|{wname}|{B}".encode())).permutation(len(cfg))
            for i in ordr:
                key, meta, kind, payload = cfg[i]
                full = f"{wname}|{B}|{key}"
                if full in done:
                    continue
                time.sleep(a.cooldown)
                if kind == "batch":
                    out, lat, rr = timed(Qs, B, payload, a.repeats, mon)
                    vals = dict(qps=len(o) / lat.sum(), lat_mean_ms=1000 * lat.mean(),
                                lat_p95_ms=1000 * np.percentile(lat, 95))
                else:
                    L1, L2, sel, wq = payload
                    total, out, waits, rr = timed_pooled(S, Qs, B, L1, L2, sel, POOL_MAX, wq, a.repeats, mon)
                    vals = dict(qps=len(o) / total,
                                hard_wait_mean_ms=1000 * waits.mean() if len(waits) else np.nan,
                                hard_wait_p95_ms=1000 * np.percentile(waits, 95) if len(waits) else np.nan)
                vals.update(key=full, workload=wname, B=B, recall=recall_at_k(out, gt[o]).mean(),
                            rerun_rate=rr / len(o), n_q=len(o), **meta, **mon.summary())
                pd.DataFrame([{c: vals.get(c, np.nan) for c in COLS}]).to_csv(
                    out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
                extra = (f"wait_p95={vals['hard_wait_p95_ms']:.1f}ms" if kind == "pool"
                         else f"p95={vals['lat_p95_ms']:.2f}ms")
                print(f"{full:34s} recall={vals['recall']:.4f} qps={vals['qps']:9.0f} {extra} "
                      f"rerun={vals['rerun_rate']:.2f} sm={vals['sm_mhz_mean']:.0f}MHz", flush=True)
    print("done")


if __name__ == "__main__":
    main()
