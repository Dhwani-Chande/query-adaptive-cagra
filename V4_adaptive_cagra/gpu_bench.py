#!/usr/bin/env python3
"""Phase 2 / Experiment 3: does adaptive search pay off on a real GPU (cuVS CAGRA, Version A)?

Methods, all timed end to end per batch (search + features + predictor + gather + 2nd launch):
  fixed            one CAGRA search with itopk=L for every query
  two_pass         pass 1 with small itopk (returns 32 neighbors); a logistic-regression selector
                   on pass-1 output distances picks queries to re-run with a large itopk
  two_pass_oracle  same, but re-runs exactly the queries whose recall improves (upper bound)
  router           knows the true ID/OOD label, uses one itopk per class (mixed workload only)

Results append to Drive and the script resumes where it stopped after a disconnect.
"""
import argparse
import os
import time
import zlib
import numpy as np
import cupy as cp
import pandas as pd
from cuvs.neighbors import cagra
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from gpu_common import LOCAL, DRIVE, K, load_queries, recall_at_k

K_FEAT = 32
FEAT_NAMES = ["d_1", "d_10", "d_32", "gap_10_1", "gap_32_10", "d_std", "q_norm"]
COLS = ["key", "workload", "B", "method", "L", "L1", "L2", "frac", "Lid", "Lood",
        "recall", "qps", "lat_mean_ms", "lat_p95_ms", "rerun_rate", "n_q",
        "sm_mhz_mean", "sm_mhz_min", "temp_c_max", "throttled_frac"]


def sync():
    cp.cuda.Device().synchronize()


class GpuMonitor:
    """Samples SM clock, temperature and slowdown reasons through NVML (outside the timed region)."""
    # NVML "clocks event" bits that mean the GPU is being slowed down (not just idle / app clocks)
    SLOW_BITS = 0x2 | 0x4 | 0x20 | 0x40 | 0x80 | 0x100  # sw power cap, hw slowdown, sw/hw thermal, power brake, ...

    def __init__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as e:  # monitor is optional
            print("GPU monitor disabled:", e)
            self.nv = None
        self.reset()

    def reset(self):
        self.clk, self.temp, self.slow = [], [], []

    def sample(self):
        if self.nv is None:
            return
        nv = self.nv
        self.clk.append(nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_SM))
        self.temp.append(nv.nvmlDeviceGetTemperature(self.h, nv.NVML_TEMPERATURE_GPU))
        self.slow.append(bool(nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.h) & self.SLOW_BITS))

    def summary(self):
        if not self.clk:
            return dict(sm_mhz_mean=np.nan, sm_mhz_min=np.nan, temp_c_max=np.nan, throttled_frac=np.nan)
        return dict(sm_mhz_mean=float(np.mean(self.clk)), sm_mhz_min=float(np.min(self.clk)),
                    temp_c_max=float(np.max(self.temp)), throttled_frac=float(np.mean(self.slow)))


class Searcher:
    def __init__(self, idx):
        self.idx, self.params = idx, {}

    def __call__(self, Qb, L, k):
        if L not in self.params:
            self.params[L] = cagra.SearchParams(itopk_size=L)
        d, n = cagra.search(self.params[L], self.idx, Qb, k)
        return cp.asarray(d), cp.asarray(n)


def gpu_features(d, Qb):
    d = cp.nan_to_num(d.astype(cp.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return cp.stack([d[:, 0], d[:, K - 1], d[:, K_FEAT - 1], d[:, K - 1] - d[:, 0],
                     d[:, K_FEAT - 1] - d[:, K - 1], d.std(axis=1),
                     cp.linalg.norm(Qb, axis=1)], axis=1)


def run_all(S, Qd, L, k, bs=1024):
    ds, ns = [], []
    for s in range(0, Qd.shape[0], bs):
        d, n = S(Qd[s:s + bs], L, k)
        ds.append(d)
        ns.append(n)
    return cp.concatenate(ds), cp.concatenate(ns)


def prepare_selectors(S, Qd, gt, is_ood, test, pairs):
    """Train one selector per (L1, L2) on train queries; report AUC on test queries."""
    info, auc_rows, p1, p2 = {}, [], {}, {}
    train = ~test
    for L1, L2 in pairs:
        if L1 not in p1:
            d1, n1 = run_all(S, Qd, L1, K_FEAT)
            p1[L1] = (cp.asnumpy(gpu_features(d1, Qd)), recall_at_k(cp.asnumpy(n1), gt))
        if L2 not in p2:
            _, n2 = run_all(S, Qd, L2, K)
            p2[L2] = recall_at_k(cp.asnumpy(n2), gt)
        F, r1 = p1[L1]
        r2 = p2[L2]
        y = (r2 - r1 >= 0.1 - 1e-9).astype(int)
        sc = StandardScaler().fit(F[train])
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(F[train]), y[train])
        score = lr.decision_function(sc.transform(F))
        for name, m in [("ID", test & ~is_ood), ("OOD", test & is_ood), ("mixed", test)]:
            auc = roc_auc_score(y[m], score[m]) if 0 < y[m].mean() < 1 else np.nan
            auc_rows.append(dict(L1=L1, L2=L2, subset=name, auc=auc, pos_rate=y[m].mean(),
                                 recall_pass1=r1[m].mean(), recall_pass2=r2[m].mean()))
        info[(L1, L2)] = dict(mu=cp.asarray(sc.mean_, cp.float32), sd=cp.asarray(sc.scale_, cp.float32),
                              w=cp.asarray(lr.coef_[0], cp.float32), b=float(lr.intercept_[0]),
                              train_scores=score[train], oracle_mask=(r2 > r1),
                              coef=dict(zip(FEAT_NAMES, np.round(lr.coef_[0], 3))))
    return info, pd.DataFrame(auc_rows)


# ---------- per-batch step functions: return (neighbors, number of re-runs) ----------
def step_fixed(S, L):
    def f(Qb, s):
        _, n = S(Qb, L, K)
        return n, 0
    return f


def model_selector(inf, thr):
    def f(d1, Qb, s):
        if thr == np.inf:
            return cp.empty(0, dtype=cp.int64)
        if thr == -np.inf:
            return cp.arange(Qb.shape[0])
        z = ((gpu_features(d1, Qb) - inf["mu"]) / inf["sd"]) @ inf["w"] + inf["b"]
        return cp.flatnonzero(z > thr)
    return f


def mask_selector(mask_stream):
    def f(d1, Qb, s):
        return cp.asarray(np.flatnonzero(mask_stream[s:s + Qb.shape[0]]))
    return f


def step_two_pass(S, L1, L2, sel_fn):
    def f(Qb, s):
        d1, n1 = S(Qb, L1, K_FEAT)
        idx = sel_fn(d1, Qb, s)
        n = n1[:, :K].copy()
        m = int(idx.size)
        if m:
            _, n2 = S(cp.ascontiguousarray(Qb[idx]), L2, K)
            n[idx] = n2
        return n, m
    return f


def step_router(S, Lid, Lood, ood_stream):
    def f(Qb, s):
        m = ood_stream[s:s + Qb.shape[0]]
        n = None
        for sub, L in ((np.flatnonzero(~m), Lid), (np.flatnonzero(m), Lood)):
            if len(sub) == 0:
                continue
            sd = cp.asarray(sub)
            _, nn = S(cp.ascontiguousarray(Qb[sd]), L, K)
            if n is None:
                n = cp.empty((Qb.shape[0], K), dtype=nn.dtype)
            n[sd] = nn
        return n, 0
    return f


def warmup_all(S, Qd, Ls, info):
    """Touch every (itopk, k, batch size) combination once so no first-call / kernel-setup cost
    lands inside a timed run. Small odd batch sizes matter: pass 2 runs on whatever subset was selected."""
    sizes = [1, 2, 3, 5, 8, 13, 16, 32, 64, 100, 128, 256, 333, 512, 1024]
    for L in sorted(Ls):
        for k in (K, K_FEAT):
            if k <= L:
                for b in sizes:
                    S(Qd[:b], L, k)
    for inf in info.values():
        for b in sizes:
            d, _ = S(Qd[:b], 32, K_FEAT)
            z = ((gpu_features(d, Qd[:b]) - inf["mu"]) / inf["sd"]) @ inf["w"] + inf["b"]
            idx = cp.flatnonzero(z > 0)
            _ = cp.ascontiguousarray(Qd[:b][idx])
    sync()


def timed(Qs, B, step, repeats, mon=None):
    """Run the whole stream `repeats` times; return the run with the median total time.
    If a GpuMonitor is given, the clock is sampled after every batch, outside the timed region."""
    n_q = Qs.shape[0]
    step(Qs[:min(B, n_q)], 0)  # warm-up, untimed
    sync()
    if mon is not None:
        mon.reset()
    runs = []
    for _ in range(repeats):
        out = np.empty((n_q, K), dtype=np.int64)
        lat, reruns = [], 0
        for s in range(0, n_q, B):
            Qb = Qs[s:s + B]
            sync()
            t = time.perf_counter()
            n, rr = step(Qb, s)
            sync()
            lat.append(time.perf_counter() - t)
            if mon is not None:
                mon.sample()
            out[s:s + Qb.shape[0]] = cp.asnumpy(n[:, :K])
            reruns += rr
        lat = np.array(lat)
        runs.append((lat.sum(), out, lat, reruns))
    runs.sort(key=lambda x: x[0])
    _, out, lat, reruns = runs[len(runs) // 2]
    return out, lat, reruns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", default=None, help="comma list, e.g. 1024 (default: all)")
    ap.add_argument("--cooldown", type=float, default=0.0, help="seconds to idle between configs")
    ap.add_argument("--out", default=None, help="csv name in DRIVE_DIR (default bench_v2.csv)")
    a = ap.parse_args()

    if a.smoke:
        pairs, batches, cap = [(32, 128)], [32, 1024], {32: 2048, 1024: 4096}
        fixed_L, fracs = [32, 64, 128, 256], [0, 0.1, 0.3, 1.0]
        router = [(32, 128), (32, 256)]
        out_csv = f"{DRIVE}/bench_smoke_v2.csv"
    else:
        pairs = [(32, 128), (32, 256), (48, 128), (48, 256)]
        batches, cap = [1, 32, 128, 1024], {1: 500, 32: 4096, 128: 10000, 1024: 10000}
        fixed_L = [16, 24, 32, 48, 64, 96, 128, 192, 256]
        fracs = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0]
        router = [(i, o) for i in [16, 24, 32, 48] for o in [64, 96, 128, 192, 256]]
        out_csv = f"{DRIVE}/bench_v2.csv"
    if a.batches:
        batches = [int(b) for b in a.batches.split(",")]
    if a.out:
        out_csv = f"{DRIVE}/{a.out}"
    mon = GpuMonitor()

    Q, gt, is_ood = load_queries()
    gt = gt[:, :K]
    S = Searcher(cagra.load(f"{LOCAL}/cagra.idx"))
    Qd = cp.asarray(Q)

    rng = np.random.default_rng(0)
    test = np.zeros(len(Q), bool)
    for flag in (False, True):
        ids = np.flatnonzero(is_ood == flag)
        rng.shuffle(ids)
        test[ids[: len(ids) // 2]] = True

    print("training selectors on pass-1 output features ...")
    info, auc = prepare_selectors(S, Qd, gt, is_ood, test, pairs)
    auc.to_csv(f"{DRIVE}/selector_auc{'_smoke' if a.smoke else ''}.csv", index=False)
    print(auc.round(4).to_string(index=False))
    for p, inf in info.items():
        print(f"selector {p} weights:", inf["coef"])

    all_L = set(fixed_L) | {p[0] for p in pairs} | {p[1] for p in pairs} | {x for r in router for x in r}
    print("warming up all kernel configurations ...")
    warmup_all(S, Qd, all_L, info)

    tid, tood = np.flatnonzero(test & ~is_ood), np.flatnonzero(test & is_ood)
    workloads = {"ID": rng.permutation(tid), "OOD": rng.permutation(tood),
                 "mixed": rng.permutation(np.r_[tid, tood])}

    done = set(pd.read_csv(out_csv)["key"]) if os.path.exists(out_csv) else set()
    print(f"\nbenchmark -> {out_csv} ({len(done)} runs already done)")
    for wname, order in workloads.items():
        for B in batches:
            o = order[: cap[B]]
            Qs = cp.ascontiguousarray(Qd[cp.asarray(o)])
            configs = [(f"fixed|{L}", dict(method="fixed", L=L), step_fixed(S, L)) for L in fixed_L]
            for L1, L2 in pairs:
                inf = info[(L1, L2)]
                for fr in fracs:
                    thr = np.inf if fr == 0 else (-np.inf if fr == 1 else
                                                  float(np.quantile(inf["train_scores"], 1 - fr)))
                    configs.append((f"two_pass|{L1}|{L2}|{fr}", dict(method="two_pass", L1=L1, L2=L2, frac=fr),
                                    step_two_pass(S, L1, L2, model_selector(inf, thr))))
                configs.append((f"oracle|{L1}|{L2}", dict(method="two_pass_oracle", L1=L1, L2=L2),
                                step_two_pass(S, L1, L2, mask_selector(inf["oracle_mask"][o]))))
            if wname == "mixed":
                for li, lo in router:
                    configs.append((f"router|{li}|{lo}", dict(method="router(true label)", Lid=li, Lood=lo),
                                    step_router(S, li, lo, is_ood[o])))

            # random order within the block, so any slow period hits all methods alike
            order_rng = np.random.default_rng(zlib.crc32(f"{wname}|{B}".encode()))
            configs = [configs[i] for i in order_rng.permutation(len(configs))]
            for key, meta, step in configs:
                full = f"{wname}|{B}|{key}"
                if full in done:
                    continue
                if a.cooldown > 0:
                    time.sleep(a.cooldown)
                out, lat, rr = timed(Qs, B, step, a.repeats, mon)
                vals = dict(key=full, workload=wname, B=B, recall=recall_at_k(out, gt[o]).mean(),
                            qps=len(o) / lat.sum(), lat_mean_ms=1000 * lat.mean(),
                            lat_p95_ms=1000 * np.percentile(lat, 95), rerun_rate=rr / len(o), n_q=len(o),
                            **meta, **mon.summary())
                row = pd.DataFrame([{c: vals.get(c, np.nan) for c in COLS}])
                row.to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
                print(f"{full:40s} recall={vals['recall']:.4f} qps={vals['qps']:9.0f} "
                      f"p95={vals['lat_p95_ms']:7.2f}ms rerun={vals['rerun_rate']:.2f} "
                      f"sm={vals['sm_mhz_mean']:.0f}MHz T={vals['temp_c_max']:.0f}C "
                      f"slow={vals['throttled_frac']:.2f}", flush=True)
    print("done")


if __name__ == "__main__":
    main()