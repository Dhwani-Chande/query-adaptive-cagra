#!/usr/bin/env python3
"""CAGRA-style graph on CPU (Ootomo et al., ICDE 2024, Sec. graph optimization):
  1) initial kNN graph (exact here, NN-descent in CAGRA)
  2) rank-based reordering: drop edges X->Y with many detours X->Z->Y
     where max(rank(X->Z), rank(Z->Y)) < rank(X->Y)
  3) reverse-edge addition: half forward edges + up to half reverse edges
"""
import argparse
import time
import numpy as np
from common import knn_bruteforce


def detour_counts(knn, batch=128):
    n, K = knn.shape
    lt = np.arange(K)[:, None] < np.arange(K)[None, :]  # lt[a, i] = a < i
    out = np.empty((n, K), dtype=np.int16)
    t0 = time.time()
    for s in range(0, n, batch):
        e = min(n, s + batch)
        N = knn[s:e]                                   # (B, K): X's list, index i = rank(X->Y)
        sub = knn[N]                                   # (B, K, K): sub[b, j, p] = p-th nbr of Z=N[b, j]
        eq = sub[:, :, :, None] == N[:, None, None, :]  # (B, j, p, i): Z's p-th nbr is Y_i
        eq &= lt[None, None, :, :]                     # rank(Z->Y)=p < i
        anyp = eq.any(axis=2)                          # (B, j, i)
        anyp &= lt[None, :, :]                         # rank(X->Z)=j < i
        out[s:e] = anyp.sum(axis=1)
        if (s // batch) % 100 == 0:
            print(f"  detour {e}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    return out


def rank_prune(knn, detour, degree):
    K = knn.shape[1]
    score = detour.astype(np.int64) * K + np.arange(K)[None, :]  # fewer detours first, then rank
    order = np.argsort(score, axis=1, kind="stable")[:, :degree]
    return np.take_along_axis(knn, order, 1)


def add_reverse_edges(pruned):
    n, d = pruned.shape
    half = d // 2
    src = np.repeat(np.arange(n, dtype=np.int64), d)
    dst = pruned.ravel().astype(np.int64)
    rank = np.tile(np.arange(d), n)
    o = np.lexsort((rank, dst))  # group by dst, ordered by forward rank
    src, dst = src[o], dst[o]
    starts = np.searchsorted(dst, np.arange(n), side="left")
    ends = np.searchsorted(dst, np.arange(n), side="right")
    graph = np.empty_like(pruned)
    for x in range(n):
        fwd = pruned[x]
        out = [int(v) for v in fwd[:half]]
        seen = set(out)
        seen.add(x)
        for r in src[starts[x]: min(ends[x], starts[x] + d)]:
            if len(out) >= d:
                break
            r = int(r)
            if r not in seen:
                out.append(r)
                seen.add(r)
        for v in fwd[half:]:
            if len(out) >= d:
                break
            v = int(v)
            if v not in seen:
                out.append(v)
                seen.add(v)
        while len(out) < d:
            out.append(out[0])  # duplicate padding is harmless (visited set dedups)
        graph[x] = out
    return graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/data.npz")
    ap.add_argument("--init_k", type=int, default=64)
    ap.add_argument("--degree", type=int, default=32)
    ap.add_argument("--out", default="data/graph.npy")
    a = ap.parse_args()

    D = np.load(a.data)
    X, metric = D["base"], str(D["metric"])
    t = time.time()
    print("1) exact kNN graph ...")
    knn, _ = knn_bruteforce(X, X, a.init_k, metric, exclude_self=True)
    print(f"   done {time.time() - t:.0f}s")
    print("2) rank-based reordering ...")
    det = detour_counts(knn)
    pruned = rank_prune(knn, det, a.degree)
    print("3) reverse edges ...")
    graph = add_reverse_edges(pruned).astype(np.int32)

    indeg = np.bincount(graph.ravel(), minlength=len(X))
    print(f"graph {graph.shape} | in-degree min={indeg.min()} median={int(np.median(indeg))} "
          f"max={indeg.max()} | nodes with in-degree 0: {(indeg == 0).sum()}")
    np.save(a.out, graph)
    print("saved", a.out, f"total {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
