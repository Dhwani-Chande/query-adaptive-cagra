#!/usr/bin/env python3
"""Build cuVS CAGRA on 1M vectors, save it locally, and print a quick recall check."""
import time
import numpy as np
import cupy as cp
from cuvs.neighbors import cagra
from gpu_common import LOCAL, METRIC, N_BASE, K, read_rows, load_queries, recall_at_k


def main():
    X = cp.asarray(read_rows(f"{LOCAL}/base.fbin", 0, N_BASE))
    params = cagra.IndexParams(metric=METRIC, intermediate_graph_degree=128, graph_degree=64)
    t = time.time()
    idx = cagra.build(params, X)
    cp.cuda.Device().synchronize()
    print(f"CAGRA build: {time.time() - t:.1f}s")
    cagra.save(f"{LOCAL}/cagra.idx", idx, include_dataset=True)
    print("saved", f"{LOCAL}/cagra.idx")

    Q, gt, is_ood = load_queries()
    Qd = cp.asarray(Q)
    for L in [32, 64, 128, 256]:
        _, n = cagra.search(cagra.SearchParams(itopk_size=L), idx, Qd, K)
        r = recall_at_k(cp.asnumpy(cp.asarray(n)), gt)
        print(f"itopk={L:4d}: recall@10 ID={r[~is_ood].mean():.4f}  OOD={r[is_ood].mean():.4f}")


if __name__ == "__main__":
    main()
