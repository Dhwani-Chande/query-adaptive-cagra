#!/usr/bin/env python3
"""Download 1M T2I base vectors + queries, compute exact ground truth on GPU (saved to Drive)."""
import os
import subprocess
import numpy as np
import cupy as cp
from cuvs.neighbors import brute_force
from gpu_common import LOCAL, DRIVE, METRIC, DIM, N_BASE, N_ID, N_OOD, read_rows

URL = "https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I"


def fetch(remote, local, rows):
    nbytes = 8 + rows * DIM * 4
    if os.path.exists(local) and os.path.getsize(local) == nbytes:
        print("already have", local)
        return
    subprocess.run(["curl", "-fL", "--max-filesize", str(nbytes + 1024), "-r", f"0-{nbytes - 1}",
                    "-o", local, f"{URL}/{remote}"], check=True)
    assert os.path.getsize(local) == nbytes, f"size mismatch for {local}"


def main():
    base_f, q_f = f"{LOCAL}/base.fbin", f"{LOCAL}/query.fbin"
    fetch("base.1B.fbin", base_f, N_BASE + N_ID)        # ~808 MB
    fetch("query.public.100K.fbin", q_f, N_OOD)         # ~8 MB

    gt_path = f"{DRIVE}/queries_gt.npz"
    if os.path.exists(gt_path):
        print("ground truth already on Drive:", gt_path)
        return

    X = cp.asarray(read_rows(base_f, 0, N_BASE))
    Q = np.vstack([read_rows(base_f, N_BASE, N_ID), read_rows(q_f, 0, N_OOD)]).astype(np.float32)
    is_ood = np.r_[np.zeros(N_ID, bool), np.ones(N_OOD, bool)]

    print("exact ground truth with cuVS brute force ...")
    bf = brute_force.build(X, metric=METRIC)
    gt = np.empty((len(Q), 100), dtype=np.int64)
    for s in range(0, len(Q), 256):
        _, n = brute_force.search(bf, cp.asarray(Q[s:s + 256]), 100)
        gt[s:s + 256] = cp.asnumpy(cp.asarray(n))

    # sanity: brute force top-1 must equal the argmax inner product
    top = cp.asnumpy((cp.asarray(Q[:8]) @ X.T).argmax(axis=1))
    print("top-1 sanity check (should be 1.0):", (top == gt[:8, 0]).mean())

    np.savez(gt_path, queries=Q, gt=gt, is_ood=is_ood)
    print("saved", gt_path)


if __name__ == "__main__":
    main()
