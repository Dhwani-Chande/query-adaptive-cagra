"""Shared helpers: fbin reading, distances, brute-force kNN."""
import os
import numpy as np


def read_fbin(path, max_rows=None, start_row=0):
    """Read a (possibly partial / range-downloaded) .fbin file.
    Header: int32 n, int32 d. Body: n*d float32.
    The header of a partial download still says the full n, so we cap by file size."""
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
    n, d = int(n), int(d)
    avail = (os.path.getsize(path) - 8) // (4 * d)
    n = min(n, avail)
    if max_rows is not None:
        n = min(n, start_row + max_rows)
    count = n - start_row
    if count <= 0:
        raise ValueError(f"{path}: no rows available (avail={avail}, start_row={start_row})")
    arr = np.memmap(path, dtype=np.float32, mode="r",
                    offset=8 + start_row * d * 4, shape=(count, d))
    return np.array(arr)


def pairwise_dist(Q, X, metric, x_sq=None):
    """Smaller is better for both metrics. ip -> negative inner product, l2 -> squared L2."""
    ip = Q @ X.T
    if metric == "ip":
        return -ip
    if x_sq is None:
        x_sq = (X * X).sum(1)
    q_sq = (Q * Q).sum(1)
    return np.maximum(q_sq[:, None] + x_sq[None, :] - 2.0 * ip, 0.0)


def knn_bruteforce(Q, X, k, metric, batch=512, exclude_self=False, verbose=True):
    """Exact top-k of each row of Q against X. If exclude_self, Q must be X (row i excludes id i)."""
    n = Q.shape[0]
    x_sq = (X * X).sum(1) if metric == "l2" else None
    I = np.empty((n, k), dtype=np.int32)
    D = np.empty((n, k), dtype=np.float32)
    for s in range(0, n, batch):
        e = min(n, s + batch)
        dist = pairwise_dist(Q[s:e], X, metric, x_sq)
        if exclude_self:
            dist[np.arange(e - s), np.arange(s, e)] = np.inf
        part = np.argpartition(dist, k, axis=1)[:, :k]
        pd_ = np.take_along_axis(dist, part, 1)
        order = np.argsort(pd_, axis=1, kind="stable")
        I[s:e] = np.take_along_axis(part, order, 1)
        D[s:e] = np.take_along_axis(pd_, order, 1)
        if verbose and (s // batch) % 20 == 0:
            print(f"  knn {e}/{n}", flush=True)
    return I, D
