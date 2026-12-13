#!/usr/bin/env python3
"""Build base set, ID queries (held-out images), OOD queries (text), and exact ground truth."""
import argparse
import numpy as np
from common import read_fbin, knn_bruteforce


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_file", default="data/t2i_base.partial.fbin")
    ap.add_argument("--query_file", default="data/t2i_query.partial.fbin")
    ap.add_argument("--n_base", type=int, default=100_000)
    ap.add_argument("--n_id", type=int, default=2000)
    ap.add_argument("--n_ood", type=int, default=2000)
    ap.add_argument("--metric", default="ip", choices=["ip", "l2"])
    ap.add_argument("--gt_k", type=int, default=100)
    ap.add_argument("--out", default="data/data.npz")
    a = ap.parse_args()

    imgs = read_fbin(a.base_file, max_rows=a.n_base + a.n_id)
    assert len(imgs) >= a.n_base + a.n_id, f"only {len(imgs)} image rows; download more"
    base = np.ascontiguousarray(imgs[: a.n_base])
    q_id = imgs[a.n_base: a.n_base + a.n_id]          # same distribution, not indexed
    q_ood = read_fbin(a.query_file, max_rows=a.n_ood)  # text embeddings
    assert len(q_ood) >= a.n_ood

    Q = np.ascontiguousarray(np.vstack([q_id, q_ood]).astype(np.float32))
    is_ood = np.r_[np.zeros(len(q_id), bool), np.ones(len(q_ood), bool)]

    print(f"base {base.shape}, queries {Q.shape} (ID={len(q_id)}, OOD={len(q_ood)}), metric={a.metric}")
    print("computing exact ground truth ...")
    gt_ids, gt_d = knn_bruteforce(Q, base, a.gt_k, a.metric, batch=256)

    # quick diagnostics: how different are OOD queries?
    nb = np.linalg.norm(base, axis=1)
    for name, m in [("ID", ~is_ood), ("OOD", is_ood)]:
        nq = np.linalg.norm(Q[m], axis=1)
        print(f"[{name}] query norm mean={nq.mean():.3f} | top1 dist mean={gt_d[m, 0].mean():.4f} "
              f"| top10 dist mean={gt_d[m, 9].mean():.4f}")
    print(f"base norm mean={nb.mean():.3f}")

    np.savez(a.out, base=base, queries=Q, is_ood=is_ood, gt_ids=gt_ids, gt_dists=gt_d,
             metric=np.array(a.metric))
    print("saved", a.out)


if __name__ == "__main__":
    main()
