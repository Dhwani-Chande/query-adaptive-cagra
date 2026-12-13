"""Shared config for the Colab GPU phase."""
import os
import numpy as np

# Big files (1M base vectors, CAGRA index) live on the Colab disk and are recreated each session.
LOCAL = os.environ.get("LOCAL_DIR", "/content/work")
# Small files that must survive disconnects (queries, ground truth, benchmark results) go to Drive.
DRIVE = os.environ.get("DRIVE_DIR", "/content/drive/MyDrive/VectorDB/gpu_results")
os.makedirs(LOCAL, exist_ok=True)
os.makedirs(DRIVE, exist_ok=True)

METRIC = "inner_product"   # T2I is an inner-product dataset
K = 10
DIM = 200
N_BASE = 1_000_000
N_ID = 10_000              # held-out images -> ID queries
N_OOD = 10_000             # text embeddings -> OOD queries


def read_rows(path, start, rows):
    """Read rows [start, start+rows) of an .fbin file (8-byte header)."""
    return np.fromfile(path, dtype=np.float32, count=rows * DIM,
                       offset=8 + start * DIM * 4).reshape(rows, DIM)


def recall_at_k(found, gt, k=K):
    f = np.asarray(found)[:, :k].astype(np.int64)
    g = np.asarray(gt)[:, :k].astype(np.int64)
    return (f[:, :, None] == g[:, None, :]).any(-1).sum(1) / k


def load_queries():
    z = np.load(os.path.join(DRIVE, "queries_gt.npz"))
    return z["queries"], z["gt"], z["is_ood"]
