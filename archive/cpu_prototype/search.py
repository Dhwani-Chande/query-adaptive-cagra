"""CAGRA-like single-query graph search with per-iteration tracing.

Mirrors CAGRA's search loop:
  - random initial nodes, internal top-k buffer of size itopk (L)
  - each iteration: pick `width` best unexpanded nodes as parents, mark expanded,
    gather their graph neighbors, skip visited (CAGRA uses a hash table), compute distances,
    merge into the buffer keeping best L
  - stop when every node in the buffer is expanded (or max_iters)

Because the search is deterministic for a given query, the state after iteration t of a
long run is exactly the state of a search stopped at t. So one traced run gives labels and
features for every possible stopping point.
"""
import numpy as np

TRACE_COLS = ["it", "n_dist", "d_best", "d_k", "n_unexp", "n_unexp_topk",
              "best_unexp_d", "n_new", "recall"]


class CagraLikeSearch:
    def __init__(self, X, graph, metric="ip", itopk=128, width=4, k=10,
                 max_iters=1000, n_init=None, seed=0):
        assert itopk >= k
        self.X, self.graph, self.metric = X, graph, metric
        self.L, self.W, self.k, self.max_iters = itopk, width, k, max_iters
        self.n = X.shape[0]
        n_init = n_init if n_init is not None else max(itopk, width * graph.shape[1])
        self.n_init = min(n_init, self.n)
        self.seed = seed
        self.x_sq = (X * X).sum(1) if metric == "l2" else None

    def _dist(self, q, q_sq, ids):
        ip = self.X[ids] @ q
        if self.metric == "ip":
            return -ip
        return np.maximum(q_sq + self.x_sq[ids] - 2.0 * ip, 0.0)

    def _snapshot(self, it, n_dist, ids, dist, exp, n_new, gt_k):
        k = self.k
        un = np.flatnonzero(~exp)
        rec = np.isin(ids[:k], gt_k).sum() / k if gt_k is not None else np.nan
        return ((it, n_dist, float(dist[0]), float(dist[k - 1]), len(un),
                 int((~exp[:k]).sum()), float(dist[un[0]]) if len(un) else np.inf,
                 n_new, rec), ids[:k].astype(np.int32).copy())

    def search(self, q, qidx, gt=None, trace=False):
        L, W, k = self.L, self.W, self.k
        q = np.ascontiguousarray(q, dtype=np.float32)
        q_sq = float(q @ q)
        rng = np.random.default_rng(self.seed * 1_000_003 + int(qidx))
        visited = np.zeros(self.n, dtype=bool)
        init = rng.choice(self.n, size=self.n_init, replace=False)
        visited[init] = True
        d = self._dist(q, q_sq, init)
        n_dist = len(init)
        o = np.argsort(d, kind="stable")[:L]
        ids, dist = init[o], d[o]
        exp = np.zeros(len(ids), dtype=bool)
        n_new = len(ids)
        gt_k = None if gt is None else gt[:k]
        rows, topks = [], []
        it = 0
        while True:
            if trace:
                r, tk = self._snapshot(it, n_dist, ids, dist, exp, n_new, gt_k)
                rows.append(r)
                topks.append(tk)
            unexp = np.flatnonzero(~exp)
            if len(unexp) == 0 or it >= self.max_iters:
                break
            par = unexp[:W]
            exp[par] = True
            nb = np.unique(self.graph[ids[par]].ravel())
            nb = nb[~visited[nb]]
            visited[nb] = True
            it += 1
            if len(nb) == 0:
                n_new = 0
                continue
            dn = self._dist(q, q_sq, nb)
            n_dist += len(nb)
            all_ids = np.concatenate([ids, nb])
            all_d = np.concatenate([dist, dn])
            all_e = np.concatenate([exp, np.zeros(len(nb), dtype=bool)])
            o = np.argsort(all_d, kind="stable")[:L]
            n_new = int((o >= len(ids)).sum())
            ids, dist, exp = all_ids[o], all_d[o], all_e[o]

        final = dict(iters=it, n_dist=n_dist,
                     recall=(np.isin(ids[:k], gt_k).sum() / k) if gt_k is not None else np.nan,
                     converged=bool(exp.all()))
        return final, rows, topks
