"""Synthetic networks and clustering (numpy/scipy only)."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def sbm(n: int, n_blocks: int, p_in: float, p_out: float, rng: np.random.Generator) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Stochastic block model: dense communities, sparse links between them. Returns (adjacency, block id)."""
    sizes = np.full(n_blocks, n // n_blocks)
    sizes[: n % n_blocks] += 1
    block = np.repeat(np.arange(n_blocks), sizes)
    rows, cols = [], []
    for i in range(0, n, 512):
        p = np.where(block[i:i + 512, None] == block[None, :], p_in, p_out)
        r, c = np.nonzero(rng.random(p.shape) < p)
        r = r + i
        keep = c > r
        rows.append(r[keep]); cols.append(c[keep])
    r, c = np.concatenate(rows), np.concatenate(cols)
    a = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    return (a + a.T).tocsr(), block


def degrees(a: sparse.csr_matrix) -> np.ndarray:
    return np.asarray(a.sum(axis=1)).ravel()


def label_propagation(a: sparse.csr_matrix, rng: np.random.Generator, max_iter: int = 30) -> np.ndarray:
    """Asynchronous label propagation: each node adopts its neighbours' most frequent label."""
    n = a.shape[0]
    labels = np.arange(n)
    ip, ix = a.indptr, a.indices
    for _ in range(max_iter):
        changed = 0
        for i in rng.permutation(n):
            nb = ix[ip[i]:ip[i + 1]]
            if len(nb) == 0:
                continue
            vals, cnt = np.unique(labels[nb], return_counts=True)
            best = vals[cnt == cnt.max()]
            if labels[i] in best:
                continue
            labels[i] = best[rng.integers(len(best))]
            changed += 1
        if changed == 0:
            break
    return np.unique(labels, return_inverse=True)[1]


def edge_cut_fraction(a: sparse.csr_matrix, labels: np.ndarray) -> float:
    """Share of edges whose endpoints are in different clusters (lower = better containment of spillovers)."""
    r, c = a.nonzero()
    return float(np.mean(labels[r] != labels[c])) if len(r) else 0.0


def purity(labels: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of nodes whose cluster's majority true block equals their own block."""
    ok = 0
    for c in np.unique(labels):
        ok += np.bincount(truth[labels == c]).max()
    return ok / len(labels)
