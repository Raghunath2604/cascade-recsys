"""Randomisation designs. A design draws a treatment vector."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bernoulli(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """Independent coin flips (the share varies, which is what makes SRM checks meaningful)."""
    return (rng.random(n) < p).astype(int)


def complete(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """Exactly round(n p) treated units."""
    t = np.zeros(n, dtype=int)
    t[rng.choice(n, int(round(n * p)), replace=False)] = 1
    return t


def cluster(labels: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Treat whole clusters: a random permutation of clusters is filled until ~p of the UNITS are treated."""
    ids, inv, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    if len(ids) < 4:
        raise ValueError(f"only {len(ids)} cluster(s): the graph has no usable community structure, so cluster randomisation is not viable")
    order = rng.permutation(len(ids))
    treated = np.zeros(len(ids), dtype=int)
    cum = np.cumsum(sizes[order])
    treated[order[cum <= p * len(labels)]] = 1
    if treated.sum() == 0 or treated.sum() == len(ids):          # always keep both arms
        treated[order[0]] = 1 - treated[order[0]]
    return treated[inv]


@dataclass
class Design:
    kind: str                       # "unit" or "cluster"
    labels: np.ndarray | None = None
    p: float = 0.5

    def assign(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.kind == "unit":
            return bernoulli(n, self.p, rng)
        if self.kind == "cluster":
            return cluster(self.labels, self.p, rng)
        raise ValueError(f"unknown design {self.kind}")

    @property
    def randomises_clusters(self) -> bool:
        return self.kind == "cluster"
