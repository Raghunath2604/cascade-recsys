"""Interference simulators with EXACT ground truth.

Both worlds expose: n, outcomes(T, rng), pre_covariate(rng), global_effect(), labels (interference clusters).
The target of inference is the global (total) treatment effect: mean outcome if EVERYONE were treated minus mean
outcome if NOBODY were treated. A naive A/B test estimates something else whenever units interact.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .graph import degrees, sbm


@dataclass
class NetworkWorld:
    """Outcome_i = base_i + tau T_i + gamma * (share of i's neighbours treated) + noise  (positive spillover)."""
    A: sparse.csr_matrix
    labels: np.ndarray
    tau: float = 0.3
    gamma: float = 0.4
    sigma: float = 1.0
    unit_sd: float = 1.0
    cluster_sd: float = 0.5
    seed: int = 0
    base: np.ndarray = field(init=False)
    deg: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + 10_000)
        u = rng.normal(0, self.cluster_sd, self.labels.max() + 1)
        self.base = rng.normal(0, self.unit_sd, self.n) + u[self.labels]
        self.deg = degrees(self.A)

    @property
    def n(self) -> int:
        return self.A.shape[0]

    def exposure(self, t: np.ndarray) -> np.ndarray:
        return (self.A @ t) / np.maximum(self.deg, 1)

    def outcomes(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.base + self.tau * t + self.gamma * self.exposure(t) + rng.normal(0, self.sigma, self.n)

    def pre_covariate(self, rng: np.random.Generator) -> np.ndarray:
        """Pre-experiment outcome: same baseline, fresh noise, no treatment (the CUPED covariate)."""
        return self.base + rng.normal(0, self.sigma, self.n)

    def global_effect(self) -> float:
        ones, zeros = np.ones(self.n), np.zeros(self.n)
        y1 = self.base + self.tau * ones + self.gamma * self.exposure(ones)
        y0 = self.base + self.tau * zeros + self.gamma * self.exposure(zeros)
        return float(np.mean(y1 - y0))

    @classmethod
    def make(cls, n: int = 3000, n_blocks: int = 30, p_in: float = 0.12, p_out: float = 0.0015, seed: int = 0, **kw) -> "NetworkWorld":
        a, block = sbm(n, n_blocks, p_in, p_out, np.random.default_rng(seed))
        return cls(a, block, seed=seed, **kw)


@dataclass
class MarketplaceWorld:
    """Units in a segment compete for limited supply: treatment raises demand but supply caps total sales.

    d_i = d0_i (1 + lift T_i);  D_m = sum of d_i in segment m;  outcome_i = d_i * min(1, S_m / D_m) + noise,
    with S_m = supply_ratio * (baseline demand of segment m). With supply_ratio = 1 a global launch sells nothing
    extra (global effect 0) while a unit-level A/B test shows a large 'lift'.
    """
    labels: np.ndarray
    lift: float = 0.2
    supply_ratio: float = 1.0
    sigma: float = 0.2
    seed: int = 0
    d0: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed + 20_000)
        self.d0 = np.exp(rng.normal(0, 0.4, self.n))
        self.supply = self.supply_ratio * np.bincount(self.labels, weights=self.d0)

    @property
    def n(self) -> int:
        return len(self.labels)

    def _sales(self, t: np.ndarray) -> np.ndarray:
        d = self.d0 * (1 + self.lift * t)
        tot = np.bincount(self.labels, weights=d)
        return d * np.minimum(1.0, self.supply / tot)[self.labels]

    def outcomes(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self._sales(t) + rng.normal(0, self.sigma, self.n)

    def pre_covariate(self, rng: np.random.Generator) -> np.ndarray:
        return self._sales(np.zeros(self.n)) + rng.normal(0, self.sigma, self.n)

    def global_effect(self) -> float:
        return float(np.mean(self._sales(np.ones(self.n)) - self._sales(np.zeros(self.n))))

    @classmethod
    def make(cls, n: int = 4000, n_segments: int = 80, seed: int = 0, **kw) -> "MarketplaceWorld":
        return cls(np.repeat(np.arange(n_segments), n // n_segments), seed=seed, **kw)
