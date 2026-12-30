"""Estimators with design-appropriate uncertainty. Every estimator returns an `Estimate`."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class Estimate:
    method: str
    est: float
    se: float
    lo: float
    hi: float
    p: float
    n: int
    extra: dict = field(default_factory=dict)

    def covers(self, truth: float) -> bool:
        return self.lo <= truth <= self.hi


def _finish(method: str, est: float, se: float, dof: float, n: int, alpha: float, extra: dict | None = None) -> Estimate:
    if se <= 0 or not np.isfinite(se):
        return Estimate(method, est, 0.0, est, est, 1.0, n, extra or {})
    q = stats.t.ppf(1 - alpha / 2, max(dof, 1.0))
    return Estimate(method, est, se, est - q * se, est + q * se, float(2 * stats.t.sf(abs(est / se), max(dof, 1.0))), n, extra or {})


def diff_in_means(y, t, alpha: float = 0.05) -> Estimate:
    """Welch difference in means. Correct only if units do not interact and assignment is per unit."""
    y, t = np.asarray(y, float), np.asarray(t)
    a, b = y[t == 1], y[t == 0]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return _finish("difference in means", float(a.mean() - b.mean()), se, dof, len(y), alpha)


def cuped_adjust(y, x) -> tuple[np.ndarray, float]:
    """Y' = Y - theta (X - mean X), theta pooled across arms. X must be measured BEFORE assignment."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)) if np.var(x) > 0 else 0.0
    return y - theta * (x - x.mean()), theta


def cuped(y, t, x, alpha: float = 0.05) -> Estimate:
    ya, theta = cuped_adjust(y, x)
    e = diff_in_means(ya, t, alpha)
    e.method = "CUPED"
    e.extra = {"theta": theta, "variance_reduction": float(1 - np.var(ya, ddof=1) / np.var(y, ddof=1))}
    return e


def cluster_ratio(y, t, cluster, alpha: float = 0.05, label: str = "cluster-level ratio") -> Estimate:
    """Hajek ratio estimator for cluster-randomised designs with a linearised cluster-robust variance.

    The unit of randomisation is the cluster, so the unit of inference is the cluster: this keeps confidence
    intervals honest when outcomes within a cluster are correlated (intra-cluster correlation).
    """
    y, t, c = np.asarray(y, float), np.asarray(t), np.asarray(cluster)
    ids, inv = np.unique(c, return_inverse=True)
    n = np.bincount(inv).astype(float)
    tsum = np.bincount(inv, weights=t)
    if not np.all((tsum == 0) | (tsum == n)):
        raise ValueError("treatment varies within a cluster: this estimator needs cluster-level assignment")
    s = np.bincount(inv, weights=y)
    arm = (tsum > 0).astype(int)
    mus, vs, gs = {}, {}, {}
    for a in (0, 1):
        m = arm == a
        g = int(m.sum())
        if g < 2:
            raise ValueError("need at least two clusters per arm")
        mu = s[m].sum() / n[m].sum()
        e = s[m] - mu * n[m]
        mus[a], gs[a] = mu, g
        vs[a] = g / (g - 1) * float((e ** 2).sum()) / float(n[m].sum()) ** 2
    est = float(mus[1] - mus[0])
    return _finish(label, est, float(np.sqrt(vs[0] + vs[1])), gs[0] + gs[1] - 2, len(y), alpha, {"clusters": (gs[0], gs[1])})


def cluster_cuped(y, t, x, cluster, alpha: float = 0.05) -> Estimate:
    ya, theta = cuped_adjust(y, x)
    e = cluster_ratio(ya, t, cluster, alpha, "cluster-level ratio + CUPED")
    e.extra.update({"theta": theta, "variance_reduction": float(1 - np.var(ya, ddof=1) / np.var(y, ddof=1))})
    return e


def exposure_regression(y, t, f, share_connected: float, alpha: float = 0.05) -> Estimate:
    """Model-based estimate of the GLOBAL effect from y ~ 1 + T + f (f = share of neighbours treated).

    Global effect = beta_T + beta_f * share_connected. Unbiased only if the exposure-response is linear; the
    robust (HC1) variance ignores dependence between neighbours, so its interval is approximate (too narrow).
    """
    y, t, f = (np.asarray(v, float) for v in (y, t, f))
    X = np.column_stack([np.ones(len(y)), t, f])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * r[:, None] ** 2).T @ X
    cov = len(y) / (len(y) - 3) * xtx_inv @ meat @ xtx_inv
    w = np.array([0.0, 1.0, share_connected])
    return _finish("exposure regression (model-based)", float(w @ beta), float(np.sqrt(w @ cov @ w)), len(y) - 3, len(y), alpha,
                   {"beta_direct": float(beta[1]), "beta_spillover": float(beta[2])})
