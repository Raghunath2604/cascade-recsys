"""Trust diagnostics: SRM, balance, A/A, ICC and design effect, power, multiple testing."""
from __future__ import annotations

import numpy as np
from scipy import stats


def srm_p_value(n_control: int, n_treatment: int, expected_treatment_share: float = 0.5) -> float:
    """Chi-square test of the observed arm sizes against the planned split. Small p = broken randomisation."""
    tot = n_control + n_treatment
    exp_t, exp_c = tot * expected_treatment_share, tot * (1 - expected_treatment_share)
    return float(stats.chi2.sf((n_treatment - exp_t) ** 2 / exp_t + (n_control - exp_c) ** 2 / exp_c, 1))


def standardized_mean_difference(x, t) -> float:
    x, t = np.asarray(x, float), np.asarray(t)
    a, b = x[t == 1], x[t == 0]
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


def icc_anova(y, cluster) -> float:
    """One-way ANOVA estimator of the intra-cluster correlation (clipped at 0)."""
    y, c = np.asarray(y, float), np.asarray(cluster)
    ids, inv = np.unique(c, return_inverse=True)
    n_c = np.bincount(inv).astype(float)
    k, n = len(ids), float(len(y))
    means = np.bincount(inv, weights=y) / n_c
    msb = float((n_c * (means - y.mean()) ** 2).sum() / (k - 1))
    msw = float(((y - means[inv]) ** 2).sum() / (n - k))
    m0 = (n - (n_c ** 2).sum() / n) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (m0 - 1) * msw))


def design_effect(mean_cluster_size: float, icc: float) -> float:
    """Variance inflation of cluster randomisation relative to unit randomisation: 1 + (m - 1) icc."""
    return 1.0 + (mean_cluster_size - 1.0) * icc


def mde(sd: float, n_per_arm: float, alpha: float = 0.05, power: float = 0.8) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(2.0 / n_per_arm))


def sample_size_per_arm(sd: float, effect: float, alpha: float = 0.05, power: float = 0.8, deff: float = 1.0) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(2 * (z * sd / effect) ** 2 * deff)


def aa_rejection_rate(assign, outcome, estimator, n_iter: int = 300, alpha: float = 0.05, seed: int = 0) -> float:
    """Re-randomise many times on data with NO treatment: a sound design + estimator rejects ~alpha of the time."""
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(n_iter):
        rej += estimator(outcome, assign(rng)).p < alpha
    return rej / n_iter


def adjust_pvalues(p, method: str = "bh") -> np.ndarray:
    """Multiple-testing adjusted p-values: 'bonferroni', 'holm' or 'bh' (Benjamini-Hochberg, controls the FDR)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    if method == "bonferroni":
        adj = np.minimum(1.0, ps * m)
    elif method == "holm":
        adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * ps))
    elif method == "bh":
        adj = np.minimum(1.0, np.minimum.accumulate((ps * m / (np.arange(m) + 1))[::-1])[::-1])
    else:
        raise ValueError(method)
    out = np.empty(m)
    out[order] = adj
    return out
