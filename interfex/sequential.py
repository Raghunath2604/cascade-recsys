"""Sequential testing: always-valid inference (mSPRT) and group-sequential boundaries.

Looking at a running A/B test and stopping when p < 0.05 inflates the false-positive rate (with 10 looks, to ~19%).
Two remedies are implemented: (1) group-sequential boundaries with alpha spent across a PLANNED number of looks, and
(2) the mixture sequential probability ratio test (mSPRT), valid at ANY time with no planned looks.
"""
from __future__ import annotations

import functools

import numpy as np
from scipy import optimize, stats


def msprt_log_lambda(theta_hat, v, tau2: float):
    """log likelihood ratio of N(theta, v) data under a N(0, tau2) mixture vs the null theta = 0.

    `v` is the variance of the estimator theta_hat (e.g. sigma^2 (1/n1 + 1/n0)). Reject when Lambda >= 1/alpha.
    """
    theta_hat, v = np.asarray(theta_hat, float), np.asarray(v, float)
    return 0.5 * np.log(v / (v + tau2)) + theta_hat ** 2 * tau2 / (2.0 * v * (v + tau2))


def always_valid_p(log_lam) -> np.ndarray:
    """p_n = min(1, min_{m<=n} 1/Lambda_m): a p-value that stays valid however often you look."""
    return np.minimum(1.0, np.exp(-np.maximum.accumulate(np.asarray(log_lam, float), axis=-1)))


def always_valid_ci(theta_hat, v, tau2: float, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Confidence sequence: theta_hat +- r from inverting the mSPRT, intersected over time so it only shrinks."""
    theta_hat, v = np.asarray(theta_hat, float), np.asarray(v, float)
    r = np.sqrt(2.0 * v * (v + tau2) / tau2 * (np.log(1.0 / alpha) + 0.5 * np.log((v + tau2) / v)))
    return np.maximum.accumulate(theta_hat - r, axis=-1), np.minimum.accumulate(theta_hat + r, axis=-1)


def _no_cross_prob(b: np.ndarray) -> float:
    k = len(b)
    t = np.arange(1, k + 1) / k
    cov = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    return float(stats.multivariate_normal(mean=np.zeros(k), cov=cov, allow_singular=True).cdf(b, lower_limit=-b))


@functools.lru_cache(maxsize=32)
def _bounds(looks: int, alpha: float, kind: str) -> tuple:
    shape = np.sqrt(looks / np.arange(1, looks + 1)) if kind == "obf" else np.ones(looks)
    c = optimize.brentq(lambda c: _no_cross_prob(c * shape) - (1 - alpha), 1.0, 6.0, xtol=1e-4)
    return tuple(c * shape)


def group_sequential_bounds(looks: int, alpha: float = 0.05, kind: str = "obf") -> np.ndarray:
    """Two-sided z boundaries for equally spaced looks. 'obf' = O'Brien-Fleming shape c*sqrt(K/k); 'pocock' = constant c."""
    return np.array(_bounds(looks, alpha, kind))


def peeking_study(R: int = 4000, looks: int = 10, delta_plan: float = 0.2, sigma: float = 1.0, alpha: float = 0.05,
                  effects: tuple[float, ...] = (0.0, 0.2), seed: int = 0) -> dict:
    """Compare stopping rules on streams of normal data with known variance (same simulated paths for every rule).

    n per arm is set so the FIXED test has 80% power at `delta_plan`. Returns the rejection rate (false-positive
    rate when the effect is 0, power otherwise) and the mean share of the planned sample used.
    """
    rng = np.random.default_rng(seed)
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(0.8)
    n_plan = int(np.ceil(2 * (z * sigma / delta_plan) ** 2))
    m = max(n_plan // looks, 2)
    n_cum = m * np.arange(1, looks + 1)
    V = 2 * sigma ** 2
    v = V / n_cum
    pocock, obf = group_sequential_bounds(looks, alpha, "pocock"), group_sequential_bounds(looks, alpha, "obf")
    tau2 = delta_plan ** 2
    zcrit = stats.norm.ppf(1 - alpha / 2)
    out = {"n_per_arm_planned": int(m * looks), "looks": looks, "alpha": alpha, "delta_plan": delta_plan,
           "bounds": {"pocock": pocock.round(3).tolist(), "obf": obf.round(3).tolist()}, "effects": {}}
    for eff in effects:
        d = rng.normal(eff, np.sqrt(V / m), size=(R, looks))
        theta = np.cumsum(d, axis=1) / np.arange(1, looks + 1)
        zs = theta / np.sqrt(v)
        rules = {
            "fixed (look once)": np.abs(zs[:, -1:]) > zcrit,
            "naive peeking": np.abs(zs) > zcrit,
            "Pocock": np.abs(zs) > pocock,
            "O'Brien-Fleming": np.abs(zs) > obf,
            "mSPRT (always valid)": msprt_log_lambda(theta, v, tau2) >= np.log(1 / alpha),
        }
        res = {}
        for name, crossed in rules.items():
            hit = crossed.any(axis=1)
            first = np.where(hit, crossed.argmax(axis=1) + 1 if crossed.shape[1] > 1 else looks, looks)
            res[name] = {"reject_rate": float(hit.mean()), "mean_sample_fraction": float((n_cum[first - 1] / n_cum[-1]).mean())}
        lo, hi = always_valid_ci(theta, v, tau2, alpha)
        res["_confidence_sequence_covers_at_all_looks"] = float(((lo <= eff) & (hi >= eff)).all(axis=1).mean())
        out["effects"][str(eff)] = res
    return out
