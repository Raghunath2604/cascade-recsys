"""Analyse a real experiment table: trust checks first, then the estimate that matches how units were randomised."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimators as E
from .diagnostics import design_effect, icc_anova, mde, srm_p_value, standardized_mean_difference
from .sequential import always_valid_ci, always_valid_p, msprt_log_lambda


def analyze_experiment(df: pd.DataFrame, arm: str = "arm", outcome: str = "y", covariate: str | None = None,
                       cluster: str | None = None, randomized_by: str = "unit", expected_treatment_share: float = 0.5,
                       alpha: float = 0.05) -> dict:
    """Return trust checks, estimates and warnings. `randomized_by` is 'unit' or 'cluster' and MUST describe the design.

    Using a unit-level test on cluster-randomised data reports intervals that are too narrow; that estimate is shown
    (flagged) only to make the danger visible. The primary estimate is the one valid for the stated design.
    """
    if randomized_by == "cluster" and cluster is None:
        raise ValueError("randomized_by='cluster' needs a cluster column")
    d = df.dropna(subset=[arm, outcome] + ([covariate] if covariate else []))
    t, y = d[arm].astype(int).to_numpy(), d[outcome].to_numpy(float)
    x = d[covariate].to_numpy(float) if covariate else None
    c = d[cluster].to_numpy() if cluster else None
    warnings: list[str] = []
    if randomized_by == "cluster":
        _, first = np.unique(c, return_index=True)
        n_t, n_c = int(t[first].sum()), int(len(first) - t[first].sum())
        srm_unit = "clusters"
    else:
        n_t, n_c, srm_unit = int(t.sum()), int(len(t) - t.sum()), "units"
    srm = srm_p_value(n_c, n_t, expected_treatment_share)
    if srm < 0.01:
        warnings.append(f"Sample-ratio mismatch (p={srm:.4f}, counted in {srm_unit}): randomisation or logging is broken; do not trust any estimate.")
    out: dict = {"n": int(len(y)), "arms": {"control": n_c, "treatment": n_t, "counted_in": srm_unit}, "srm_p": srm}
    if x is not None:
        smd = standardized_mean_difference(x, t)
        out["covariate_smd"] = smd
        if abs(smd) > 0.1:
            warnings.append(f"Pre-experiment covariate is imbalanced (SMD={smd:.2f}); check assignment.")
    ests: list[E.Estimate] = []
    deff = 1.0
    if c is not None:
        icc = icc_anova(y, c)
        m = len(y) / len(np.unique(c))
        deff = design_effect(m, icc)
        out["icc"], out["mean_cluster_size"], out["design_effect"] = icc, m, deff
    if randomized_by == "cluster":
        naive = E.diff_in_means(y, t, alpha)
        naive.method = "difference in means (INVALID here: ignores clustering)"
        ests.append(naive)
        ests.append(E.cluster_ratio(y, t, c, alpha))
        if x is not None:
            ests.append(E.cluster_cuped(y, t, x, c, alpha))
        if deff > 2:
            warnings.append(f"Design effect {deff:.1f}: the effective sample is about {len(y) / deff:,.0f} units, not {len(y):,}.")
        g = min(n_c, n_t)
        if g < 10:
            warnings.append(f"Only {g} clusters in the smaller arm; cluster-robust intervals are unreliable below ~10.")
    else:
        ests.append(E.diff_in_means(y, t, alpha))
        if x is not None:
            ests.append(E.cuped(y, t, x, alpha))
    primary = ests[-1]
    if x is not None and randomized_by == "unit":
        sd = float(np.std(y, ddof=1) * np.sqrt(1 - E.cuped(y, t, x).extra["variance_reduction"]))
    else:
        sd = float(np.std(y, ddof=1))
    out["estimates"] = [e.__dict__ for e in ests]
    out["primary"] = primary.__dict__
    out["mde"] = mde(sd, len(y) / 2 / deff, alpha)
    out["warnings"] = warnings
    out["verdict"] = ("Do not interpret: fix the warnings above first." if srm < 0.01 else
                      ("Significant" if primary.p < alpha else "Not significant") + f" at alpha={alpha}: effect {primary.est:+.4g} (CI {primary.lo:+.4g} to {primary.hi:+.4g}).")
    out["markdown"] = _markdown(out)
    return out


def _markdown(r: dict) -> str:
    rows = "\n".join(f"| {e['method']} | {e['est']:+.4f} | {e['se']:.4f} | [{e['lo']:+.4f}, {e['hi']:+.4f}] | {e['p']:.3g} |" for e in r["estimates"])
    extra = f"\nICC {r['icc']:.3f}, mean cluster size {r['mean_cluster_size']:.0f}, design effect {r['design_effect']:.2f}." if "icc" in r else ""
    warn = "\n".join(f"- WARNING: {w}" for w in r["warnings"]) or "- No warnings."
    return (f"### Experiment analysis\n\nUnits {r['n']:,}; control {r['arms']['control']:,} / treatment {r['arms']['treatment']:,} "
            f"(counted in {r['arms']['counted_in']}); SRM p = {r['srm_p']:.3f}.{extra}\n\n| Method | Estimate | SE | 95% CI | p |\n|---|---|---|---|---|\n{rows}\n\n"
            f"Minimum detectable effect at 80% power: {r['mde']:.4g}.\n\n{warn}\n\n**{r['verdict']}**\n")


def monitor(df: pd.DataFrame, arm: str = "arm", outcome: str = "y", covariate: str | None = None, looks: int = 10,
            tau: float | None = None, alpha: float = 0.05) -> pd.DataFrame:
    """Always-valid monitoring of a unit-randomised experiment. Rows must be in arrival order.

    At `looks` checkpoints, returns the running estimate, an always-valid p-value and a confidence sequence that
    stays valid however often it is read. tau is the prior sd of the effect (default 10% of the outcome sd);
    variances are estimated from the data seen so far, so use it once each arm has a few hundred units.
    """
    t, y = df[arm].astype(int).to_numpy(), df[outcome].to_numpy(float)
    if covariate:
        y, _ = E.cuped_adjust(y, df[covariate].to_numpy(float))
    tau = tau if tau is not None else 0.1 * float(np.std(y, ddof=1))
    rows = []
    for n in np.linspace(len(y) / looks, len(y), looks).astype(int):
        yy, tt = y[:n], t[:n]
        a, b = yy[tt == 1], yy[tt == 0]
        if len(a) < 30 or len(b) < 30:
            continue
        rows.append((n, float(a.mean() - b.mean()), float(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))))
    arr = np.array(rows)
    ll = msprt_log_lambda(arr[:, 1], arr[:, 2], tau ** 2)
    lo, hi = always_valid_ci(arr[:, 1], arr[:, 2], tau ** 2, alpha)
    p = always_valid_p(ll)
    return pd.DataFrame({"n": arr[:, 0].astype(int), "estimate": arr[:, 1], "ci_low": lo, "ci_high": hi, "always_valid_p": p, "can_stop": p < alpha})
