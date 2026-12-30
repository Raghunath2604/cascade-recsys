"""A/B experiment simulation with CUPED variance reduction, powered by ``interfex``.

Control   : static popularity (default) or single-stage retrieval-only (--baseline single_stage)
Treatment : full two-stage policy + Thompson-sampling exploration (learns online from simulated clicks)

Pipeline: random 50/50 user assignment -> SRM & covariate balance (SMD) checks -> simulate sessions with
the held-out-behaviour click model -> per-user CTR -> naive Welch test AND CUPED-adjusted test ->
A/A false-positive check -> power analysis.

All core statistical primitives delegate directly to the bundled ``interfex`` experimentation engine
(``interfex.estimators`` and ``interfex.diagnostics``), while keeping the legacy public API stable.
"""
from __future__ import annotations

import argparse

import numpy as np

from interfex import diagnostics as ix_diag
from interfex import estimators as ix_est
from src.baselines import PopularityPolicy
from src.cache import MemoryCache
from src.data_pipeline import load_processed, split_windows
from src.features import positives_by_user
from src.service import RecommenderService
from src.simulator import ReplayClickModel, run_policy
from src.utils import DAY_MS, get_logger, load_config, parse_overrides, reports_dir, save_json

log = get_logger("ab")


# ----------------------------------------------------------------------------- statistics (delegated to interfex)
def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    """Two-sided Welch t-test for mean(b) - mean(a), backed by ``interfex.estimators.diff_in_means``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    y = np.r_[a, b]
    t_ind = np.r_[np.zeros(na, dtype=int), np.ones(nb, dtype=int)]
    va, vb = np.var(a, ddof=1) / na, np.var(b, ddof=1) / nb
    est = ix_est.diff_in_means(y, t_ind, alpha=alpha)
    if est.se == 0:
        return {"diff": est.est, "se": 0.0, "t": 0.0, "dof": float(na + nb - 2), "p": 1.0,
                "ci_low": est.est, "ci_high": est.est}
    dof = float((va + vb) ** 2 / ((va ** 2) / (na - 1) + (vb ** 2) / (nb - 1)))
    return {"diff": est.est, "se": est.se, "t": float(est.est / est.se), "dof": dof,
            "p": est.p, "ci_low": est.lo, "ci_high": est.hi}


def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    _, theta = ix_est.cuped_adjust(y, x)
    return float(theta)


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float, x_mean: float) -> np.ndarray:
    """Y' = Y - theta * (X - mean(X)). Unbiased for the treatment effect because X is pre-experiment."""
    return np.asarray(y, dtype=float) - theta * (np.asarray(x, dtype=float) - x_mean)


def required_n_per_arm(sd: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> float:
    if mde == 0:
        return float("inf")
    return ix_diag.sample_size_per_arm(sd, mde, alpha=alpha, power=power, deff=1.0)


def minimum_detectable_effect(sd: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    return ix_diag.mde(sd, n_per_arm, alpha=alpha, power=power)


def srm_p_value(n_control: int, n_treatment: int, expected_ratio: float = 0.5) -> float:
    """Sample-ratio-mismatch chi-square test; a tiny p-value means assignment is broken."""
    return ix_diag.srm_p_value(n_control, n_treatment, expected_treatment_share=expected_ratio)


def analyze(y_c, x_c, y_t, x_t, alpha: float = 0.05, power: float = 0.8) -> dict:
    y_c, x_c, y_t, x_t = (np.asarray(v, dtype=float) for v in (y_c, x_c, y_t, x_t))
    y_all, x_all = np.r_[y_c, y_t], np.r_[x_c, x_t]
    t_all = np.r_[np.zeros(len(y_c), dtype=int), np.ones(len(y_t), dtype=int)]
    ya_all, theta = ix_est.cuped_adjust(y_all, x_all)
    ya_c, ya_t = ya_all[: len(y_c)], ya_all[len(y_c) :]
    naive, cuped = welch_ttest(y_c, y_t, alpha), welch_ttest(ya_c, ya_t, alpha)
    base = float(y_c.mean())
    rho = float(np.corrcoef(y_all, x_all)[0, 1]) if np.std(y_all) > 0 and np.std(x_all) > 0 else 0.0
    sd_n = float(np.sqrt((np.var(y_c, ddof=1) + np.var(y_t, ddof=1)) / 2))
    sd_c = float(np.sqrt((np.var(ya_c, ddof=1) + np.var(ya_t, ddof=1)) / 2))
    n = min(len(y_c), len(y_t))
    var_y = float(np.var(y_all, ddof=1))
    var_red = float(1.0 - np.var(ya_all, ddof=1) / var_y) if var_y > 0 else 0.0
    out = {
        "engine": "interfex",
        "n_control": len(y_c),
        "n_treatment": len(y_t),
        "mean_control": base,
        "mean_treatment": float(y_t.mean()),
        "theta": float(theta),
        "corr_y_x": rho,
        "covariate_smd": ix_diag.standardized_mean_difference(x_all, t_all),
        "variance_reduction": var_red,
        "naive": naive,
        "cuped": cuped,
    }
    for _tag, res in (("naive", naive), ("cuped", cuped)):
        res["rel_lift"] = res["diff"] / base if base else float("nan")
        res["rel_ci_low"], res["rel_ci_high"] = (res["ci_low"] / base, res["ci_high"] / base) if base else (float("nan"),) * 2
        res["significant"] = bool(res["p"] < alpha)
    out["power"] = {
        "alpha": alpha,
        "power": power,
        "mde_naive": minimum_detectable_effect(sd_n, n, alpha, power),
        "mde_cuped": minimum_detectable_effect(sd_c, n, alpha, power),
        "n_per_arm_for_observed_effect_naive": required_n_per_arm(sd_n, abs(naive["diff"]), alpha, power),
        "n_per_arm_for_observed_effect_cuped": required_n_per_arm(sd_c, abs(cuped["diff"]), alpha, power),
    }
    out["srm_p"] = srm_p_value(len(y_c), len(y_t))
    return out


def aa_test(y: np.ndarray, x: np.ndarray, iters: int, alpha: float, rng: np.random.Generator) -> dict:
    """Randomly split ONE population into two fake arms many times: ~alpha of the tests should 'win'."""
    n = len(y)
    fp_naive = fp_cuped = 0
    for _ in range(iters):
        mask = rng.random(n) < 0.5
        if mask.sum() < 3 or (~mask).sum() < 3:
            continue
        r = analyze(y[~mask], x[~mask], y[mask], x[mask], alpha)
        fp_naive += r["naive"]["p"] < alpha
        fp_cuped += r["cuped"]["p"] < alpha
    return {"iterations": iters, "alpha": alpha, "false_positive_rate_naive": fp_naive / iters,
            "false_positive_rate_cuped": fp_cuped / iters}


# ----------------------------------------------------------------------------- experiment runner
def _memo(fn):
    """Memoise a deterministic policy per (user, k). Keying on k matters: a slate cached for k=100 must never
    be replayed as a k=10 slate (that bug once diluted baseline CTR across 100 positions)."""
    cache: dict = {}

    def wrapped(uid, k):
        key = (uid, k)
        if key not in cache:
            cache[key] = fn(uid, k)
        return cache[key]
    return wrapped


def prepare_context(cfg: dict):
    """Load events, serving stack and ground-truth click model shared by experiment / ablation / ope."""
    events, catalog, split = load_processed(cfg)
    service = RecommenderService.from_artifacts(cfg, serving_backend=cfg["retrieval"]["offline_backend"],
                                                cache=MemoryCache(10 ** 9, 10 ** 7))
    test = split_windows(events, split)["test"]
    positives = positives_by_user(test, cfg["labels"], service.store, cfg["retrieval"]["exclude_seen"])
    clicks = ReplayClickModel(positives, service.store, cfg)
    return events, split, service, positives, clicks


def run_experiment(cfg: dict, baseline: str | None = None) -> dict:
    e = cfg["experiment"]
    baseline = baseline or e["baseline"]
    rng = np.random.default_rng(cfg["seed"])
    events, split, service, positives, clicks = prepare_context(cfg)
    store = service.store
    eligible = [u for u in positives if store.has_user(u) and len(store.history(u, cfg["data"]["history_len"]))]
    users = list(rng.choice(eligible, min(e["n_users"] * 2, len(eligible)), replace=False))
    arm = rng.random(len(users)) < 0.5                                 # 1 = treatment
    ctrl_users = [u for u, a in zip(users, arm) if not a]
    treat_users = [u for u, a in zip(users, arm) if a]

    pop = PopularityPolicy(store, cfg["retrieval"]["exclude_seen"])
    if e.get("covariate", "activity") == "pre_ctr":
        # classic CUPED covariate: the SAME metric measured in a pre-experiment period where everyone
        # saw the same baseline policy (independent click draws, same underlying user propensities)
        pre_res = run_policy(_memo(lambda u, k: pop.recommend(u, k)), users, clicks, e["pre_sessions"], e["k"], rng)
        pre_ctr = {u: pre_res["clicks"][u] / max(pre_res["impressions"][u], 1) for u in users}
        def cov(us):
            return np.array([pre_ctr[u] for u in us], dtype=float)
    else:
        pre = events.loc[(events["ts"] >= split["T2"] - e["covariate_days"] * DAY_MS) & (events["ts"] < split["T2"])]
        pre_cnt = pre.groupby("user_id").size()

        def cov(us):
            return np.log1p(np.array([pre_cnt.get(u, 0) for u in us], dtype=float))

    if baseline == "popularity":
        ctrl_fn = _memo(lambda u, k: pop.recommend(u, k))
    elif baseline == "single_stage":
        ctrl_fn = _memo(lambda u, k: service.retrieve_only(u, k)[0])
    else:
        raise ValueError(f"unknown baseline {baseline}")
    service.bandit.state.reset()
    def treat_fn(u, k):
        return [it["item_id"] for it in service.recommend(u, k, explore=True)["items"]]

    log.info("simulating %d control users (%s) and %d treatment users", len(ctrl_users), baseline, len(treat_users))
    res_c = run_policy(ctrl_fn, ctrl_users, clicks, e["sessions"], e["k"], rng)
    res_t = run_policy(treat_fn, treat_users, clicks, e["sessions"], e["k"], rng,
                       on_click=lambda u, i: service.feedback(u, i, True))

    def ctr(res, us):
        return np.array([res["clicks"][u] / max(res["impressions"][u], 1) for u in us])
    y_c, y_t = ctr(res_c, ctrl_users), ctr(res_t, treat_users)
    report = analyze(y_c, cov(ctrl_users), y_t, cov(treat_users), e["alpha"], e["power"])
    report["aa_test"] = aa_test(y_c, cov(ctrl_users), e["aa_iterations"], e["alpha"], rng)
    report.update({"baseline": baseline, "covariate": e.get("covariate", "activity"), "sessions": e["sessions"], "k": e["k"],
                   "pooled_ctr_control": sum(res_c["clicks"].values()) / max(sum(res_c["impressions"].values()), 1),
                   "pooled_ctr_treatment": sum(res_t["clicks"].values()) / max(sum(res_t["impressions"].values()), 1)})
    out = reports_dir(cfg)
    save_json(report, out / f"experiment_{baseline}.json")
    (out / f"experiment_{baseline}.md").write_text(render_markdown(report), encoding="utf-8")
    log.info("\n%s", render_markdown(report))
    return report


def render_markdown(r: dict) -> str:
    n, c = r["naive"], r["cuped"]
    def row(name, x):
        return (f"| {name} | {x['diff']:+.5f} | {x['rel_lift'] * 100:+.1f}% "
                f"[{x['rel_ci_low'] * 100:+.1f}%, {x['rel_ci_high'] * 100:+.1f}%] | {x['se']:.5f} | {x['p']:.3g} |")
    return (f"### A/B simulation: two-stage + bandit vs **{r['baseline']}**\n\n"
            f"Users: {r['n_control']} control / {r['n_treatment']} treatment, {r['sessions']} sessions x {r['k']} slots. "
            f"Pooled CTR: {r['pooled_ctr_control']:.4f} -> {r['pooled_ctr_treatment']:.4f}. SRM p={r['srm_p']:.3f}.\n\n"
            "| Method | Abs. diff in per-user CTR | Relative lift [95% CI] | SE | p-value |\n|---|---|---|---|---|\n"
            f"{row('Naive (Welch)', n)}\n{row('CUPED', c)}\n\n"
            f"CUPED covariate `{r['covariate']}`: corr(Y, X) = {r['corr_y_x']:.3f}, variance reduction = {r['variance_reduction'] * 100:.1f}%, "
            f"SE shrinks by {(1 - c['se'] / n['se']) * 100:.1f}%.  \n"
            f"A/A check ({r['aa_test']['iterations']} random splits): false-positive rate naive "
            f"{r['aa_test']['false_positive_rate_naive']:.3f}, CUPED {r['aa_test']['false_positive_rate_cuped']:.3f} "
            f"(target {r['aa_test']['alpha']}).  \n"
            f"Power: MDE (abs. CTR) naive {r['power']['mde_naive']:.5f} vs CUPED {r['power']['mde_cuped']:.5f} at n={min(r['n_control'], r['n_treatment'])}/arm.\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--baseline", choices=["popularity", "single_stage"], default=None)
    a = ap.parse_args()
    run_experiment(load_config(a.config, parse_overrides(a.overrides)), a.baseline)


if __name__ == "__main__":
    main()
