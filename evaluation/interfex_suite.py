"""Interfex × Shelfwise combined experimentation suite.

Runs two complementary, 100% computed reports with zero placeholder values:
1. ``interfex_validation.json``:
   - 4-world Monte Carlo validation (S0 network no spillover, S1 network positive spillover,
     S2 marketplace scarce supply, S3 marketplace abundant supply) against exact global effects.
   - Cluster-quality sweep (edge cut vs bias, analytical ``-gamma * edge_cut`` reference,
     ``viable=False`` refusal when community structure dissolves).
   - Sequential peeking study (10 looks: fixed, naive peeking, Pocock, O'Brien-Fleming, mSPRT).
2. ``interfex_retailrocket.json``:
   - Runs the real RetailRocket A/B simulation (``popularity`` and ``single_stage`` baselines)
     preserving arrival order, pre-experiment ``pre_ctr`` covariate, user cold/warm segments,
     and each user's dominant pre-cutoff category cluster.
   - Applies ``interfex.analysis.analyze_experiment`` (SRM, SMD, ICC, DEFF, effective sample size).
   - Runs a cluster-randomisation sizing audit on the real RetailRocket ``pre_ctr`` baseline using
     dominant categories as clusters (clearly separated from the unit-randomised online A/B).
   - Runs ``interfex.analysis.monitor`` (always-valid mSPRT + nested confidence sequences) across
     arrival-ordered checkpoints for both RetailRocket comparisons.
   - Applies ``interfex.diagnostics.adjust_pvalues`` (Bonferroni / Holm / Benjamini-Hochberg)
     across the family of headline + cold/warm subgroup tests.

Usage:
    python -m evaluation.interfex_suite [--config configs/config.yaml] [--quick]
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from evaluation.ab_cuped import _memo, prepare_context
from interfex import __version__ as interfex_version
from interfex.analysis import analyze_experiment, monitor
from interfex.design import Design
from interfex.diagnostics import adjust_pvalues, design_effect, icc_anova, sample_size_per_arm
from interfex.sequential import peeking_study
from interfex.validation import cluster_quality_sweep, run_validation
from src.baselines import PopularityPolicy
from src.console_api import _sanitize_json
from src.simulator import run_policy
from src.utils import get_logger, load_config, parse_overrides, reports_dir, save_json

log = get_logger("interfex_suite")


def _dominant_category_and_len(store, user_id: int, hist_len: int) -> tuple[int, int]:
    hist = store.history(user_id, hist_len)
    if len(hist) == 0:
        return -1, 0
    cats = [int(c) for c in store.categories(hist) if int(c) >= 0]
    dom = Counter(cats).most_common(1)[0][0] if cats else -1
    return dom, int(len(hist))


def run_validation_suite(
    R_val: int = 300,
    R_sweep: int = 150,
    R_peek: int = 4000,
    n_network: int = 3000,
    n_market: int = 4000,
    seed: int = 0,
) -> dict:
    log.info("Running Interfex 4-world validation (R=%d)...", R_val)
    val = run_validation(R=R_val, seed=seed, n_network=n_network, n_market=n_market)

    log.info("Running cluster-quality sweep (R=%d)...", R_sweep)
    sweep_rows = cluster_quality_sweep(R=R_sweep, seed=seed, n=n_network)
    gamma = 0.4
    for row in sweep_rows:
        row["theory_bias_neg_gamma_cut"] = float(-gamma * row["edge_cut"])

    log.info("Running sequential peeking study (R=%d, looks=10)...", R_peek)
    peek = peeking_study(R=R_peek, looks=10, delta_plan=0.2, sigma=1.0, alpha=0.05, effects=(0.0, 0.2), seed=seed)

    return _sanitize_json(
        {
            "interfex_version": interfex_version,
            "seed": seed,
            "validation": val,
            "cluster_sweep": {
                "gamma": gamma,
                "replicates": R_sweep,
                "n_network": n_network,
                "rows": sweep_rows,
            },
            "peeking": peek,
        }
    )


def _simulate_ab_frame(
    cfg: dict,
    baseline: str,
    users: list[int],
    arm: np.ndarray,
    pre_ctr: dict[int, float],
    dom_cat: dict[int, int],
    is_warm: dict[int, bool],
    service,
    clicks,
    pop: PopularityPolicy,
    rng: np.random.Generator,
) -> pd.DataFrame:
    e = cfg["experiment"]
    ctrl_users = [u for u, a in zip(users, arm) if a == 0]
    treat_users = [u for u, a in zip(users, arm) if a == 1]

    if baseline == "popularity":
        ctrl_fn = _memo(lambda u, k: pop.recommend(u, k))
    elif baseline == "single_stage":
        ctrl_fn = _memo(lambda u, k: service.retrieve_only(u, k)[0])
    else:
        raise ValueError(f"unknown baseline {baseline}")

    service.bandit.state.reset()

    def treat_fn(u, k):
        return [it["item_id"] for it in service.recommend(u, k, explore=True)["items"]]

    log.info("Simulating arrival-ordered RetailRocket A/B (%s): %d ctrl / %d treat",
             baseline, len(ctrl_users), len(treat_users))
    res_c = run_policy(ctrl_fn, ctrl_users, clicks, e["sessions"], e["k"], rng)
    res_t = run_policy(treat_fn, treat_users, clicks, e["sessions"], e["k"], rng,
                       on_click=lambda u, i: service.feedback(u, i, True))

    rows = []
    for pos, (u, a) in enumerate(zip(users, arm)):
        res = res_t if a == 1 else res_c
        imp = max(res["impressions"][u], 1)
        rows.append(
            {
                "arrival_idx": pos,
                "user_id": int(u),
                "arm": int(a),
                "y": float(res["clicks"][u] / imp),
                "pre_ctr": float(pre_ctr[u]),
                "category_cluster": int(dom_cat[u]),
                "segment": "warm" if is_warm[u] else "cold",
            }
        )
    return pd.DataFrame(rows)


def _strip_md(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "markdown"}


def _cluster_audit_on_retailrocket(df: pd.DataFrame, alpha: float, seed: int) -> dict:
    """Measure real RetailRocket dominant-category ICC/DEFF and verify cluster-randomised sizing on pre_ctr.

    This is explicitly a design/sizing audit over real RetailRocket users (A/A null assignment by
    category), distinct from the unit-randomised online A/B simulation above.
    """
    valid = df.loc[df["category_cluster"] >= 0].copy()
    counts = valid["category_cluster"].value_counts()
    keep_cats = counts[counts >= 5].index
    sub = valid.loc[valid["category_cluster"].isin(keep_cats)].copy()
    if len(keep_cats) < 10 or len(sub) < 100:
        return {"available": False, "reason": "insufficient categories with >=5 users"}

    cat_ids, inv = np.unique(sub["category_cluster"].to_numpy(), return_inverse=True)
    y_out = sub["y"].to_numpy(float)
    x_pre = sub["pre_ctr"].to_numpy(float)
    icc_y = icc_anova(y_out, inv)
    icc_x = icc_anova(x_pre, inv)
    mean_m = float(len(sub) / len(cat_ids))
    deff_y = design_effect(mean_m, icc_y)
    deff_x = design_effect(mean_m, icc_x)

    rng = np.random.default_rng(seed + 77)
    sub["cluster_arm"] = Design("cluster", inv, p=0.5).assign(len(sub), rng)
    # Use outcome on A/A synthetic cluster assignment of pre_ctr (zero true effect by construction)
    cluster_aa = analyze_experiment(
        sub,
        arm="cluster_arm",
        outcome="pre_ctr",
        cluster="category_cluster",
        randomized_by="cluster",
        alpha=alpha,
    )
    sd_y = float(np.std(y_out, ddof=1))
    mean_y = max(float(np.mean(y_out)), 1e-6)
    rel_10 = 0.10 * mean_y
    n_unit = sample_size_per_arm(sd_y, rel_10, alpha=alpha, power=0.8, deff=1.0)
    n_cluster = sample_size_per_arm(sd_y, rel_10, alpha=alpha, power=0.8, deff=deff_y)
    return {
        "available": True,
        "note": "Category-cluster sizing audit using real RetailRocket users (categories with >=5 users). Cluster A/A assigns whole categories to pre_ctr so true effect = 0.",
        "n_users": int(len(sub)),
        "n_clusters": int(len(cat_ids)),
        "mean_cluster_size": mean_m,
        "icc_outcome_ctr": float(icc_y),
        "icc_pre_ctr": float(icc_x),
        "deff_outcome_ctr": float(deff_y),
        "deff_pre_ctr": float(deff_x),
        "effective_n_outcome": float(len(sub) / deff_y),
        "n_per_arm_10pct_rel_lift_unit": float(n_unit),
        "n_per_arm_10pct_rel_lift_cluster": float(n_cluster),
        "aa_cluster_analysis": _strip_md(cluster_aa),
    }


def _monitor_records(df: pd.DataFrame, looks: int = 8, alpha: float = 0.05) -> list[dict]:
    mon = monitor(df, arm="arm", outcome="y", covariate="pre_ctr", looks=looks, alpha=alpha)
    return [
        {
            "look": int(i + 1),
            "n": int(row["n"]),
            "estimate": float(row["estimate"]),
            "ci_low": float(row["ci_low"]),
            "ci_high": float(row["ci_high"]),
            "always_valid_p": float(row["always_valid_p"]),
            "can_stop": bool(row["can_stop"]),
        }
        for i, (_, row) in enumerate(mon.iterrows())
    ]


def run_retailrocket_suite(cfg: dict, looks: int = 8) -> dict:
    e = cfg["experiment"]
    alpha = float(e["alpha"])
    rng = np.random.default_rng(cfg["seed"])
    _events, _split, service, positives, clicks = prepare_context(cfg)
    store = service.store
    hist_len = cfg["data"]["history_len"]
    cold_max = int(cfg["evaluation"]["cold_user_max_history"])

    eligible = [u for u in positives if store.has_user(u) and len(store.history(u, hist_len))]
    users = list(rng.choice(eligible, min(e["n_users"] * 2, len(eligible)), replace=False))
    arm = (rng.random(len(users)) < 0.5).astype(int)

    dom_cat: dict[int, int] = {}
    is_warm: dict[int, bool] = {}
    for u in users:
        cat, hlen = _dominant_category_and_len(store, u, hist_len)
        dom_cat[u] = cat
        is_warm[u] = hlen > cold_max

    pop = PopularityPolicy(store, cfg["retrieval"]["exclude_seen"])
    pre_res = run_policy(_memo(lambda u, k: pop.recommend(u, k)), users, clicks, e["pre_sessions"], e["k"], rng)
    pre_ctr = {u: float(pre_res["clicks"][u] / max(pre_res["impressions"][u], 1)) for u in users}

    experiments: dict[str, dict] = {}
    family_tests: list[dict] = []
    cluster_audit: dict | None = None

    for baseline in ("popularity", "single_stage"):
        df = _simulate_ab_frame(
            cfg, baseline, users, arm, pre_ctr, dom_cat, is_warm, service, clicks, pop, rng
        )
        unit_analysis = analyze_experiment(
            df,
            arm="arm",
            outcome="y",
            covariate="pre_ctr",
            cluster="category_cluster",
            randomized_by="unit",
            alpha=alpha,
        )
        mon_rows = _monitor_records(df, looks=looks, alpha=alpha)

        # Cold / warm subgroup tests on the exact same RetailRocket experimental df
        subgroups = {}
        for seg in ("cold", "warm"):
            sub_df = df.loc[df["segment"] == seg]
            if (sub_df["arm"] == 0).sum() >= 30 and (sub_df["arm"] == 1).sum() >= 30:
                sa = analyze_experiment(sub_df, arm="arm", outcome="y", covariate="pre_ctr", randomized_by="unit", alpha=alpha)
                subgroups[seg] = {
                    "n": int(len(sub_df)),
                    "est": float(sa["primary"]["est"]),
                    "se": float(sa["primary"]["se"]),
                    "lo": float(sa["primary"]["lo"]),
                    "hi": float(sa["primary"]["hi"]),
                    "p": float(sa["primary"]["p"]),
                }
                family_tests.append(
                    {
                        "name": f"vs {baseline} ({seg} users)",
                        "baseline": baseline,
                        "segment": seg,
                        "n": int(len(sub_df)),
                        "est": float(sa["primary"]["est"]),
                        "p_raw": float(sa["primary"]["p"]),
                    }
                )

        family_tests.append(
            {
                "name": f"vs {baseline} (all users)",
                "baseline": baseline,
                "segment": "all",
                "n": int(len(df)),
                "est": float(unit_analysis["primary"]["est"]),
                "p_raw": float(unit_analysis["primary"]["p"]),
            }
        )

        # Finalize cluster audit once (on single_stage df, which has rich category structure & outcome)
        if baseline == "single_stage":
            cluster_audit = _cluster_audit_on_retailrocket(df, alpha=alpha, seed=int(cfg["seed"]))

        experiments[baseline] = {
            "baseline": baseline,
            "n_users": int(len(df)),
            "analysis": _strip_md(unit_analysis),
            "monitor": mon_rows,
            "subgroups": subgroups,
            "mean_ctrl": float(df.loc[df["arm"] == 0, "y"].mean()),
            "mean_treat": float(df.loc[df["arm"] == 1, "y"].mean()),
        }

    # Multiple-testing adjustments across the 6 headline + cold/warm comparisons
    raw_ps = np.array([t["p_raw"] for t in family_tests], dtype=float)
    bonf = adjust_pvalues(raw_ps, "bonferroni")
    holm = adjust_pvalues(raw_ps, "holm")
    bh = adjust_pvalues(raw_ps, "bh")
    for idx, t in enumerate(family_tests):
        t["p_bonferroni"] = float(bonf[idx])
        t["p_holm"] = float(holm[idx])
        t["p_bh"] = float(bh[idx])
        t["sig_raw"] = bool(t["p_raw"] < alpha)
        t["sig_bh"] = bool(t["p_bh"] < alpha)

    return _sanitize_json(
        {
            "interfex_version": interfex_version,
            "dataset": cfg["data"]["source"],
            "n_users_total": int(len(users)),
            "sessions": int(e["sessions"]),
            "k": int(e["k"]),
            "alpha": alpha,
            "looks": looks,
            "experiments": experiments,
            "cluster_audit": cluster_audit,
            "multiple_testing": {
                "m": len(family_tests),
                "alpha": alpha,
                "tests": family_tests,
            },
        }
    )


def run_interfex_suite(cfg: dict, quick: bool = False) -> dict:
    out_dir = reports_dir(cfg)
    val_report = run_validation_suite(
        R_val=60 if quick else 300,
        R_sweep=40 if quick else 150,
        R_peek=800 if quick else 4000,
        n_network=1200 if quick else 3000,
        n_market=1600 if quick else 4000,
        seed=int(cfg["seed"]),
    )
    save_json(val_report, out_dir / "interfex_validation.json")
    log.info("Saved interfex_validation.json to %s", out_dir)

    rr_report = run_retailrocket_suite(cfg, looks=6 if quick else 8)
    save_json(rr_report, out_dir / "interfex_retailrocket.json")
    full_dir = out_dir / "full_run_retailrocket"
    if not quick and cfg["data"]["source"] == "retailrocket" and full_dir.exists():
        save_json(val_report, full_dir / "interfex_validation.json")
        save_json(rr_report, full_dir / "interfex_retailrocket.json")

    log.info("Saved interfex_retailrocket.json to %s", out_dir)
    return {"validation": val_report, "retailrocket": rr_report}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--quick", action="store_true", help="Reduced Monte Carlo replicates for fast checks")
    a = ap.parse_args()
    run_interfex_suite(load_config(a.config, parse_overrides(a.overrides)), quick=a.quick)


if __name__ == "__main__":
    main()
