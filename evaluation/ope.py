"""Off-policy evaluation (IPS / SNIPS / Doubly-Robust) validated against simulator ground truth.

Offline logs come from a different policy than the one we want to evaluate, so naive averaging is biased.
Setup (single-slot decision, action set = the user's top-K ranked candidates):
    logging policy pi0 : 50% uniform over K candidates + 50% the most popular candidate  (propensities KNOWN)
    target policies    : (a) ranker top-1   (b) popularity-among-candidates top-1
    reward             : Bernoulli click from the held-out-behaviour simulator (position 0)
Because the simulator exposes the true click probability, we can check each estimator's error.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluation.ab_cuped import prepare_context
from src.utils import get_logger, load_config, reports_dir, save_json

log = get_logger("ope")


def _bootstrap_ci(terms: np.ndarray, rng: np.random.Generator, n_boot: int = 300) -> tuple[float, float]:
    n = len(terms)
    means = np.array([terms[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_ope(cfg: dict, n_users: int | None = None, k: int = 10) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    _, _, service, positives, clicks = prepare_context(cfg)
    store = service.store
    hl = cfg["data"]["history_len"]
    eligible = [u for u in positives if store.has_user(u) and len(store.history(u, hl))]
    n_users = n_users or min(cfg["experiment"]["n_users"] * 2, len(eligible))
    users = list(rng.choice(eligible, min(n_users, len(eligible)), replace=False))

    rows = []                                   # per-user record
    for u in users:
        ids, sc = service.retrieve_only(u)
        if len(ids) < k:
            continue
        ids, pred = service.rank_candidates(u, ids, sc)
        ids, pred = ids[:k], pred[:k]
        X = store.pair_features(u, ids, pred)
        pop_scores = store.item_mat[np.maximum(store.item_rows(ids), 0), 1]
        rows.append({"u": u, "ids": ids, "X": X, "pop_idx": int(np.argmax(pop_scores)),
                     "p_true": clicks.relevance(u, ids)})          # true click prob at position 0
    n = len(rows)
    log.info("OPE on %d users, action set size %d", n, k)

    # --- log data under the logging policy ---------------------------------------------------------------
    pi0 = np.full((n, k), 0.5 / k)
    for i, r in enumerate(rows):
        pi0[i, r["pop_idx"]] += 0.5
    a_log = np.array([rng.choice(k, p=pi0[i]) for i in range(n)])
    p_true = np.array([r["p_true"] for r in rows])                       # (n, k)
    reward = (rng.random(n) < p_true[np.arange(n), a_log]).astype(float)

    # --- reward model, 2-fold cross-fitting ----------------------------------------------------------------
    Xall = np.stack([r["X"] for r in rows])                              # (n, k, F)
    fold = rng.integers(0, 2, n)
    q_hat = np.zeros((n, k))
    for f in (0, 1):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        model = HistGradientBoostingClassifier(max_iter=80, max_depth=3, learning_rate=0.05, l2_regularization=2.0,
                                               random_state=cfg["seed"])
        model.fit(Xall[tr, a_log[tr]], reward[tr].astype(int)) if reward[tr].sum() > 5 else None
        if reward[tr].sum() > 5:
            q_hat[te] = model.predict_proba(Xall[te].reshape(-1, Xall.shape[-1]))[:, 1].reshape(len(te), k)
        else:
            q_hat[te] = reward[tr].mean()

    # --- evaluate target policies -----------------------------------------------------------------------------
    targets = {"ranker top-1": np.zeros(n, dtype=int), "popularity top-1": np.array([r["pop_idx"] for r in rows])}
    out: dict[str, dict] = {}
    ar = np.arange(n)
    for name, a_t in targets.items():
        truth_terms = p_true[ar, a_t]
        match = (a_log == a_t).astype(float)
        w = match / pi0[ar, a_log]
        ips_t = w * reward
        dr_t = q_hat[ar, a_t] + w * (reward - q_hat[ar, a_log])
        snips = float((w * reward).sum() / max(w.sum(), 1e-12))
        res = {"true_value": float(truth_terms.mean()), "IPS": float(ips_t.mean()), "SNIPS": snips, "DR": float(dr_t.mean())}
        for tag, terms in (("IPS", ips_t), ("DR", dr_t)):
            res[f"{tag}_ci95"] = _bootstrap_ci(terms, rng)
        res["abs_error"] = {m: abs(res[m] - res["true_value"]) for m in ("IPS", "SNIPS", "DR")}
        out[name] = res
    out["_meta"] = {"users": n, "action_set": k, "logging_policy": "0.5 uniform + 0.5 popularity-among-candidates",
                    "naive_logged_mean_reward": float(reward.mean())}
    save_json(out, reports_dir(cfg) / "ope.json")
    md = ("### Off-policy evaluation (single-slot, position 0)\n\n"
          f"{n} users, action set = top-{k} ranked candidates. Naive mean reward in the log: {reward.mean():.4f} (biased).\n\n"
          "| Target policy | True value | IPS | SNIPS | DR | DR 95% CI |\n|---|---|---|---|---|---|\n")
    for name, r in out.items():
        if name.startswith("_"):
            continue
        md += (f"| {name} | {r['true_value']:.4f} | {r['IPS']:.4f} | {r['SNIPS']:.4f} | {r['DR']:.4f} | "
               f"[{r['DR_ci95'][0]:.4f}, {r['DR_ci95'][1]:.4f}] |\n")
    (reports_dir(cfg) / "ope.md").write_text(md, encoding="utf-8")
    log.info("\n%s", md)
    return out


if __name__ == "__main__":
    run_ope(load_config())
