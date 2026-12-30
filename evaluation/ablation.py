"""Ablation: popularity -> SVD-MF -> retrieval (two-tower) -> + LightGBM ranker -> + bandit.

Offline metrics (Recall/NDCG/MRR, coverage, diversity, cold-start) use held-out test-window behaviour.
`Sim CTR` runs every policy through the same position-biased click simulator.
"""
from __future__ import annotations

import numpy as np

from evaluation.ab_cuped import _memo, prepare_context
from evaluation.offline_metrics import evaluate_lists, to_markdown_table
from src.baselines import PopularityPolicy, SvdEncoder
from src.simulator import run_policy
from src.utils import artifacts_dir, get_logger, reports_dir, save_json
from src.vector_index import NumpyIndex, retrieve

log = get_logger("ablation")
COLS = ["recall@10", "recall@50", "recall@100", "ndcg@10", "mrr@10", "coverage@10", "diversity@10",
        "cold_item_share@10", "cold_item_recall@10", "sim_ctr"]


def run_ablation(cfg: dict) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    _, _, service, positives, clicks = prepare_context(cfg)
    store, hl = service.store, cfg["data"]["history_len"]
    eligible = [u for u in positives if store.has_user(u) and len(store.history(u, hl))]
    users = list(rng.choice(eligible, min(cfg["evaluation"]["n_users"], len(eligible)), replace=False))
    sessions, k = cfg["experiment"]["sessions"], cfg["experiment"]["k"]
    pop = PopularityPolicy(store, cfg["retrieval"]["exclude_seen"])

    policies: dict[str, dict] = {"popularity": {"top": lambda u, n: pop.recommend(u, n)}}
    art = artifacts_dir(cfg)
    if cfg["retrieval"]["type"] == "two_tower" and (art / "encoder_svd_baseline.pkl").exists():
        svd = SvdEncoder.load(art / "encoder_svd_baseline.pkl")
        ids = store.catalog_items()
        sidx = NumpyIndex(ids, svd.encode_items(ids))
        policies["svd_mf (baseline)"] = {"top": lambda u, n: retrieve(
            sidx, svd.encode_users([store.history(u, hl)])[0], n, store.seen_items(u))[0]}
    name_ret = "two_tower retrieval" if cfg["retrieval"]["type"] == "two_tower" else "svd retrieval"
    policies[name_ret] = {"top": lambda u, n: service.retrieve_only(u, n)[0]}
    policies["+ LightGBM ranker" if cfg["ranker"]["type"] == "lightgbm" else "+ ranker"] = {
        "top": lambda u, n: service.ranked_list(u, n)[0]}

    results: dict[str, dict] = {}
    for name, p in policies.items():
        top = _memo(p["top"])
        lists = {u: top(u, 100) for u in users}
        m = evaluate_lists(lists, positives, store, cfg, ks=(10, 50, 100))
        sim = run_policy(top, users, clicks, sessions, k, rng)
        m["sim_ctr"] = sum(sim["clicks"].values()) / max(sum(sim["impressions"].values()), 1)
        results[name] = m
        log.info("%-22s NDCG@10=%.4f Recall@100=%.4f simCTR=%.4f", name, m["ndcg@10"], m["recall@100"], m["sim_ctr"])

    # + Thompson-sampling bandit (stateful, learns from simulated clicks)
    service.bandit.state.reset()
    def fn(u, kk):
        return [it["item_id"] for it in service.recommend(u, kk, explore=True)["items"]]
    sim = run_policy(fn, users, clicks, sessions, k, rng, on_click=lambda u, i: service.feedback(u, i, True))
    m = evaluate_lists(sim["first_slates"], positives, store, cfg, ks=(10,))
    m["sim_ctr"] = sum(sim["clicks"].values()) / max(sum(sim["impressions"].values()), 1)
    for c in ("recall@50", "recall@100"):
        m[c] = None
    results["+ Thompson bandit"] = m

    out = reports_dir(cfg)
    save_json(results, out / "ablation.json")
    table = to_markdown_table(results, COLS)
    seg = to_markdown_table(results, ["ndcg@10[cold_users]", "n[cold_users]", "ndcg@10[warm_users]", "n[warm_users]"])
    n_users = results[next(iter(results))]["n_users"]
    md = (f"### Ablation ({n_users} evaluation users, test window, items new to the user)\n\n{table}\n"
          f"Bandit row: metrics are over the first-session slates (top-10 only), so Recall@50/100 do not apply.\n\n"
          f"#### By user segment (NDCG@10)\n\n{seg}")
    (out / "ablation.md").write_text(md, encoding="utf-8")
    log.info("\n%s", md)
    return results


if __name__ == "__main__":
    from src.utils import load_config
    run_ablation(load_config())
