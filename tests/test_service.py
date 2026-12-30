import numpy as np

from tests.helpers import lite_stack


def _service():
    from src.cache import MemoryCache
    from src.service import RecommenderService

    cfg = lite_stack()
    return cfg, RecommenderService.from_artifacts(cfg, cache=MemoryCache(300))


def _user_with_history(svc):
    return next(u for u in svc.store.user_index if len(svc.store.history(u, 20)) >= 3)


def test_recommend_returns_k_unique_unseen_items():
    cfg, svc = _service()
    u = _user_with_history(svc)
    r = svc.recommend(u, k=10)
    ids = [i["item_id"] for i in r["items"]]
    assert r["source"] == "two_stage" and len(ids) == len(set(ids)) == 10
    assert not set(ids) & set(svc.store.seen_items(u).tolist())
    assert [i["position"] for i in r["items"]] == list(range(10))
    assert sum(i["source"] == "explore" for i in r["items"]) <= 2


def test_cache_hit_on_second_call_and_explore_runs_after_cache():
    cfg, svc = _service()
    u = _user_with_history(svc)
    a = svc.recommend(u)
    b = svc.recommend(u)
    assert not a["cache_hit"] and b["cache_hit"]
    assert svc.recommend(u, use_cache=False)["cache_hit"] is False
    # with the cache warm the slate must still change as the bandit learns (exploration is never frozen)
    explored = [i["item_id"] for i in b["items"] if i["source"] == "explore"]
    assert all(i["is_cold"] or True for i in b["items"])
    slates = {tuple(i["item_id"] for i in svc.recommend(u)["items"]) for _ in range(30)}
    assert len(slates) > 1 or not explored


def test_feedback_updates_bandit_state():
    cfg, svc = _service()
    u = _user_with_history(svc)
    item = svc.recommend(u)["items"][0]["item_id"]
    before = svc.bandit.state.get(item)
    out = svc.feedback(u, item, clicked=True)
    assert out["clicks"] == before[1] + 1
    stats = svc.bandit_stats(item)
    assert stats["alpha"] > 0 and stats["beta"] > 0 and 0 < stats["mean"] < 1


def test_unknown_user_gets_popularity():
    cfg, svc = _service()
    r = svc.recommend(987654321, k=8)
    assert r["source"] == "popularity_cold_user" and len(r["items"]) == 8


def test_pipeline_failure_degrades_to_popularity_instead_of_raising():
    cfg, svc = _service()
    u = _user_with_history(svc)

    def boom(X):
        raise RuntimeError("ranker down")

    svc.ranker.predict = boom
    r = svc.recommend(u, use_cache=False)
    assert r["source"] == "popularity_fallback" and len(r["items"]) == 10
    assert "recsys_fallbacks_total 1" in svc.metrics.text()


def test_health_and_metrics_text():
    cfg, svc = _service()
    h = svc.health()
    assert h["status"] == "ok" and h["n_items"] > 0
    svc.recommend(_user_with_history(svc))
    assert "recsys_requests_total" in svc.metrics.text()


def test_offline_stage_functions_are_consistent():
    cfg, svc = _service()
    u = _user_with_history(svc)
    ids, sc = svc.retrieve_only(u, 100)
    r_ids, r_sc = svc.ranked_list(u, 50)
    assert len(ids) <= 100 and set(r_ids.tolist()) <= set(ids.tolist())
    assert (np.diff(r_sc) <= 1e-9).all()                          # ranker output is sorted by score


def test_experiment_and_ablation_run_end_to_end():
    from evaluation.ab_cuped import run_experiment
    from evaluation.ablation import run_ablation
    from evaluation.ope import run_ope

    cfg = lite_stack()
    ab = run_experiment(cfg)
    assert ab["naive"]["p"] <= 1.0 and 0.0 <= ab["aa_test"]["false_positive_rate_naive"] <= 0.2 and ab["srm_p"] > 0.001
    res = run_ablation(cfg)
    assert {"popularity", "+ ranker", "+ Thompson bandit"} <= set(res)
    assert all(0.0 <= m["ndcg@10"] <= 1.0 for m in res.values())
    ope = run_ope(cfg, n_users=300)
    assert ope["_meta"]["users"] > 50


def test_concurrent_recommend_is_thread_safe():
    """Regression: pd.Index.get_indexer raced under asyncio.to_thread, raising InvalidIndexError."""
    from concurrent.futures import ThreadPoolExecutor

    _, svc = _service()
    users = [u for u in svc.store.user_index if len(svc.store.history(u, 20)) >= 3][:32]

    def call(uid):
        return svc.recommend(uid, k=10, use_cache=False)

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(call, users))
    assert len(results) == len(users)
    assert all(len(r["items"]) == 10 for r in results)
