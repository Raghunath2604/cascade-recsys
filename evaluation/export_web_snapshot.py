"""Export a tiny, 100% REAL static snapshot of trained RetailRocket outputs for Vercel / static hosting.

Writes compact JSON files into `web/public/data/` so the React + TypeScript console works seamlessly
even when deployed as a static frontend on Vercel (without a live GPU/FastAPI/Qdrant/Redis backend).
When `VITE_API_BASE_URL` is configured (or a local FastAPI server responds), the frontend always uses
the live backend instead and clearly badges `Live API` vs `Snapshot · Real RetailRocket`.

Usage:
    python -m evaluation.export_web_snapshot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.console_api import _load_all_reports, _sanitize_json
from src.service import RecommenderService
from src.utils import ensure_dir, get_logger, load_config, parse_overrides, save_json

log = get_logger("web_snapshot")


def export_snapshot(cfg: dict, n_users: int = 20, pool_k: int = 60, n_cold: int = 20) -> dict:
    # Always use exact NumPy index + local memory cache so export works cleanly offline too.
    from src.cache import MemoryCache

    svc = RecommenderService.from_artifacts(cfg, serving_backend="numpy", cache=MemoryCache(300))
    store = svc.store
    out_dir = ensure_dir(Path("web/public/data"))

    reports = _load_all_reports(cfg)
    save_json(reports, out_dir / "reports.json")

    # Select diverse real users with rich histories (>= 4 distinct items, some purchases)
    chosen: list[int] = []
    for u in store.user_index:
        h = store.history(u, cfg["data"]["history_len"])
        if len(h) >= 4:
            ui = store.user_index[int(u)]
            if len(chosen) < n_users // 2 and store.user_mat[ui, 1] >= 1:
                chosen.append(int(u))
            elif len(chosen) >= n_users // 2:
                chosen.append(int(u))
        if len(chosen) >= n_users:
            break

    # Precompute real per-user context + real top-pool candidates for popularity / two_tower / lightgbm
    users_payload: dict[str, dict] = {}
    for uid in chosen:
        ui = store.user_index[uid]
        uvec = store.user_mat[ui]
        hist_ids = store.history(uid, 16)
        h_cats = store.categories(hist_ids)
        h_cold = store.is_cold(hist_ids)
        h_rows = store.item_rows(hist_ids)
        h_tiers = [int(store.item_mat[r, 7]) if r >= 0 else 0 for r in h_rows]

        # Real popularity recommendations
        pop_ids = svc.popularity.recommend(uid, 20)
        pop_scores = np.linspace(1.0, 0.0, len(pop_ids), endpoint=False)

        # Real Two-Tower retrieval (top-100) + real LightGBM ranking (top pool_k for client-side bandit!)
        ret_ids, ret_sc = svc.retrieve_only(uid, svc.top_k)
        rk_ids, rk_sc = svc.rank_candidates(uid, ret_ids, ret_sc)

        def pack_items(ids, scores):
            ids = np.asarray(ids, dtype=np.int64)
            cats = store.categories(ids)
            cold = store.is_cold(ids)
            return [
                {
                    "item_id": int(i),
                    "category_id": int(c),
                    "is_cold": bool(cl),
                    "score": round(float(sc), 5),
                }
                for i, sc, c, cl in zip(ids, scores, cats, cold)
            ]

        users_payload[str(uid)] = _sanitize_json(
            {
                "context": {
                    "user_id": uid,
                    "has_history": True,
                    "n_events": int(uvec[0]),
                    "n_buy": int(uvec[1]),
                    "recency_days": round(float(uvec[2]), 2),
                    "mean_price_tier": round(float(uvec[3]), 2),
                    "n_seen": int(uvec[4]),
                    "history": [
                        {"item_id": int(i), "category_id": int(c), "price_tier": t, "is_cold": bool(cl)}
                        for i, c, t, cl in zip(hist_ids[::-1], h_cats[::-1], h_tiers[::-1], h_cold[::-1])
                    ],
                },
                "seen_excluded": int(len(store.seen_items(uid))),
                "popularity": pack_items(pop_ids, pop_scores),
                "two_tower": pack_items(ret_ids[:20], ret_sc[:20]),
                "ranked_pool": pack_items(rk_ids[:pool_k], rk_sc[:pool_k]),
            }
        )

    # Real cold items (known categories first so category shrinkage is meaningful)
    counts = store.item_mat[:, 0]
    cold_idx = np.flatnonzero(counts <= store.cold_max)
    cand_cold = store.item_index.to_numpy(dtype=np.int64)[cold_idx[: n_cold * 6]]
    cand_cats = store.categories(cand_cold)
    order = np.argsort(-(cand_cats >= 0).astype(int), kind="stable")[:n_cold]
    cold_items = []
    for iid, cat in zip(cand_cold[order], cand_cats[order]):
        r = int(store.item_rows([iid])[0])
        cold_items.append(
            {
                "item_id": int(iid),
                "category_id": int(cat),
                "pre_cutoff_events": int(store.item_mat[r, 0]) if r >= 0 else 0,
                "price_tier": int(store.item_mat[r, 7]) if r >= 0 else 0,
                "is_cold": True,
            }
        )

    # Build overview payload mirroring GET /api/v1/overview
    health = {
        **svc.health(),
        "index_backend": "qdrant (snapshot)",
        "cache_backend": "redis (snapshot)",
        "bandit_backend": "local Beta-Bernoulli",
    }
    bench_http = reports.get("benchmark_http")
    bench_in = reports.get("benchmark_inprocess")
    bandit_cfg = cfg["bandit"]
    snapshot_meta = {
        "mode": "snapshot",
        "model_version": svc.version,
        "health": health,
        "user_ids": chosen,
        "users": users_payload,
        "cold_threshold": int(store.cold_max),
        "total_cold_items": int(cold_idx.size),
        "cold_items": cold_items,
        "bandit_prior": {
            "alpha0": float(bandit_cfg["default_prior"][0]),
            "beta0": float(bandit_cfg["default_prior"][1]),
            "kappa": float(bandit_cfg["prior_strength"]),
            "cat_shrinkage": float(bandit_cfg["cat_shrinkage"]),
            "min_impressions": int(bandit_cfg["min_impressions"]),
            "n_explore": int(bandit_cfg["n_explore"]),
            "explore_positions": list(bandit_cfg["explore_positions"]),
        },
        "ref_timings": {
            "inproc_uncached_ms": bench_in["uncached"]["breakdown_mean_ms"] if bench_in else None,
            "inproc_cached_ms": bench_in["cached"]["p50_ms"] if bench_in else None,
            "http_uncached_p50_ms": bench_http["uncached"]["p50_ms"] if bench_http else None,
        },
    }
    save_json(snapshot_meta, out_dir / "snapshot.json")
    sizes = {p.name: p.stat().st_size for p in sorted(out_dir.glob("*.json"))}
    log.info("Exported real RetailRocket web snapshot to %s: %s", out_dir, sizes)
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    a = ap.parse_args()
    export_snapshot(load_config(a.config, parse_overrides(a.overrides)))


if __name__ == "__main__":
    main()
