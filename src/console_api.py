"""Read-only Console & Comparison API router (`/api/v1/*`) backing the React/TypeScript UI.

Serves live telemetry, real user feature context, side-by-side policy diffs, bandit posterior
distributions, and persisted evaluation JSON reports directly from disk without fabricated values.
"""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from .utils import load_json

REPORT_KEYS = {
    "data_report": "data_report.json",
    "two_tower_training": "two_tower_training.json",
    "ranker_training": "ranker_training.json",
    "ablation": "ablation.json",
    "experiment_popularity": "experiment_popularity.json",
    "experiment_single_stage": "experiment_single_stage.json",
    "ope": "ope.json",
    "interfex_validation": "interfex_validation.json",
    "interfex_retailrocket": "interfex_retailrocket.json",
    "benchmark_inprocess": "benchmark_inprocess.json",
    "benchmark_http": "benchmark_http.json",
    "drift": "drift.json",
    "onnx_export": "onnx_export.json",
}


class CompareRequest(BaseModel):
    user_id: int
    k: int = Field(10, ge=5, le=20)


def _sanitize_json(obj: Any) -> Any:
    """Replace NaN/Inf floats with None so JSON responses are always strict RFC 8259."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _load_report(reports_root: Path, filename: str) -> dict | list | None:
    for candidate in (reports_root / filename, reports_root / "full_run_retailrocket" / filename,
                      reports_root / "sample_run_lite_retailrocket" / filename):
        if candidate.exists():
            try:
                return _sanitize_json(load_json(candidate))
            except Exception:  # noqa: BLE001
                continue
    return None


def _load_all_reports(cfg: dict) -> dict[str, Any]:
    root = Path(cfg["paths"]["reports_dir"])
    out: dict[str, Any] = {}
    for key, fname in REPORT_KEYS.items():
        data = _load_report(root, fname)
        if data is not None:
            out[key] = data
    return out


def build_console_router(get_svc, get_cfg) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["console"])

    @router.get("/overview")
    async def overview():
        s = get_svc()
        cfg = get_cfg()
        reports = await asyncio.to_thread(_load_all_reports, cfg)
        health = s.health()
        metrics = s.metrics.snapshot()
        return {
            "health": health,
            "metrics": metrics,
            "data_report": reports.get("data_report"),
            "ablation": reports.get("ablation"),
            "experiment_popularity": reports.get("experiment_popularity"),
            "experiment_single_stage": reports.get("experiment_single_stage"),
            "benchmark_inprocess": reports.get("benchmark_inprocess"),
            "benchmark_http": reports.get("benchmark_http"),
            "drift": reports.get("drift"),
            "onnx_export": reports.get("onnx_export"),
            "two_tower_training": reports.get("two_tower_training"),
            "ranker_training": reports.get("ranker_training"),
        }

    @router.get("/reports")
    async def all_reports():
        return await asyncio.to_thread(_load_all_reports, get_cfg())

    @router.get("/interfex")
    async def interfex_reports():
        reports = await asyncio.to_thread(_load_all_reports, get_cfg())
        return {
            "interfex_validation": reports.get("interfex_validation"),
            "interfex_retailrocket": reports.get("interfex_retailrocket"),
        }

    @router.get("/metrics/snapshot")
    async def metrics_snapshot():
        s = get_svc()
        return {**s.metrics.snapshot(), "health": s.health()}

    @router.get("/user/{user_id}/context")
    async def user_context(user_id: int, limit: int = 20):
        s = get_svc()
        store = s.store
        limit = max(1, min(limit, 50))
        has_user = store.has_user(user_id)
        if not has_user:
            return {"user_id": user_id, "has_history": False, "n_events": 0, "n_seen": 0,
                    "features": {}, "history": []}
        ui = store.user_index[int(user_id)]
        uvec = store.user_mat[ui]
        hist_ids = store.history(user_id, limit)
        cats = store.categories(hist_ids)
        cold = store.is_cold(hist_ids)
        irows = store.item_rows(hist_ids)
        tiers = [int(store.item_mat[r, 7]) if r >= 0 else 0 for r in irows]
        items = [
            {"item_id": int(iid), "category_id": int(c), "price_tier": t, "is_cold": bool(cl)}
            for iid, c, t, cl in zip(hist_ids[::-1], cats[::-1], tiers[::-1], cold[::-1])
        ]
        return {
            "user_id": user_id,
            "has_history": len(items) > 0,
            "n_events": int(uvec[0]),
            "n_buy": int(uvec[1]),
            "recency_days": _sanitize_json(float(uvec[2])),
            "mean_price_tier": _sanitize_json(float(uvec[3])),
            "n_seen": int(uvec[4]),
            "history": items,
        }

    @router.post("/simulate/compare")
    async def simulate_compare(req: CompareRequest):
        s = get_svc()

        def run():
            uid, k = req.user_id, req.k
            store = s.store

            def fmt_items(ids, scores, source_tag="exploit"):
                ids = np.asarray(ids, dtype=np.int64)[:k]
                cats = store.categories(ids)
                cold = store.is_cold(ids)
                return [
                    {"item_id": int(i), "position": p, "source": source_tag,
                     "score": float(sc), "category_id": int(c), "is_cold": bool(cl), "theta": None}
                    for p, (i, sc, c, cl) in enumerate(zip(ids, scores, cats, cold))
                ]

            t0 = time.perf_counter()
            pop_ids = store.pop_order
            seen = store.seen_items(uid) if s.exclude_seen else np.zeros(0, dtype=np.int64)
            pop_sel = s.popularity.recommend(uid, k) if len(pop_ids) else np.zeros(0, dtype=np.int64)
            pop_ms = (time.perf_counter() - t0) * 1e3
            pop_scores = np.linspace(1.0, 0.0, len(pop_sel), endpoint=False)

            has_hist = store.has_user(uid) and len(store.history(uid, s.hist_len)) > 0
            if not has_hist:
                base_items = fmt_items(pop_sel, pop_scores, "exploit")
                return {
                    "user_id": uid, "has_history": False, "k": k,
                    "policies": {
                        "popularity": {"latency_ms": round(pop_ms, 3), "items": base_items},
                        "two_tower": {"latency_ms": 0.0, "items": base_items},
                        "lightgbm": {"latency_ms": 0.0, "items": base_items},
                        "bandit": {"latency_ms": 0.0, "items": base_items},
                    },
                }

            t1 = time.perf_counter()
            ret_ids, ret_sc = s.retrieve_only(uid, s.top_k)
            ret_ms = (time.perf_counter() - t1) * 1e3

            t2 = time.perf_counter()
            rk_ids, rk_sc = s.rank_candidates(uid, ret_ids, ret_sc)
            rk_ms = (time.perf_counter() - t2) * 1e3

            bandit_res = s.recommend(uid, k=k, explore=True, use_cache=False, log_impressions=False)
            return {
                "user_id": uid,
                "has_history": True,
                "k": k,
                "seen_excluded": int(len(seen)),
                "policies": {
                    "popularity": {"latency_ms": round(pop_ms, 3), "items": fmt_items(pop_sel, pop_scores)},
                    "two_tower": {"latency_ms": round(ret_ms, 3), "items": fmt_items(ret_ids[:k], ret_sc[:k])},
                    "lightgbm": {"latency_ms": round(ret_ms + rk_ms, 3), "items": fmt_items(rk_ids[:k], rk_sc[:k])},
                    "bandit": {
                        "latency_ms": bandit_res["timings_ms"].get("total_ms", 0.0),
                        "items": bandit_res["items"],
                    },
                },
            }

        return await asyncio.to_thread(run)

    @router.get("/bandit/overview")
    async def bandit_overview(limit: int = 24):
        s = get_svc()
        limit = max(1, min(limit, 100))

        def build():
            snap = s.bandit.state.overview(limit=limit)
            a0, b0 = s.bandit.a0, s.bandit.b0
            g_imp, g_clk = snap["glob"]["imp"], snap["glob"]["clk"]
            g_ctr = (g_clk + a0) / (g_imp + a0 + b0)
            items = []
            for row in snap["top_items"]:
                iid = int(row["item_id"])
                cat = int(s.store.categories([iid])[0])
                cold = bool(s.store.is_cold([iid])[0])
                a, b = s.bandit.posterior(iid, cat)
                items.append({
                    "item_id": iid,
                    "category_id": cat,
                    "is_cold": cold,
                    "impressions": int(row["impressions"]),
                    "clicks": int(row["clicks"]),
                    "alpha": round(float(a), 4),
                    "beta": round(float(b), 4),
                    "posterior_mean": round(float(a / (a + b)), 6),
                })
            cats = []
            for row in snap["top_categories"]:
                cid = int(row["category_id"])
                ci, cc = int(row["impressions"]), int(row["clicks"])
                shrunk = (cc + s.bandit.shrink * g_ctr) / (ci + s.bandit.shrink)
                cats.append({
                    "category_id": cid,
                    "impressions": ci,
                    "clicks": cc,
                    "shrunk_ctr": round(float(shrunk), 6),
                })
            return {
                "backend": getattr(s.bandit.state, "backend", "memory"),
                "prior": {"alpha0": a0, "beta0": b0, "kappa": s.bandit.kappa, "cat_shrinkage": s.bandit.shrink,
                          "min_impressions": s.bandit.min_imp, "n_explore": s.bandit.n_explore,
                          "explore_positions": s.bandit.positions},
                "global": {"impressions": g_imp, "clicks": g_clk, "posterior_mean": round(float(g_ctr), 6)},
                "top_items": items,
                "top_categories": cats,
                "tracked_items": snap["tracked_items"],
                "tracked_categories": snap["tracked_categories"],
            }

        return await asyncio.to_thread(build)

    @router.get("/cold-items")
    async def cold_items(limit: int = 20):
        s = get_svc()
        limit = max(1, min(limit, 60))

        def build():
            store = s.store
            counts = store.item_mat[:, 0]
            cold_idx = np.flatnonzero(counts <= store.cold_max)
            # Pick deterministic mix with known categories first
            ids = store.item_index.to_numpy(dtype=np.int64)[cold_idx[: limit * 5]]
            cats = store.categories(ids)
            order = np.argsort(-(cats >= 0).astype(int), kind="stable")[:limit]
            chosen = ids[order]
            chosen_cats = cats[order]
            out = []
            for iid, cat in zip(chosen, chosen_cats):
                r = int(store.item_rows([iid])[0])
                a, b = s.bandit.posterior(int(iid), int(cat))
                imp, clk = s.bandit.state.get(int(iid))
                out.append({
                    "item_id": int(iid),
                    "category_id": int(cat),
                    "pre_cutoff_events": int(store.item_mat[r, 0]) if r >= 0 else 0,
                    "price_tier": int(store.item_mat[r, 7]) if r >= 0 else 0,
                    "impressions": imp,
                    "clicks": clk,
                    "alpha": round(float(a), 4),
                    "beta": round(float(b), 4),
                    "posterior_mean": round(float(a / (a + b)), 6),
                })
            return {"cold_threshold": int(store.cold_max), "total_cold_items": int(cold_idx.size), "items": out}

        return await asyncio.to_thread(build)

    return router
