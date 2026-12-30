"""Framework-free recommendation service (the FastAPI layer in api.py is a thin wrapper around this).

Request flow:  cache(ranked list) -> [miss: retrieve (ANN) -> features -> rank] -> bandit slate -> impressions.
Failure handling: any error in retrieval/ranking degrades to popularity instead of returning a 500.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .bandit import ThompsonBandit, make_bandit_state
from .baselines import PopularityPolicy, SvdEncoder
from .cache import make_cache
from .features import FeatureStore
from .ranker import Ranker
from .utils import artifacts_dir, get_logger, load_json
from .vector_index import load_index, retrieve

log = get_logger("service")
BUCKETS_MS = (5, 10, 20, 30, 50, 100, 250, 500, 1000)


def load_encoder(art: Path, kind: str):
    if kind == "svd":
        return SvdEncoder.load(art / "encoder_svd.pkl")
    from .two_tower import TwoTowerEncoder

    return TwoTowerEncoder.load(art / "encoder_two_tower")


class Metrics:
    """Tiny Prometheus-style metrics (no external dependency)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = {}
        self.latencies: deque[float] = deque(maxlen=20_000)
        self.hist = {b: 0 for b in BUCKETS_MS}
        self.hist_inf = 0
        self.hist_sum = 0.0

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def observe(self, ms: float) -> None:
        with self._lock:
            self.latencies.append(ms)
            for b in BUCKETS_MS:
                if ms <= b:
                    self.hist[b] += 1
            self.hist_inf += 1
            self.hist_sum += ms

    def text(self) -> str:
        with self._lock:
            lines: list[str] = []
            for k, v in sorted(self.counters.items()):
                metric = f"recsys_{k}_total"
                lines.append(f"# HELP {metric} Cumulative count of {k.replace('_', ' ')}.")
                lines.append(f"# TYPE {metric} counter")
                lines.append(f"{metric} {v}")
            lines.append("# HELP recsys_request_latency_ms End-to-end recommendation latency in milliseconds.")
            lines.append("# TYPE recsys_request_latency_ms histogram")
            lines += [f'recsys_request_latency_ms_bucket{{le="{b}"}} {c}' for b, c in self.hist.items()]
            lines += [f'recsys_request_latency_ms_bucket{{le="+Inf"}} {self.hist_inf}',
                      f"recsys_request_latency_ms_sum {self.hist_sum:.3f}",
                      f"recsys_request_latency_ms_count {self.hist_inf}"]
        return "\n".join(lines) + "\n"

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self.counters)
            lats = list(self.latencies)
            buckets = [{"le": str(b), "count": int(self.hist[b])} for b in BUCKETS_MS]
            buckets.append({"le": "+Inf", "count": int(self.hist_inf)})
            total_ms = float(self.hist_sum)
            total_count = int(self.hist_inf)
        hits = counters.get("cache_hits", 0)
        misses = counters.get("cache_misses", 0)
        reqs = counters.get("requests", 0)
        arr = np.asarray(lats, dtype=float) if lats else np.zeros(0, dtype=float)
        return {
            "counters": counters,
            "cache_hit_ratio": float(hits / (hits + misses)) if (hits + misses) else 0.0,
            "explore_slots_per_req": float(counters.get("explore_slots_served", 0) / reqs) if reqs else 0.0,
            "latency_p50_ms": float(np.percentile(arr, 50)) if arr.size else 0.0,
            "latency_p95_ms": float(np.percentile(arr, 95)) if arr.size else 0.0,
            "latency_p99_ms": float(np.percentile(arr, 99)) if arr.size else 0.0,
            "latency_mean_ms": float(np.mean(arr)) if arr.size else 0.0,
            "latency_count": total_count,
            "latency_sum_ms": total_ms,
            "histogram": buckets,
        }


class RecommenderService:
    def __init__(self, cfg: dict, encoder, index, store: FeatureStore, ranker: Ranker, bandit: ThompsonBandit,
                 cache, version: str = "dev") -> None:
        self.cfg, self.encoder, self.index, self.store, self.ranker = cfg, encoder, index, store, ranker
        self.bandit, self.cache, self.version = bandit, cache, version
        self.k = cfg["serving"]["k"]
        self.rank_k = cfg["serving"]["rank_k"]
        self.top_k = cfg["retrieval"]["top_k"]
        self.hist_len = cfg["data"]["history_len"]
        self.exclude_seen = cfg["retrieval"]["exclude_seen"]
        self.popularity = PopularityPolicy(store, self.exclude_seen)
        self.metrics = Metrics()

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def from_artifacts(cls, cfg: dict, serving_backend: str | None = None, cache=None) -> "RecommenderService":
        art = artifacts_dir(cfg)
        meta = load_json(art / "meta.json")
        encoder = load_encoder(art, meta["retrieval_type"])
        backend = serving_backend or cfg["retrieval"]["serving_backend"]
        index = load_index(cfg, "T2", backend, encoder.dim)
        store = FeatureStore.load(art / "store_T2.pkl")
        ranker = Ranker.load(art / "ranker.joblib")
        bandit_state = make_bandit_state(cfg["bandit"], redis_url=cfg.get("cache", {}).get("url"))
        bandit = ThompsonBandit(cfg["bandit"], seed=cfg["seed"], state=bandit_state)
        return cls(cfg, encoder, index, store, ranker, bandit, cache if cache is not None else make_cache(cfg["cache"]),
                   version=meta["version"])

    # -- pipeline stages (public so evaluation can call them individually) -----------------------------
    def retrieve_only(self, uid: int, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        hist = self.store.history(uid, self.hist_len)
        if len(hist) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        vec = self.encoder.encode_users([hist])[0]
        seen = self.store.seen_items(uid) if self.exclude_seen else None
        return retrieve(self.index, vec, k or self.top_k, seen)

    def rank_candidates(self, uid: int, ids: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self.store.pair_features(uid, ids, scores)
        pred = self.ranker.predict(X)
        order = np.argsort(-pred, kind="stable")
        return ids[order], pred[order]

    def ranked_list(self, uid: int, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Retrieval + ranking (no cache, no bandit)."""
        ids, sc = self.retrieve_only(uid)
        if len(ids) == 0:
            return ids, sc
        ids, pred = self.rank_candidates(uid, ids, sc)
        return ids[: n or self.rank_k], pred[: n or self.rank_k]

    # -- main entry point -----------------------------------------------------------------------------
    def recommend(self, uid: int, k: int | None = None, explore: bool = True, use_cache: bool = True,
                  log_impressions: bool = True) -> dict:
        t0 = time.perf_counter()
        k = k or self.k
        timings: dict[str, float] = {}
        ids = scores = None
        cache_hit, source = False, "two_stage"
        key = f"rec:{self.version}:{int(uid)}"

        if use_cache:
            t = time.perf_counter()
            cached = self.cache.get(key)
            timings["cache_ms"] = (time.perf_counter() - t) * 1e3
            if cached:
                ids, scores, cache_hit = np.asarray(cached["ids"], dtype=np.int64), np.asarray(cached["scores"]), True

        if ids is None:
            try:
                if not self.store.has_user(uid) or len(self.store.history(uid, self.hist_len)) == 0:
                    source = "popularity_cold_user"
                    ids = self.popularity.recommend(uid, self.rank_k)
                    scores = np.linspace(1.0, 0.0, len(ids), endpoint=False)
                else:
                    t = time.perf_counter()
                    ids, sc = self.retrieve_only(uid)
                    timings["retrieval_ms"] = (time.perf_counter() - t) * 1e3
                    t = time.perf_counter()
                    ids, scores = self.rank_candidates(uid, ids, sc)
                    ids, scores = ids[: self.rank_k], scores[: self.rank_k]
                    timings["rank_ms"] = (time.perf_counter() - t) * 1e3
            except Exception:  # noqa: BLE001 - serving must degrade, not fail
                log.exception("two-stage pipeline failed for user %s; serving popularity", uid)
                self.metrics.inc("fallbacks")
                source = "popularity_fallback"
                ids = self.popularity.recommend(uid, self.rank_k)
                scores = np.linspace(1.0, 0.0, len(ids), endpoint=False)
            if use_cache and source == "two_stage" and len(ids):
                self.cache.set(key, {"ids": [int(i) for i in ids], "scores": [float(s) for s in scores]})

        t = time.perf_counter()
        cats = self.store.categories(ids)
        cold = self.store.is_cold(ids)
        slate = self.bandit.compose_slate(ids, cats, cold, k, explore)
        pos_of = {int(i): n for n, i in enumerate(ids)}
        items = []
        for p, s in enumerate(slate):
            j = pos_of[s["item_id"]]
            items.append({"item_id": s["item_id"], "position": p, "source": s["source"],
                          "score": float(scores[j]), "category_id": int(cats[j]), "is_cold": bool(cold[j]),
                          "theta": s["theta"]})
        if log_impressions and items:
            self.bandit.state.record_impressions([i["item_id"] for i in items], [i["category_id"] for i in items])
        timings["bandit_ms"] = (time.perf_counter() - t) * 1e3
        total = (time.perf_counter() - t0) * 1e3
        timings["total_ms"] = total
        self.metrics.inc("requests")
        self.metrics.inc("cache_hits" if cache_hit else "cache_misses")
        n_exp = sum(1 for i in items if i["source"] == "explore")
        if n_exp:
            self.metrics.inc("explore_slots_served", n_exp)
        self.metrics.observe(total)
        return {"user_id": int(uid), "items": items, "cache_hit": cache_hit, "source": source,
                "timings_ms": {k_: round(v, 3) for k_, v in timings.items()}, "model_version": self.version}

    def feedback(self, uid: int, item_id: int, clicked: bool = True) -> dict:
        if clicked:
            cat = int(self.store.categories([item_id])[0])
            self.bandit.state.record_click(item_id, cat)
            self.metrics.inc("clicks")
        self.metrics.inc("feedback_events")
        imp, clk = self.bandit.state.get(item_id)
        return {"item_id": int(item_id), "impressions": imp, "clicks": clk}

    def bandit_stats(self, item_id: int) -> dict:
        cat = int(self.store.categories([item_id])[0])
        a, b = self.bandit.posterior(item_id, cat)
        imp, clk = self.bandit.state.get(item_id)
        return {"item_id": int(item_id), "alpha": a, "beta": b, "impressions": imp, "clicks": clk, "mean": a / (a + b)}

    def health(self) -> dict:
        return {"status": "ok", "model_version": self.version, "n_items": int(len(self.store.catalog_items())),
                "index_backend": getattr(self.index, "backend", "?"), "cache_backend": getattr(self.cache, "backend", "?"),
                "bandit_backend": getattr(self.bandit.state, "backend", "memory"),
                "retriever": getattr(self.encoder, "name", "?"), "ranker": self.ranker.kind}

    def ready(self) -> tuple[bool, dict]:
        n_items = int(len(self.store.catalog_items()))
        index_ok = False
        try:
            index_ok = len(self.index) > 0
        except Exception as exc:  # noqa: BLE001
            log.warning("readiness index check failed: %s", exc)
        ok = n_items > 0 and index_ok and self.ranker.model is not None
        return ok, {**self.health(), "status": "ready" if ok else "not_ready", "index_ok": index_ok}
