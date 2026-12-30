"""Thompson Sampling exploration layer.

Honest naming: this is a NON-contextual Beta-Bernoulli bandit over items. Cold-start items inherit a
hierarchical prior from their *category's* observed click rate (shrinkage), so a brand-new item in a
good category starts optimistic instead of at Beta(1,1).

Prior hierarchy (global -> category -> item), all on a realistic CTR scale (default prior mean 1%):
    g   = (global_clicks + a0) / (global_imps + a0 + b0)                  global CTR
    m_c = (cat_clicks + s * g) / (cat_imps + s)                           category CTR, shrunk to g
    alpha_i = kappa * m_c + c_i      beta_i = kappa * (1 - m_c) + (n_i - c_i)       item posterior
    theta_i ~ Beta(alpha_i, beta_i)
The bandit fills `n_explore` slots of the final slate with the highest-theta items drawn from the
"uncertain" pool (cold items or items with few impressions) taken from the ranker's deeper results.
Exploit slots keep the ranker order. It runs AFTER the cache so exploration is never frozen.
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

from .utils import get_logger, load_json, save_json

log = get_logger("bandit")


class BanditState:
    """Thread-safe impression/click counters (items and categories)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.imp: dict[int, int] = defaultdict(int)
        self.clk: dict[int, int] = defaultdict(int)
        self.cat_imp: dict[int, int] = defaultdict(int)
        self.cat_clk: dict[int, int] = defaultdict(int)
        self.glob = {"imp": 0, "clk": 0}

    def record_impressions(self, items, cats) -> None:
        with self._lock:
            for i, c in zip(items, cats):
                self.imp[int(i)] += 1
                self.cat_imp[int(c)] += 1
                self.glob["imp"] += 1

    def record_click(self, item: int, cat: int) -> None:
        with self._lock:
            self.clk[int(item)] += 1
            self.cat_clk[int(cat)] += 1
            self.glob["clk"] += 1

    def get(self, item: int) -> tuple[int, int]:
        with self._lock:
            return self.imp.get(int(item), 0), self.clk.get(int(item), 0)

    def get_many(self, items) -> list[tuple[int, int]]:
        with self._lock:
            return [(self.imp.get(int(i), 0), self.clk.get(int(i), 0)) for i in items]

    def global_rate(self, a0: float, b0: float) -> float:
        with self._lock:
            return (self.glob["clk"] + a0) / (self.glob["imp"] + a0 + b0)

    def cat_rate(self, cat: int, a0: float, b0: float, shrink: float) -> float:
        g = self.global_rate(a0, b0)
        with self._lock:
            return (self.cat_clk.get(int(cat), 0) + shrink * g) / (self.cat_imp.get(int(cat), 0) + shrink)

    def cat_rates_many(self, cats, a0: float, b0: float, shrink: float) -> list[float]:
        g = self.global_rate(a0, b0)
        with self._lock:
            return [
                (self.cat_clk.get(int(c), 0) + shrink * g) / (self.cat_imp.get(int(c), 0) + shrink)
                if int(c) >= 0 else g
                for c in cats
            ]

    def posterior_inputs_many(self, items, cats, a0: float, b0: float, shrink: float) -> tuple[list[tuple[int, int]], list[float]]:
        with self._lock:
            counts = [(self.imp.get(int(i), 0), self.clk.get(int(i), 0)) for i in items]
            g = (self.glob["clk"] + a0) / (self.glob["imp"] + a0 + b0)
            rates = [
                (self.cat_clk.get(int(c), 0) + shrink * g) / (self.cat_imp.get(int(c), 0) + shrink)
                if int(c) >= 0 else g
                for c in cats
            ]
        return counts, rates

    def overview(self, limit: int = 24) -> dict:
        with self._lock:
            top_i = sorted(self.imp.items(), key=lambda kv: (-self.clk.get(kv[0], 0), -kv[1]))[:limit]
            top_c = sorted(self.cat_imp.items(), key=lambda kv: (-self.cat_clk.get(kv[0], 0), -kv[1]))[:limit]
            return {
                "glob": dict(self.glob),
                "tracked_items": len(self.imp),
                "tracked_categories": len(self.cat_imp),
                "top_items": [{"item_id": int(i), "impressions": int(im), "clicks": int(self.clk.get(i, 0))}
                              for i, im in top_i],
                "top_categories": [{"category_id": int(c), "impressions": int(im), "clicks": int(self.cat_clk.get(c, 0))}
                                   for c, im in top_c],
            }

    def reset(self) -> None:
        with self._lock:
            for d in (self.imp, self.clk, self.cat_imp, self.cat_clk):
                d.clear()
            self.glob = {"imp": 0, "clk": 0}

    def save(self, path: str | Path) -> None:
        with self._lock:
            save_json({"imp": self.imp, "clk": self.clk, "cat_imp": self.cat_imp, "cat_clk": self.cat_clk,
                       "glob": self.glob}, path)

    def load(self, path: str | Path) -> None:
        data = load_json(path)
        with self._lock:
            for name in ("imp", "clk", "cat_imp", "cat_clk"):
                d = getattr(self, name)
                d.clear()
                d.update({int(k): int(v) for k, v in data[name].items()})
            self.glob = {k: int(v) for k, v in data.get("glob", {"imp": 0, "clk": 0}).items()}


class RedisBanditState:
    """Multi-worker-safe Redis hash backend (`HINCRBY` / batched `HMGET`) with fail-open fallback.

    Uses five Redis hashes under `prefix`: `imp`, `clk`, `cat_imp`, `cat_clk`, `glob`.
    If Redis becomes unreachable, operations degrade gracefully to the local in-memory state.
    """

    backend = "redis"

    def __init__(self, url: str, prefix: str = "bandit:v1", fail_open: bool = True) -> None:
        import redis  # lazy optional dependency

        self.prefix = prefix
        self.fail_open = fail_open
        self._fallback = BanditState()
        self.client = redis.Redis.from_url(url, socket_timeout=0.05, socket_connect_timeout=0.25, decode_responses=True)
        self.client.ping()

    def _k(self, name: str) -> str:
        return f"{self.prefix}:{name}"

    def record_impressions(self, items, cats) -> None:
        items_i = [int(i) for i in items]
        cats_i = [int(c) for c in cats]
        if not items_i:
            return
        try:
            pipe = self.client.pipeline(transaction=False)
            for i, c in zip(items_i, cats_i):
                pipe.hincrby(self._k("imp"), str(i), 1)
                pipe.hincrby(self._k("cat_imp"), str(c), 1)
            pipe.hincrby(self._k("glob"), "imp", len(items_i))
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit record_impressions failed (%s); updating local fallback", exc)
            self._fallback.record_impressions(items_i, cats_i)

    def record_click(self, item: int, cat: int) -> None:
        i, c = int(item), int(cat)
        try:
            pipe = self.client.pipeline(transaction=False)
            pipe.hincrby(self._k("clk"), str(i), 1)
            pipe.hincrby(self._k("cat_clk"), str(c), 1)
            pipe.hincrby(self._k("glob"), "clk", 1)
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit record_click failed (%s); updating local fallback", exc)
            self._fallback.record_click(i, c)

    def get(self, item: int) -> tuple[int, int]:
        return self.get_many([item])[0]

    def get_many(self, items) -> list[tuple[int, int]]:
        fields = [str(int(i)) for i in items]
        if not fields:
            return []
        try:
            pipe = self.client.pipeline(transaction=False)
            pipe.hmget(self._k("imp"), fields)
            pipe.hmget(self._k("clk"), fields)
            imps, clks = pipe.execute()
            return [(int(im or 0), int(cl or 0)) for im, cl in zip(imps, clks)]
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit get_many failed (%s); using local fallback", exc)
            return self._fallback.get_many(items)

    def global_rate(self, a0: float, b0: float) -> float:
        try:
            vals = self.client.hmget(self._k("glob"), ["imp", "clk"])
            imp, clk = int(vals[0] or 0), int(vals[1] or 0)
            return (clk + a0) / (imp + a0 + b0)
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit global_rate failed (%s); using local fallback", exc)
            return self._fallback.global_rate(a0, b0)

    def cat_rate(self, cat: int, a0: float, b0: float, shrink: float) -> float:
        return self.cat_rates_many([cat], a0, b0, shrink)[0]

    def cat_rates_many(self, cats, a0: float, b0: float, shrink: float) -> list[float]:
        cats_i = [int(c) for c in cats]
        if not cats_i:
            return []
        uniq = sorted({c for c in cats_i if c >= 0})
        try:
            pipe = self.client.pipeline(transaction=False)
            pipe.hmget(self._k("glob"), ["imp", "clk"])
            if uniq:
                fields = [str(c) for c in uniq]
                pipe.hmget(self._k("cat_imp"), fields)
                pipe.hmget(self._k("cat_clk"), fields)
            res = pipe.execute()
            g_imp, g_clk = int(res[0][0] or 0), int(res[0][1] or 0)
            g = (g_clk + a0) / (g_imp + a0 + b0)
            cmap = {}
            if uniq:
                for c, ci, cc in zip(uniq, res[1], res[2]):
                    cmap[c] = (int(cc or 0) + shrink * g) / (int(ci or 0) + shrink)
            return [cmap.get(c, g) for c in cats_i]
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit cat_rates_many failed (%s); using local fallback", exc)
            return self._fallback.cat_rates_many(cats_i, a0, b0, shrink)

    def posterior_inputs_many(self, items, cats, a0: float, b0: float, shrink: float) -> tuple[list[tuple[int, int]], list[float]]:
        """Single-round-trip Redis pipeline fetching item counts + category/global rates together."""
        i_fields = [str(int(i)) for i in items]
        cats_i = [int(c) for c in cats]
        uniq = sorted({c for c in cats_i if c >= 0})
        if not i_fields:
            return [], []
        try:
            pipe = self.client.pipeline(transaction=False)
            pipe.hmget(self._k("imp"), i_fields)
            pipe.hmget(self._k("clk"), i_fields)
            pipe.hmget(self._k("glob"), ["imp", "clk"])
            if uniq:
                c_fields = [str(c) for c in uniq]
                pipe.hmget(self._k("cat_imp"), c_fields)
                pipe.hmget(self._k("cat_clk"), c_fields)
            res = pipe.execute()
            counts = [(int(im or 0), int(cl or 0)) for im, cl in zip(res[0], res[1])]
            g_imp, g_clk = int(res[2][0] or 0), int(res[2][1] or 0)
            g = (g_clk + a0) / (g_imp + a0 + b0)
            cmap = {}
            if uniq:
                for c, ci, cc in zip(uniq, res[3], res[4]):
                    cmap[c] = (int(cc or 0) + shrink * g) / (int(ci or 0) + shrink)
            rates = [cmap.get(c, g) for c in cats_i]
            return counts, rates
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit posterior_inputs_many failed (%s); using local fallback", exc)
            return self._fallback.posterior_inputs_many(items, cats_i, a0, b0, shrink)

    def overview(self, limit: int = 24) -> dict:
        try:
            pipe = self.client.pipeline(transaction=False)
            for n in ("imp", "clk", "cat_imp", "cat_clk", "glob"):
                pipe.hgetall(self._k(n))
            imp_raw, clk_raw, ci_raw, cc_raw, glob_raw = pipe.execute()
            imp = {int(k): int(v) for k, v in imp_raw.items()}
            clk = {int(k): int(v) for k, v in clk_raw.items()}
            ci = {int(k): int(v) for k, v in ci_raw.items()}
            cc = {int(k): int(v) for k, v in cc_raw.items()}
            top_i = sorted(imp.items(), key=lambda kv: (-clk.get(kv[0], 0), -kv[1]))[:limit]
            top_c = sorted(ci.items(), key=lambda kv: (-cc.get(kv[0], 0), -kv[1]))[:limit]
            return {
                "glob": {"imp": int(glob_raw.get("imp", 0)), "clk": int(glob_raw.get("clk", 0))},
                "tracked_items": len(imp),
                "tracked_categories": len(ci),
                "top_items": [{"item_id": i, "impressions": im, "clicks": clk.get(i, 0)} for i, im in top_i],
                "top_categories": [{"category_id": c, "impressions": im, "clicks": cc.get(c, 0)} for c, im in top_c],
            }
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit overview failed (%s); using local fallback", exc)
            return self._fallback.overview(limit)

    def reset(self) -> None:
        try:
            self.client.delete(*(self._k(n) for n in ("imp", "clk", "cat_imp", "cat_clk", "glob")))
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit reset failed (%s)", exc)
        self._fallback.reset()

    def save(self, path: str | Path) -> None:
        try:
            data = {
                name: {int(k): int(v) for k, v in self.client.hgetall(self._k(name)).items()}
                for name in ("imp", "clk", "cat_imp", "cat_clk")
            }
            glob_raw = self.client.hgetall(self._k("glob"))
            data["glob"] = {k: int(v) for k, v in glob_raw.items()} or {"imp": 0, "clk": 0}
            save_json(data, path)
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit save failed (%s); saving fallback state", exc)
            self._fallback.save(path)

    def load(self, path: str | Path) -> None:
        data = load_json(path)
        try:
            pipe = self.client.pipeline(transaction=False)
            pipe.delete(*(self._k(n) for n in ("imp", "clk", "cat_imp", "cat_clk", "glob")))
            for name in ("imp", "clk", "cat_imp", "cat_clk"):
                mapping = {str(k): int(v) for k, v in data.get(name, {}).items()}
                if mapping:
                    pipe.hset(self._k(name), mapping=mapping)
            glob_map = {str(k): int(v) for k, v in data.get("glob", {"imp": 0, "clk": 0}).items()}
            pipe.hset(self._k("glob"), mapping=glob_map)
            pipe.execute()
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis bandit load failed (%s); loading into local fallback", exc)
            self._fallback.load(path)


def make_bandit_state(cfg: dict, redis_url: str | None = None):
    """Build bandit state store; honors env `BANDIT_BACKEND` (memory | redis) with fail-open fallback."""
    backend = os.getenv("BANDIT_BACKEND") or cfg.get("state_backend", "memory")
    if backend == "redis":
        url = os.getenv("REDIS_URL") or redis_url or cfg.get("redis_url", "redis://localhost:6379/0")
        prefix = cfg.get("redis_prefix", "bandit:v1")
        try:
            state = RedisBanditState(url, prefix=prefix)
            log.info("bandit state backend: redis (%s)", prefix)
            return state
        except Exception as exc:  # noqa: BLE001
            log.warning("Redis bandit state unavailable (%s); falling back to memory", exc)
    return BanditState()


class ThompsonBandit:
    def __init__(self, cfg: dict, seed: int = 0, state=None) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.n_explore = int(cfg["n_explore"])
        self.positions = list(cfg["explore_positions"])
        self.pool_size = int(cfg["pool_size"])
        self.min_imp = int(cfg["min_impressions"])
        self.kappa = float(cfg["prior_strength"])
        self.shrink = float(cfg.get("cat_shrinkage", 200.0))
        self.a0, self.b0 = (float(x) for x in cfg["default_prior"])
        self.state = state if state is not None else BanditState()
        self._rng = np.random.default_rng(seed)
        self._rng_lock = threading.Lock()

    # -- posterior ------------------------------------------------------------------------------
    def posterior(self, item: int, cat: int) -> tuple[float, float]:
        imp, clk = self.state.get(item)
        clk = min(clk, imp) if imp else clk
        m = (self.state.cat_rate(cat, self.a0, self.b0, self.shrink) if cat >= 0
             else self.state.global_rate(self.a0, self.b0))
        return self.kappa * m + clk, self.kappa * (1.0 - m) + max(imp - clk, 0)

    def sample(self, items, cats) -> np.ndarray:
        counts, rates = self.state.posterior_inputs_many(items, cats, self.a0, self.b0, self.shrink)
        ab = np.empty((len(counts), 2), dtype=float)
        for idx, ((imp, clk), m) in enumerate(zip(counts, rates)):
            c = min(clk, imp) if imp else clk
            ab[idx, 0] = self.kappa * m + c
            ab[idx, 1] = self.kappa * (1.0 - m) + max(imp - c, 0)
        with self._rng_lock:
            return self._rng.beta(ab[:, 0], ab[:, 1])

    # -- slate composition ---------------------------------------------------------------------
    def compose_slate(self, ranked_ids, cats, cold_mask, k: int, explore: bool = True) -> list[dict]:
        ranked_ids = [int(i) for i in ranked_ids]
        n_exp = min(self.n_explore, max(k - 1, 0)) if (explore and self.enabled) else 0
        chosen: list[tuple[int, float]] = []
        if n_exp:
            lo = k - n_exp
            end = min(len(ranked_ids), self.pool_size)
            cand_slice = ranked_ids[lo:end]
            counts = self.state.get_many(cand_slice) if cand_slice else []
            pool = [
                lo + offset
                for offset, (imp, _) in enumerate(counts)
                if cold_mask[lo + offset] or imp < self.min_imp
            ]
            if pool:
                thetas = self.sample([ranked_ids[j] for j in pool], [cats[j] for j in pool])
                top = np.argsort(-thetas, kind="stable")[:n_exp]
                chosen = [(ranked_ids[pool[t]], float(thetas[t])) for t in top]
        chosen_ids = {i for i, _ in chosen}
        rest = [i for i in ranked_ids if i not in chosen_ids]
        free = [p for p in self.positions if p < k][:len(chosen)]
        extra = [p for p in range(k - 1, -1, -1) if p not in free]
        free += extra[:len(chosen) - len(free)]
        slate: list[dict | None] = [None] * k
        for pos, (item, theta) in zip(sorted(free), sorted(chosen, key=lambda x: -x[1])):
            slate[pos] = {"item_id": item, "source": "explore", "theta": theta}
        it = iter(rest)
        for pos in range(k):
            if slate[pos] is None:
                nxt = next(it, None)
                if nxt is None:
                    break
                slate[pos] = {"item_id": nxt, "source": "exploit", "theta": None}
        return [s for s in slate if s is not None]
