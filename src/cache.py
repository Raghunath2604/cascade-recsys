"""Recommendation cache. Redis in production, an in-process TTL cache as fail-open fallback.

IMPORTANT design rule: only the *ranked candidate list* (retrieval + ranker output) is cached.
The bandit runs after the cache, so exploration and /feedback updates are never frozen by it.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict

from .utils import get_logger

log = get_logger("cache")


class NoCache:
    backend = "none"

    def get(self, key: str):
        return None

    def set(self, key: str, value) -> None:
        return None


class MemoryCache:
    backend = "memory"

    def __init__(self, ttl: float = 300.0, max_items: int = 50_000) -> None:
        self.ttl, self.max_items = ttl, max_items
        self._d: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return None
            if hit[0] < time.monotonic():
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return hit[1]

    def set(self, key: str, value) -> None:
        with self._lock:
            self._d[key] = (time.monotonic() + self.ttl, value)
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)


class RedisCache:
    backend = "redis"

    def __init__(self, url: str, ttl: int = 300, fail_open: bool = True) -> None:
        import redis  # lazy: optional dependency

        self.ttl, self.fail_open = int(ttl), fail_open
        self.client = redis.Redis.from_url(url, socket_timeout=0.05, socket_connect_timeout=0.25)
        self.client.ping()

    def get(self, key: str):
        try:
            raw = self.client.get(key)
            return None if raw is None else json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis get failed: %s", exc)
            return None

    def set(self, key: str, value) -> None:
        try:
            self.client.setex(key, self.ttl, json.dumps(value))
        except Exception as exc:  # noqa: BLE001
            if not self.fail_open:
                raise
            log.warning("redis set failed: %s", exc)


def make_cache(cfg: dict):
    """Build the configured cache; if Redis is unreachable, degrade to the in-memory cache."""
    backend = cfg.get("backend", "memory")
    if backend == "none":
        return NoCache()
    if backend == "redis":
        try:
            return RedisCache(os.getenv("REDIS_URL") or cfg["url"], cfg["ttl_seconds"])
        except Exception as exc:  # noqa: BLE001
            log.warning("Redis unavailable (%s); falling back to in-memory cache", exc)
    return MemoryCache(cfg["ttl_seconds"], cfg.get("max_items", 50_000))
