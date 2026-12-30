"""Latency / throughput benchmark.

inprocess : calls the service directly -> isolates model latency (retrieval / ranking / bandit breakdown).
http      : async load test against the running FastAPI app (needs `httpx`) -> end-to-end p50/p95/p99 + QPS.

Both modes report UNCACHED (cold cache, every request runs retrieval + ranking) and CACHED phases separately,
plus the hardware used, so the numbers on your README are reproducible and honest.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import platform
import time

import numpy as np

from src.cache import make_cache
from src.data_pipeline import load_processed
from src.service import RecommenderService
from src.utils import get_logger, load_config, parse_overrides, reports_dir, save_json

log = get_logger("benchmark")


def pct(vals, q: float) -> float:
    return float(np.percentile(vals, q)) if len(vals) else float("nan")


def summarize(lat_ms: list[float], wall_s: float) -> dict:
    return {"n": len(lat_ms), "p50_ms": pct(lat_ms, 50), "p95_ms": pct(lat_ms, 95), "p99_ms": pct(lat_ms, 99),
            "mean_ms": float(np.mean(lat_ms)) if lat_ms else float("nan"), "qps": len(lat_ms) / wall_s if wall_s else 0.0}


def hardware() -> dict:
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "processor": platform.processor() or "n/a"}


def bench_inprocess(cfg: dict) -> dict:
    b = cfg["benchmark"]
    rng = np.random.default_rng(cfg["seed"])
    service = RecommenderService.from_artifacts(cfg, cache=make_cache(cfg["cache"]))
    store = service.store
    cand = [u for u in store.user_index if len(store.history(u, cfg["data"]["history_len"]))]
    users = list(rng.choice(cand, min(b["n_users"], len(cand)), replace=False))
    stream = [users[i % len(users)] for i in range(b["requests"])]
    for u in users[:20]:                                          # warm-up (imports, BLAS threads, JIT-ish effects)
        service.recommend(u, use_cache=False)

    parts: dict[str, list[float]] = {"retrieval_ms": [], "rank_ms": [], "bandit_ms": []}
    lat, t0 = [], time.perf_counter()
    for u in stream:
        r = service.recommend(u, use_cache=False)
        lat.append(r["timings_ms"]["total_ms"])
        for key in parts:
            if key in r["timings_ms"]:
                parts[key].append(r["timings_ms"][key])
    uncached = summarize(lat, time.perf_counter() - t0)
    uncached["breakdown_mean_ms"] = {k: float(np.mean(v)) for k, v in parts.items() if v}

    for u in users:                                               # populate the cache
        service.recommend(u, use_cache=True)
    lat, t0 = [], time.perf_counter()
    for u in stream:
        lat.append(service.recommend(u, use_cache=True)["timings_ms"]["total_ms"])
    cached = summarize(lat, time.perf_counter() - t0)
    return {"mode": "inprocess", "index_backend": service.health()["index_backend"],
            "cache_backend": service.health()["cache_backend"], "uncached": uncached, "cached": cached}


async def _http_phase(client, url: str, stream: list[int], concurrency: int, use_cache: bool) -> dict:
    sem, lat = asyncio.Semaphore(concurrency), []

    async def one(uid: int) -> None:
        async with sem:
            t = time.perf_counter()
            r = await client.post(f"{url}/recommend", json={"user_id": int(uid), "use_cache": use_cache})
            r.raise_for_status()
            lat.append((time.perf_counter() - t) * 1e3)

    t0 = time.perf_counter()
    await asyncio.gather(*(one(u) for u in stream))
    return summarize(lat, time.perf_counter() - t0)


def bench_http(cfg: dict) -> dict:
    import httpx

    b = cfg["benchmark"]
    rng = np.random.default_rng(cfg["seed"])
    events, _, _ = load_processed(cfg)
    counts = events["user_id"].value_counts()
    users = list(rng.choice(counts[counts >= 2].index.to_numpy(), b["n_users"], replace=False))
    stream = [users[i % len(users)] for i in range(b["requests"])]

    async def run() -> dict:
        async with httpx.AsyncClient(timeout=30.0, limits=httpx.Limits(max_connections=b["concurrency"] * 2)) as c:
            health = (await c.get(f"{b['url']}/health")).json()
            await _http_phase(c, b["url"], users[:20], 4, False)                     # warm-up
            unc = await _http_phase(c, b["url"], stream, b["concurrency"], False)
            await _http_phase(c, b["url"], users, b["concurrency"], True)           # populate cache
            cac = await _http_phase(c, b["url"], stream, b["concurrency"], True)
            return {
                "mode": "http",
                "concurrency": b["concurrency"],
                "index_backend": health.get("index_backend"),
                "cache_backend": health.get("cache_backend"),
                "bandit_backend": health.get("bandit_backend"),
                "retriever": health.get("retriever"),
                "ranker": health.get("ranker"),
                "uncached": unc,
                "cached": cac,
            }

    return asyncio.run(run())


def run_benchmark(cfg: dict, mode: str | None = None) -> dict:
    mode = mode or cfg["benchmark"]["mode"]
    res = bench_http(cfg) if mode == "http" else bench_inprocess(cfg)
    res["hardware"] = hardware()
    res["requests"] = cfg["benchmark"]["requests"]
    out = reports_dir(cfg)
    save_json(res, out / f"benchmark_{res['mode']}.json")
    def row(name, r):
        return f"| {name} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['qps']:.0f} |"
    md = (f"### Latency benchmark ({res['mode']}, {res['requests']} requests, {res['hardware']['cpu_count']} CPU)\n\n"
          "| Phase | p50 ms | p95 ms | p99 ms | QPS |\n|---|---|---|---|---|\n"
          f"{row('uncached (retrieval + rank)', res['uncached'])}\n{row('cached ranked list', res['cached'])}\n")
    if "breakdown_mean_ms" in res["uncached"]:
        md += "\nMean uncached breakdown (ms): " + ", ".join(f"{k}={v:.2f}" for k, v in res["uncached"]["breakdown_mean_ms"].items()) + "\n"
    if "index_backend" in res:
        extra = f" | bandit backend: {res['bandit_backend']}" if res.get("bandit_backend") else ""
        stack = f" | stack: {res['retriever']} + {res['ranker']}" if res.get("retriever") else ""
        md += f"\nIndex backend: {res['index_backend']} | cache backend: {res['cache_backend']}{extra}{stack}\n"
    (out / f"benchmark_{res['mode']}.md").write_text(md, encoding="utf-8")
    log.info("\n%s", md)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--mode", choices=["inprocess", "http"], default=None)
    a = ap.parse_args()
    run_benchmark(load_config(a.config, parse_overrides(a.overrides)), a.mode)


if __name__ == "__main__":
    main()
