import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api import create_app  # noqa: E402
from src.cache import MemoryCache  # noqa: E402
from src.service import RecommenderService  # noqa: E402
from tests.helpers import lite_stack  # noqa: E402


def _client():
    svc = RecommenderService.from_artifacts(lite_stack(), cache=MemoryCache(300))
    uid = next(u for u in svc.store.user_index if len(svc.store.history(u, 20)) >= 3)
    return TestClient(create_app(svc, lite_stack())), uid


def test_health_recommend_feedback_metrics():
    c, uid = _client()
    assert c.get("/health").json()["status"] == "ok"
    ready = c.get("/ready")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    r = c.post("/recommend", json={"user_id": uid, "k": 10}, headers={"X-Request-ID": "req-test-123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "req-test-123"
    body = r.json()
    assert len(body["items"]) == 10 and "total_ms" in body["timings_ms"]
    item = body["items"][0]["item_id"]
    fb = c.post("/feedback", json={"user_id": uid, "item_id": item, "clicked": True})
    assert fb.status_code == 200 and fb.json()["clicks"] >= 1
    m = c.get("/metrics").text
    assert "# TYPE recsys_requests_total counter" in m and "recsys_request_latency_ms_sum" in m
    assert c.get(f"/bandit/{item}").json()["alpha"] > 0
    assert len(c.get("/sample_users?n=5").json()["user_ids"]) >= 1


def test_validation_errors_and_cold_user():
    c, _ = _client()
    assert c.post("/recommend", json={"user_id": 1, "k": 0}).status_code == 422
    assert c.post("/recommend", json={"user_id": "abc"}).status_code == 422
    r = c.post("/recommend", json={"user_id": 123456789, "k": 5})
    assert r.status_code == 200 and r.json()["source"] == "popularity_cold_user"


def test_console_v1_endpoints():
    c, uid = _client()
    ov = c.get("/api/v1/overview")
    assert ov.status_code == 200 and ov.json()["health"]["status"] == "ok"
    assert c.get("/api/v1/reports").status_code == 200
    snap = c.get("/api/v1/metrics/snapshot")
    assert snap.status_code == 200 and "histogram" in snap.json()
    uctx = c.get(f"/api/v1/user/{uid}/context")
    assert uctx.status_code == 200 and uctx.json()["has_history"] is True
    cold_ctx = c.get("/api/v1/user/999999999/context")
    assert cold_ctx.status_code == 200 and cold_ctx.json()["has_history"] is False
    cmp_res = c.post("/api/v1/simulate/compare", json={"user_id": uid, "k": 10})
    assert cmp_res.status_code == 200
    pols = cmp_res.json()["policies"]
    assert {"popularity", "two_tower", "lightgbm", "bandit"} <= set(pols)
    assert all(len(v["items"]) == 10 for v in pols.values())
    bov = c.get("/api/v1/bandit/overview?limit=10")
    assert bov.status_code == 200 and "global" in bov.json()
    ci = c.get("/api/v1/cold-items?limit=10")
    assert ci.status_code == 200 and len(ci.json()["items"]) >= 1
