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
