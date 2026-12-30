"""FastAPI serving layer:  POST /recommend  POST /feedback  GET /health  GET /metrics  (+ helpers for the UI).

Run:  uvicorn src.api:app --host 0.0.0.0 --port 8000      (single worker: bandit state is in-process)
"""
from __future__ import annotations

import asyncio
import itertools
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .console_api import build_console_router
from .service import RecommenderService
from .utils import get_logger, load_config

log = get_logger("api")


class RecommendRequest(BaseModel):
    user_id: int
    k: int = Field(10, ge=1, le=50)
    explore: bool = True
    use_cache: bool = True


class SlateItem(BaseModel):
    item_id: int
    position: int
    source: str                      # exploit (ranker order) | explore (Thompson sampling slot)
    score: float
    category_id: int
    is_cold: bool
    theta: float | None = None       # Thompson sample for explore slots


class RecommendResponse(BaseModel):
    user_id: int
    items: list[SlateItem]
    cache_hit: bool
    source: str                      # two_stage | popularity_cold_user | popularity_fallback
    timings_ms: dict[str, float]
    model_version: str


class FeedbackRequest(BaseModel):
    user_id: int
    item_id: int
    clicked: bool = True


class FeedbackResponse(BaseModel):
    item_id: int
    impressions: int
    clicks: int


def create_app(service: RecommenderService | None = None, cfg: dict | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        conf = cfg or load_config()
        if getattr(app.state, "service", None) is None:
            app.state.service = RecommenderService.from_artifacts(conf)
        state_path = Path(conf["bandit"].get("state_path", "artifacts/bandit_state.json"))
        if state_path.exists():
            try:
                app.state.service.bandit.state.load(state_path)
                log.info("bandit state restored from %s", state_path)
            except Exception as exc:  # noqa: BLE001 - corrupt state must not block startup
                log.warning("failed to restore bandit state from %s (%s); starting fresh", state_path, exc)
        yield
        try:
            app.state.service.bandit.state.save(state_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("failed to persist bandit state to %s (%s)", state_path, exc)

    app = FastAPI(title="Cascade RecSys — Two-Stage Recommender", version="1.0.0", lifespan=lifespan)
    app.state.service = service
    app.state.cfg = cfg

    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in raw_origins.split(",") if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response

    def svc() -> RecommenderService:
        if app.state.service is None:
            raise HTTPException(503, "model not loaded")
        return app.state.service

    @app.post("/recommend", response_model=RecommendResponse)
    async def recommend(req: RecommendRequest):
        # CPU-bound numpy/model work runs in a worker thread so the event loop stays responsive
        return await asyncio.to_thread(svc().recommend, req.user_id, req.k, req.explore, req.use_cache)

    @app.post("/feedback", response_model=FeedbackResponse)
    async def feedback(req: FeedbackRequest):
        return await asyncio.to_thread(svc().feedback, req.user_id, req.item_id, req.clicked)

    @app.get("/health")
    async def health():
        return svc().health()

    @app.get("/ready")
    async def ready(response: Response):
        ok, payload = await asyncio.to_thread(svc().ready)
        if not ok:
            response.status_code = 503
        return payload

    @app.get("/metrics")
    async def metrics():
        return Response(svc().metrics.text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/bandit/{item_id}")
    async def bandit_item(item_id: int):
        return svc().bandit_stats(item_id)

    @app.get("/sample_users")
    async def sample_users(n: int = 10):
        s = svc()
        limit = max(1, min(n, 100))
        users = []
        for u in itertools.islice(s.store.user_index, 20_000):
            if len(s.store.history(u, 5)):
                users.append(u)
                if len(users) >= limit:
                    break
        return {"user_ids": users}

    app.include_router(build_console_router(svc, lambda: app.state.cfg or load_config()))

    return app


app = create_app()
