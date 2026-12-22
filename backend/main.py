"""
backend/main.py
---------------
FastAPI entrypoint for the decoupled AGENT_MIND (Neuroplexa AI) backend.
Run locally with:
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, get_settings
from backend.database import ChatDatabase
from backend.rate_limiter import SlidingWindowRateLimiter
from backend.routers import arena, auth, chat, health


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or get_settings()
    db = ChatDatabase(cfg.database_url)
    limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
        redis_url=cfg.redis_url,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        db.init_schema()
        yield

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Stateless multi-model agent API with JWT/Supabase auth, SSE streaming, PostgreSQL/SQLite persistence, Redis rate limiting, and Qdrant vector memory.",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.db = db
    application.state.rate_limiter = limiter

    # Initialize schema immediately as well for TestClient contexts without lifespan
    db.init_schema()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(auth.router)
    application.include_router(chat.router)
    application.include_router(arena.router)
    return application


app = create_app()
