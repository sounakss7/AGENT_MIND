"""
backend/routers/health.py
-------------------------
Liveness and dependency readiness endpoint for Docker / Render / Kubernetes health checks.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.config import Settings
from backend.database import ChatDatabase
from backend.rate_limiter import SlidingWindowRateLimiter
from backend.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    settings: Settings = request.app.state.settings
    db: ChatDatabase = request.app.state.db
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter

    db_ok = db.ping()
    db_kind = "postgresql" if db.is_postgres else "sqlite"

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=settings.app_version,
        database=f"{db_kind}:{'up' if db_ok else 'down'}",
        rate_limiter=limiter.backend_name,
        supabase_auth_enabled=bool(
            settings.supabase_jwt_secret or (settings.supabase_url and settings.supabase_anon_key)
        ),
        qdrant_configured=bool(settings.qdrant_url and settings.qdrant_api_key),
    )
