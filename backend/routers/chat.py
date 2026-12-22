"""
backend/routers/chat.py
-----------------------
Async chat inference, Server-Sent Events (SSE) streaming, and persistent thread endpoints.
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from backend.auth import AuthUser, get_current_user
from backend.config import Settings
from backend.database import ChatDatabase
from backend.rate_limiter import enforce_rate_limit
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    MessageRecord,
    ThreadDetail,
    ThreadSummary,
)
from backend.services.chat_service import process_chat, stream_chat_sse

router = APIRouter(prefix="/api/v1", tags=["Chat & Threads"])


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    req: ChatRequest,
    request: Request,
    user: AuthUser = Depends(get_current_user),
) -> ChatResponse:
    enforce_rate_limit(request, key_suffix=f"user:{user.user_id}")
    settings: Settings = request.app.state.settings
    db: ChatDatabase = request.app.state.db
    return await process_chat(req, user, settings, db)


@router.post("/chat/stream")
async def chat_stream_endpoint(
    req: ChatRequest,
    request: Request,
    user: AuthUser = Depends(get_current_user),
) -> StreamingResponse:
    enforce_rate_limit(request, key_suffix=f"user:{user.user_id}")
    settings: Settings = request.app.state.settings
    db: ChatDatabase = request.app.state.db
    return StreamingResponse(
        stream_chat_sse(req, user, settings, db),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/threads", response_model=List[ThreadSummary])
def list_threads(
    request: Request,
    limit: int = 30,
    user: AuthUser = Depends(get_current_user),
) -> List[ThreadSummary]:
    db: ChatDatabase = request.app.state.db
    rows = db.list_threads(user.user_id, limit=min(max(limit, 1), 100))
    return [ThreadSummary(id=r["id"], title=r["title"], created_at=r["created_at"], updated_at=r["updated_at"]) for r in rows]


@router.get("/threads/{thread_id}", response_model=ThreadDetail)
def get_thread_detail(
    thread_id: str,
    request: Request,
    user: AuthUser = Depends(get_current_user),
) -> ThreadDetail:
    db: ChatDatabase = request.app.state.db
    thread = db.get_thread(thread_id, user.user_id)
    if not thread:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    msgs = db.list_messages(thread_id)
    return ThreadDetail(
        thread=ThreadSummary(
            id=thread["id"],
            title=thread["title"],
            created_at=thread["created_at"],
            updated_at=thread["updated_at"],
        ),
        messages=[MessageRecord(**{k: m[k] for k in MessageRecord.model_fields}) for m in msgs],
    )
