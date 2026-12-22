"""
backend/routers/arena.py
------------------------
Human-in-the-Loop (HITL) Arena override endpoint.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.auth import AuthUser, get_current_user
from backend.database import ChatDatabase
from backend.rate_limiter import enforce_rate_limit
from backend.schemas import ArenaOverrideRequest, ArenaOverrideResponse
from vector_memory import save_memory

router = APIRouter(prefix="/api/v1/arena", tags=["Arena & Evaluation"])


@router.post("/override", response_model=ArenaOverrideResponse)
def override_winner(
    req: ArenaOverrideRequest,
    request: Request,
    user: AuthUser = Depends(get_current_user),
) -> ArenaOverrideResponse:
    enforce_rate_limit(request, key_suffix=f"user:{user.user_id}")
    db: ChatDatabase = request.app.state.db
    updated = db.promote_message_winner(
        thread_id=req.thread_id,
        message_id=req.message_id,
        user_id=user.user_id,
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arena message not found or has no alternative contender to promote",
        )

    # Persist human-preferred response into long-term vector memory
    save_memory("assistant", f"[{updated['promoted_winner']} - Human Override]: {updated['content']}", user.memory_session_id)
    return ArenaOverrideResponse(**updated)
