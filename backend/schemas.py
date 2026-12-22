"""
backend/schemas.py
------------------
Pydantic v2 request and response schemas for OpenAPI / Swagger validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    name: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    user_id: str
    email: str
    name: str
    provider: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserProfile


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12000)
    thread_id: Optional[str] = None
    routing_mode: Literal["self", "gemini", "groq"] = "self"
    candidate_a: str = Field(default="groq", description="First contender: gemini, groq, deepseek-flash, kimi-k3")
    candidate_b: str = Field(default="gemini", description="Second contender: gemini, groq, deepseek-flash, kimi-k3")
    judge_type: Literal["mistral", "gemini", "groq", "human"] = "mistral"
    enable_fallbacks: bool = True


class ChatResponse(BaseModel):
    thread_id: str
    message_id: str
    route: str
    routing_engine: str
    routing_latency_ms: float
    answer: str
    winner_model: str = ""
    loser_model: str = ""
    loser_answer: str = ""
    judge_source: str = ""
    judgment: str = ""
    eval_scores: Dict[str, Any] = Field(default_factory=dict)
    blocked: bool = False
    block_reason: str = ""


class ArenaOverrideRequest(BaseModel):
    thread_id: str
    message_id: str


class ArenaOverrideResponse(BaseModel):
    thread_id: str
    message_id: str
    original_winner: str
    promoted_winner: str
    content: str


class ThreadSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    id: str
    role: str
    content: str
    route: str = ""
    routing_latency_ms: float = 0.0
    winner_model: str = ""
    loser_model: str = ""
    loser_content: str = ""
    judge_source: str = ""
    eval_scores: Dict[str, Any] = Field(default_factory=dict)
    human_overridden: bool = False
    created_at: str


class ThreadDetail(BaseModel):
    thread: ThreadSummary
    messages: List[MessageRecord]


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    rate_limiter: str
    supabase_auth_enabled: bool
    qdrant_configured: bool


class OtpSendRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    create_user: bool = True


class OtpResendRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)


class OtpVerifyRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    token: str = Field(..., min_length=6, max_length=64)
    otp_type: Literal["email", "signup"] = "email"


class MessageResponse(BaseModel):
    status: str
    message: str

