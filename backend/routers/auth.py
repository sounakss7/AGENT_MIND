"""
backend/routers/auth.py
-----------------------
Native JWT registration/login endpoints + current-user introspection.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.auth import (
    AuthUser,
    create_access_token,
    create_demo_guest_session,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.config import Settings
from backend.database import ChatDatabase
from backend.rate_limiter import enforce_rate_limit
from backend.schemas import LoginRequest, RegisterRequest, TokenResponse, UserProfile

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings

    if "@" not in req.email:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid email format")

    if db.get_user_by_email(req.email):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered")

    user = db.create_user(
        email=req.email,
        name=req.name,
        password_hash=hash_password(req.password),
        provider="local",
    )
    token = create_access_token(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        secret_key=settings.jwt_secret_key,
        expires_minutes=settings.jwt_expire_minutes,
        provider="local",
    )
    return TokenResponse(
        access_token=token,
        expires_in_seconds=settings.jwt_expire_minutes * 60,
        user=UserProfile(user_id=user["id"], email=user["email"], name=user["name"], provider="local"),
    )


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest, request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings

    user = db.get_user_by_email(req.email)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    token = create_access_token(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        secret_key=settings.jwt_secret_key,
        expires_minutes=settings.jwt_expire_minutes,
        provider=user.get("provider", "local"),
    )
    return TokenResponse(
        access_token=token,
        expires_in_seconds=settings.jwt_expire_minutes * 60,
        user=UserProfile(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider=user.get("provider", "local"),
        ),
    )


@router.post("/guest", response_model=TokenResponse)
def demo_guest(request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings
    res = create_demo_guest_session(settings, db)
    u = res["user"]
    return TokenResponse(
        access_token=res["access_token"],
        expires_in_seconds=7200,
        user=UserProfile(user_id=u.user_id, email=u.email, name=u.name, provider="guest"),
    )


@router.get("/me", response_model=UserProfile)
def get_me(user: AuthUser = Depends(get_current_user)) -> UserProfile:
    return UserProfile(user_id=user.user_id, email=user.email, name=user.name, provider=user.provider)
