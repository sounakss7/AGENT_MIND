"""
backend/routers/auth.py
-----------------------
Native JWT registration/login endpoints + current-user introspection.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.auth import (
    AuthUser,
    authenticate_account,
    create_demo_guest_session,
    get_current_user,
    register_account,
    resend_signup_otp,
    send_email_otp,
    verify_email_otp,
)
from backend.config import Settings
from backend.database import ChatDatabase
from backend.rate_limiter import enforce_rate_limit
from backend.schemas import (
    LoginRequest,
    MessageResponse,
    OtpResendRequest,
    OtpSendRequest,
    OtpVerifyRequest,
    RegisterRequest,
    TokenResponse,
    UserProfile,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings

    if "@" not in req.email:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid email format")

    try:
        res = register_account(req.email, req.name, req.password, settings, db)
    except ValueError as exc:
        msg = str(exc)
        low = msg.lower()
        if "already exists" in low or "already registered" in low:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered") from exc
        if "valid email" in low:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=msg) from exc
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg) from exc

    u = res["user"]
    token = "" if res.get("requires_email_confirmation") else res["access_token"]
    return TokenResponse(
        access_token=token,
        expires_in_seconds=settings.jwt_expire_minutes * 60 if token else 0,
        user=UserProfile(user_id=u.user_id, email=u.email, name=u.name, provider=u.provider),
    )


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest, request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings

    try:
        res = authenticate_account(req.email, req.password, settings, db)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc

    u = res["user"]
    return TokenResponse(
        access_token=res["access_token"],
        expires_in_seconds=settings.jwt_expire_minutes * 60,
        user=UserProfile(user_id=u.user_id, email=u.email, name=u.name, provider=u.provider),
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


@router.post("/otp/send", response_model=MessageResponse)
def send_otp(req: OtpSendRequest, request: Request) -> MessageResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings
    try:
        send_email_otp(req.email, settings, create_user=req.create_user, db=db)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return MessageResponse(status="ok", message="Verification code sent to email.")


@router.post("/otp/resend", response_model=MessageResponse)
def resend_otp(req: OtpResendRequest, request: Request) -> MessageResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings
    try:
        resend_signup_otp(req.email, settings, db=db)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return MessageResponse(status="ok", message="Verification code resent.")


@router.post("/otp/verify", response_model=TokenResponse)
def verify_otp(req: OtpVerifyRequest, request: Request) -> TokenResponse:
    enforce_rate_limit(request)
    db: ChatDatabase = request.app.state.db
    settings: Settings = request.app.state.settings
    try:
        res = verify_email_otp(req.email, req.token, settings, db, otp_type=req.otp_type)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    u = res["user"]
    return TokenResponse(
        access_token=res["access_token"],
        expires_in_seconds=settings.jwt_expire_minutes * 60,
        user=UserProfile(user_id=u.user_id, email=u.email, name=u.name, provider=u.provider),
    )

