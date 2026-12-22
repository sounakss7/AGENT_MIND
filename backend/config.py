"""
backend/config.py
-----------------
12-factor configuration loader for the FastAPI backend.
Reads environment variables first, falling back to `.streamlit/secrets.toml`
without importing Streamlit so the API stays completely decoupled from the UI.
"""

from __future__ import annotations

import os
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)
except Exception:
    pass


def _load_toml_secrets() -> dict:
    secrets_path = REPO_ROOT / ".streamlit" / "secrets.toml"
    if not secrets_path.exists():
        return {}
    try:
        return tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


_TOML_CACHE: dict = _load_toml_secrets()
_EPHEMERAL_DEV_JWT_SECRET: str = secrets.token_urlsafe(32)


def _cfg(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    toml_val = _TOML_CACHE.get(key)
    if toml_val is not None and str(toml_val) != "":
        return str(toml_val)
    return default


@dataclass
class Settings:
    app_name: str = "Neuroplexa AI Backend (AGENT_MIND)"
    app_version: str = "1.0.0"

    # Persistence & Caching
    database_url: str = field(default_factory=lambda: _cfg("DATABASE_URL", "sqlite:///./agent_mind.db"))
    redis_url: str = field(default_factory=lambda: _cfg("REDIS_URL", ""))

    # Authentication (Native HS256 JWT + Optional Supabase Auth JWT)
    jwt_secret_key: str = field(
        default_factory=lambda: _cfg("JWT_SECRET_KEY", _cfg("AUTH_PEPPER", _EPHEMERAL_DEV_JWT_SECRET))
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = field(default_factory=lambda: int(_cfg("JWT_EXPIRE_MINUTES", "1440")))
    supabase_jwt_secret: str = field(default_factory=lambda: _cfg("SUPABASE_JWT_SECRET", ""))
    supabase_url: str = field(default_factory=lambda: _cfg("SUPABASE_URL", ""))
    supabase_anon_key: str = field(
        default_factory=lambda: _cfg("SUPABASE_ANON_KEY") or _cfg("SUPABASE_PUBLISHABLE_KEY", "")
    )
    supabase_secret_key: str = field(default_factory=lambda: _cfg("SUPABASE_SECRET_KEY", ""))
    auth_pepper: str = field(default_factory=lambda: _cfg("AUTH_PEPPER", "agent-mind-dev-pepper"))

    # Custom Email OTP Delivery (Gmail SMTP / Brevo / Resend)
    smtp_host: str = field(default_factory=lambda: _cfg("SMTP_HOST", ""))
    smtp_port: int = field(default_factory=lambda: int(_cfg("SMTP_PORT", "465")))
    smtp_user: str = field(default_factory=lambda: _cfg("SMTP_USER", ""))
    smtp_pass: str = field(default_factory=lambda: _cfg("SMTP_PASS", ""))
    smtp_from: str = field(default_factory=lambda: _cfg("SMTP_FROM", ""))
    resend_api_key: str = field(default_factory=lambda: _cfg("RESEND_API_KEY", ""))

    # Rate Limiting
    rate_limit_requests: int = field(default_factory=lambda: int(_cfg("RATE_LIMIT_REQUESTS", "30")))
    rate_limit_window_seconds: int = field(default_factory=lambda: int(_cfg("RATE_LIMIT_WINDOW_SECONDS", "60")))

    # CORS
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in _cfg("CORS_ORIGINS", "http://localhost:3000,http://localhost:8501").split(",")
            if o.strip()
        ]
    )

    # Provider Keys
    google_api_key: str = field(default_factory=lambda: _cfg("GOOGLE_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: _cfg("GROQ_API_KEY", ""))
    mistral_api_key: str = field(default_factory=lambda: _cfg("MISTRAL_API_KEY", ""))
    deepseek_api_key: str = field(default_factory=lambda: _cfg("DEEPSEEK_API_KEY", ""))
    kimi_api_key: str = field(default_factory=lambda: _cfg("KIMI_API_KEY", ""))
    tavily_api_key: str = field(default_factory=lambda: _cfg("TAVILY_API_KEY", ""))
    pollinations_token: str = field(default_factory=lambda: _cfg("POLLINATIONS_TOKEN", ""))
    qdrant_url: str = field(default_factory=lambda: _cfg("QDRANT_URL", ""))
    qdrant_api_key: str = field(default_factory=lambda: _cfg("QDRANT_API_KEY", ""))


def get_settings() -> Settings:
    return Settings()
