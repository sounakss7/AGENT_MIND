"""
backend/auth.py
---------------
Stateless JWT authentication + PBKDF2-SHA256 password hashing.
Supports two drop-in authentication providers behind one interface:
  1. Native Local Auth (/api/v1/auth/register & /login) — zero external dependencies,
     ideal for local Docker / standalone deployments.
  2. Supabase Auth JWT Verification — set SUPABASE_JWT_SECRET to accept Bearer
     tokens issued by Supabase OAuth (Google/GitHub/Magic Link) directly.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    from fastapi import Depends, HTTPException, Request, status
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

    _HAS_FASTAPI = True
    _bearer_scheme = HTTPBearer(auto_error=False)
except ImportError:
    Depends = None  # type: ignore
    HTTPException = None  # type: ignore
    Request = Any  # type: ignore
    status = None  # type: ignore
    HTTPAuthorizationCredentials = Any  # type: ignore
    _HAS_FASTAPI = False
    _bearer_scheme = None

from backend.config import Settings
from backend.otp_mailer import mailer_configured, send_otp_email

PBKDF2_ITERATIONS = 210_000


class AuthTokenError(Exception):
    """Fallback exception when FastAPI is absent (e.g., Streamlit-only runtime)."""


def _unauthorized(detail: str) -> Exception:
    if _HAS_FASTAPI and HTTPException is not None and status is not None:
        return HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return AuthTokenError(detail)


@dataclass
class AuthUser:
    user_id: str
    email: str
    name: str
    provider: str
    memory_session_id: str


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${_b64url_encode(salt)}${_b64url_encode(dk)}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_s, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iter_s)
        salt = _b64url_decode(salt_b64)
        expected = _b64url_decode(dk_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(
    user_id: str,
    email: str,
    name: str,
    secret_key: str,
    expires_minutes: int = 1440,
    provider: str = "local",
) -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "name": name,
        "provider": provider,
        "iat": now,
        "exp": now + expires_minutes * 60,
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def decode_hs256_jwt(token: str, secret_key: str) -> Dict[str, Any]:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed JWT")
        h_b64, p_b64, sig_b64 = parts
        header = json.loads(_b64url_decode(h_b64))
        if header.get("alg") != "HS256":
            raise ValueError("Unsupported JWT algorithm")
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid JWT signature")
        payload = json.loads(_b64url_decode(p_b64))
        exp = payload.get("exp")
        if exp is None or int(exp) < int(time.time()):
            raise ValueError("Token expired")
        if not payload.get("sub"):
            raise ValueError("Missing subject claim")
        return payload
    except ValueError as e:
        raise _unauthorized(str(e))
    except Exception:
        raise _unauthorized("Invalid authentication token")


def derive_memory_session_id(user_id: str, pepper: str) -> str:
    return hmac.new(pepper.encode("utf-8"), f"uid:{user_id}".encode("utf-8"), hashlib.sha256).hexdigest()


def _verify_supabase_user_token(token: str, settings: Settings) -> Optional[Dict[str, Any]]:
    """Verify a Supabase access token (HS256, ES256, or RS256) against /auth/v1/user."""
    if not _supabase_auth_configured(settings):
        return None
    import requests

    url = f"{settings.supabase_url.rstrip('/')}/auth/v1/user"
    headers = {
        "apikey": settings.supabase_anon_key,
        "Authorization": f"Bearer {token}",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
    except Exception:
        return None
    if resp.status_code != 200:
        return None
    return resp.json() if resp.content else None


def verify_bearer_token(token: str, settings: Settings, db: Any) -> AuthUser:
    auth_exc_cls = (HTTPException, AuthTokenError) if (_HAS_FASTAPI and HTTPException is not None) else (AuthTokenError,)
    last_err: Exception = _unauthorized("Invalid authentication token")

    # 1. Try native backend HS256 JWT first
    try:
        payload = decode_hs256_jwt(token, settings.jwt_secret_key)
        uid = str(payload["sub"])
        user = db.get_user_by_id(uid)
        if not user:
            raise _unauthorized("User no longer exists")
        return AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider=user.get("provider", "local"),
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        )
    except auth_exc_cls as exc:
        last_err = exc
        if not settings.supabase_jwt_secret and not _supabase_auth_configured(settings):
            raise

    # 2. Optional legacy Supabase HS256 JWT verification
    if settings.supabase_jwt_secret:
        try:
            payload = decode_hs256_jwt(token, settings.supabase_jwt_secret)
            uid = str(payload["sub"])
            email = str(payload.get("email", ""))
            meta = payload.get("user_metadata") or {}
            name = str(meta.get("full_name") or meta.get("name") or (email.split("@")[0] if email else "Supabase User"))
            user = db.upsert_external_user(user_id=uid, email=email, name=name, provider="supabase")
            return AuthUser(
                user_id=user["id"],
                email=user["email"],
                name=user["name"],
                provider="supabase",
                memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
            )
        except auth_exc_cls as exc:
            last_err = exc
            if not _supabase_auth_configured(settings):
                raise

    # 3. Supabase Auth REST /auth/v1/user verification (supports ES256/RS256 & session revocation)
    supa_user = _verify_supabase_user_token(token, settings)
    if supa_user and supa_user.get("id"):
        uid = str(supa_user["id"])
        email = str(supa_user.get("email", ""))
        meta = supa_user.get("user_metadata") or {}
        name = str(meta.get("full_name") or meta.get("name") or (email.split("@")[0] if email else "Supabase User"))
        user = db.upsert_external_user(user_id=uid, email=email, name=name, provider="supabase")
        return AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider="supabase",
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        )

    raise last_err


if _HAS_FASTAPI:
    def get_current_user(
        request: Request,
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    ) -> AuthUser:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise _unauthorized("Missing Bearer authentication token")
        settings: Settings = request.app.state.settings
        db = request.app.state.db
        return verify_bearer_token(credentials.credentials, settings, db)
else:
    def get_current_user(*args: Any, **kwargs: Any) -> AuthUser:  # pragma: no cover
        raise ImportError("FastAPI is required to use get_current_user dependency.")


def _supabase_auth_configured(settings: Settings) -> bool:
    return bool(settings.supabase_url and settings.supabase_anon_key)


def _supabase_auth_request(
    settings: Settings,
    endpoint: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    import requests

    url = f"{settings.supabase_url.rstrip('/')}/auth/v1/{endpoint}"
    headers = {
        "apikey": settings.supabase_anon_key,
        "Content-Type": "application/json",
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=10)
    data = resp.json() if resp.content else {}
    if resp.status_code >= 400:
        msg = data.get("msg") or data.get("error_description") or data.get("message") or "Supabase authentication failed"
        raise ValueError(msg)
    return data


def register_account(
    email: str,
    name: str,
    password: str,
    settings: Settings,
    db: Any,
) -> Dict[str, Any]:
    """Register a user via Custom Mailer + Supabase/Local DB, Supabase Auth, or local DB."""
    clean_email = email.strip().lower()
    clean_name = name.strip()
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if not clean_name:
        raise ValueError("Full name is required.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    db.init_schema()
    if mailer_configured(settings):
        if _supabase_auth_configured(settings) and (getattr(settings, "supabase_secret_key", "") or "").strip():
            res = _supabase_admin_request(
                settings,
                "POST",
                "users",
                {
                    "email": clean_email,
                    "password": password,
                    "email_confirm": False,
                    "user_metadata": {"full_name": clean_name},
                },
            )
            supa_uid = str(res.get("id") or f"supa_{secrets.token_hex(8)}")
            try:
                _issue_custom_otp_challenge(
                    email=clean_email,
                    purpose="signup",
                    settings=settings,
                    db=db,
                    external_user_id=supa_uid,
                    name=clean_name,
                )
            except Exception:
                if res.get("id"):
                    try:
                        _supabase_admin_request(settings, "DELETE", f"users/{supa_uid}")
                    except Exception:
                        pass
                raise
            user = db.upsert_external_user(user_id=supa_uid, email=clean_email, name=clean_name, provider="supabase")
            return {
                "access_token": "",
                "user": AuthUser(
                    user_id=user["id"],
                    email=user["email"],
                    name=user["name"],
                    provider="supabase",
                    memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
                ),
                "requires_email_confirmation": True,
            }

        existing_u = db.get_user_by_email(clean_email)
        if existing_u and (
            existing_u.get("provider") == "local"
            or str(existing_u.get("password_hash", "")).startswith("pbkdf2_sha256$")
        ):
            raise ValueError("An account with this email already exists.")
        pw_hash = hash_password(password)
        _issue_custom_otp_challenge(
            email=clean_email,
            purpose="signup",
            settings=settings,
            db=db,
            name=clean_name,
            password_hash=pw_hash,
        )
        temp_uid = f"pending_{secrets.token_hex(6)}"
        return {
            "access_token": "",
            "user": AuthUser(
                user_id=temp_uid,
                email=clean_email,
                name=clean_name,
                provider="local",
                memory_session_id=derive_memory_session_id(temp_uid, settings.auth_pepper),
            ),
            "requires_email_confirmation": True,
        }

    if _supabase_auth_configured(settings):
        res = _supabase_auth_request(
            settings,
            "signup",
            {"email": clean_email, "password": password, "data": {"full_name": clean_name}},
        )
        supa_user = res.get("user") or (res if res.get("id") else {})
        uid = str(supa_user.get("id") or f"supa_{secrets.token_hex(8)}")
        user = db.upsert_external_user(user_id=uid, email=clean_email, name=clean_name, provider="supabase")
        supa_token = str(res.get("access_token") or "")
        return {
            "access_token": supa_token,
            "user": AuthUser(
                user_id=user["id"],
                email=user["email"],
                name=user["name"],
                provider="supabase",
                memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
            ),
            "requires_email_confirmation": not bool(supa_token),
        }

    if db.get_user_by_email(clean_email):
        raise ValueError("An account with this email already exists.")

    user = db.create_user(
        email=clean_email,
        name=clean_name,
        password_hash=hash_password(password),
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
    return {
        "access_token": token,
        "user": AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider="local",
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        ),
        "requires_email_confirmation": False,
    }


def authenticate_account(
    email: str,
    password: str,
    settings: Settings,
    db: Any,
) -> Dict[str, Any]:
    """Sign in via verified local PBKDF2 DB or Supabase Auth (when configured)."""
    clean_email = email.strip().lower()
    if not clean_email or not password:
        raise ValueError("Email and password are required.")

    db.init_schema()
    user = db.get_user_by_email(clean_email)
    if user and str(user.get("password_hash", "")).startswith("pbkdf2_sha256$"):
        if not verify_password(password, user["password_hash"]):
            raise ValueError("Invalid email or password.")
        provider = user.get("provider", "local")
        token = create_access_token(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            secret_key=settings.jwt_secret_key,
            expires_minutes=settings.jwt_expire_minutes,
            provider=provider,
        )
        return {
            "access_token": token,
            "user": AuthUser(
                user_id=user["id"],
                email=user["email"],
                name=user["name"],
                provider=provider,
                memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
            ),
        }

    if _supabase_auth_configured(settings):
        res = _supabase_auth_request(
            settings,
            "token?grant_type=password",
            {"email": clean_email, "password": password},
        )
        supa_user = res.get("user") or {}
        uid = str(supa_user.get("id") or clean_email)
        meta = supa_user.get("user_metadata") or {}
        name = str(meta.get("full_name") or meta.get("name") or clean_email.split("@")[0])
        user = db.upsert_external_user(user_id=uid, email=clean_email, name=name, provider="supabase")
        access_token = res.get("access_token") or create_access_token(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            secret_key=settings.jwt_secret_key,
            expires_minutes=settings.jwt_expire_minutes,
            provider="supabase",
        )
        return {
            "access_token": access_token,
            "user": AuthUser(
                user_id=user["id"],
                email=user["email"],
                name=user["name"],
                provider="supabase",
                memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
            ),
        }

    raise ValueError("Invalid email or password.")


def create_demo_guest_session(settings: Settings, db: Any) -> Dict[str, Any]:
    """Create an isolated temporary Demo Guest user + JWT for frictionless evaluation."""
    db.init_schema()
    guest_suffix = secrets.token_hex(4)
    guest_id = f"guest_{guest_suffix}"
    guest_email = f"{guest_id}@demo.neuroplexa.local"
    user = db.upsert_external_user(
        user_id=guest_id,
        email=guest_email,
        name=f"Demo Guest ({guest_suffix})",
        provider="guest",
    )
    token = create_access_token(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        secret_key=settings.jwt_secret_key,
        expires_minutes=120,
        provider="guest",
    )
    return {
        "access_token": token,
        "user": AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider="guest",
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        ),
    }


def _validate_email_address(email: str) -> str:
    clean = email.strip().lower()
    if "@" not in clean or "." not in clean.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    return clean


def _supabase_admin_request(
    settings: Settings,
    method: str,
    endpoint: str,
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    import requests

    secret_key = (getattr(settings, "supabase_secret_key", "") or "").strip()
    if not (settings.supabase_url and secret_key):
        raise ValueError("Supabase Admin secret key is not configured.")
    url = f"{settings.supabase_url.rstrip('/')}/auth/v1/admin/{endpoint.lstrip('/')}"
    headers = {
        "apikey": secret_key,
        "Authorization": f"Bearer {secret_key}",
        "Content-Type": "application/json",
    }
    resp = requests.request(method, url, json=payload, headers=headers, timeout=10)
    data = resp.json() if resp.content else {}
    if resp.status_code >= 400:
        msg = data.get("msg") or data.get("error_description") or data.get("message") or "Supabase Admin API error"
        raise ValueError(msg)
    return data


def _hash_otp_code(email: str, purpose: str, code: str, pepper: str) -> str:
    return hmac.new(
        pepper.encode("utf-8"),
        f"otp:{purpose}:{email}:{code}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _issue_custom_otp_challenge(
    email: str,
    purpose: str,
    settings: Settings,
    db: Any,
    external_user_id: str = "",
    name: str = "",
    password_hash: str = "",
) -> None:
    now = time.time()
    existing = db.get_otp_challenge(email, purpose)
    if existing and (now - float(existing.get("created_at", 0.0))) < 60.0:
        wait_s = max(1, int(60.0 - (now - float(existing["created_at"]))))
        raise ValueError(f"Please wait {wait_s}s before requesting another code.")

    code = f"{secrets.randbelow(1_000_000):06d}"
    otp_hash = _hash_otp_code(email, purpose, code, settings.auth_pepper)
    db.upsert_otp_challenge(
        email=email,
        purpose=purpose,
        otp_hash=otp_hash,
        expires_at=now + 600.0,
        created_at=now,
        external_user_id=external_user_id,
        name=name,
        password_hash=password_hash,
    )
    try:
        send_otp_email(email, code, settings, app_name=getattr(settings, "app_name", "Neuroplexa AI").split("(")[0].strip())
    except Exception:
        db.delete_otp_challenge(email, purpose)
        raise


def _verify_custom_otp_challenge(
    clean_email: str,
    clean_token: str,
    otp_type: str,
    settings: Settings,
    db: Any,
) -> Optional[Dict[str, Any]]:
    candidate_purposes = [otp_type, "email" if otp_type == "signup" else "signup"]
    challenge = None
    matched_purpose = otp_type
    for p in candidate_purposes:
        row = db.get_otp_challenge(clean_email, p)
        if row:
            challenge = row
            matched_purpose = p
            break
    if challenge is None:
        return None

    now = time.time()
    if now > float(challenge["expires_at"]):
        db.delete_otp_challenge(clean_email, matched_purpose)
        raise ValueError("Verification code expired. Please request a new code.")
    if int(challenge.get("attempts", 0)) >= 5:
        db.delete_otp_challenge(clean_email, matched_purpose)
        raise ValueError("Too many incorrect OTP attempts. Please request a new code.")

    expected_hash = str(challenge["otp_hash"])
    actual_hash = _hash_otp_code(clean_email, matched_purpose, clean_token, settings.auth_pepper)
    if not hmac.compare_digest(expected_hash, actual_hash):
        db.increment_otp_attempts(clean_email, matched_purpose)
        raise ValueError("Invalid verification code.")

    db.delete_otp_challenge(clean_email, matched_purpose)

    ext_uid = str(challenge.get("external_user_id") or "")
    cname = str(challenge.get("name") or "") or clean_email.split("@")[0]
    pw_hash = str(challenge.get("password_hash") or "")

    if ext_uid and _supabase_auth_configured(settings) and (getattr(settings, "supabase_secret_key", "") or "").strip():
        _supabase_admin_request(settings, "PUT", f"users/{ext_uid}", {"email_confirm": True})
        user = db.upsert_external_user(user_id=ext_uid, email=clean_email, name=cname, provider="supabase")
    elif pw_hash:
        existing_u = db.get_user_by_email(clean_email)
        if existing_u and not str(existing_u.get("password_hash", "")).startswith("pbkdf2_sha256$"):
            user = db.update_user_credentials(existing_u["id"], cname, pw_hash, provider="local") or existing_u
        else:
            user = existing_u or db.create_user(email=clean_email, name=cname, password_hash=pw_hash, provider="local")
    else:
        existing_u = db.get_user_by_email(clean_email)
        if existing_u:
            user = existing_u
        else:
            uid = f"otp_{hashlib.sha256(clean_email.encode('utf-8')).hexdigest()[:16]}"
            user = db.upsert_external_user(user_id=uid, email=clean_email, name=cname, provider="otp")

    provider = user.get("provider", "otp")
    token = create_access_token(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        secret_key=settings.jwt_secret_key,
        expires_minutes=settings.jwt_expire_minutes,
        provider=provider,
    )
    return {
        "access_token": token,
        "user": AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider=provider,
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        ),
    }


def send_email_otp(
    email: str,
    settings: Settings,
    create_user: bool = True,
    db: Any = None,
) -> None:
    """Send a 6-digit Email OTP via Custom SMTP/Resend (when set) or Supabase /auth/v1/otp."""
    clean_email = _validate_email_address(email)
    if mailer_configured(settings) and db is not None:
        db.init_schema()
        if not create_user and not db.get_user_by_email(clean_email):
            raise ValueError("No account found for this email address.")
        existing_u = db.get_user_by_email(clean_email)
        _issue_custom_otp_challenge(
            email=clean_email,
            purpose="email",
            settings=settings,
            db=db,
            external_user_id=str(existing_u["id"]) if existing_u else "",
            name=str(existing_u["name"]) if existing_u else "",
        )
        return

    if not _supabase_auth_configured(settings):
        raise ValueError("Email OTP requires Custom SMTP/Resend or Supabase Auth configuration.")
    _supabase_auth_request(
        settings,
        "otp",
        {"email": clean_email, "create_user": create_user},
    )


def resend_signup_otp(email: str, settings: Settings, db: Any = None) -> None:
    """Resend signup confirmation OTP via Custom SMTP/Resend (when set) or Supabase /auth/v1/resend."""
    clean_email = _validate_email_address(email)
    if mailer_configured(settings) and db is not None:
        db.init_schema()
        prev = db.get_otp_challenge(clean_email, "signup")
        if prev:
            _issue_custom_otp_challenge(
                email=clean_email,
                purpose="signup",
                settings=settings,
                db=db,
                external_user_id=str(prev.get("external_user_id") or ""),
                name=str(prev.get("name") or ""),
                password_hash=str(prev.get("password_hash") or ""),
            )
            return
        existing_u = db.get_user_by_email(clean_email)
        _issue_custom_otp_challenge(
            email=clean_email,
            purpose="signup",
            settings=settings,
            db=db,
            external_user_id=str(existing_u["id"]) if existing_u else "",
            name=str(existing_u["name"]) if existing_u else "",
        )
        return

    if not _supabase_auth_configured(settings):
        raise ValueError("Email OTP requires Custom SMTP/Resend or Supabase Auth configuration.")
    _supabase_auth_request(
        settings,
        "resend",
        {"type": "signup", "email": clean_email},
    )


def verify_email_otp(
    email: str,
    token: str,
    settings: Settings,
    db: Any,
    otp_type: str = "email",
) -> Dict[str, Any]:
    """Verify a 6-digit Email OTP code via Custom Challenge DB or Supabase /auth/v1/verify."""
    clean_email = _validate_email_address(email)
    clean_token = token.strip().replace(" ", "").replace("-", "")
    if len(clean_token) < 6:
        raise ValueError("Please enter the 6-digit verification code from your email.")

    db.init_schema()
    if mailer_configured(settings):
        custom_res = _verify_custom_otp_challenge(clean_email, clean_token, otp_type, settings, db)
        if custom_res is not None:
            return custom_res
        if not _supabase_auth_configured(settings):
            raise ValueError("No pending OTP found for this email. Click Resend Code first.")

    if not _supabase_auth_configured(settings):
        raise ValueError("Email OTP requires Custom SMTP/Resend or Supabase Auth configuration.")

    candidate_types = ["signup", "email"] if otp_type == "signup" else ["email", "signup"]
    res: Optional[Dict[str, Any]] = None
    last_err: Optional[ValueError] = None
    for t in candidate_types:
        try:
            res = _supabase_auth_request(
                settings,
                "verify",
                {"email": clean_email, "token": clean_token, "type": t},
            )
            break
        except ValueError as exc:
            last_err = exc

    if res is None:
        raise last_err or ValueError("Invalid or expired verification code.")

    supa_user = res.get("user") or {}
    uid = str(supa_user.get("id") or clean_email)
    meta = supa_user.get("user_metadata") or {}
    name = str(meta.get("full_name") or meta.get("name") or clean_email.split("@")[0])
    user = db.upsert_external_user(user_id=uid, email=clean_email, name=name, provider="supabase")
    access_token = res.get("access_token") or create_access_token(
        user_id=user["id"],
        email=user["email"],
        name=user["name"],
        secret_key=settings.jwt_secret_key,
        expires_minutes=settings.jwt_expire_minutes,
        provider="supabase",
    )
    return {
        "access_token": access_token,
        "user": AuthUser(
            user_id=user["id"],
            email=user["email"],
            name=user["name"],
            provider="supabase",
            memory_session_id=derive_memory_session_id(user["id"], settings.auth_pepper),
        ),
    }



