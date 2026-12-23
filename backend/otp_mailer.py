"""
backend/otp_mailer.py
---------------------
App-level 6-digit Email OTP delivery via Custom SMTP (e.g., Gmail App Password,
Brevo, SendGrid) or Resend HTTPS API. Bypasses Supabase's 2-emails/hour built-in
sandbox limit and team-only recipient restrictions.
"""

from __future__ import annotations

import html
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import parseaddr
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from backend.config import Settings

_FREE_WEBMAIL_DOMAINS = frozenset({
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "ymail.com",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "msn.com",
    "icloud.com",
    "me.com",
    "proton.me",
    "protonmail.com",
})

_SMTP_HOST_BY_DOMAIN = {
    "gmail.com": "smtp.gmail.com",
    "googlemail.com": "smtp.gmail.com",
    "outlook.com": "smtp-mail.outlook.com",
    "hotmail.com": "smtp-mail.outlook.com",
    "live.com": "smtp-mail.outlook.com",
    "msn.com": "smtp-mail.outlook.com",
    "yahoo.com": "smtp.mail.yahoo.com",
    "ymail.com": "smtp.mail.yahoo.com",
    "zoho.com": "smtp.zoho.com",
}


def _extract_email_domain(address: str) -> str:
    _, email_addr = parseaddr((address or "").strip())
    if "@" not in email_addr:
        return ""
    return email_addr.split("@", 1)[1].strip().lower()


def _resolve_smtp_host(settings: "Settings") -> str:
    host = (getattr(settings, "smtp_host", "") or "").strip()
    if host:
        return host
    domain = _extract_email_domain(getattr(settings, "smtp_user", "") or "")
    return _SMTP_HOST_BY_DOMAIN.get(domain, "")


def _resolve_smtp_port(settings: "Settings", smtp_host: str) -> int:
    raw_port = int(getattr(settings, "smtp_port", 465) or 0)
    host_l = smtp_host.strip().lower()
    if raw_port <= 0:
        return 587 if any(k in host_l for k in ("outlook", "office365", "brevo", "sendgrid")) else 465
    if raw_port == 465 and any(k in host_l for k in ("smtp-mail.outlook.com", "smtp.office365.com")):
        return 587
    return raw_port


def smtp_configured(settings: "Settings") -> bool:
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = (getattr(settings, "smtp_pass", "") or "").strip()
    return bool(smtp_user and smtp_pass and _resolve_smtp_host(settings))


def resend_configured(settings: "Settings") -> bool:
    return bool((getattr(settings, "resend_api_key", "") or "").strip())


def has_custom_resend_sender(settings: "Settings") -> bool:
    """Return True if SMTP_FROM uses a non-sandbox, non-webmail domain suitable for Resend."""
    smtp_from = (getattr(settings, "smtp_from", "") or "").strip()
    domain = _extract_email_domain(smtp_from)
    if not domain:
        return False
    if domain == "resend.dev" or domain.endswith(".resend.dev"):
        return False
    return domain not in _FREE_WEBMAIL_DOMAINS


def is_resend_sandbox_only(settings: "Settings") -> bool:
    """Return True when only Resend's single-recipient sandbox sender is configured."""
    return resend_configured(settings) and not smtp_configured(settings) and not has_custom_resend_sender(settings)


def describe_mailer_mode(settings: "Settings") -> str:
    has_smtp = smtp_configured(settings)
    has_resend = resend_configured(settings)
    if has_smtp and has_resend:
        return "SMTP + Resend OTP" if has_custom_resend_sender(settings) else "Custom SMTP OTP"
    if has_smtp:
        return "Custom SMTP OTP"
    if has_resend:
        return "Resend Domain OTP" if has_custom_resend_sender(settings) else "Resend Sandbox OTP"
    return ""


def mailer_configured(settings: "Settings") -> bool:
    return resend_configured(settings) or smtp_configured(settings)


def _build_otp_bodies(code: str, app_name: str) -> tuple[str, str, str]:
    safe_app = html.escape(app_name)
    safe_code = html.escape(code)
    subject = f"Your {app_name} Verification Code: {code}"
    text_body = (
        f"Your {app_name} email verification code is: {code}\n\n"
        "This code expires in 10 minutes. If you did not request this, you can safely ignore this email."
    )
    html_body = f"""
    <div style="font-family:Inter,Arial,sans-serif;max-width:480px;margin:0 auto;padding:24px;background:#0f172a;color:#f8fafc;border-radius:12px;border:1px solid #334155;">
      <h2 style="margin:0 0 12px;color:#a5b4fc;">{safe_app} Verification</h2>
      <p style="margin:0 0 18px;color:#cbd5e1;font-size:15px;line-height:1.5;">
        Enter the 6-digit verification code below to verify your email and sign in:
      </p>
      <div style="background:#1e293b;border:1px solid #6366f1;border-radius:10px;padding:16px;text-align:center;font-family:monospace;font-size:28px;font-weight:700;letter-spacing:6px;color:#ffffff;">
        {safe_code}
      </div>
      <p style="margin:18px 0 0;color:#94a3b8;font-size:13px;">
        Expires in 10 minutes. If you did not request this code, ignore this message.
      </p>
    </div>
    """
    return subject, text_body, html_body


def _send_via_resend(
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str,
    settings: "Settings",
    app_name: str,
) -> None:
    import requests

    resend_key = (getattr(settings, "resend_api_key", "") or "").strip()
    sender = (
        (getattr(settings, "smtp_from", "") or "").strip()
        if has_custom_resend_sender(settings)
        else f"{app_name} <onboarding@resend.dev>"
    )
    try:
        resp = requests.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {resend_key}",
                "Content-Type": "application/json",
            },
            json={
                "from": sender,
                "to": [to_email],
                "subject": subject,
                "text": text_body,
                "html": html_body,
            },
            timeout=12,
        )
    except Exception as exc:
        raise ValueError(f"Could not reach Resend email service ({type(exc).__name__}).") from exc

    if resp.status_code >= 400:
        err_detail = ""
        try:
            err_detail = str((resp.json() or {}).get("message", "")).strip()
        except Exception:
            err_detail = ""

        detail_l = err_detail.lower()
        if resp.status_code == 403 and (
            "testing emails" in detail_l
            or "only send" in detail_l
            or "verify a domain" in detail_l
            or "not verified" in detail_l
            or not has_custom_resend_sender(settings)
        ):
            raise ValueError(
                "Resend sandbox (onboarding@resend.dev) can only deliver to your own Resend account email, "
                "not external addresses. To send OTPs to any email, add Gmail/Brevo SMTP "
                "(SMTP_USER + SMTP_PASS App Password) or verify a custom sender domain in Resend (SMTP_FROM)."
            )
        suffix = f": {err_detail}" if err_detail else ". Verify RESEND_API_KEY and sender domain."
        raise ValueError(f"Email delivery error (Resend HTTP {resp.status_code}){suffix}")


def _resolve_smtp_from(smtp_user: str, smtp_host: str, raw_smtp_from: str, app_name: str) -> str:
    clean_from = (raw_smtp_from or "").strip()
    if not clean_from:
        return f"{app_name} <{smtp_user}>"
    from_addr = parseaddr(clean_from)[1].strip().lower()
    from_domain = _extract_email_domain(clean_from)
    if from_domain == "resend.dev" or from_domain.endswith(".resend.dev"):
        return f"{app_name} <{smtp_user}>"
    if smtp_host.strip().lower() in {"smtp.gmail.com", "smtp-mail.outlook.com", "smtp.office365.com", "smtp.mail.yahoo.com"}:
        if from_addr != smtp_user.strip().lower():
            return f"{app_name} <{smtp_user}>"
    return clean_from


def _deliver_smtp_once(
    smtp_host: str,
    port: int,
    smtp_user: str,
    smtp_pass: str,
    msg: EmailMessage,
    ctx: ssl.SSLContext,
) -> None:
    if port == 465:
        with smtplib.SMTP_SSL(smtp_host, port, context=ctx, timeout=15) as server:
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
    else:
        with smtplib.SMTP(smtp_host, port, timeout=15) as server:
            server.ehlo()
            server.starttls(context=ctx)
            server.ehlo()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)


def _send_via_smtp(
    to_email: str,
    subject: str,
    text_body: str,
    html_body: str,
    settings: "Settings",
    app_name: str = "Neuroplexa AI",
) -> None:
    smtp_host = _resolve_smtp_host(settings)
    smtp_port = _resolve_smtp_port(settings, smtp_host)
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = "".join((getattr(settings, "smtp_pass", "") or "").split())
    smtp_from = _resolve_smtp_from(smtp_user, smtp_host, getattr(settings, "smtp_from", "") or "", app_name)

    if not (smtp_host and smtp_user and smtp_pass):
        raise ValueError("Custom SMTP credentials are not configured.")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    ctx = ssl.create_default_context()
    ports_to_try = [smtp_port, 587] if smtp_port == 465 else [smtp_port]
    last_exc: Exception | None = None
    for port in ports_to_try:
        try:
            _deliver_smtp_once(smtp_host, port, smtp_user, smtp_pass, msg, ctx)
            return
        except smtplib.SMTPAuthenticationError as exc:
            raise ValueError(
                "SMTP login failed. Check SMTP_USER and 16-character Gmail App Password in SMTP_PASS."
            ) from exc
        except Exception as exc:
            last_exc = exc

    raise ValueError(f"Could not send verification email via SMTP ({type(last_exc).__name__}).") from last_exc


def send_otp_email(
    to_email: str,
    code: str,
    settings: "Settings",
    app_name: str = "Neuroplexa AI",
) -> None:
    subject, text_body, html_body = _build_otp_bodies(code, app_name)

    has_smtp = smtp_configured(settings)
    has_resend = resend_configured(settings)
    if not has_smtp and not has_resend:
        raise ValueError("Custom SMTP or Resend credentials are not configured.")

    # Prefer SMTP whenever Resend lacks a custom verified sender domain so external emails work immediately.
    if has_smtp and (not has_resend or not has_custom_resend_sender(settings)):
        order = ["smtp", "resend"] if has_resend else ["smtp"]
    elif has_resend:
        order = ["resend", "smtp"] if has_smtp else ["resend"]
    else:
        order = ["smtp"]

    runners: dict[str, Callable[[], None]] = {
        "resend": lambda: _send_via_resend(to_email, subject, text_body, html_body, settings, app_name),
        "smtp": lambda: _send_via_smtp(to_email, subject, text_body, html_body, settings, app_name),
    }

    errors: list[str] = []
    for transport in order:
        try:
            runners[transport]()
            return
        except Exception as exc:
            errors.append(str(exc))

    if len(errors) == 1:
        raise ValueError(errors[0])
    raise ValueError(f"{errors[0]} (Fallback error: {errors[1]})")

