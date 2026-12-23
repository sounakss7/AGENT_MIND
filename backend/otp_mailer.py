"""
backend/otp_mailer.py
---------------------
Clean 6-digit Email OTP delivery via Google SMTP (16-char Google App Password)
or standard SMTP relays. Supports SSL (port 465) with automatic STARTTLS (port 587) fallback.
"""

from __future__ import annotations

import html
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import parseaddr
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.config import Settings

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


def smtp_configured(settings: "Settings") -> bool:
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = "".join((getattr(settings, "smtp_pass", "") or "").split())
    return bool(smtp_user and smtp_pass and _resolve_smtp_host(settings))


def mailer_configured(settings: "Settings") -> bool:
    return smtp_configured(settings)


def describe_mailer_mode(settings: "Settings") -> str:
    if not smtp_configured(settings):
        return ""
    host = _resolve_smtp_host(settings).lower()
    return "Google SMTP" if "gmail" in host else "Custom SMTP"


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
        Enter this 6-digit verification code to verify your email and sign in:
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


def send_otp_email(
    to_email: str,
    code: str,
    settings: "Settings",
    app_name: str = "Neuroplexa AI",
) -> None:
    smtp_host = _resolve_smtp_host(settings)
    smtp_port = _resolve_smtp_port(settings, smtp_host)
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = "".join((getattr(settings, "smtp_pass", "") or "").split())
    smtp_from = _resolve_smtp_from(smtp_user, smtp_host, getattr(settings, "smtp_from", "") or "", app_name)

    if not (smtp_host and smtp_user and smtp_pass):
        raise ValueError("Google / Custom SMTP credentials are not configured (SMTP_USER and SMTP_PASS).")

    subject, text_body, html_body = _build_otp_bodies(code, app_name)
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
                "SMTP login failed. Check SMTP_USER and your 16-character Google App Password in SMTP_PASS."
            ) from exc
        except Exception as exc:
            last_exc = exc

    raise ValueError(f"Could not send verification email via SMTP ({type(last_exc).__name__}).") from last_exc
