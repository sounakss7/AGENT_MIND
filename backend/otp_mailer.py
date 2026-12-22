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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.config import Settings


def _resolve_smtp_host(settings: "Settings") -> str:
    host = (getattr(settings, "smtp_host", "") or "").strip()
    if host:
        return host
    user = (getattr(settings, "smtp_user", "") or "").strip().lower()
    if user.endswith(("@gmail.com", "@googlemail.com")):
        return "smtp.gmail.com"
    return ""


def mailer_configured(settings: "Settings") -> bool:
    if (getattr(settings, "resend_api_key", "") or "").strip():
        return True
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = (getattr(settings, "smtp_pass", "") or "").strip()
    return bool(smtp_user and smtp_pass and _resolve_smtp_host(settings))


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


def send_otp_email(
    to_email: str,
    code: str,
    settings: "Settings",
    app_name: str = "Neuroplexa AI",
) -> None:
    subject, text_body, html_body = _build_otp_bodies(code, app_name)

    resend_key = (getattr(settings, "resend_api_key", "") or "").strip()
    if resend_key:
        import requests

        sender = (getattr(settings, "smtp_from", "") or "").strip() or f"{app_name} <onboarding@resend.dev>"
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
        if resp.status_code >= 400:
            raise ValueError(f"Email delivery error (Resend HTTP {resp.status_code}). Verify RESEND_API_KEY and sender domain.")
        return

    smtp_host = _resolve_smtp_host(settings)
    smtp_port = int(getattr(settings, "smtp_port", 465) or 465)
    smtp_user = (getattr(settings, "smtp_user", "") or "").strip()
    smtp_pass = (getattr(settings, "smtp_pass", "") or "").replace(" ", "").strip()
    smtp_from = (getattr(settings, "smtp_from", "") or "").strip() or smtp_user

    if not (smtp_host and smtp_user and smtp_pass):
        raise ValueError("Custom SMTP credentials are not configured.")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    ctx = ssl.create_default_context()
    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, context=ctx, timeout=15) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        raise ValueError("SMTP login failed. Check SMTP_USER and SMTP_PASS (App Password).") from exc
    except Exception as exc:
        raise ValueError(f"Could not send verification email via SMTP ({type(exc).__name__}).") from exc
