from __future__ import annotations

import smtplib
from datetime import datetime, UTC
from email.message import EmailMessage
from typing import Any


def send_test_email(
    smtp_config: dict[str, Any],
    *,
    to_address: str,
    subject: str = "Face Gallery SMTP Test",
) -> None:
    """Send a basic test email using SMTP settings from config."""
    host = str(smtp_config.get("host", "")).strip()
    port = int(smtp_config.get("port", 587) or 587)
    username = str(smtp_config.get("username", "")).strip()
    password = str(smtp_config.get("password", "")).strip()
    from_address = str(smtp_config.get("from_address", "")).strip() or username

    if not host:
        raise ValueError("SMTP host is not configured")
    if not username:
        raise ValueError("SMTP username is not configured")
    if not password:
        raise ValueError("SMTP password is not configured")
    if not to_address.strip():
        raise ValueError("Recipient email address is required")

    sent_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    body = (
        "This is a Face Gallery SMTP test email.\n\n"
        f"Sent at: {sent_at}\n"
        f"SMTP host: {host}:{port}\n"
        f"From: {from_address}\n"
        f"To: {to_address}\n"
    )

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = from_address
    message["To"] = to_address
    message.set_content(body)

    with smtplib.SMTP(host, port, timeout=30) as server:
        server.ehlo()
        server.starttls()
        server.ehlo()
        server.login(username, password)
        server.send_message(message)
