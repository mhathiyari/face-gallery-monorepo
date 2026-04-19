from __future__ import annotations

import smtplib
from email.message import EmailMessage
from typing import Any


class EmailService:
    def send(self, *, to_address: str, subject: str, text_body: str) -> None:
        raise NotImplementedError


class NullEmailService(EmailService):
    def send(self, *, to_address: str, subject: str, text_body: str) -> None:
        return None


class SmtpEmailService(EmailService):
    def __init__(self, smtp_config: dict[str, Any]) -> None:
        self.smtp_config = smtp_config

    def send(self, *, to_address: str, subject: str, text_body: str) -> None:
        host = str(self.smtp_config.get("host", "")).strip()
        port = int(self.smtp_config.get("port", 587))
        username = str(self.smtp_config.get("username", "")).strip()
        password = str(self.smtp_config.get("password", "")).strip()
        from_address = str(self.smtp_config.get("from_address", username)).strip()
        use_tls = bool(self.smtp_config.get("use_tls", True))

        if not host or not from_address:
            raise RuntimeError("SMTP host and from_address are required")

        message = EmailMessage()
        message["From"] = from_address
        message["To"] = to_address
        message["Subject"] = subject
        message.set_content(text_body)

        with smtplib.SMTP(host, port, timeout=30) as server:
            if use_tls:
                server.starttls()
            if username:
                server.login(username, password)
            server.send_message(message)


def build_email_service(portal_config: dict[str, Any]) -> EmailService:
    smtp = portal_config.get("smtp")
    if not isinstance(smtp, dict):
        return NullEmailService()
    if not smtp.get("host"):
        return NullEmailService()
    return SmtpEmailService(smtp)
