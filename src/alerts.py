"""
alerts.py
---------
Configurable alert system. When a prediction's risk_score crosses
config.RISK_ALERT_THRESHOLD, DeepShield can notify operators through one
or more independently-enabled providers:

    - Email (SMTP)
    - Telegram (Bot API)
    - Firebase Cloud Messaging (optional)

Each provider is enabled/disabled through environment variables (see
.env.example) and never through hardcoded credentials. A provider that
is disabled, misconfigured, or fails to send never raises out of
send_alerts() -- prediction requests must keep succeeding even if an
alert channel is down; failures are only logged.
"""

from __future__ import annotations

import logging
import smtplib
from dataclasses import dataclass
from email.mime.text import MIMEText

from src import config

logger = logging.getLogger(__name__)


@dataclass
class AlertPayload:
    """Everything an alert provider needs to compose its message."""

    filename: str
    predicted_class: str
    confidence: float
    risk_score: float
    timestamp: str

    def as_message(self) -> str:
        return (
            f"DeepShield Alert - High Risk Traffic Detected\n\n"
            f"File: {self.filename}\n"
            f"Predicted class: {self.predicted_class}\n"
            f"Confidence: {self.confidence * 100:.2f}%\n"
            f"Risk score: {self.risk_score}/100\n"
            f"Timestamp: {self.timestamp}\n"
        )


class AlertProvider:
    """Base interface for an alert provider."""

    name = "base"

    def is_enabled(self) -> bool:
        raise NotImplementedError

    def send(self, payload: AlertPayload) -> bool:
        raise NotImplementedError


class EmailAlertProvider(AlertProvider):
    name = "email"

    def is_enabled(self) -> bool:
        return bool(
            config.ALERTS_EMAIL_ENABLED
            and config.EMAIL_USERNAME
            and config.EMAIL_PASSWORD
            and config.EMAIL_FROM
            and config.EMAIL_TO
        )

    def send(self, payload: AlertPayload) -> bool:
        recipients = [addr.strip() for addr in config.EMAIL_TO.split(",") if addr.strip()]
        if not recipients:
            logger.warning("Email alert enabled but EMAIL_TO has no valid recipients.")
            return False

        message = MIMEText(payload.as_message())
        message["Subject"] = f"[DeepShield] High risk alert: {payload.predicted_class}"
        message["From"] = config.EMAIL_FROM
        message["To"] = ", ".join(recipients)

        try:
            if config.EMAIL_SMTP_PORT == 465:
                # Port 465 = implicit TLS (SMTPS); STARTTLS is not available there.
                server_cm = smtplib.SMTP_SSL(config.EMAIL_SMTP_HOST, config.EMAIL_SMTP_PORT, timeout=10)
            else:
                server_cm = smtplib.SMTP(config.EMAIL_SMTP_HOST, config.EMAIL_SMTP_PORT, timeout=10)
            with server_cm as server:
                if config.EMAIL_SMTP_PORT != 465:
                    server.starttls()
                server.login(config.EMAIL_USERNAME, config.EMAIL_PASSWORD)
                server.sendmail(config.EMAIL_FROM, recipients, message.as_string())
            logger.info(f"Email alert sent to {recipients}")
            return True
        except Exception as e:  # pragma: no cover - network dependent
            logger.error(f"Failed to send email alert: {e}")
            return False


class TelegramAlertProvider(AlertProvider):
    name = "telegram"

    def is_enabled(self) -> bool:
        return bool(
            config.ALERTS_TELEGRAM_ENABLED
            and config.TELEGRAM_BOT_TOKEN
            and config.TELEGRAM_CHAT_ID
        )

    def send(self, payload: AlertPayload) -> bool:
        try:
            import requests

            url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
            response = requests.post(
                url,
                data={"chat_id": config.TELEGRAM_CHAT_ID, "text": payload.as_message()},
                timeout=10,
            )
            if response.status_code == 200:
                logger.info("Telegram alert sent.")
                return True
            logger.error(
                f"Telegram alert failed: HTTP {response.status_code} "
                f"{self._redact(response.text)}"
            )
            return False
        except Exception as e:
            # Network errors from requests/urllib3 include the full URL, which
            # contains the bot token -- never write the token to the logs.
            logger.error(f"Failed to send Telegram alert: {self._redact(str(e))}")
            return False

    @staticmethod
    def _redact(text: str) -> str:
        token = config.TELEGRAM_BOT_TOKEN
        return text.replace(token, "<redacted-bot-token>") if token else text


class FirebaseAlertProvider(AlertProvider):
    """
    Optional provider. Only activates if ALERTS_FIREBASE_ENABLED is true
    AND the `firebase-admin` package plus credentials file are available.
    Absence of either is treated as "disabled", not an error.
    """

    name = "firebase"

    def is_enabled(self) -> bool:
        return bool(config.ALERTS_FIREBASE_ENABLED and config.FIREBASE_CREDENTIALS_PATH)

    def send(self, payload: AlertPayload) -> bool:
        try:
            import firebase_admin
            from firebase_admin import credentials, messaging

            if not firebase_admin._apps:
                cred = credentials.Certificate(config.FIREBASE_CREDENTIALS_PATH)
                firebase_admin.initialize_app(cred)

            message = messaging.Message(
                notification=messaging.Notification(
                    title=f"DeepShield Alert: {payload.predicted_class}",
                    body=payload.as_message(),
                ),
                topic=config.FIREBASE_TOPIC,
            )
            messaging.send(message)
            logger.info("Firebase alert sent.")
            return True
        except ImportError:
            logger.warning(
                "Firebase alerts enabled but 'firebase-admin' is not installed; skipping."
            )
            return False
        except Exception as e:  # pragma: no cover - network dependent
            logger.error(f"Failed to send Firebase alert: {e}")
            return False


_PROVIDERS: list[AlertProvider] = [
    EmailAlertProvider(),
    TelegramAlertProvider(),
    FirebaseAlertProvider(),
]


def send_alerts(
    filename: str,
    predicted_class: str,
    confidence: float,
    risk_score: float,
    timestamp: str,
) -> dict:
    """
    Sends the alert through every enabled provider. Never raises: a
    prediction that crossed the risk threshold must still return
    successfully to the caller even if every alert channel fails.

    Returns:
        dict mapping provider name -> True/False (sent or not attempted).
    """
    payload = AlertPayload(
        filename=filename,
        predicted_class=predicted_class,
        confidence=confidence,
        risk_score=risk_score,
        timestamp=timestamp,
    )

    results = {}
    for provider in _PROVIDERS:
        if not provider.is_enabled():
            results[provider.name] = False
            continue
        try:
            results[provider.name] = provider.send(payload)
        except Exception as e:  # belt-and-suspenders: alerts must never crash a request
            logger.error(f"Unexpected error in alert provider '{provider.name}': {e}")
            results[provider.name] = False

    if any(results.values()):
        logger.info(f"Alert dispatched for '{filename}' via: "
                    f"{[k for k, v in results.items() if v]}")
    return results
