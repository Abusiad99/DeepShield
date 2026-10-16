"""Tests for src/alerts.py (no real e-mail / Telegram / Firebase traffic)."""

import pytest

pytestmark = pytest.mark.unit

from src import alerts, config


def _send():
    return alerts.send_alerts(
        filename="upload.csv",
        predicted_class="DDoS",
        confidence=0.97,
        risk_score=97.0,
        timestamp="2026-10-16T08:00:00+00:00",
    )


@pytest.fixture
def all_providers_disabled(monkeypatch):
    for flag in ("ALERTS_EMAIL_ENABLED", "ALERTS_TELEGRAM_ENABLED", "ALERTS_FIREBASE_ENABLED"):
        monkeypatch.setattr(config, flag, False)


def test_disabled_providers_are_skipped(all_providers_disabled):
    assert _send() == {"email": False, "telegram": False, "firebase": False}


def test_enabled_but_incomplete_email_config_is_treated_as_disabled(all_providers_disabled, monkeypatch):
    monkeypatch.setattr(config, "ALERTS_EMAIL_ENABLED", True)
    monkeypatch.setattr(config, "EMAIL_USERNAME", "")
    assert alerts.EmailAlertProvider().is_enabled() is False


class _FakeSMTP:
    instances = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.calls = host, port, []
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user))

    def sendmail(self, sender, recipients, message):
        self.calls.append(("sendmail", sender, tuple(recipients)))
        self.message = message


@pytest.fixture
def email_enabled(all_providers_disabled, monkeypatch):
    _FakeSMTP.instances = []
    monkeypatch.setattr(config, "ALERTS_EMAIL_ENABLED", True)
    monkeypatch.setattr(config, "EMAIL_SMTP_HOST", "smtp.example.test")
    monkeypatch.setattr(config, "EMAIL_USERNAME", "bot@example.test")
    monkeypatch.setattr(config, "EMAIL_PASSWORD", "app-password")
    monkeypatch.setattr(config, "EMAIL_FROM", "bot@example.test")
    monkeypatch.setattr(config, "EMAIL_TO", "a@example.test, b@example.test")
    monkeypatch.setattr(alerts.smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setattr(alerts.smtplib, "SMTP_SSL", _FakeSMTP)


def test_email_alert_uses_starttls_on_587(email_enabled, monkeypatch):
    monkeypatch.setattr(config, "EMAIL_SMTP_PORT", 587)
    assert _send()["email"] is True
    server = _FakeSMTP.instances[-1]
    assert server.calls[0] == "starttls"
    assert server.calls[-1] == ("sendmail", "bot@example.test", ("a@example.test", "b@example.test"))
    assert "DDoS" in server.message


def test_email_alert_uses_implicit_tls_on_465(email_enabled, monkeypatch):
    monkeypatch.setattr(config, "EMAIL_SMTP_PORT", 465)
    assert _send()["email"] is True
    assert "starttls" not in _FakeSMTP.instances[-1].calls


def test_telegram_alert_posts_to_bot_api(all_providers_disabled, monkeypatch):
    requests = pytest.importorskip("requests")
    sent = {}

    class _Resp:
        status_code = 200
        text = "ok"

    def fake_post(url, data=None, timeout=None):
        sent.update(url=url, data=data, timeout=timeout)
        return _Resp()

    monkeypatch.setattr(config, "ALERTS_TELEGRAM_ENABLED", True)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(requests, "post", fake_post)

    assert _send()["telegram"] is True
    assert sent["url"] == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert sent["data"]["chat_id"] == "42"
    assert sent["timeout"] == 10


def test_a_crashing_provider_never_breaks_send_alerts(all_providers_disabled, monkeypatch):
    class Boom(alerts.AlertProvider):
        name = "boom"

        def is_enabled(self):
            return True

        def send(self, payload):
            raise RuntimeError("provider exploded")

    monkeypatch.setattr(alerts, "_PROVIDERS", [Boom()])
    assert _send() == {"boom": False}


def test_telegram_errors_never_log_the_bot_token(all_providers_disabled, monkeypatch, caplog):
    requests = pytest.importorskip("requests")
    token = "123456:SECRET-TOKEN-VALUE"

    def failing_post(url, data=None, timeout=None):
        raise requests.exceptions.ConnectionError(f"Max retries exceeded with url: /bot{token}/sendMessage")

    monkeypatch.setattr(config, "ALERTS_TELEGRAM_ENABLED", True)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(requests, "post", failing_post)

    with caplog.at_level("ERROR"):
        assert _send()["telegram"] is False
    assert token not in caplog.text
    assert "redacted" in caplog.text
