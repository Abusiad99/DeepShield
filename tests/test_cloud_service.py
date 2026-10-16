"""
Tests for the Firestore cloud integration layer (src/cloud/).

These tests never require real Firestore credentials or network access:
they exercise the Null Object fallback, the retry-with-backoff
decorator, and the factory's fallback behavior when Firestore is
disabled -- which is exactly the path exercised in any environment
(including CI) that hasn't configured FIRESTORE_ENABLED.
"""

import pytest

pytestmark = pytest.mark.unit

from src.cloud.interfaces import CloudPredictionRecord
from src.cloud.null_service import NullCloudPredictionService
from src.cloud.retry import retry_with_backoff


def _sample_record() -> CloudPredictionRecord:
    return CloudPredictionRecord(
        filename="test.csv",
        predicted_class="DDoS",
        confidence=0.9,
        risk_score=90.0,
        should_alert=True,
        timestamp="2026-01-01T00:00:00+00:00",
    )


def test_null_service_reports_unavailable():
    service = NullCloudPredictionService(reason="test")
    assert service.is_available() is False


def test_null_service_save_prediction_returns_false():
    service = NullCloudPredictionService(reason="test")
    assert service.save_prediction(_sample_record()) is False


def test_null_service_history_and_stats_are_empty():
    service = NullCloudPredictionService(reason="test")
    assert service.get_history() == []

    stats = service.get_statistics()
    assert stats["total_predictions"] == 0
    assert stats["by_class"] == {}

    analytics = service.get_analytics()
    assert analytics["daily"] == []


def test_null_service_health_check_reports_disabled():
    service = NullCloudPredictionService(reason="Firestore disabled for test")
    health = service.health_check()
    assert health["status"] == "disabled"
    assert health["backend"] == "none"


def test_factory_falls_back_when_disabled(monkeypatch):
    from src import config
    from src.cloud import factory

    monkeypatch.setattr(config, "FIRESTORE_ENABLED", False)
    factory.reset_cloud_service()
    try:
        service = factory.get_cloud_service()
        assert service.is_available() is False
        assert service.health_check()["status"] == "disabled"
    finally:
        factory.reset_cloud_service()


def test_factory_falls_back_when_enabled_but_unconfigured(monkeypatch):
    """
    FIRESTORE_ENABLED=true with no credentials path must still degrade
    gracefully to the Null service rather than raising or crashing the app.
    """
    from src import config
    from src.cloud import factory

    monkeypatch.setattr(config, "FIRESTORE_ENABLED", True)
    monkeypatch.setattr(config, "FIRESTORE_CREDENTIALS_PATH", "")
    factory.reset_cloud_service()
    try:
        service = factory.get_cloud_service()
        assert service.is_available() is False
        # Enabled-but-broken must not be reported as merely "disabled".
        health = service.health_check()
        assert health["status"] == "unavailable"
        assert "credentials" in health["detail"].lower()
    finally:
        factory.reset_cloud_service()


def test_factory_reports_unavailable_for_missing_credentials_file(monkeypatch, tmp_path):
    pytest.importorskip("firebase_admin")
    from src import config
    from src.cloud import factory

    monkeypatch.setattr(config, "FIRESTORE_ENABLED", True)
    monkeypatch.setattr(config, "FIRESTORE_CREDENTIALS_PATH", str(tmp_path / "missing-key.json"))
    factory.reset_cloud_service()
    try:
        health = factory.get_cloud_service().health_check()
        assert health["status"] == "unavailable"
    finally:
        factory.reset_cloud_service()


def test_retry_with_backoff_retries_then_succeeds():
    calls = {"count": 0}

    @retry_with_backoff(max_retries=2, backoff_seconds=0, exceptions=(ValueError,))
    def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise ValueError("temporary failure")
        return "ok"

    assert flaky() == "ok"
    assert calls["count"] == 3


def test_retry_with_backoff_raises_after_exhausting_retries():
    @retry_with_backoff(max_retries=1, backoff_seconds=0, exceptions=(ValueError,))
    def always_fails():
        raise ValueError("nope")

    with pytest.raises(ValueError):
        always_fails()


def test_retry_with_backoff_does_not_catch_unrelated_exceptions():
    @retry_with_backoff(max_retries=3, backoff_seconds=0, exceptions=(ValueError,))
    def wrong_error():
        raise TypeError("not retried")

    with pytest.raises(TypeError):
        wrong_error()
