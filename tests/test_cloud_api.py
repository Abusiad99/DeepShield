"""
Tests for the /api/cloud/* endpoints (src/cloud_api.py).

Firestore is not configured in the test environment (FIRESTORE_ENABLED
defaults to false), so these confirm the graceful local-SQLite fallback
behavior described in src/cloud_api.py rather than exercising a real
Firestore connection -- that's exactly the codepath every user runs
until they configure Firestore, so it's the one that most needs to be
correct.
"""

import importlib

import pytest

pytestmark = pytest.mark.integration

pytest.importorskip("tensorflow", reason="app.py imports src.predict, which requires tensorflow")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from src import config
    from src.cloud import factory

    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "test_cloud_api.db"))
    monkeypatch.setattr(config, "FIRESTORE_ENABLED", False)
    factory.reset_cloud_service()

    import app as app_module

    importlib.reload(app_module)

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client

    factory.reset_cloud_service()


def test_cloud_health_reports_disabled(client):
    response = client.get("/api/cloud/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "disabled"


def test_cloud_history_falls_back_to_local(client):
    from src import db

    db.save_prediction("a.csv", "DDoS", 0.9, 90.0, True)

    response = client.get("/api/cloud/history")
    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "local_fallback"
    assert body["count"] == 1
    assert body["records"][0]["filename"] == "a.csv"


def test_cloud_history_respects_filters(client):
    from src import db

    db.save_prediction("low.csv", "Normal", 0.9, 5.0, False)
    db.save_prediction("high.csv", "DDoS", 0.9, 90.0, True)

    response = client.get("/api/cloud/history?min_risk_score=50")
    body = response.get_json()
    assert body["count"] == 1
    assert body["records"][0]["filename"] == "high.csv"


def test_cloud_statistics_falls_back_to_local(client):
    from src import db

    db.save_prediction("a.csv", "Normal", 0.9, 5.0, False)

    response = client.get("/api/cloud/statistics")
    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "local_fallback"
    assert body["total_predictions"] == 1


def test_cloud_analytics_falls_back_to_local(client):
    response = client.get("/api/cloud/analytics")
    assert response.status_code == 200
    body = response.get_json()
    assert body["source"] == "local_fallback"
    assert "daily" in body


@pytest.mark.parametrize("raw_limit,expected_count", [("-1", 1), ("0", 1), ("abc", 3), ("100000", 3)])
def test_cloud_history_limit_is_bounded(client, raw_limit, expected_count):
    """A negative limit used to mean 'whole table' in SQLite; huge values are clamped."""
    from src import db

    for i in range(3):
        db.save_prediction(f"f{i}.csv", "Normal", 0.9, 5.0, False)

    body = client.get(f"/api/cloud/history?limit={raw_limit}").get_json()
    assert body["count"] == expected_count


def test_cloud_analytics_days_param_is_bounded(client):
    for raw in ("-5", "100000", "abc"):
        response = client.get(f"/api/cloud/analytics?days={raw}")
        assert response.status_code == 200
