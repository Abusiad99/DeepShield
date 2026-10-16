"""Integration tests for dashboard.py using Streamlit's headless AppTest runner."""

import json
import os

import pytest

from src import config

pytestmark = pytest.mark.integration
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run(env_models_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", env_models_dir)
    at = AppTest.from_file(os.path.join(config.BASE_DIR, "dashboard.py"), default_timeout=60)
    return at.run()


def test_dashboard_without_model_says_so(tmp_path, monkeypatch, temp_db_path):
    monkeypatch.setattr(config, "MANIFEST_PATH", str(tmp_path / "model_manifest.json"))
    at = _run(str(tmp_path), monkeypatch)
    assert not at.exception
    assert any("No trained model" in e.value for e in at.error)


def test_dashboard_shows_model_metrics_and_live_detections(tmp_path, monkeypatch, temp_db_path):
    from src import db

    manifest = {"model_version": "20261016-120000", "created_at": "2026-10-16T12:00:00+00:00",
                "metrics": {"test_accuracy": 0.9, "test_attack_detection_rate": 0.8,
                            "test_false_positive_rate": 0.01, "weak_classes": ["Other"]},
                "training": {"data": {"total_rows": 1000}}, "features": {"model_features": ["a"]},
                "decision": {"attack_threshold": 0.7}}
    (tmp_path / "model_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(config, "MANIFEST_PATH", str(tmp_path / "model_manifest.json"))
    db.save_live_detections([{"timestamp": "t", "src_ip": "1.1.1.1", "dst_ip": "2.2.2.2", "src_port": 1,
                              "dst_port": 22, "protocol": "6", "predicted_class": "Brute Force",
                              "attack_probability": 0.99, "model_version": "v", "drift": 0.0,
                              "source": "live"}])
    at = _run(str(tmp_path), monkeypatch)
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Model version"] == "20261016-120000"
    assert labels["Flows classified as attack"] == "1"
    assert any("Other" in w.value for w in at.warning)
