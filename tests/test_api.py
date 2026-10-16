"""
Tests for the Flask API endpoints in app.py.

Uses Flask's test client rather than a running server. The database is
redirected to a temporary file before app.py is imported, so these tests
never touch database/deepshield.db used by a real running instance.
"""

import importlib
import io
import os

import pytest

pytest.importorskip("tensorflow", reason="app.py imports src.predict, which requires tensorflow")

pytestmark = pytest.mark.integration


@pytest.fixture
def client(tmp_path, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "DATABASE_PATH", str(tmp_path / "test_api.db"))

    import app as app_module
    importlib.reload(app_module)  # re-run module-level db.init_db() against temp path

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "model": "not_trained"}


def test_index_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200


def test_predict_endpoint_requires_file(client):
    response = client.post("/predict", data={})
    assert response.status_code == 400
    body = response.get_json()
    assert "error" in body


def test_predict_endpoint_rejects_non_csv(client):
    data = {"file": (io.BytesIO(b"not a csv"), "notes.txt")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400


def test_predict_endpoint_missing_columns_returns_400(client, trained_models_dir):
    data = {"file": (io.BytesIO(b"Flow Duration,Label\n100,BENIGN\n"), "bad.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 400
    body = response.get_json()
    assert body["success"] is False


# ---------------------------------------------------------------------------
# Security defaults and error handling
# ---------------------------------------------------------------------------
def test_debug_mode_and_error_details_are_off_by_default(client):
    import app as app_module

    assert app_module.app.debug is False
    assert app_module.DEBUG_ERRORS is False


def test_unexpected_errors_do_not_leak_internal_details(client, monkeypatch):
    import app as app_module

    def boom(_path):
        raise RuntimeError("secret internal detail /etc/passwd")

    monkeypatch.setattr(app_module.predict, "predict_from_csv", boom)
    data = {"file": (io.BytesIO(b"Flow Duration,Destination Port\n1,80\n"), "x.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 500
    assert "secret internal detail" not in response.get_data(as_text=True)


def test_incompatible_model_returns_503_with_guidance(client, monkeypatch):
    import app as app_module
    from src.artifacts import IncompatibleArtifactError

    def broken(_path):
        raise IncompatibleArtifactError("keras version mismatch")

    monkeypatch.setattr(app_module.predict, "predict_from_csv", broken)
    data = {"file": (io.BytesIO(b"Flow Duration,Destination Port\n1,80\n"), "x.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 503
    assert "requirements.txt" in response.get_json()["details"]


def test_oversized_upload_returns_json_413(client):
    import app as app_module

    app_module.app.config["MAX_CONTENT_LENGTH"] = 1024
    data = {"file": (io.BytesIO(b"a,b\n" + b"1,2\n" * 2000), "big.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 413
    body = response.get_json()
    assert body["success"] is False


def test_oversized_upload_on_web_form_shows_error_page(client):
    import app as app_module

    app_module.app.config["MAX_CONTENT_LENGTH"] = 1024
    data = {"file": (io.BytesIO(b"a,b\n" + b"1,2\n" * 2000), "big.csv")}
    response = client.post("/analyze", data=data, content_type="multipart/form-data")

    assert response.status_code == 413
    assert "too large" in response.get_data(as_text=True)


def test_analyze_without_file_shows_error(client):
    response = client.post("/analyze", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "No file was selected" in response.get_data(as_text=True)


def test_analyze_rejects_non_csv(client):
    data = {"file": (io.BytesIO(b"hello"), "notes.txt")}
    response = client.post("/analyze", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "Unsupported file type" in response.get_data(as_text=True)


def test_upload_temp_files_are_removed(client, monkeypatch, tmp_path, trained_models_dir):
    """Uploaded CSVs are written to a private temp folder that is always deleted."""
    import tempfile

    upload_tmp = tmp_path / "upload-tmp"
    upload_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(upload_tmp))
    data = {"file": (io.BytesIO(b"Flow Duration,Label\n100,BENIGN\n"), "../../evil.csv")}
    client.post("/predict", data=data, content_type="multipart/form-data")
    assert list(upload_tmp.iterdir()) == []


# ---------------------------------------------------------------------------
# Trained-model availability
# ---------------------------------------------------------------------------
def test_without_model_predict_returns_503_and_ui_says_so(client, synthetic_flows_csv):
    with open(synthetic_flows_csv, "rb") as f:
        data = {"file": (io.BytesIO(f.read()), "flows.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 503
    body = response.get_json()
    assert body["success"] is False and "python -m src.train" in body["details"]

    page = client.get("/").get_data(as_text=True)
    assert "No trained model is available" in page
    assert client.get("/api/model/status").get_json()["state"] == "not_trained"


@pytest.mark.slow
def test_with_trained_model_predict_and_status(client, trained_models_dir, synthetic_flows_csv):
    status = client.get("/api/model/status").get_json()
    assert status["state"] == "ready" and status["num_features"] > 0
    assert client.get("/health").get_json()["model"] == "ready"
    assert "Trained model" in client.get("/").get_data(as_text=True)

    with open(synthetic_flows_csv, "rb") as f:
        data = {"file": (io.BytesIO(f.read()), "flows.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["success"] is True
    assert body["window_summary"]["windows_analyzed"] == body["csv_compatibility"]["rows_used"] == 300
    assert body["model"]["version"] == status["model_version"]
    assert "labelled_evaluation" in body


@pytest.mark.slow
def test_analyze_page_and_history_record_model_version(client, trained_models_dir, synthetic_flows_csv):
    from src import db

    with open(synthetic_flows_csv, "rb") as f:
        data = {"file": (io.BytesIO(f.read()), "flows.csv")}
    html = client.post("/analyze", data=data, content_type="multipart/form-data").get_data(as_text=True)
    assert "Analysis Result" in html and "Flows analyzed: <strong>300</strong>" in html
    assert "Compared with the file" in html
    rec = db.get_all_predictions()[0]
    assert rec.model_version and rec.flows == 300 and rec.source == "upload"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["test_01_normal_traffic.csv", "test_09_invalid_empty.csv",
                                  "test_10_invalid_missing_columns.csv"])
def test_bundled_hand_made_files_are_rejected_with_a_clear_message(client, trained_models_dir, name):
    from src import config

    with open(os.path.join(config.BASE_DIR, "test_files", name), "rb") as f:
        data = {"file": (io.BytesIO(f.read()), name)}
    response = client.post("/predict", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_high_risk_prediction_dispatches_alerts_off_the_request_thread(client, monkeypatch):
    import threading

    import app as app_module

    calls = []
    done = threading.Event()

    def fake_send_alerts(**kwargs):
        calls.append(threading.current_thread().name)
        done.set()
        return {}

    monkeypatch.setattr(app_module.alerts, "send_alerts", fake_send_alerts)
    monkeypatch.setattr(
        app_module.predict,
        "predict_from_csv",
        lambda _p: {
            "predicted_class": "DDoS", "confidence": 0.99, "risk_score": 99.0,
            "should_alert": True, "probabilities": {}, "csv_compatibility": {},
            "window_summary": {}, "model": {"version": "x"},
        },
    )
    data = {"file": (io.BytesIO(b"Flow Duration,Destination Port\n1,80\n"), "x.csv")}
    response = client.post("/predict", data=data, content_type="multipart/form-data")

    assert response.status_code == 200
    assert done.wait(5)
    assert calls == ["alert-dispatch"]
