"""
app.py
------
Full Flask web application for the DeepShield Intrusion Detection project.

Provides:
    GET  /            -> Home page (upload form)
    POST /analyze      -> Handles the CSV upload from the web UI, runs the
                          LSTM pipeline, and renders a results page
    POST /predict       -> JSON API (unchanged behaviour), for programmatic use
    GET  /health        -> Liveness check
    GET  /api/cloud/... -> Cloud/local history, statistics, analytics
                          (src/cloud_api.py)

Run from the project root:
    python app.py
Then open:
    http://localhost:5000

Server settings come from .env / environment variables (see
.env.example): HOST (default 127.0.0.1), PORT (default 5000),
FLASK_DEBUG (default false), DEBUG_ERRORS (default false).
"""

import logging
import os
import shutil
import tempfile
import threading
import traceback
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src import alerts, config, db, predict
from src.artifacts import ArtifactError
from src.cleaning import InsufficientDataError
from src.cloud.factory import get_cloud_service
from src.cloud.interfaces import CloudPredictionRecord
from src.cloud_api import cloud_bp
from src.encoding import FeatureValidationError
from src.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)
logger.info("DeepShield API starting up.")

# Load and verify the trained model from models/ at start-up (checksums,
# versions, consistency probe). If it is missing or invalid the app still
# starts, shows why on every page, and refuses to make predictions; it is
# re-checked automatically when the files in models/ change.
_startup_model_status = predict.model_status()
if _startup_model_status["state"] == "ready":
    logger.info(f"Trained model ready: version {_startup_model_status['model_version']}")
else:
    logger.warning(
        f"NO USABLE TRAINED MODEL ({_startup_model_status['state']}): "
        f"{_startup_model_status['message']} -- {_startup_model_status['hint']}"
    )

# Creates database/deepshield.db and the prediction_history table if they
# don't exist yet. Safe to call on every startup.
db.init_db()

# Initializes the Firestore cloud service (or falls back to local-only
# mode) once at startup, and logs which mode is active. See src/cloud/.
_cloud_status = get_cloud_service().health_check()
logger.info(f"Cloud service status: {_cloud_status}")


def record_prediction_and_maybe_alert(filename: str, result: dict, source: str = "upload") -> None:
    """
    Saves a successful prediction to the history database and, if its
    risk_score crossed the configured alert threshold, dispatches alerts
    through every enabled provider. Never raises -- a failure here must
    not turn a successful prediction into a failed HTTP response.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        db.save_prediction(
            filename=filename,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            risk_score=result["risk_score"],
            should_alert=result["should_alert"],
            timestamp=timestamp,
            source=source,
            model_version=(result.get("model") or {}).get("version"),
            flows=(result.get("window_summary") or {}).get("windows_analyzed"),
            attack_flows=(result.get("window_summary") or {}).get("attack_windows"),
        )
    except Exception as e:
        logger.error(f"Failed to save prediction history for '{filename}': {e}")

    if result.get("should_alert"):
        dispatch_alerts_async(filename, result, timestamp)

    upload_prediction_to_cloud_async(filename, result, timestamp)


def dispatch_alerts_async(filename: str, result: dict, timestamp: str) -> threading.Thread:
    """
    Sends Email/Telegram/Firebase alerts on a background thread. Each
    provider has its own network timeout (up to ~10 s each); running them
    inline used to delay the HTTP response by that long whenever a
    provider was slow or unreachable. Never raises.
    """

    def _task() -> None:
        try:
            alerts.send_alerts(
                filename=filename,
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                risk_score=result["risk_score"],
                timestamp=timestamp,
            )
        except Exception as e:
            logger.error(f"Failed to dispatch alerts for '{filename}': {e}")

    thread = threading.Thread(target=_task, daemon=True, name="alert-dispatch")
    thread.start()
    return thread


def upload_prediction_to_cloud_async(filename: str, result: dict, timestamp: str) -> None:
    """
    Uploads the prediction to Firestore (src/cloud/) on a background
    thread, so a slow or unreachable cloud backend never adds latency to
    the HTTP response. Local SQLite history (already saved above) and
    the HTTP response are never affected by anything that happens here:
    if Firestore is disabled, not installed, or the upload fails after
    its own internal retries, this only logs -- it never raises.
    """

    def _task() -> None:
        try:
            cloud_service = get_cloud_service()
            if not cloud_service.is_available():
                return
            record = CloudPredictionRecord(
                filename=filename,
                predicted_class=result["predicted_class"],
                confidence=result["confidence"],
                risk_score=result["risk_score"],
                should_alert=result["should_alert"],
                timestamp=timestamp,
                probabilities=result.get("probabilities"),
            )
            cloud_service.save_prediction(record)
        except Exception as e:
            logger.error(f"Unexpected error uploading '{filename}' to Firestore: {e}")

    threading.Thread(target=_task, daemon=True, name="firestore-upload").start()

# When True, unexpected errors return their real message in the JSON/HTML
# response, which is useful while testing locally. Controlled by the
# DEBUG_ERRORS environment variable and OFF by default, so internal
# details aren't exposed to API clients.
DEBUG_ERRORS = config.DEBUG_ERRORS

ALLOWED_EXTENSIONS = {"csv"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024  # upload limit (default 25 MB)
app.secret_key = config.SECRET_KEY

# Cloud computing APIs: GET /api/cloud/health, /history, /statistics, /analytics
# (src/cloud_api.py). Purely additive -- registering this blueprint does not
# change any existing route's behavior.
app.register_blueprint(cloud_bp)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def risk_level(risk_score: float) -> str:
    """Maps a 0-100 risk score to a color band used by the UI."""
    if risk_score >= 70:
        return "red"
    if risk_score >= 40:
        return "yellow"
    return "green"


def run_prediction(tmp_path: str):
    """
    Shared inference call used by both the web UI (/analyze) and the JSON
    API (/predict). Returns (result_dict, None) on success, or
    (None, (error_message, http_status)) on failure.
    """
    try:
        result = predict.predict_from_csv(tmp_path)
        return result, None

    except ArtifactError as e:
        # No verified trained model: never answer with an untrained model.
        logger.error(f"Prediction refused, trained model unavailable: {e}")
        return None, (f"No trained model is available ({e}) {e.hint}", 503)

    except InsufficientDataError as e:
        # The CSV compatibility layer (src/encoding.py) already tried
        # fuzzy column matching and filling missing columns with safe
        # defaults; this only fires when the file genuinely contains
        # almost no usable information. Never a crash -- always a clear,
        # user-facing message.
        logger.warning(f"Insufficient data for prediction: {e}")
        return None, (str(e), 400)

    except FeatureValidationError as e:
        # Column-alignment failed even after normalizing whitespace/case/
        # order and ignoring extra columns -- the CSV is genuinely missing
        # data the model needs. Report exactly which features, instead of
        # a raw KeyError/traceback reaching the client.
        details = (
            f"Missing required feature(s): {', '.join(e.missing)}. "
            f"Please upload a valid CICIDS2017 flow CSV."
        )
        logger.warning(f"Feature validation error: {details}")
        return None, (details, 400)

    except ValueError as e:
        logger.warning(f"Validation error: {e}")
        return None, (str(e), 400)

    except KeyError as e:
        logger.warning(f"Schema error: {e}")
        return None, (f"Invalid file schema: {e}", 400)

    except Exception as e:
        tb = traceback.format_exc()
        logger.error(f"Unexpected error:\n{tb}")
        if DEBUG_ERRORS:
            return None, (f"Internal server error: {type(e).__name__}: {e}", 500)
        return None, ("Internal server error while processing the file.", 500)


def _predict_uploaded_file(file):
    """
    Saves an uploaded file to a private temporary folder, runs the
    prediction, and always removes the temporary folder afterwards (even
    if saving the upload itself fails). A fixed internal filename is used
    so a client-supplied name can never influence the temp path.
    """
    tmp_dir = tempfile.mkdtemp(prefix="deepshield-upload-")
    try:
        tmp_path = os.path.join(tmp_dir, "upload.csv")
        file.save(tmp_path)
        return run_prediction(tmp_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _display_filename(raw_name: str) -> str:
    """Sanitised filename for logs/history/UI (never used as a path)."""
    return secure_filename(raw_name or "") or "upload.csv"


# --------------------------------------------------------------------------
# Web UI routes
# --------------------------------------------------------------------------
@app.context_processor
def _inject_model_status():
    # Every page shows whether a verified trained model is loaded.
    return {"model_status": predict.model_status(), "config_max_mb": config.MAX_UPLOAD_MB}


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files or request.files["file"].filename == "":
        return render_template(
            "index.html",
            error="No file was selected. Please choose a CSV file first.",
        ), 400

    file = request.files["file"]

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            error="Unsupported file type. Please upload a CSV (.csv) file only.",
        ), 400

    filename = _display_filename(file.filename)
    logger.info(f"Received upload '{filename}' from client {request.remote_addr}")

    result, error = _predict_uploaded_file(file)

    if error:
        message, status = error
        logger.warning(f"Prediction failed for '{filename}': {message}")
        return render_template("index.html", error=message), status

    record_prediction_and_maybe_alert(filename, result)

    result["risk_level"] = risk_level(result["risk_score"])
    result["confidence_percent"] = round(result["confidence"] * 100, 2)

    return render_template("result.html", filename=filename, **result)


# --------------------------------------------------------------------------
# JSON API (kept for programmatic / automated use)
# --------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    """Liveness + whether a verified trained model is loaded ("model": "ready" / "not_trained" / ...)."""
    return jsonify({"status": "ok", "model": predict.model_status()["state"]}), 200


@app.route("/api/model/status", methods=["GET"])
def model_status_route():
    """Full model status: version, classes, threshold, test metrics, or why no model is usable."""
    return jsonify(predict.model_status()), 200


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    Accepts an uploaded CSV of network traffic flows and returns the
    predicted attack classification as JSON.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file part in the request. Expected field 'file'."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Only .csv files are supported."}), 400

    filename = _display_filename(file.filename)
    logger.info(f"Received upload '{filename}' from client {request.remote_addr}")

    result, error = _predict_uploaded_file(file)

    if error:
        message, status = error
        logger.warning(f"Prediction failed for '{filename}': {message}")
        return jsonify({
            "success": False,
            "error": "Prediction failed.",
            "details": message,
        }), status

    logger.info(f"Prediction succeeded for '{filename}': {result['predicted_class']} "
                f"(risk_score={result['risk_score']})")

    record_prediction_and_maybe_alert(filename, result)

    return jsonify({"success": True, **result}), 200


@app.errorhandler(RequestEntityTooLarge)
def handle_upload_too_large(_error):
    """Uploads above MAX_UPLOAD_MB: JSON for the API, the form page for the web UI."""
    message = f"The uploaded file is too large. The maximum size is {config.MAX_UPLOAD_MB} MB."
    if request.path == "/analyze":
        return render_template("index.html", error=message), 413
    return jsonify({"success": False, "error": "File too large.", "details": message}), 413


if __name__ == "__main__":
    if config.FLASK_DEBUG and config.HOST not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "FLASK_DEBUG is enabled while listening on %s. The Werkzeug debugger "
            "allows arbitrary code execution -- never expose it to a network.",
            config.HOST,
        )
    logger.info(f"Open http://localhost:{config.PORT} in your browser.")
    app.run(host=config.HOST, port=config.PORT, debug=config.FLASK_DEBUG)
