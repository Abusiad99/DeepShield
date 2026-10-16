"""
config.py
---------
Central place for paths, constants, and hyper-parameters used across the
whole project (dataset loading, preprocessing, model, training,
evaluation, inference, live monitoring, API). Every other module imports
from here instead of hard-coding values.

Everything that a user may need to change is overridable through
environment variables / the `.env` file in the project root -- nobody has
to edit Python code to point DeepShield at their dataset or model.
"""

import os
import secrets

# Project root (the folder that contains app.py, src/, models/, ...).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    # Loaded from the project root explicitly, so it is found no matter
    # which folder DeepShield is started from. Real environment variables
    # always win (override=False), which is what lets tests and Docker
    # override .env values.
    from dotenv import load_dotenv

    load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)
except ImportError:  # pragma: no cover - optional dependency
    pass


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_path(name: str, default: str) -> str:
    """
    Reads a filesystem path from the environment. Relative paths are
    resolved against the project root, NOT the current working directory,
    so DeepShield works no matter which folder it is started from.
    """
    value = os.path.expanduser(_env_str(name, default))
    if not os.path.isabs(value):
        value = os.path.join(BASE_DIR, value)
    return os.path.normpath(value)


def _env_list(name: str, default: list) -> list:
    value = os.getenv(name)
    if value in (None, ""):
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------
# The real CIC-IDS-2017 CSV files go here (any sub-folder depth). Never
# committed to Git -- see datasets/CIC-IDS-2017/README.md.
DATA_DIR = _env_path("DATA_DIR", os.path.join(BASE_DIR, "datasets", "CIC-IDS-2017"))
MODELS_DIR = _env_path("MODEL_DIR", os.path.join(BASE_DIR, "models"))
OUTPUTS_DIR = _env_path("OUTPUTS_DIR", os.path.join(BASE_DIR, "outputs"))
LOGS_DIR_DEFAULT = os.path.join(BASE_DIR, "logs")

# --------------------------------------------------------------------------
# Trained model artifacts (written by `python -m src.train`, loaded by the
# app on start-up). All of them live in MODELS_DIR and are meant to be
# committed to Git so that a clone can run without retraining.
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join(MODELS_DIR, "model.keras")               # full Keras model
MODEL_WEIGHTS_PATH = os.path.join(MODELS_DIR, "model.weights.h5")  # learned weights only
PREPROCESSING_PATH = os.path.join(MODELS_DIR, "preprocessing.json")
MANIFEST_PATH = os.path.join(MODELS_DIR, "model_manifest.json")
PROBE_PATH = os.path.join(MODELS_DIR, "consistency_probe.npz")
ARTIFACT_FILES = ["model.keras", "model.weights.h5", "preprocessing.json",
                  "model_manifest.json", "consistency_probe.npz"]
MANIFEST_SCHEMA_VERSION = 2
# Training-only scratch space (resume checkpoints). Git-ignored.
CHECKPOINT_DIR = os.path.join(MODELS_DIR, "checkpoints")
# Above this size a model file should go through Git LFS (GitHub warns at
# 50 MB and rejects files over 100 MB).
LFS_RECOMMENDED_MB = _env_int("LFS_RECOMMENDED_MB", 50)
# Max absolute difference allowed between the stored and recomputed
# consistency-probe probabilities when the model is loaded.
PROBE_TOLERANCE = _env_float("PROBE_TOLERANCE", 1e-3)

# Evaluation outputs
EVALUATION_DIR = os.path.join(OUTPUTS_DIR, "evaluation")
METRICS_REPORT_PATH = os.path.join(OUTPUTS_DIR, "metrics_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
ROC_CURVE_PATH = os.path.join(OUTPUTS_DIR, "roc_curve.png")
PRECISION_RECALL_CURVE_PATH = os.path.join(OUTPUTS_DIR, "precision_recall_curve.png")
PER_CLASS_ROC_CURVE_PATH = os.path.join(OUTPUTS_DIR, "per_class_roc_curve.png")
TRAINING_ACCURACY_PLOT_PATH = os.path.join(OUTPUTS_DIR, "training_accuracy.png")
TRAINING_LOSS_PLOT_PATH = os.path.join(OUTPUTS_DIR, "training_loss.png")
TRAINING_HISTORY_CSV_PATH = os.path.join(OUTPUTS_DIR, "history.csv")
SAMPLES_DIR = os.path.join(OUTPUTS_DIR, "samples")

# --------------------------------------------------------------------------
# Prediction history database (SQLite)
# --------------------------------------------------------------------------
DATABASE_PATH = _env_path("DATABASE_PATH", os.path.join(BASE_DIR, "database", "deepshield.db"))

# --------------------------------------------------------------------------
# Uploaded-CSV / live-flow compatibility
# --------------------------------------------------------------------------
# Fraction of the model's input features an uploaded CSV must provide.
# Missing features are NOT invented: below this coverage the file is
# rejected; at or above it, the few missing features are filled with the
# training median and the prediction is marked "degraded".
MIN_FEATURE_COVERAGE = _env_float("MIN_FEATURE_COVERAGE", 0.9)
# Similarity cutoff (0-1) for fuzzy column-name matching of uploads.
FUZZY_COLUMN_MATCH_CUTOFF = _env_float("FUZZY_COLUMN_MATCH_CUTOFF", 0.88)
# A feature value outside the training range [clip_low, clip_high] counts
# as "out of distribution". If more than this fraction of an input's
# values are out of range, the result carries a drift warning.
DRIFT_WARNING_FRACTION = _env_float("DRIFT_WARNING_FRACTION", 0.2)

# File-level verdict: a file is labelled with an attack class when at
# least this fraction of its flows are classified as attacks.
FILE_ATTACK_FRACTION = _env_float("FILE_ATTACK_FRACTION", 0.05)
# File risk score = mean attack probability of the most suspicious
# RISK_TOP_FRACTION of flows (at least one flow), x 100.
RISK_TOP_FRACTION = _env_float("RISK_TOP_FRACTION", 0.05)

# --------------------------------------------------------------------------
# Outlier clipping / transform (fitted on the TRAINING split only)
# --------------------------------------------------------------------------
CLIP_LOWER_QUANTILE = _env_float("CLIP_LOWER_QUANTILE", 0.001)
CLIP_UPPER_QUANTILE = _env_float("CLIP_UPPER_QUANTILE", 0.999)

# --------------------------------------------------------------------------
# Flask / app-level environment configuration
# --------------------------------------------------------------------------
PORT = _env_int("PORT", 5000)
# Interface the built-in server binds to. 127.0.0.1 (default) = reachable
# only from this computer. Set HOST=0.0.0.0 to expose it on your network
# (the Docker image does this, because the port is published by Docker).
HOST = _env_str("HOST", "127.0.0.1")
# Flask/Werkzeug debug mode. NEVER enable this on a network-reachable
# server: the interactive debugger allows arbitrary code execution.
FLASK_DEBUG = _env_bool("FLASK_DEBUG", False)
# When true, unexpected 500 errors include the exception type/message in
# the response body (useful while developing locally). Off by default so
# internals are not leaked to API clients.
DEBUG_ERRORS = _env_bool("DEBUG_ERRORS", False)
# Maximum accepted upload size for /predict and /analyze.
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
LOG_LEVEL = _env_str("LOG_LEVEL", "INFO")
# The app does not currently use Flask sessions/cookies, but a secret key
# is still configured for safety. If none is provided, a random one is
# generated per process instead of falling back to a publicly-known string.
SECRET_KEY = _env_str("SECRET_KEY", "") or secrets.token_hex(32)
LOGS_DIR = _env_path("LOGS_DIR", LOGS_DIR_DEFAULT)

# --------------------------------------------------------------------------
# Alert system configuration
# --------------------------------------------------------------------------
ALERTS_EMAIL_ENABLED = _env_bool("ALERTS_EMAIL_ENABLED", False)
EMAIL_SMTP_HOST = _env_str("EMAIL_SMTP_HOST", "smtp.gmail.com")
EMAIL_SMTP_PORT = _env_int("EMAIL_SMTP_PORT", 587)
EMAIL_USERNAME = _env_str("EMAIL_USERNAME", "")
EMAIL_PASSWORD = _env_str("EMAIL_PASSWORD", "")
EMAIL_FROM = _env_str("EMAIL_FROM", "")
EMAIL_TO = _env_str("EMAIL_TO", "")  # comma-separated list of recipients

ALERTS_TELEGRAM_ENABLED = _env_bool("ALERTS_TELEGRAM_ENABLED", False)
TELEGRAM_BOT_TOKEN = _env_str("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = _env_str("TELEGRAM_CHAT_ID", "")

ALERTS_FIREBASE_ENABLED = _env_bool("ALERTS_FIREBASE_ENABLED", False)
FIREBASE_CREDENTIALS_PATH = (
    _env_path("FIREBASE_CREDENTIALS_PATH", "") if os.getenv("FIREBASE_CREDENTIALS_PATH") else ""
)
FIREBASE_TOPIC = _env_str("FIREBASE_TOPIC", "deepshield-alerts")

# --------------------------------------------------------------------------
# Cloud computing integration — Google Cloud Firestore (src/cloud/)
# --------------------------------------------------------------------------
# Real cloud persistence layer: every successful prediction is uploaded to
# Firestore in addition to the local SQLite history (src/db.py), and the
# cloud APIs (/api/cloud/*) read history/statistics/analytics from it.
# Disabled by default so the project runs exactly as before with zero
# configuration; set FIRESTORE_ENABLED=true and provide credentials to
# turn it on. See .env.example and README.md ("Cloud Integration") for
# full setup instructions.
FIRESTORE_ENABLED = _env_bool("FIRESTORE_ENABLED", False)

# Path to a Firebase/GCP service-account JSON key file. NEVER commit this
# file or hardcode its contents — keep it outside the repo (or mounted as
# a Docker secret) and only ever reference it by path via this env var.
# Falls back to FIREBASE_CREDENTIALS_PATH (used by the existing Firebase
# Cloud Messaging alert provider in src/alerts.py) if that's the only one
# set, since both typically point at the same service-account file.
FIRESTORE_CREDENTIALS_PATH = (
    _env_path("FIRESTORE_CREDENTIALS_PATH", "")
    if os.getenv("FIRESTORE_CREDENTIALS_PATH")
    else FIREBASE_CREDENTIALS_PATH
)
# Optional — only needed if it can't be inferred from the credentials file.
FIRESTORE_PROJECT_ID = _env_str("FIRESTORE_PROJECT_ID", "")

# Firestore collection names. Keeping these configurable (rather than
# hardcoded strings scattered through src/cloud/) makes it easy to point
# a staging/production deployment at separate collections in the same
# Firestore database.
FIRESTORE_COLLECTION_PREDICTIONS = _env_str(
    "FIRESTORE_COLLECTION_PREDICTIONS", "predictions"
)

# Retry / resilience settings for every Firestore call (src/cloud/retry.py).
FIRESTORE_MAX_RETRIES = _env_int("FIRESTORE_MAX_RETRIES", 3)
FIRESTORE_RETRY_BACKOFF_SECONDS = _env_float("FIRESTORE_RETRY_BACKOFF_SECONDS", 1.0)

# --------------------------------------------------------------------------
# Real CIC-IDS-2017 dataset — official source only
# --------------------------------------------------------------------------
DATASET_OFFICIAL_PAGE = "https://www.unb.ca/cic/datasets/ids-2017.html"
DATASET_DOWNLOAD_URL = (
    "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/CIC-IDS-2017/"
    "CSVs/MachineLearningCSV.zip"
)
DATASET_DOWNLOAD_MD5_URL = (
    "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/CIC-IDS-2017/"
    "CSVs/MachineLearningCSV.md5"
)

# Filename fragments (case-insensitive) that mark a CSV as NOT being real
# CICIDS2017 data. Such files found in DATA_DIR are reported and skipped.
FORBIDDEN_FILENAME_MARKERS = ["sample", "synthetic", "dummy", "fake", "random"]

# The 8 official daily CSV files of MachineLearningCSV.zip. The loader
# accepts any real CIC-IDS-2017 CSV (also the "TrafficLabelling" /
# GeneratedLabelledFlows variant) but reports which of these are missing.
OFFICIAL_DATASET_FILENAMES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
# A real daily file has tens of thousands of rows at minimum.
MIN_ROWS_PER_FILE = _env_int("MIN_ROWS_PER_FILE", 1000)

# --------------------------------------------------------------------------
# Label mapping — raw CIC-IDS-2017 labels -> DeepShield target classes
# --------------------------------------------------------------------------
# DoS (single-source: Hulk, GoldenEye, slowloris, Slowhttptest) and DDoS
# (distributed LOIC) are different attacks and are kept apart. Very rare
# types (Infiltration: 36 rows, Heartbleed: 11 rows) go to "Other".
LABEL_MAP = {
    "BENIGN": "Normal",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    # The separator in "Web Attack ? Brute Force" etc. is stored as a
    # mangled byte in the official CSVs; matching is done by prefix in
    # encoding.map_single_label(). Kept here for documentation.
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Bot": "Bot",
    "Infiltration": "Other",
    "Heartbleed": "Other",
}
DEFAULT_LABEL = "Other"  # any raw label not listed above
NORMAL_CLASS = "Normal"
TARGET_CLASSES = ["Normal", "DoS", "DDoS", "PortScan", "Brute Force", "Web Attack", "Bot", "Other"]
LABEL_COLUMN = "Label"

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
# Candidate model inputs = the CIC-IDS-2017 flow features (src/features.py),
# minus EXCLUDED_FEATURES. Features that are constant in the training
# split are dropped automatically; the exact final list/order is saved in
# models/preprocessing.json and reused by every prediction.
EXCLUDED_FEATURES = _env_list("EXCLUDED_FEATURES", ["Fwd Header Length.1"])

# --------------------------------------------------------------------------
# Sequence construction (consecutive flows in capture order)
# --------------------------------------------------------------------------
TIMESTEPS = _env_int("TIMESTEPS", 10)
SEQUENCE_STRIDE = 1
INFERENCE_BATCH_SIZE = _env_int("INFERENCE_BATCH_SIZE", 1024)

# --------------------------------------------------------------------------
# Leakage-resistant train / validation / test split
# --------------------------------------------------------------------------
# Each CSV file (one capture day) is cut into contiguous blocks of
# SPLIT_BLOCK_ROWS rows; whole blocks are assigned to train/val/test and
# windows never cross a block boundary, so no flow appears in two splits.
SPLIT_BLOCK_ROWS = _env_int("SPLIT_BLOCK_ROWS", 2000)
TEST_SIZE = _env_float("TEST_SIZE", 0.15)
VAL_SIZE = _env_float("VAL_SIZE", 0.15)
RANDOM_STATE = _env_int("RANDOM_STATE", 42)

# --------------------------------------------------------------------------
# Training hyper-parameters
# --------------------------------------------------------------------------
LSTM_UNITS = _env_int("LSTM_UNITS", 64)
DROPOUT_RATE = _env_float("DROPOUT_RATE", 0.3)
L2_REGULARIZATION = _env_float("L2_REGULARIZATION", 1e-5)
LEARNING_RATE = _env_float("LEARNING_RATE", 1e-3)
BATCH_SIZE = _env_int("BATCH_SIZE", 512)
EPOCHS = _env_int("TRAIN_EPOCHS", 30)            # max; early stopping usually ends sooner
EARLY_STOPPING_PATIENCE = _env_int("EARLY_STOPPING_PATIENCE", 5)
# Each epoch uses every window of the small classes and a fresh random
# sample of at most this many windows of each large class, so epochs stay
# fast while all data is seen over the course of training.
EPOCH_WINDOWS_PER_CLASS = _env_int("EPOCH_WINDOWS_PER_CLASS", 150000)
# Remaining imbalance is handled with class weights capped at this value.
MAX_CLASS_WEIGHT = _env_float("MAX_CLASS_WEIGHT", 20.0)
# The attack/benign decision threshold is calibrated on the validation
# split: the lowest threshold whose false-positive rate on benign
# validation flows is <= TARGET_FPR.
TARGET_FPR = _env_float("TARGET_FPR", 0.01)

# --------------------------------------------------------------------------
# Risk scoring / alerting
# --------------------------------------------------------------------------
RISK_ALERT_THRESHOLD = _env_float("RISK_ALERT_THRESHOLD", 90)  # alert if risk score (0-100) exceeds this

# --------------------------------------------------------------------------
# Live monitoring (python -m src.live)
# --------------------------------------------------------------------------
LIVE_BATCH_FLOWS = _env_int("LIVE_BATCH_FLOWS", 32)        # score after this many new flows ...
LIVE_FLUSH_SECONDS = _env_float("LIVE_FLUSH_SECONDS", 2.0)  # ... or after this many seconds
LIVE_ALERT_COOLDOWN_SECONDS = _env_int("LIVE_ALERT_COOLDOWN_SECONDS", 300)
LIVE_FIN_GRACE_SECONDS = _env_float("LIVE_FIN_GRACE_SECONDS", 1.0)      # emit a TCP flow 1 s after FIN/RST
LIVE_IDLE_TIMEOUT_SECONDS = _env_float("LIVE_IDLE_TIMEOUT_SECONDS", 120.0)  # CIC-IDS-2017 flow timeout
