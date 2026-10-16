"""
conftest.py
-----------
Shared pytest fixtures for the DeepShield test suite.

Key design points:

* Test isolation from the real project state. Before any project module
  is imported, the environment is pointed at a throwaway folder for the
  SQLite database and logs, and every outbound integration (Email /
  Telegram / Firebase alerts, Firestore) is forced OFF -- so running the
  tests can never write to database/deepshield.db, send a real alert, or
  touch a real Firestore project, even if the developer's own .env
  enables those features. (python-dotenv never overrides variables that
  are already set, so these values win over .env.)
* `protect_model_artifacts` (autouse) fingerprints every file in models/
  before each test and fails the test if any of them changed. A previous
  version of tests/test_scaling.py silently overwrote the real
  models/feature_clip_bounds.joblib with dummy data; this guard makes
  sure that can't happen again unnoticed.
"""

import hashlib
import os
import sys
import tempfile

_TEST_STATE_DIR = tempfile.mkdtemp(prefix="deepshield-tests-")
os.environ["DATABASE_PATH"] = os.path.join(_TEST_STATE_DIR, "deepshield-test.db")
os.environ["LOGS_DIR"] = os.path.join(_TEST_STATE_DIR, "logs")
# By default every test sees an EMPTY models folder ("no trained model"),
# never the real models/ or datasets/ of the project. Tests that need a
# trained model use the `trained_models_dir` fixture below.
os.environ["MODEL_DIR"] = os.path.join(_TEST_STATE_DIR, "models-empty")
os.environ["OUTPUTS_DIR"] = os.path.join(_TEST_STATE_DIR, "outputs")
os.environ["DATA_DIR"] = os.path.join(_TEST_STATE_DIR, "dataset-empty")
for _flag in (
    "ALERTS_EMAIL_ENABLED",
    "ALERTS_TELEGRAM_ENABLED",
    "ALERTS_FIREBASE_ENABLED",
    "FIRESTORE_ENABLED",
    "FLASK_DEBUG",
    "DEBUG_ERRORS",
):
    os.environ[_flag] = "false"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

# Make the project root importable when running `pytest` from anywhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402

TEST_FILES_DIR = os.path.join(config.BASE_DIR, "test_files")


REAL_MODELS_DIR = os.path.join(config.BASE_DIR, "models")


def _fingerprint_models_dir() -> dict:
    fingerprints = {}
    if not os.path.isdir(REAL_MODELS_DIR):
        return fingerprints
    for name in sorted(os.listdir(REAL_MODELS_DIR)):
        path = os.path.join(REAL_MODELS_DIR, name)
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                fingerprints[name] = hashlib.sha256(fh.read()).hexdigest()
    return fingerprints


@pytest.fixture(autouse=True)
def protect_model_artifacts():
    """Fails any test that modifies the real trained model artifacts in models/."""
    before = _fingerprint_models_dir()
    yield
    after = _fingerprint_models_dir()
    changed = sorted(
        name for name in set(before) | set(after) if before.get(name) != after.get(name)
    )
    assert not changed, f"Test modified real model artifacts in models/: {changed}"


@pytest.fixture
def temp_db_path(tmp_path, monkeypatch):
    """Points src.config.DATABASE_PATH at a throwaway file for this test."""
    db_file = tmp_path / "test_deepshield.db"
    monkeypatch.setattr(config, "DATABASE_PATH", str(db_file))
    return str(db_file)


@pytest.fixture
def sample_raw_dataframe() -> pd.DataFrame:
    """A tiny, valid-looking raw CICIDS2017-style DataFrame for unit tests."""
    return pd.DataFrame({
        " Flow Duration": [100, 200, 300, 400],
        "Total Fwd Packets": [1, 2, 3, 4],
        "Total Backward Packets": [1, 1, 2, 2],
        "Total Length of Fwd Packets": [50, 60, 70, 80],
        "Total Length of Bwd Packets ": [10, 20, 30, 40],
        "Flow Bytes/s": [10.5, 20.5, 30.5, 40.5],
        "Flow Packets/s": [1.0, 2.0, 3.0, 4.0],
        "Flow IAT Mean": [5.0, 6.0, 7.0, 8.0],
        "Fwd Packet Length Mean": [50.0, 60.0, 70.0, 80.0],
        "Bwd Packet Length Mean": [10.0, 20.0, 30.0, 40.0],
        "SYN Flag Count": [0, 1, 0, 1],
        "ACK Flag Count": [1, 1, 0, 0],
        "Destination Port": [80, 443, 22, 21],
        "Label": ["BENIGN", "DDoS", "PortScan", "FTP-Patator"],
    })


@pytest.fixture
def sample_csv_path(tmp_path, sample_raw_dataframe) -> str:
    """Writes sample_raw_dataframe to a temp CSV and returns its path."""
    path = tmp_path / "sample.csv"
    sample_raw_dataframe.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def real_test_csv_path() -> str:
    """Path to one of the project's bundled example CSVs, if present."""
    candidate = os.path.join(TEST_FILES_DIR, "test_01_normal_traffic.csv")
    if not os.path.exists(candidate):
        pytest.skip("Bundled test_files/ CSVs not found in this environment.")
    return candidate


def _train_tiny_model(root: str) -> str:
    """
    Trains a tiny throwaway model with `python -m src.train` on TEST-ONLY
    synthetic CIC-IDS-2017-shaped data (tests/synthetic_cicids.py) in a temp
    folder. Used to exercise saving / loading / inference code paths; its
    predictions say nothing about real detection accuracy.
    """
    import subprocess

    from synthetic_cicids import write_csv

    data = os.path.join(root, "dataset", "MachineLearningCVE")
    os.makedirs(os.path.join(data, "nested"))
    write_csv(os.path.join(data, "Monday-WorkingHours.pcap_ISCX.csv"), 6000, 1, 0.3)
    write_csv(os.path.join(data, "nested", "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"), 6000, 2, 0.5,
              encoding="cp1252")
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": config.BASE_DIR, "DATA_DIR": os.path.dirname(data),
        "MODEL_DIR": os.path.join(root, "models"), "OUTPUTS_DIR": os.path.join(root, "outputs"),
        "LOGS_DIR": os.path.join(root, "logs"), "DATABASE_PATH": os.path.join(root, "db.sqlite"),
        "TRAIN_EPOCHS": "2", "SPLIT_BLOCK_ROWS": "400", "EPOCH_WINDOWS_PER_CLASS": "1500",
        "TF_CPP_MIN_LOG_LEVEL": "3",
    })
    result = subprocess.run([sys.executable, "-m", "src.train"], cwd=config.BASE_DIR, env=env,
                            capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        raise RuntimeError("tiny model training failed:\n" + result.stdout[-4000:] + result.stderr[-4000:])
    return os.path.join(root, "models")


@pytest.fixture(scope="session")
def trained_model_template(tmp_path_factory):
    """Session-wide tiny trained model (trained once, ~30-60 s)."""
    pytest.importorskip("tensorflow")
    root = str(tmp_path_factory.mktemp("tiny-model"))
    return _train_tiny_model(root)


@pytest.fixture
def trained_models_dir(trained_model_template, tmp_path, monkeypatch):
    """A private copy of the tiny trained model, installed as config.MODELS_DIR for this test."""
    import shutil

    from src import predict

    dst = tmp_path / "models"
    shutil.copytree(trained_model_template, dst)
    monkeypatch.setattr(config, "MODELS_DIR", str(dst))
    monkeypatch.setattr(config, "MANIFEST_PATH", str(dst / "model_manifest.json"))
    predict.reset_cached_artifacts()
    yield str(dst)
    predict.reset_cached_artifacts()


@pytest.fixture
def synthetic_flows_csv(tmp_path):
    """A TEST-ONLY CIC-IDS-2017-shaped flow CSV (random values, real header layout)."""
    from synthetic_cicids import write_csv

    path = tmp_path / "flows.csv"
    write_csv(path, 300, seed=7, attack_share=0.4)
    return str(path)
