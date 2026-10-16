"""Checks that the repository layout supports "train once, share the model".

- trained model artifacts in models/ are NOT git-ignored (they get committed);
- the CIC-IDS-2017 dataset, secrets and training scratch space ARE ignored;
- the folders users must fill exist in a fresh checkout.

Uses `git check-ignore` in a throw-away repository that contains only the
project's .gitignore, so it never touches a real repository.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from src import config

pytestmark = pytest.mark.unit

ROOT = config.BASE_DIR

NOT_IGNORED = [
    *[f"models/{name}" for name in config.ARTIFACT_FILES],
    "models/README.md",
    "datasets/CIC-IDS-2017/README.md",
    "datasets/CIC-IDS-2017/.gitkeep",
    "outputs/metrics_report.txt",
    "outputs/evaluation/evaluation_report.md",
    "outputs/evaluation/evaluation_report.json",
    "outputs/evaluation/per_class_metrics.csv",
    "outputs/evaluation/confusion_matrix.png",
    "outputs/evaluation/roc_curves.png",
    "outputs/history.csv",
    "outputs/training_accuracy.png",
    "outputs/training_loss.png",
    "test_files/test_01_normal_traffic.csv",
    "scripts/check_github_ready.ps1",
    ".env.example",
    "src/train.py",
]

IGNORED = [
    "datasets/CIC-IDS-2017/Monday-WorkingHours.pcap_ISCX.csv",
    "datasets/CIC-IDS-2017/MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv",
    "MachineLearningCSV.zip",
    "capture.pcap",
    "models/checkpoints/latest.weights.h5",
    "models/.staging-123/model.keras",
    "outputs/samples/heldout_DDoS.csv",
    "outputs/roc_curve.png",
    "models/scaler.joblib",
    "models/label_encoder.joblib",
    "datasets/other-dataset/flows.csv",
    "data/Monday-WorkingHours.pcap_ISCX.csv",
    "demo_ddos_real.csv",
    "deepshield.log",
    ".env",
    "credentials/serviceAccount.json",
    "database/deepshield.db",
    "logs/app.log",
    "venv/pyvenv.cfg",
]


def _git_available() -> bool:
    return shutil.which("git") is not None


@pytest.fixture(scope="module")
def scratch_repo(tmp_path_factory):
    if not _git_available():
        pytest.skip("git is not installed")
    repo = tmp_path_factory.mktemp("gitignore_check")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    shutil.copyfile(os.path.join(ROOT, ".gitignore"), repo / ".gitignore")
    return repo


def _is_ignored(repo, path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", path],
        cwd=repo, capture_output=True,
    )
    return result.returncode == 0


@pytest.mark.parametrize("path", NOT_IGNORED)
def test_artifacts_and_docs_are_committed(scratch_repo, path):
    assert not _is_ignored(scratch_repo, path), f"{path} must not be git-ignored"


@pytest.mark.parametrize("path", IGNORED)
def test_dataset_secrets_and_scratch_are_ignored(scratch_repo, path):
    assert _is_ignored(scratch_repo, path), f"{path} must be git-ignored"


def test_required_folders_exist_in_checkout():
    for rel in ("datasets/CIC-IDS-2017/README.md", "datasets/CIC-IDS-2017/.gitkeep",
                "models/README.md", "database/.gitkeep", "logs/.gitkeep"):
        assert os.path.isfile(os.path.join(ROOT, rel)), rel


def test_artifact_file_names_match_documentation():
    expected = {"model.keras", "model.weights.h5", "preprocessing.json",
                "model_manifest.json", "consistency_probe.npz"}
    assert set(config.ARTIFACT_FILES) == expected


def test_model_files_are_stored_byte_exact(scratch_repo):
    """models/** must be '-text' so Windows CRLF JSON keeps its recorded SHA-256."""
    shutil.copyfile(os.path.join(ROOT, ".gitattributes"), scratch_repo / ".gitattributes")
    out = subprocess.run(
        ["git", "check-attr", "text", "--", *[f"models/{n}" for n in config.ARTIFACT_FILES]],
        cwd=scratch_repo, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert len(out) == len(config.ARTIFACT_FILES)
    assert all(line.endswith(": text: unset") for line in out), out


def test_crlf_model_json_survives_commit_and_clone(tmp_path):
    """Reproduces a Windows training run (CRLF JSON) pushed through Git and cloned elsewhere."""
    if not _git_available():
        pytest.skip("git is not installed")
    from src.artifacts import sha256_file

    src_repo = tmp_path / "windows"
    (src_repo / "models").mkdir(parents=True)
    shutil.copyfile(os.path.join(ROOT, ".gitattributes"), src_repo / ".gitattributes")
    payload = b'{\r\n  "format": "deepshield-preprocessing-v1",\r\n  "features": []\r\n}\r\n'
    (src_repo / "models" / "preprocessing.json").write_bytes(payload)
    before = sha256_file(str(src_repo / "models" / "preprocessing.json"))

    git = ["git", "-c", "core.autocrlf=true", "-c", "user.email=t@example.com", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(src_repo)], check=True)
    subprocess.run(git + ["add", "-A"], cwd=src_repo, check=True, capture_output=True)
    subprocess.run(git + ["commit", "-qm", "model"], cwd=src_repo, check=True, capture_output=True)
    for autocrlf in ("false", "true", "input"):
        clone = tmp_path / f"clone_{autocrlf}"
        subprocess.run(["git", "-c", f"core.autocrlf={autocrlf}", "clone", "-q", str(src_repo), str(clone)],
                       check=True, capture_output=True)
        assert sha256_file(str(clone / "models" / "preprocessing.json")) == before, autocrlf
