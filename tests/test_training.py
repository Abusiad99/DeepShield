"""
Training tests.

* Unit tests of the training helpers (class weights, threshold calibration).
* SMOKE tests that run `python -m src.train` end-to-end in a subprocess on
  TEST-ONLY synthetic CIC-IDS-2017-shaped data: they prove the code path
  (validation -> split -> preprocessing -> training -> evaluation -> atomic
  save -> verified reload -> resume) works. They do NOT measure detection
  accuracy; real accuracy can only come from the real dataset.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from src import config

PROJECT_ROOT = config.BASE_DIR


# --------------------------------------------------------------------------
# Unit
# --------------------------------------------------------------------------
@pytest.mark.unit
def test_class_weights_are_capped_and_zero_for_absent_classes():
    from src.train import compute_class_weights

    y = np.array([0] * 100000 + [1] * 10 + [3] * 5000)
    w = compute_class_weights(y, 4, cap_per_class=20000, max_weight=20)
    assert w[2] == 0.0
    assert w[1] == 20.0                       # capped
    assert w[0] < w[3] < w[1]


@pytest.mark.unit
def test_threshold_calibration_meets_target_fpr_on_validation():
    from src.train import calibrate_threshold

    rng = np.random.default_rng(0)
    n = 5000
    p_attack = np.concatenate([rng.beta(1, 8, n), rng.beta(8, 1, n)])
    probs = np.column_stack([1 - p_attack, p_attack])
    y = np.array([0] * n + [1] * n)
    info = calibrate_threshold(probs, y, normal_idx=0, target_fpr=0.01)
    assert info["validation_fpr"] <= 0.0105
    assert 0.5 <= info["attack_threshold"] < 1
    assert info["validation_detection_rate"] > 0.5


# --------------------------------------------------------------------------
# Smoke (subprocess)
# --------------------------------------------------------------------------
def _env(root, **extra):
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": PROJECT_ROOT, "DATA_DIR": os.path.join(root, "dataset"),
        "MODEL_DIR": os.path.join(root, "models"), "OUTPUTS_DIR": os.path.join(root, "outputs"),
        "LOGS_DIR": os.path.join(root, "logs"), "DATABASE_PATH": os.path.join(root, "db.sqlite"),
        "TRAIN_EPOCHS": "2", "SPLIT_BLOCK_ROWS": "400", "EPOCH_WINDOWS_PER_CLASS": "1500",
        "TF_CPP_MIN_LOG_LEVEL": "3",
    })
    env.update(extra)
    return env


def _train(root, *args, timeout=900, **extra):
    return subprocess.run([sys.executable, "-m", "src.train", *args], cwd=PROJECT_ROOT, env=_env(root, **extra),
                          capture_output=True, text=True, timeout=timeout)


@pytest.mark.smoke
@pytest.mark.slow
def test_training_writes_artifacts_reports_and_paths(trained_model_template):
    root = os.path.dirname(trained_model_template)
    outputs = os.path.join(root, "outputs")
    for name in ("evaluation/evaluation_report.json", "evaluation/evaluation_report.md",
                 "evaluation/per_class_metrics.csv", "evaluation/raw_label_detection.csv",
                 "evaluation/confusion_matrix.png", "evaluation/roc_curves.png", "evaluation/pr_curves.png",
                 "metrics_report.txt", "training_accuracy.png", "training_loss.png", "history.csv"):
        assert os.path.exists(os.path.join(outputs, name)), name
    report = json.load(open(os.path.join(outputs, "evaluation", "evaluation_report.json"), encoding="utf-8"))
    for key in ("multiclass", "attack_vs_benign", "per_class", "confusion_matrix", "weak_classes",
                "raw_label_detection", "latency"):
        assert key in report, key
    ab = report["attack_vs_benign"]
    assert {"false_positive_rate", "false_negative_rate", "attack_detection_rate", "roc_auc", "pr_auc"} <= set(ab)
    assert report["latency"]["single_flow_ms"] > 0
    assert not os.path.exists(os.path.join(trained_model_template, "checkpoints"))  # cleaned after success


@pytest.mark.smoke
@pytest.mark.slow
def test_missing_dataset_fails_clearly_and_leaves_models_untouched(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "keep.txt").write_text("existing")
    r = _train(str(tmp_path))
    assert r.returncode == 1
    assert "NO REAL CIC-IDS-2017 DATA FOUND" in r.stdout
    assert "nothing in models/ was changed" in r.stdout
    assert os.listdir(tmp_path / "models") == ["keep.txt"]


@pytest.mark.smoke
@pytest.mark.slow
def test_invalid_csv_stops_training_with_per_file_reason(tmp_path):
    from synthetic_cicids import write_csv

    (tmp_path / "dataset").mkdir()
    write_csv(tmp_path / "dataset" / "good.csv", 2000, 1)
    (tmp_path / "dataset" / "broken.csv").write_text("not,a,flow,file\n1,2,3,4\n")
    r = _train(str(tmp_path))
    assert r.returncode == 1
    assert "broken.csv" in r.stdout and "--skip-invalid" in r.stdout
    assert not (tmp_path / "models" / "model.keras").exists()


@pytest.mark.smoke
@pytest.mark.slow
def test_interrupted_training_resumes_from_last_epoch(tmp_path):
    from synthetic_cicids import write_csv

    (tmp_path / "dataset").mkdir()
    write_csv(tmp_path / "dataset" / "a.csv", 5000, 1, 0.4)
    write_csv(tmp_path / "dataset" / "b.csv", 5000, 2, 0.4)
    env = _env(str(tmp_path), TRAIN_EPOCHS="6")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "src.train"], cwd=PROJECT_ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seen = []
    for line in proc.stdout:                        # wait until epoch 2 has been saved, then "crash"
        seen.append(line)
        if "Epoch 3/6" in line:
            proc.kill()
            break
    proc.wait(timeout=60)
    assert any("Epoch 3/6" in line for line in seen), "".join(seen[-30:])
    assert not (tmp_path / "models" / "model.keras").exists()          # nothing published yet
    assert (tmp_path / "models" / "checkpoints" / "backup").exists()

    r = subprocess.run([sys.executable, "-m", "src.train"], cwd=PROJECT_ROOT, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "Resuming the interrupted training run" in r.stdout
    assert "Epoch 1/6" not in r.stdout
    assert (tmp_path / "models" / "model_manifest.json").exists()
