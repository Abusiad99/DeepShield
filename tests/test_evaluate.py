"""Tests for src/evaluate.py: metric definitions (unit) and the evaluate command (integration)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from src import config, evaluate


@pytest.mark.unit
def test_metrics_on_a_hand_checked_example(tmp_path):
    classes = ["Normal", "DoS", "PortScan"]
    #            true   P(Normal) P(DoS) P(PortScan)
    rows = [(0, [0.9, 0.05, 0.05]),   # TN
            (0, [0.3, 0.6, 0.1]),     # FP (flagged DoS)
            (1, [0.1, 0.8, 0.1]),     # TP correct class
            (1, [0.8, 0.1, 0.1]),     # FN
            (2, [0.2, 0.5, 0.3]),     # TP but wrong attack class
            (2, [0.05, 0.05, 0.9])]   # TP correct
    y = np.array([r[0] for r in rows])
    probs = np.array([r[1] for r in rows])
    raw = np.array(["BENIGN", "BENIGN", "DoS Hulk", "DoS Hulk", "PortScan", "PortScan"], dtype=object)
    res = evaluate.compute_metrics(y, probs, classes, threshold=0.5, raw_labels=raw)
    ab = res["attack_vs_benign"]
    assert ab["false_positive_rate"] == pytest.approx(0.5)
    assert ab["false_negative_rate"] == pytest.approx(0.25)
    assert ab["attack_detection_rate"] == pytest.approx(0.75)
    assert res["multiclass"]["accuracy"] == pytest.approx(3 / 6)
    assert res["confusion_matrix"]["matrix"] == [[1, 1, 0], [1, 1, 0], [0, 1, 1]]
    dos = [d for d in res["raw_label_detection"] if d["raw_label"] == "DoS Hulk"][0]
    assert dos["flagged_as_attack"] == 0.5 and dos["correct_class"] == 0.5
    assert {w["class"] for w in res["weak_classes"]} == set(classes)   # tiny supports are flagged
    paths = evaluate.write_reports(res, str(tmp_path), probs=probs, y_true=y, classes=classes)
    for key in ("json", "markdown", "per_class_csv", "raw_label_csv", "confusion_matrix", "roc_curves", "pr_curves"):
        assert os.path.exists(paths[key]), key


@pytest.mark.integration
@pytest.mark.slow
def test_evaluate_command_on_a_labelled_csv(trained_model_template, synthetic_flows_csv, tmp_path):
    env = dict(os.environ, PYTHONPATH=config.BASE_DIR, MODEL_DIR=trained_model_template,
               OUTPUTS_DIR=str(tmp_path / "out"), TF_CPP_MIN_LOG_LEVEL="3")
    r = subprocess.run([sys.executable, "-m", "src.evaluate", "--csv", synthetic_flows_csv],
                       cwd=config.BASE_DIR, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (tmp_path / "out" / "evaluation" / "csv_flows" / "evaluation_report.md").exists()


@pytest.mark.integration
@pytest.mark.slow
def test_evaluate_command_rebuilds_the_test_split(trained_model_template, tmp_path):
    root = os.path.dirname(trained_model_template)
    env = dict(os.environ, PYTHONPATH=config.BASE_DIR, MODEL_DIR=trained_model_template,
               DATA_DIR=os.path.join(root, "dataset"), OUTPUTS_DIR=str(tmp_path / "out"),
               TF_CPP_MIN_LOG_LEVEL="3", SPLIT_BLOCK_ROWS="400")
    r = subprocess.run([sys.executable, "-m", "src.evaluate"], cwd=config.BASE_DIR, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Test split (re-evaluated)" in r.stdout
    import json
    original = json.load(open(os.path.join(root, "outputs", "evaluation", "evaluation_report.json")))
    again = json.load(open(tmp_path / "out" / "evaluation" / "evaluation_report.json"))
    assert again["multiclass"]["rows"] == original["multiclass"]["rows"]
    assert again["multiclass"]["accuracy"] == pytest.approx(original["multiclass"]["accuracy"], abs=1e-6)


@pytest.mark.integration
def test_evaluate_command_without_model(tmp_path):
    env = dict(os.environ, PYTHONPATH=config.BASE_DIR, MODEL_DIR=str(tmp_path), TF_CPP_MIN_LOG_LEVEL="3")
    r = subprocess.run([sys.executable, "-m", "src.evaluate"], cwd=config.BASE_DIR, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 1 and "No trained model" in r.stdout
