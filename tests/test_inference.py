"""
Integration tests for src/predict.py + src/pipeline.py inference, using a
tiny model trained on TEST-ONLY synthetic data (no accuracy is implied).
"""

import os

import numpy as np
import pandas as pd
import pytest

from src import config, predict
from src.artifacts import ModelNotTrainedError
from src.cleaning import InsufficientDataError

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_without_trained_model_predictions_are_refused(synthetic_flows_csv):
    predict.reset_cached_artifacts()
    with pytest.raises(ModelNotTrainedError):
        predict.predict_from_csv(synthetic_flows_csv)
    status = predict.model_status()
    assert status["state"] == "not_trained" and "python -m src.train" in status["hint"]


def test_every_row_is_scored_and_summarised(trained_models_dir, synthetic_flows_csv):
    r = predict.predict_from_csv(synthetic_flows_csv)
    s = r["window_summary"]
    assert s["windows_analyzed"] == 300          # every row, including the 10 with NaN/Infinity cells
    assert r["csv_compatibility"]["imputed_cells"] == 10   # ... whose bad cells are imputed and reported
    assert r["reliability"] == "full"                       # 10 of 23,100 values: not degraded
    assert any("Infinity" in w for w in r["warnings"])
    assert sum(s["class_counts"].values()) == s["windows_analyzed"]
    assert r["predicted_class"] in config.TARGET_CLASSES
    assert 0 <= r["risk_score"] <= 100
    assert r["model"]["version"] and r["csv_compatibility"]["matched_columns"] == 77


def test_labelled_files_get_a_ground_truth_comparison(trained_models_dir, synthetic_flows_csv):
    r = predict.predict_from_csv(synthetic_flows_csv)
    ev = r["labelled_evaluation"]
    assert ev["rows"] == r["window_summary"]["windows_analyzed"]
    assert 0 <= ev["accuracy"] <= 1


def test_rows_before_the_last_window_affect_the_result(trained_models_dir, tmp_path, synthetic_flows_csv):
    df = pd.read_csv(synthetic_flows_csv)
    tail = df.tail(20)
    tail.to_csv(tmp_path / "tail.csv", index=False)
    pd.concat([df.head(200), tail]).to_csv(tmp_path / "long.csv", index=False)
    a = predict.predict_from_csv(str(tmp_path / "tail.csv"))
    b = predict.predict_from_csv(str(tmp_path / "long.csv"))
    assert a["window_summary"]["windows_analyzed"] == 20
    assert b["window_summary"]["windows_analyzed"] == 220
    assert a["probabilities"] != b["probabilities"]


def test_bundled_13_column_files_are_rejected_not_padded(trained_models_dir):
    path = os.path.join(config.BASE_DIR, "test_files", "test_01_normal_traffic.csv")
    with pytest.raises(InsufficientDataError) as exc:
        predict.predict_from_csv(path)
    assert "of the model's 77 flow features" in str(exc.value)


def test_partially_missing_features_give_degraded_result(trained_models_dir, tmp_path, synthetic_flows_csv):
    df = pd.read_csv(synthetic_flows_csv)
    df = df.drop(columns=[c for c in df.columns if "Idle" in c])  # 4 of 77 missing (coverage 95 %)
    df.to_csv(tmp_path / "partial.csv", index=False)
    r = predict.predict_from_csv(str(tmp_path / "partial.csv"))
    assert r["reliability"] == "degraded"
    assert len(r["csv_compatibility"]["missing_columns"]) == 4
    assert any("features are missing" in w for w in r["warnings"])


def test_cicflowmeter_v4_headers_are_accepted(trained_models_dir, tmp_path, synthetic_flows_csv):
    from src import features

    df = pd.read_csv(synthetic_flows_csv)
    v4 = {canon: alias for alias, canon in features._CICFLOWMETER_NAMES.items()}
    df = df.rename(columns=lambda c: v4.get(c.strip(), c))
    assert "Tot Fwd Pkts" in df.columns
    df.to_csv(tmp_path / "v4.csv", index=False)
    r = predict.predict_from_csv(str(tmp_path / "v4.csv"))
    assert r["csv_compatibility"]["missing_columns"] == []
    assert r["csv_compatibility"]["matched_columns"] == 77


def test_model_is_picked_up_after_training_without_restart(tmp_path, monkeypatch, trained_model_template,
                                                          synthetic_flows_csv):
    import shutil

    target = tmp_path / "models"
    target.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", str(target))
    predict.reset_cached_artifacts()
    assert predict.model_status()["state"] == "not_trained"
    for name in os.listdir(trained_model_template):          # "training finished" while app runs
        shutil.copy(os.path.join(trained_model_template, name), target / name)
    assert predict.model_status()["state"] == "ready"
    assert predict.predict_from_csv(synthetic_flows_csv)["predicted_class"] in config.TARGET_CLASSES
    predict.reset_cached_artifacts()


def test_risk_score_uses_most_suspicious_flows():
    assert predict.compute_risk_score(np.array([0.01] * 95 + [0.9] * 5)) == 90.0
    assert predict.compute_risk_score(np.array([0.3])) == 30.0
