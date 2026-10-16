"""
Integration tests for src/artifacts.py: saving, distributing and loading
the trained model. Uses a tiny model trained on TEST-ONLY synthetic data.
"""

import json
import os
import shutil

import numpy as np
import pytest

from src import artifacts, config

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _rewrite_checksum(models_dir, name):
    path = os.path.join(models_dir, "model_manifest.json")
    m = json.load(open(path, encoding="utf-8"))
    m["files"][name]["sha256"] = artifacts.sha256_file(os.path.join(models_dir, name))
    json.dump(m, open(path, "w", encoding="utf-8"), indent=2)


def test_saved_artifact_set_is_complete_and_described(trained_models_dir):
    assert sorted(os.listdir(trained_models_dir)) == sorted(config.ARTIFACT_FILES)
    m = json.load(open(os.path.join(trained_models_dir, "model_manifest.json"), encoding="utf-8"))
    for key in ("model_version", "framework", "architecture", "classes", "label_map", "decision",
                "features", "training", "metrics", "files"):
        assert key in m, key
    assert m["classes"] == config.TARGET_CLASSES
    assert m["architecture"]["num_features"] == len(m["features"]["model_features"])
    assert 0.5 <= m["decision"]["attack_threshold"] < 1
    assert not any(os.path.isabs(str(f)) for f in m["training"]["data"]["files"])  # no local paths in Git


def test_load_verifies_and_predicts(trained_models_dir):
    b = artifacts.load_bundle(trained_models_dir)
    assert b.load_info["probe_max_abs_diff"] <= config.PROBE_TOLERANCE
    x = np.load(os.path.join(trained_models_dir, "consistency_probe.npz"))["inputs"]
    p = b.predict_windows(x)
    assert p.shape == (len(x), len(config.TARGET_CLASSES))
    assert np.allclose(p.sum(axis=1), 1, atol=1e-4)


def test_copy_to_another_location_gives_identical_predictions(trained_models_dir, tmp_path):
    """Simulates cloning the repository on another computer: same files -> same predictions."""
    other = tmp_path / "other-computer" / "models"
    shutil.copytree(trained_models_dir, other)
    a, b = artifacts.load_bundle(trained_models_dir), artifacts.load_bundle(str(other))
    x = np.load(os.path.join(trained_models_dir, "consistency_probe.npz"))["inputs"]
    assert np.allclose(a.predict_windows(x), b.predict_windows(x), atol=1e-6)


def test_no_model_at_all(tmp_path):
    with pytest.raises(artifacts.ModelNotTrainedError) as exc:
        artifacts.load_bundle(str(tmp_path))
    assert "python -m src.train" in exc.value.hint


def test_missing_file(trained_models_dir):
    os.remove(os.path.join(trained_models_dir, "preprocessing.json"))
    with pytest.raises(artifacts.MissingArtifactsError) as exc:
        artifacts.load_bundle(trained_models_dir)
    assert "preprocessing.json" in str(exc.value)


def test_corrupted_file_fails_checksum(trained_models_dir):
    path = os.path.join(trained_models_dir, "model.weights.h5")
    data = bytearray(open(path, "rb").read())
    data[len(data) // 2] ^= 0xFF
    open(path, "wb").write(bytes(data))
    with pytest.raises(artifacts.CorruptedArtifactError):
        artifacts.load_bundle(trained_models_dir)


def test_git_lfs_pointer_is_detected(trained_models_dir):
    with open(os.path.join(trained_models_dir, "model.keras"), "w") as fh:
        fh.write("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")
    with pytest.raises(artifacts.CorruptedArtifactError) as exc:
        artifacts.load_bundle(trained_models_dir)
    assert "git lfs pull" in exc.value.hint


def test_unsupported_manifest_schema(trained_models_dir):
    path = os.path.join(trained_models_dir, "model_manifest.json")
    m = json.load(open(path, encoding="utf-8"))
    m["schema_version"] = 1
    json.dump(m, open(path, "w", encoding="utf-8"))
    with pytest.raises(artifacts.IncompatibleArtifactError):
        artifacts.load_bundle(trained_models_dir)


def test_mismatched_preprocessing_is_caught_by_consistency_probe(trained_models_dir):
    """Files from different runs (valid checksums, different numbers) must not load."""
    path = os.path.join(trained_models_dir, "preprocessing.json")
    d = json.load(open(path, encoding="utf-8"))
    d["mean"] = [v + 0.5 for v in d["mean"]]
    json.dump(d, open(path, "w", encoding="utf-8"))
    _rewrite_checksum(trained_models_dir, "preprocessing.json")
    with pytest.raises(artifacts.InconsistentPredictionError):
        artifacts.load_bundle(trained_models_dir)


def test_feature_count_mismatch_is_incompatible(trained_models_dir):
    path = os.path.join(trained_models_dir, "preprocessing.json")
    d = json.load(open(path, encoding="utf-8"))
    for k in ("clip_low", "clip_high", "mean", "std"):
        d[k] = d[k][:-1]
    d["features"] = d["features"][:-1]
    json.dump(d, open(path, "w", encoding="utf-8"))
    _rewrite_checksum(trained_models_dir, "preprocessing.json")
    with pytest.raises(artifacts.IncompatibleArtifactError):
        artifacts.load_bundle(trained_models_dir)


def test_unreadable_keras_file_falls_back_to_weights_and_is_verified(trained_models_dir):
    """If model.keras can't be deserialised (e.g. Keras version change), the architecture is
    rebuilt from the manifest, model.weights.h5 is loaded, and the probe must still match."""
    path = os.path.join(trained_models_dir, "model.keras")
    open(path, "wb").write(b"not a keras archive")
    _rewrite_checksum(trained_models_dir, "model.keras")
    b = artifacts.load_bundle(trained_models_dir)
    assert b.load_info["loaded_from"].startswith("model.weights.h5")
    assert b.load_info["probe_max_abs_diff"] <= config.PROBE_TOLERANCE


def test_decision_rule_uses_calibrated_threshold():
    probs = np.array([[0.40, 0.50, 0.10], [0.95, 0.03, 0.02], [0.05, 0.15, 0.80]])
    cls, p_attack = artifacts.decide(probs, normal_idx=0, threshold=0.7)
    assert cls.tolist() == [0, 0, 2]          # 0.60 < 0.7 -> Normal even though class 1 is argmax
    assert np.allclose(p_attack, [0.6, 0.05, 0.95])
