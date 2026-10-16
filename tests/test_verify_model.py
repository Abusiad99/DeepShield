"""`python -m src.verify_model` - the pre-publish / post-clone model check."""

from __future__ import annotations

import os

import pytest

from src import verify_model

pytestmark = pytest.mark.integration


def test_ready_model_passes_without_dataset(trained_models_dir, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "no-dataset-here"))
    assert verify_model.main(["--models-dir", trained_models_dir]) == 0
    out = capsys.readouterr().out
    assert "MODEL READY" in out
    assert "Test prediction:   OK" in out


def test_empty_models_dir_fails(tmp_path, capsys):
    empty = tmp_path / "models"
    empty.mkdir()
    assert verify_model.main(["--models-dir", str(empty)]) == 1
    assert "MODEL NOT USABLE (ModelNotTrainedError)" in capsys.readouterr().out


def test_line_ending_changed_json_fails(trained_models_dir, capsys):
    """What a Git line-ending conversion would do to a model file -> clear checksum failure."""
    path = os.path.join(trained_models_dir, "preprocessing.json")
    with open(path, "rb") as fh:
        data = fh.read()
    with open(path, "wb") as fh:
        fh.write(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert verify_model.main(["--models-dir", trained_models_dir]) == 1
    out = capsys.readouterr().out
    assert "CorruptedArtifactError" in out and "checksum" in out
