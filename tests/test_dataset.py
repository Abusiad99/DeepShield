"""Unit tests for src/dataset.py: discovery, validation and loading (TEST-ONLY synthetic files)."""

import os

import numpy as np
import pytest

from src import config, dataset
from src.cleaning import DatasetNotFoundError
from synthetic_cicids import write_csv

pytestmark = pytest.mark.unit


def test_discovery_is_recursive_and_sorted(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    for p in ("z.csv", "a/x.csv", "a/b/y.CSV", "a/notes.txt"):
        (tmp_path / p).write_text("x")
    found = [os.path.relpath(p, tmp_path).replace(os.sep, "/") for p in dataset.discover_csv_files(str(tmp_path))]
    assert found == ["a/b/y.CSV", "a/x.csv", "z.csv"]


def test_missing_or_empty_folder_raises_with_instructions(tmp_path):
    with pytest.raises(DatasetNotFoundError) as exc:
        dataset.load_dataset(str(tmp_path / "nope"), progress=lambda *_: None)
    assert "MachineLearningCSV" in str(exc.value)
    with pytest.raises(DatasetNotFoundError):
        dataset.load_dataset(str(tmp_path), progress=lambda *_: None)


def test_validation_reports_each_bad_file(tmp_path):
    write_csv(tmp_path / "good.csv", 200, 1)
    (tmp_path / "no_label.csv").write_text("Flow Duration,Destination Port\n1,80\n")
    (tmp_path / "wrong_columns.csv").write_text("a,b,Label\n1,2,BENIGN\n")
    (tmp_path / "sample_flows.csv").write_text("Label\nBENIGN\n")
    (tmp_path / "binary.csv").write_bytes(bytes(range(256)) * 10)
    with pytest.raises(dataset.DatasetValidationError) as exc:
        dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    problems = exc.value.problems
    assert set(problems) == {"no_label.csv", "wrong_columns.csv", "sample_flows.csv", "binary.csv"}
    assert "Label" in problems["no_label.csv"][0]
    assert "missing required flow columns" in problems["wrong_columns.csv"][0]


def test_skip_invalid_trains_on_valid_files_only(tmp_path):
    write_csv(tmp_path / "good.csv", 300, 1)
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    data = dataset.load_dataset(str(tmp_path), skip_invalid=True, progress=lambda *_: None)
    assert [s.name for s in data.segments] == ["good.csv"]
    assert "bad.csv" in data.skipped


def test_loading_counts_removed_rows_and_keeps_order(tmp_path):
    df = write_csv(tmp_path / "Monday-WorkingHours.pcap_ISCX.csv", 500, 3)
    data = dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    rep = data.reports[0]
    assert rep.rows_read == 500
    assert rep.rows_nan_or_inf == 10          # 5 Infinity + 5 NaN injected by the generator
    assert rep.rows_kept == rep.rows_read - rep.rows_nan_or_inf - rep.rows_duplicate
    seg = data.segments[0]
    assert seg.X.dtype == np.float32 and seg.X.shape == (rep.rows_kept, len(data.feature_names))
    assert "Fwd Header Length.1" not in data.feature_names           # duplicated column excluded
    assert len(data.feature_names) == 77
    assert set(seg.labels) <= set(config.TARGET_CLASSES)
    assert "Web Attack" in set(seg.labels)                            # mangled separator mapped
    # order preserved: first kept row equals the first clean source row
    first_clean = df.replace([np.inf, -np.inf], np.nan).dropna().iloc[0]
    assert seg.X[0, data.feature_names.index("Flow Duration")] == pytest.approx(first_clean["Flow Duration"], rel=1e-6)


def test_exact_duplicates_are_removed(tmp_path):
    write_csv(tmp_path / "d.csv", 200, 4)
    lines = (tmp_path / "d.csv").read_text().splitlines()
    (tmp_path / "d.csv").write_text("\n".join(lines + lines[1:51]) + "\n")
    data = dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    assert data.reports[0].rows_duplicate >= 45   # (a copied row may itself contain NaN/Infinity)


def test_cp1252_file_with_late_non_utf8_byte(tmp_path):
    write_csv(tmp_path / "traffic_labelling.csv", 3000, 5, 0.6, encoding="cp1252")
    data = dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    assert data.reports[0].encoding == "cp1252"
    assert any(r.startswith("Web Attack") for r in data.segments[0].raw_labels)


def test_missing_official_files_are_reported(tmp_path):
    write_csv(tmp_path / "Monday-WorkingHours.pcap_ISCX.csv", 200, 1)
    data = dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    assert len(data.missing_official_files) == 7


def test_cap_rows_per_class_keeps_order(tmp_path):
    write_csv(tmp_path / "x.csv", 3000, 6, 0.5)
    data = dataset.load_dataset(str(tmp_path), progress=lambda *_: None)
    capped = dataset.cap_rows_per_class(data, 200, seed=0)
    counts = capped.class_counts()
    assert max(counts.values()) <= 300                 # approximately capped
    assert set(counts) == set(data.class_counts())     # no class removed
    durations = capped.segments[0].X[:, data.feature_names.index("Flow Duration")]
    orig = list(data.segments[0].X[:, data.feature_names.index("Flow Duration")])
    positions = [orig.index(v) for v in durations[:50]]
    assert positions == sorted(positions)
