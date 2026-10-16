"""Unit tests for src/cleaning.py: upload parsing and cleaning helpers."""

import numpy as np
import pandas as pd
import pytest

from src import cleaning, config

pytestmark = pytest.mark.unit


def test_strip_column_names_removes_whitespace():
    df = pd.DataFrame({" Flow Duration ": [1], "Label": ["BENIGN"]})
    cleaned = cleaning.strip_column_names(df)
    assert "Flow Duration" in cleaned.columns
    assert " Flow Duration " not in cleaned.columns


def test_convert_features_to_numeric_coerces_junk_to_nan():
    df = pd.DataFrame({
        "Flow Duration": ["100", "not-a-number", "300"],
        "Label": ["BENIGN", "BENIGN", "BENIGN"],
    })
    converted = cleaning.convert_features_to_numeric(df)
    assert pd.isna(converted["Flow Duration"].iloc[1])
    assert converted["Flow Duration"].iloc[0] == 100


def test_replace_inf_with_nan():
    df = pd.DataFrame({"Flow Bytes/s": [1.0, np.inf, -np.inf, 2.0]})
    result = cleaning.replace_inf_with_nan(df)
    assert result["Flow Bytes/s"].isna().sum() == 2


def test_drop_missing_removes_nan_rows():
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": [1, 2, np.nan]})
    result = cleaning.drop_missing(df)
    assert len(result) == 1


def test_drop_duplicates_removes_exact_dupes():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    result = cleaning.drop_duplicates(df)
    assert len(result) == 2


def test_validate_not_empty_raises_on_empty_dataframe():
    with pytest.raises(Exception):
        cleaning.validate_not_empty(pd.DataFrame())


def test_validate_not_empty_passes_on_nonempty_dataframe():
    cleaning.validate_not_empty(pd.DataFrame({"a": [1]}))  # should not raise


def test_clean_dataframe_end_to_end(sample_raw_dataframe):
    cleaned = cleaning.clean_dataframe(sample_raw_dataframe)
    assert "Flow Duration" in cleaned.columns  # whitespace stripped
    assert not cleaned.isna().any().any()
    assert config.LABEL_COLUMN in cleaned.columns


def test_clean_pipeline_single_file(sample_csv_path):
    cleaned = cleaning.clean_pipeline_single_file(sample_csv_path)
    assert len(cleaned) > 0
    assert config.LABEL_COLUMN in cleaned.columns


# ---------------------------------------------------------------------------
# load_and_prepare_for_inference(): delimiter / encoding / bad-file handling
# ---------------------------------------------------------------------------
_HEADER = ["Flow Duration", "Total Fwd Packets", "Destination Port", "Label"]
_ROWS = [["100", "3", "80", "BENIGN"], ["200", "5", "443", "BENIGN – test"]]


def _write_delimited(path, sep, encoding="utf-8"):
    lines = [sep.join(_HEADER)] + [sep.join(r) for r in _ROWS]
    path.write_bytes(("\n".join(lines) + "\n").encode(encoding))
    return str(path)


@pytest.mark.parametrize(
    "sep,encoding",
    [
        (",", "utf-8"),
        (";", "utf-8"),        # Excel export in many locales
        ("\t", "utf-8"),       # tab-separated
        ("|", "utf-8"),
        (",", "utf-8-sig"),    # UTF-8 with BOM (Excel "CSV UTF-8")
        (";", "cp1252"),       # Windows-1252 encoded file
    ],
)
def test_inference_loader_detects_delimiter_and_encoding(tmp_path, sep, encoding):
    path = _write_delimited(tmp_path / "upload.csv", sep, encoding)
    df = cleaning.load_and_prepare_for_inference(path)
    assert list(df.columns) == _HEADER
    assert len(df) == 2
    assert df["Destination Port"].tolist() == [80, 443]


def test_inference_loader_rejects_zero_byte_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(cleaning.InsufficientDataError):
        cleaning.load_and_prepare_for_inference(str(path))


def test_inference_loader_rejects_header_only_file(tmp_path):
    path = tmp_path / "header_only.csv"
    path.write_text(",".join(_HEADER) + "\n")
    with pytest.raises(cleaning.InsufficientDataError):
        cleaning.load_and_prepare_for_inference(str(path))


def test_inference_loader_rejects_binary_file(tmp_path):
    path = tmp_path / "image.csv"
    path.write_bytes(bytes(range(256)) * 20)
    with pytest.raises(cleaning.InsufficientDataError):
        cleaning.load_and_prepare_for_inference(str(path))


def test_inference_loader_single_column_file(tmp_path):
    path = tmp_path / "one_column.csv"
    path.write_text("Flow Duration\n1\n2\n")
    df = cleaning.load_and_prepare_for_inference(str(path))
    assert list(df.columns) == ["Flow Duration"]


def test_inference_loader_handles_non_utf8_byte_beyond_sniffed_sample(tmp_path):
    """A cp1252 byte far into the file (like 'Web Attack \x96 XSS' rows) must not crash parsing."""
    path = tmp_path / "late_cp1252.csv"
    rows = ["Flow Duration,Label"] + [f"{i},BENIGN" for i in range(20000)] + ["5,Web Attack \u2013 XSS"]
    path.write_bytes(("\n".join(rows) + "\n").encode("cp1252"))
    df = cleaning.load_and_prepare_for_inference(str(path))
    assert len(df) == 20001
    assert df["Label"].iloc[-1].startswith("Web Attack")
