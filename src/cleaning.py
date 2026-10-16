"""
cleaning.py
-----------
CSV parsing and cleaning helpers.

* load_and_prepare_for_inference(): reads ONE uploaded CSV with
  automatic delimiter / text-encoding detection and turns every failure
  into InsufficientDataError (a clear 400 message in the web app).
* Generic cleaning helpers (whitespace in headers, Infinity/NaN,
  non-numeric junk, duplicates).
* DatasetNotFoundError and its instructions, raised by the training
  loader (src/dataset.py) when the real CIC-IDS-2017 files are missing.
"""

import logging
import os

import numpy as np
import pandas as pd

from src import config, features

logger = logging.getLogger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """
    Raised whenever DATA_DIR does not contain a usable, real CIC-IDS-2017
    dataset — missing folder, no CSVs, or every CSV present failed
    validation (empty / corrupted / no Label column / too small /
    flagged as sample-synthetic data).
    """
    pass


class InsufficientDataError(ValueError):
    """
    Raised at PREDICTION time (never during training) when an uploaded CSV
    cannot be parsed at all, or is technically parseable but contains
    "almost no usable information" — e.g. almost none of the required
    feature columns can be matched even after fuzzy name-matching.

    This is always caught by app.py and turned into a clear, user-facing
    message. It is deliberately a ValueError subclass so any caller that
    already handles ValueError degrades gracefully even before an
    explicit except-clause for this exact type is added.
    """
    pass


def _no_real_dataset_error(folder: str) -> DatasetNotFoundError:
    message = (
        "\n"
        "============================================================\n"
        "  NO REAL CIC-IDS-2017 DATA FOUND\n"
        "============================================================\n"
        f"  Expected location: {os.path.abspath(folder)}\n"
        "\n"
        "  DeepShield trains ONLY on the real CIC-IDS-2017 dataset\n"
        "  (MachineLearningCSV). It never uses sample or synthetic data.\n"
        "\n"
        "  How to fix this:\n"
        f"    1. Download MachineLearningCSV.zip from\n"
        f"       {config.DATASET_OFFICIAL_PAGE}\n"
        f"       (direct link: {config.DATASET_DOWNLOAD_URL})\n"
        "    2. Extract it and copy the 8 .csv files (or the whole\n"
        "       MachineLearningCVE folder) into:\n"
        f"       {os.path.abspath(folder)}\n"
        "       Sub-folders are fine; nothing has to be merged or renamed.\n"
        "    3. Run:  python -m src.train\n"
        "\n"
        "  Or run  python download_dataset.py  (needs internet access).\n"
        "  Details: datasets/CIC-IDS-2017/README.md\n"
        "============================================================\n"
    )
    return DatasetNotFoundError(message)


def load_raw_csv(path: str) -> pd.DataFrame:
    """Loads a single CSV file (used for one uploaded file at inference time)."""
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Loaded {path} with shape {df.shape}")
    return df


def load_and_prepare_for_inference(path: str) -> pd.DataFrame:
    """
    Loads ONE uploaded CSV for prediction with maximum tolerance for a
    messy/unexpected file, per the "accept ANY CSV" requirement.

    Unlike load_raw_csv(), this never lets a raw pandas exception (parser
    errors, encoding errors, a genuinely empty file, ...) escape to the
    caller — every failure mode is translated into InsufficientDataError
    with a clear, user-friendly bilingual message, which app.py catches
    and returns as a normal 400 response instead of crashing.

    Deliberately does very little else here: it only loads the file and
    strips whitespace from column names. Numeric coercion, missing-value
    handling, and column matching/defaulting are all deferred to
    src/encoding.py, which operates ONLY on the columns the model
    actually needs — so garbage or NaNs in unrelated/extra columns can
    never affect a prediction or drop otherwise-usable rows.

    Delimiter and text encoding are detected explicitly (see
    _detect_text_encoding / _detect_delimiter): pandas' own `sep=None`
    sniffing silently fell back to a single column for semicolon- and
    tab-separated files (e.g. CSVs saved by Excel in many locales), and
    Windows-1252 encoded files were rejected outright.
    """
    try:
        with open(path, "rb") as fh:
            sample = fh.read(_SNIFF_BYTES)
    except OSError as e:
        raise InsufficientDataError(f"Could not read the uploaded file ({type(e).__name__}).")

    if not sample.strip():
        raise InsufficientDataError("The file is empty and contains no usable data.")
    if b"\x00" in sample:
        raise InsufficientDataError(
            "The file does not look like a text CSV file (it contains binary data). "
            "Please upload a comma-, semicolon- or tab-separated text file."
        )

    encoding = _detect_text_encoding(sample)
    sep = _detect_delimiter(sample.decode(encoding, errors="replace"))

    try:
        try:
            df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
        except UnicodeDecodeError:
            # a non-UTF-8 byte beyond the inspected sample -> Windows-1252
            encoding = "cp1252"
            df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
    except pd.errors.EmptyDataError:
        raise InsufficientDataError("The file is empty and contains no usable data.")
    except (pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as e:
        raise InsufficientDataError(
            f"Could not parse the file as valid CSV ({type(e).__name__}). "
            "Please make sure it is a well-formed CSV file."
        )

    if df is None or df.shape[0] == 0 or df.shape[1] == 0:
        raise InsufficientDataError(
            "The file has no columns or rows to analyze."
        )

    df = strip_column_names(df)
    logger.info(
        f"Loaded '{os.path.basename(path)}' for inference with shape {df.shape} "
        f"(delimiter={sep!r}, encoding={encoding})"
    )
    return df


# How much of an uploaded file is inspected to detect encoding/delimiter.
_SNIFF_BYTES = 64 * 1024
_CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]


def _detect_text_encoding(sample: bytes) -> str:
    """UTF-8 (with or without BOM) if the sample decodes cleanly, else Windows-1252/Latin-1."""
    try:
        sample.decode("utf-8")
        return "utf-8-sig"
    except UnicodeDecodeError as e:
        # A multi-byte UTF-8 character may simply be cut off at the end of
        # the sample; only fall back if the error is not at the very end.
        if e.start >= len(sample) - 4:
            return "utf-8-sig"
    try:
        sample.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"  # decodes any byte sequence


def _detect_delimiter(text: str) -> str:
    """
    Picks the field delimiter for an uploaded file. Tries csv.Sniffer on
    the first lines (restricted to common delimiters); if that is
    inconclusive, uses whichever candidate occurs most often in the
    header line. Defaults to a comma.
    """
    import csv

    lines = [ln for ln in text.splitlines() if ln.strip()][:20]
    if not lines:
        return ","
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters="".join(_CANDIDATE_DELIMITERS))
        if dialect.delimiter in _CANDIDATE_DELIMITERS:
            return dialect.delimiter
    except csv.Error:
        pass
    header = lines[0]
    counts = {d: header.count(d) for d in _CANDIDATE_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def strip_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Removes leading/trailing whitespace from all column names."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def convert_features_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forces every configured numeric feature column to a numeric dtype.
    Any stray non-numeric value (corrupted cell, stray text) becomes NaN,
    which drop_missing() then removes — this is what guarantees the model
    only ever sees real numeric data.
    """
    df = df.copy()
    for col in features.CICIDS2017_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def replace_inf_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Converts +/- Infinity to NaN so a single missing-value strategy handles both."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Drops any row containing at least one NaN value."""
    before = len(df)
    df = df.dropna()
    dropped = before - len(df)
    if before > 0:
        logger.info(f"Dropped {dropped} rows containing NaN/Inf ({dropped / before:.2%})")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Removes exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"Dropped {before - len(df)} duplicate rows")
    return df


def validate_not_empty(df: pd.DataFrame) -> None:
    """
    Raises ValueError if the DataFrame is empty. This is what produces the
    "Empty CSV" / "Invalid data" errors in the V&V test suite and the
    Flask /predict route's error response.
    """
    if df is None or df.empty:
        raise ValueError("Dataset contains no valid rows after cleaning.")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Runs the full cleaning sequence on an already-loaded DataFrame."""
    df = strip_column_names(df)
    df = convert_features_to_numeric(df)
    df = replace_inf_with_nan(df)
    df = drop_missing(df)
    df = drop_duplicates(df)
    validate_not_empty(df)
    return df


def clean_pipeline_single_file(path: str) -> pd.DataFrame:
    """Loads and cleans one CSV file (used at inference time)."""
    df = load_raw_csv(path)
    return clean_dataframe(df)
