"""
dataset.py
----------
Discovery, validation and memory-efficient loading of the REAL
CIC-IDS-2017 CSV files for training.

* Discovery: every *.csv under config.DATA_DIR, at any folder depth
  (e.g. datasets/CIC-IDS-2017/MachineLearningCVE/*.csv), sorted.
* Validation (before anything is loaded into memory): each file must be
  readable text, have a "Label" column and the core CIC-IDS-2017 flow
  columns, and not be a sample/synthetic file. Problems are collected and
  reported together, file by file, with what to do about them.
* Loading: one file at a time -> canonical column names -> numeric
  float32 features -> Inf/NaN rows removed (counted) -> exact duplicate
  rows removed (counted) -> raw + mapped labels kept. Files are kept as
  separate, ordered segments (one capture day each) so consecutive-flow
  windows never mix days.

No sample, synthetic or generated data is ever used here: if the real
dataset is missing, DatasetNotFoundError explains how to obtain it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src import config, features
from src.cleaning import DatasetNotFoundError, _detect_text_encoding, _detect_delimiter
from src.encoding import map_single_label

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """One or more CSV files in the dataset folder are not usable CIC-IDS-2017 data."""

    def __init__(self, problems: Dict[str, List[str]]):
        self.problems = problems
        lines = ["The dataset folder contains files that are not valid CIC-IDS-2017 CSVs:"]
        for path, issues in problems.items():
            lines.append(f"  - {path}")
            lines.extend(f"      * {issue}" for issue in issues)
        lines.append(
            "Fix or remove these files (or re-run with --skip-invalid to train on the "
            "valid files only). See datasets/CIC-IDS-2017/README.md."
        )
        super().__init__("\n".join(lines))


@dataclass
class FileReport:
    path: str
    rows_read: int = 0
    rows_nan_or_inf: int = 0
    rows_duplicate: int = 0
    rows_kept: int = 0
    encoding: str = ""
    raw_label_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class Segment:
    """One cleaned capture file, rows in original order."""
    name: str
    X: np.ndarray            # float32 (rows, n_features)
    labels: np.ndarray       # mapped target class names (object)
    raw_labels: np.ndarray   # original CIC-IDS-2017 labels (object)


@dataclass
class LoadedDataset:
    segments: List[Segment]
    feature_names: List[str]
    reports: List[FileReport]
    skipped: Dict[str, List[str]]
    missing_official_files: List[str]

    @property
    def total_rows(self) -> int:
        return int(sum(len(s.labels) for s in self.segments))

    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for seg in self.segments:
            values, n = np.unique(seg.labels, return_counts=True)
            for v, c in zip(values, n):
                counts[str(v)] = counts.get(str(v), 0) + int(c)
        return counts

    def raw_label_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for rep in self.reports:
            for k, v in rep.raw_label_counts.items():
                counts[k] = counts.get(k, 0) + v
        return counts


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------
def discover_csv_files(folder: Optional[str] = None) -> List[str]:
    """All *.csv files under `folder` (default config.DATA_DIR), recursively, sorted."""
    folder = folder or config.DATA_DIR
    if not os.path.isdir(folder):
        return []
    found = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(".csv"):
                found.append(os.path.join(root, name))
    return sorted(found)


def _read_header(path: str):
    with open(path, "rb") as fh:
        sample = fh.read(256 * 1024)
    if not sample.strip():
        raise ValueError("file is empty")
    if b"\x00" in sample:
        raise ValueError("file contains binary data, not CSV text")
    encoding = _detect_text_encoding(sample)
    text = sample.decode(encoding, errors="replace")
    sep = _detect_delimiter(text)
    header = pd.read_csv(path, sep=sep, encoding=encoding, nrows=5, low_memory=False)
    return header, encoding, sep


def _canonical_columns(columns) -> Dict[str, str]:
    """original column -> canonical name (first occurrence wins)."""
    mapping, seen = {}, set()
    for col in columns:
        name = str(col).strip()
        canon = name if name in features.CICIDS2017_FEATURES else features.canonical_name(name)
        if canon and canon not in seen:
            mapping[col] = canon
            seen.add(canon)
    return mapping


def validate_file(path: str) -> List[str]:
    """Returns a list of problems (empty list = file looks like CIC-IDS-2017 data)."""
    problems = []
    name = os.path.basename(path)
    if any(m in name.lower() for m in config.FORBIDDEN_FILENAME_MARKERS):
        return ["file name marks it as sample/synthetic/dummy data, not the real dataset"]
    try:
        header, _enc, _sep = _read_header(path)
    except Exception as exc:  # unreadable, empty, binary, not CSV
        return [f"cannot be read as CSV ({type(exc).__name__}: {exc})"]
    mapping = _canonical_columns(header.columns)
    present = set(mapping.values())
    if config.LABEL_COLUMN not in present:
        problems.append("no 'Label' column (the MachineLearningCSV / TrafficLabelling files have one)")
    missing_core = [c for c in features.CORE_FEATURES if c not in present]
    if missing_core:
        problems.append(f"missing required flow columns: {missing_core}")
    if len(header) == 0:
        problems.append("file has a header but no data rows")
    return problems


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _load_file(path: str, candidate: List[str]) -> tuple:
    header, encoding, sep = _read_header(path)
    mapping = _canonical_columns(header.columns)
    wanted = {orig: canon for orig, canon in mapping.items()
              if canon in candidate or canon == config.LABEL_COLUMN}
    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, usecols=list(wanted.keys()), low_memory=False)
    except UnicodeDecodeError:
        # Non-UTF-8 bytes can appear far into a file (e.g. the 0x96 separator of
        # "Web Attack - ..." labels in the TrafficLabelling CSVs): re-read as cp1252.
        encoding = "cp1252"
        df = pd.read_csv(path, sep=sep, encoding=encoding, usecols=list(wanted.keys()), low_memory=False)
    df = df.rename(columns=wanted)
    rep = FileReport(path=path, rows_read=len(df), encoding=encoding)

    present = [c for c in candidate if c in df.columns]
    num = df[present].apply(pd.to_numeric, errors="coerce")
    num = num.replace([np.inf, -np.inf], np.nan)
    labels_raw = df[config.LABEL_COLUMN].astype(str).str.strip()
    bad = num.isna().any(axis=1) | labels_raw.isin(["", "nan"])
    rep.rows_nan_or_inf = int(bad.sum())
    num, labels_raw = num[~bad], labels_raw[~bad]

    # Exact duplicates (same features AND same label), consecutive order kept.
    dup = pd.concat([num, labels_raw.rename("__label__")], axis=1).duplicated()
    rep.rows_duplicate = int(dup.sum())
    num, labels_raw = num[~dup], labels_raw[~dup]

    rep.rows_kept = len(num)
    rep.raw_label_counts = {str(k): int(v) for k, v in labels_raw.value_counts().items()}
    return num.astype(np.float32), labels_raw.to_numpy(dtype=object), rep


def load_dataset(folder: Optional[str] = None, skip_invalid: bool = False,
                 max_rows_per_class: Optional[int] = None, seed: int = None,
                 progress=print) -> LoadedDataset:
    """
    Validates and loads every CIC-IDS-2017 CSV under `folder`.

    Raises:
        DatasetNotFoundError: folder missing / no CSV files / no valid file.
        DatasetValidationError: invalid files present and skip_invalid=False.
    """
    folder = folder or config.DATA_DIR
    seed = config.RANDOM_STATE if seed is None else seed
    paths = discover_csv_files(folder)
    if not paths:
        from src.cleaning import _no_real_dataset_error
        raise _no_real_dataset_error(folder)

    progress(f"Dataset folder: {os.path.abspath(folder)}")
    progress(f"CSV files found (including sub-folders): {len(paths)}")

    problems = {}
    for p in paths:
        issues = validate_file(p)
        status = "OK " if not issues else "BAD"
        progress(f"  [{status}] {os.path.relpath(p, folder)}" + ("" if not issues else f"  -> {'; '.join(issues)}"))
        if issues:
            problems[os.path.relpath(p, folder)] = issues
    if problems and not skip_invalid:
        raise DatasetValidationError(problems)
    valid = [p for p in paths if os.path.relpath(p, folder) not in problems]
    if not valid:
        from src.cleaning import _no_real_dataset_error
        raise _no_real_dataset_error(folder)

    found_names = {os.path.basename(p) for p in valid}
    missing_official = [f for f in config.OFFICIAL_DATASET_FILENAMES if f not in found_names]
    if missing_official:
        progress(f"WARNING: {len(missing_official)} of the 8 official daily files were not found: {missing_official}")

    candidate = features.candidate_features(config.EXCLUDED_FEATURES)

    raw_segments, reports = [], []
    for p in valid:
        X_df, raw, rep = _load_file(p, candidate)
        reports.append(rep)
        raw_segments.append((p, X_df, raw))
        progress(
            f"  loaded {os.path.basename(p)}: {rep.rows_read:,} rows read, "
            f"{rep.rows_nan_or_inf:,} removed (NaN/Infinity), {rep.rows_duplicate:,} removed "
            f"(exact duplicates), {rep.rows_kept:,} kept"
        )

    # Features present in EVERY file, in canonical order.
    common = [c for c in candidate if all(c in x.columns for _, x, _ in raw_segments)]
    absent = [c for c in candidate if c not in common]
    if absent:
        progress(f"NOTE: {len(absent)} candidate feature(s) not present in every file and not used: {absent}")

    segments = []
    for p, X_df, raw in raw_segments:
        mapped = np.array([map_single_label(r) for r in raw], dtype=object)
        segments.append(Segment(name=os.path.relpath(p, folder), X=X_df[common].to_numpy(dtype=np.float32),
                                labels=mapped, raw_labels=raw))

    data = LoadedDataset(segments=segments, feature_names=common, reports=reports,
                         skipped=problems, missing_official_files=missing_official)
    if max_rows_per_class:
        data = cap_rows_per_class(data, int(max_rows_per_class), seed)
        progress(f"Rows capped at {max_rows_per_class:,} per class (--max-rows-per-class): {data.total_rows:,} rows remain")
    if data.total_rows == 0:
        raise DatasetNotFoundError("All rows were removed during cleaning; no usable data left.")
    return data


def cap_rows_per_class(data: LoadedDataset, max_rows: int, seed: int) -> LoadedDataset:
    """
    Keeps at most `max_rows` rows of each target class over the whole
    dataset (all rows of smaller classes are kept). Rows are dropped
    uniformly at random but each file keeps its original row ORDER, so
    consecutive-flow windows still follow capture order.
    """
    rng = np.random.default_rng(seed)
    counts = data.class_counts()
    keep_prob = {c: min(1.0, max_rows / n) for c, n in counts.items()}
    new_segments = []
    for seg in data.segments:
        probs = np.array([keep_prob[c] for c in seg.labels])
        keep = rng.random(len(probs)) < probs
        new_segments.append(Segment(seg.name, seg.X[keep], seg.labels[keep], seg.raw_labels[keep]))
    return LoadedDataset(new_segments, data.feature_names, data.reports, data.skipped,
                         data.missing_official_files)
