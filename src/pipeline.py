"""
pipeline.py
-----------
Data preparation shared by training, evaluation, uploads and live
monitoring, so all of them use the SAME features, order and transforms.

Training:
    load + validate real CSVs (src/dataset.py)
    -> leakage-resistant block split per capture file (src/splitting.py)
    -> fit preprocessing on TRAIN rows only (src/scaling.py)
    -> windows of consecutive flows inside each block (src/sequence_builder.py)

Inference (uploaded CSV, live flows):
    parse -> map column names to the model's features (src/encoding.py)
    -> coverage check (no invented features) -> saved preprocessing
    -> one window per row -> model -> calibrated per-flow decision
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src import config, dataset, splitting
from src.cleaning import InsufficientDataError, load_and_prepare_for_inference
from src.encoding import map_single_label, prepare_inference_features, resolve_feature_columns
from src.scaling import FeaturePreprocessor
from src.sequence_builder import WindowedSplit, build_inference_windows

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def load_training_data(data_dir=None, skip_invalid=False, max_rows_per_class=None, seed=None,
                       progress=print) -> dataset.LoadedDataset:
    return dataset.load_dataset(data_dir, skip_invalid=skip_invalid,
                                max_rows_per_class=max_rows_per_class, seed=seed, progress=progress)


@dataclass
class PreparedData:
    train: WindowedSplit
    val: WindowedSplit
    test: WindowedSplit
    preprocessor: FeaturePreprocessor
    classes: List[str]
    split: Dict[str, list]
    split_summary: Dict[str, Dict[str, int]]
    test_unseen_mask: np.ndarray
    raw_test_windows_sample: np.ndarray


def prepare_training_data(data: dataset.LoadedDataset, seed: int = None, progress=print) -> PreparedData:
    seed = config.RANDOM_STATE if seed is None else seed
    classes = list(config.TARGET_CLASSES)
    seg_y = [np.array([classes.index(c) for c in s.labels], dtype=np.int64) for s in data.segments]

    split = splitting.split_dataset([len(s.labels) for s in data.segments],
                                    [s.labels for s in data.segments], seed=seed)

    summary = {}
    for name, blocks in split.items():
        counts = {}
        for b in blocks:
            vals, n = np.unique(data.segments[b.segment].labels[b.start:b.end], return_counts=True)
            for v, c in zip(vals, n):
                counts[str(v)] = counts.get(str(v), 0) + int(c)
        summary[name] = counts
        progress(f"  {name:5s}: {sum(counts.values()):>10,} rows in {len(blocks):,} blocks  {counts}")
    for cls in classes:
        present = [s for s in splitting.SPLITS if summary[s].get(cls, 0) > 0]
        if 0 < len(present) < 3:
            progress(f"  WARNING: class '{cls}' only appears in {present} (too few blocks to spread it).")

    # Fit preprocessing on TRAINING rows only.
    train_rows = np.concatenate([data.segments[b.segment].X[b.start:b.end] for b in split["train"]])
    pre = FeaturePreprocessor().fit(train_rows, data.feature_names, seed=seed)
    progress(f"Preprocessing fitted on {len(train_rows):,} training rows: "
             f"{len(pre.features)} features used, {len(pre.dropped_constant)} constant feature(s) dropped")

    # Leakage check: test rows whose exact feature vector occurs in training.
    train_hash = set(pd.util.hash_pandas_object(pd.DataFrame(train_rows), index=False).to_numpy())
    del train_rows
    test_rows = [data.segments[b.segment].X[b.start:b.end] for b in split["test"]]
    test_hash = (pd.util.hash_pandas_object(pd.DataFrame(np.concatenate(test_rows)), index=False).to_numpy()
                 if test_rows else np.empty(0, np.uint64))
    unseen = ~np.isin(test_hash, np.fromiter(train_hash, dtype=np.uint64, count=len(train_hash)))
    progress(f"Leakage check: {(~unseen).mean() * 100 if len(unseen) else 0:.1f} % of test rows have a feature "
             f"vector identical to a training row (reported separately in the evaluation).")

    seg_Z = [pre.transform(s.X) for s in data.segments]
    seg_raw = [s.raw_labels for s in data.segments]
    train = WindowedSplit(seg_Z, seg_y, split["train"], config.TIMESTEPS)
    val = WindowedSplit(seg_Z, seg_y, split["val"], config.TIMESTEPS, seg_raw)
    test = WindowedSplit(seg_Z, seg_y, split["test"], config.TIMESTEPS, seg_raw)
    del seg_Z

    raw_test = WindowedSplit([s.X for s in data.segments], seg_y, split["test"][:3], config.TIMESTEPS)
    sample = raw_test.windows(np.arange(min(len(raw_test), 4096))) if len(raw_test) else np.empty(0)

    return PreparedData(train, val, test, pre, classes, split, summary, unseen, sample)


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def frame_to_model_input(df: pd.DataFrame, bundle, min_coverage: Optional[float] = None):
    """DataFrame of flows -> (raw feature matrix in the model's feature order, details)."""
    X, details = prepare_inference_features(df, bundle.feature_names, bundle.preprocessor.median,
                                            min_coverage)
    drift = bundle.preprocessor.out_of_range_fraction(X)
    details["out_of_range_fraction"] = round(float(drift.mean()), 4) if len(drift) else 0.0
    details["drift_warning"] = bool(len(drift) and drift.mean() > config.DRIFT_WARNING_FRACTION)
    return X, details


def predict_frame(df: pd.DataFrame, bundle, min_coverage: Optional[float] = None) -> dict:
    X, details = frame_to_model_input(df, bundle, min_coverage)
    if len(X) == 0:
        raise InsufficientDataError("The file has no rows to analyze.")
    windows = build_inference_windows(X, bundle.timesteps)
    probs = bundle.predict_windows(windows)
    labels = raw = None
    resolved = resolve_feature_columns(df.columns, [config.LABEL_COLUMN], fuzzy=False)
    if config.LABEL_COLUMN in resolved:
        raw = df[resolved[config.LABEL_COLUMN]].astype(str).str.strip().to_numpy(dtype=object)
        labels = np.array([map_single_label(r) for r in raw], dtype=object)
    details["rows_used"] = int(len(X))
    return {"probs": probs, "details": details, "labels": labels, "raw_labels": raw}


def run_inference(csv_path: str, bundle, min_coverage: Optional[float] = None) -> dict:
    """Uploaded CSV path -> per-flow probabilities + compatibility details (+ labels if present)."""
    df = load_and_prepare_for_inference(csv_path)
    return predict_frame(df, bundle, min_coverage)
