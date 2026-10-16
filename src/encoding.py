"""
encoding.py
-----------
Label mapping and column resolution.

1. map_single_label(): raw CIC-IDS-2017 label -> DeepShield target class.
2. resolve_feature_columns(): maps the columns of an uploaded CSV or a live
   flow record (CIC-IDS-2017, CICFlowMeter V4 or Python cicflowmeter
   naming, any case / spacing / order) onto the model's feature list.
3. prepare_inference_features(): builds the model input matrix in the
   EXACT feature order the model was trained with, and reports precisely
   which features were missing or imputed. Nothing is silently invented:
   if too few features are available the input is rejected.
"""

from __future__ import annotations

import difflib
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src import config, features
from src.cleaning import InsufficientDataError
from src.features import normalize_column_name  # re-exported for backward compatibility

logger = logging.getLogger(__name__)

__all__ = [
    "map_single_label", "map_labels", "resolve_feature_columns",
    "prepare_inference_features", "normalize_column_name", "FeatureValidationError",
    "InsufficientDataError",
]


class FeatureValidationError(ValueError):
    """Required feature columns are missing (carries the exact list)."""

    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__(f"Missing required feature column(s): {', '.join(self.missing)}")


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
def map_single_label(raw) -> str:
    """
    Maps one raw CIC-IDS-2017 label to a DeepShield target class. "Web
    Attack ..." labels are matched by prefix because the official CSVs
    store the separator as a mangled byte. Unknown labels -> "Other".
    """
    raw = str(raw).strip()
    if raw in config.LABEL_MAP:
        return config.LABEL_MAP[raw]
    if raw.startswith("Web Attack"):
        return "Web Attack"
    if raw.upper() == "BENIGN":
        return config.NORMAL_CLASS
    return config.DEFAULT_LABEL


def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of df with the Label column mapped to target classes."""
    df = df.copy()
    df[config.LABEL_COLUMN] = df[config.LABEL_COLUMN].astype(str).str.strip().map(map_single_label)
    return df


# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------
def resolve_feature_columns(columns, required: List[str], fuzzy: bool = True) -> Dict[str, str]:
    """
    Maps input column names to the `required` canonical feature names.

    Order of preference: exact canonical name -> known alias (CICFlowMeter
    V4 / Python cicflowmeter / normalised spelling) -> fuzzy name match
    (difflib, cutoff config.FUZZY_COLUMN_MATCH_CUTOFF) for what is left.

    Returns: {canonical_feature: original_column}. Duplicate columns that
    resolve to the same feature keep the first occurrence.
    """
    required_set = set(required)
    resolved: Dict[str, str] = {}
    unused = []
    for col in columns:
        name = str(col).strip()
        canon = name if name in required_set else features.canonical_name(name)
        if canon in required_set and canon not in resolved:
            resolved[canon] = col
        else:
            unused.append(col)

    if fuzzy:
        missing = [f for f in required if f not in resolved]
        pool = {col: normalize_column_name(col) for col in unused}
        for target in missing:
            if not pool:
                break
            best = difflib.get_close_matches(
                normalize_column_name(target), list(pool.values()), n=1,
                cutoff=config.FUZZY_COLUMN_MATCH_CUTOFF,
            )
            if best:
                orig = next(c for c, n in pool.items() if n == best[0])
                resolved[target] = orig
                del pool[orig]
                logger.info(f"Fuzzy-matched column '{orig}' -> feature '{target}'")
    return resolved


def _coerce_messy_numeric(series: pd.Series) -> pd.Series:
    """Numeric coercion tolerant of '1,000', '5%', ' 3 ', 'N/A', '-' etc."""
    if not pd.api.types.is_numeric_dtype(series):
        series = (
            series.astype(str).str.strip()
            .str.replace(",", "", regex=False)
            .str.replace("%", "", regex=False)
        )
        series = series.mask(series.str.lower().isin(["", "nan", "none", "null", "na", "n/a", "-"]))
    return pd.to_numeric(series, errors="coerce")


def prepare_inference_features(
    df: pd.DataFrame,
    feature_names: List[str],
    medians: Dict[str, float],
    min_coverage: Optional[float] = None,
):
    """
    Builds the model input (rows x features, float32, training order).

    Rejects the input (InsufficientDataError) when fewer than
    `min_coverage` (default config.MIN_FEATURE_COVERAGE) of the model's
    features can be found. Otherwise missing features and unparsable /
    Infinity / NaN cells are filled with the TRAINING MEDIAN and reported,
    so the caller can mark the result as degraded.

    Returns: (X, details) with details = {total_required_columns,
    matched_columns, missing_columns, fuzzy_matched_columns,
    imputed_cells, reliability}.
    """
    min_coverage = config.MIN_FEATURE_COVERAGE if min_coverage is None else min_coverage
    resolved = resolve_feature_columns(df.columns, feature_names)
    total = len(feature_names)
    matched = len(resolved)
    coverage = matched / total if total else 0.0
    missing = [f for f in feature_names if f not in resolved]

    if coverage < min_coverage:
        raise InsufficientDataError(
            f"Prediction is not possible: only {matched} of the model's {total} flow "
            f"features were found in this file (coverage {coverage:.0%}, at least "
            f"{min_coverage:.0%} required). Upload a CIC-IDS-2017 or CICFlowMeter flow "
            f"CSV. Missing features include: {', '.join(missing[:10])}"
            + (" ..." if len(missing) > 10 else "")
        )

    fuzzy = {}
    columns = {}
    for feat in feature_names:
        if feat in resolved:
            col = resolved[feat]
            if str(col).strip() != feat and features.canonical_name(col) != feat:
                fuzzy[feat] = str(col)
            series = df[col]
            if isinstance(series, pd.DataFrame):  # duplicated header
                series = series.iloc[:, 0]
            columns[feat] = _coerce_messy_numeric(series).to_numpy(dtype=np.float64)
        else:
            columns[feat] = np.full(len(df), np.nan)

    X = np.column_stack([columns[f] for f in feature_names]) if feature_names else np.empty((len(df), 0))
    X[~np.isfinite(X)] = np.nan
    present_mask = np.array([f in resolved for f in feature_names])
    imputed_cells = int(np.isnan(X[:, present_mask]).sum()) if present_mask.any() else 0
    med = np.array([medians.get(f, 0.0) for f in feature_names], dtype=np.float64)
    nan_r, nan_c = np.where(np.isnan(X))
    X[nan_r, nan_c] = med[nan_c]

    present_cells = int(present_mask.sum()) * len(X)
    imputed_fraction = imputed_cells / present_cells if present_cells else 0.0
    # A few unparsable / Infinity cells (normal in CICFlowMeter output) do not
    # degrade the whole result; missing features or >1 % imputed cells do.
    reliability = "full" if not missing and imputed_fraction <= 0.01 else "degraded"
    details = {
        "total_required_columns": total,
        "matched_columns": matched,
        "missing_columns": missing,
        "auto_filled_columns": missing,  # backward-compatible name
        "fuzzy_matched_columns": fuzzy,
        "imputed_cells": imputed_cells,
        "imputed_cell_fraction": round(imputed_fraction, 6),
        "reliability": reliability,
    }
    return X.astype(np.float32), details
