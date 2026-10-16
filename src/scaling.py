"""
scaling.py
----------
Feature preprocessing for the LSTM, fitted on the TRAINING split only and
saved as plain JSON (models/preprocessing.json) -- no pickles, so it loads
identically on any computer and any scikit-learn version.

Transform applied to every feature value x (same at training and at
inference time):

    1. clip x to [q_low, q_high]   (training quantiles, default 0.1 % / 99.9 %)
       -> CICFlowMeter produces a few huge/negative rate values (division by
          near-zero durations) that would otherwise dominate the scale.
    2. signed log:  sign(x) * log1p(|x|)
       -> flow features are extremely heavy-tailed (bytes/s range over ~9
          orders of magnitude); the log keeps small and large flows apart.
    3. standardise: (x - mean) / std  (statistics of the transformed
       training data; std = 0 -> 1)

Features that are constant in the training split carry no information
and are dropped (recorded in the JSON, so inference drops them too).
Missing values at inference time are filled with the training median.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

import numpy as np

from src import config

logger = logging.getLogger(__name__)

PREPROCESSING_FORMAT = "deepshield-preprocessing-v1"


class FeaturePreprocessor:
    def __init__(self):
        self.input_features: List[str] = []   # raw feature order expected as input
        self.features: List[str] = []         # features kept (model input order)
        self.dropped_constant: List[str] = []
        self.median: Dict[str, float] = {}
        self.clip_low: Optional[np.ndarray] = None
        self.clip_high: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.lower_quantile = config.CLIP_LOWER_QUANTILE
        self.upper_quantile = config.CLIP_UPPER_QUANTILE

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, feature_names: List[str], max_rows: int = 1_000_000,
            seed: int = 0) -> "FeaturePreprocessor":
        """Fits on TRAINING rows only (X: rows x len(feature_names))."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(feature_names):
            raise ValueError("X must be 2-D with one column per feature name")
        if len(X) == 0:
            raise ValueError("Cannot fit preprocessing on zero rows")
        sample = X
        if len(X) > max_rows:  # quantiles on a large random sample keep memory bounded
            rng = np.random.default_rng(seed)
            sample = X[rng.choice(len(X), size=max_rows, replace=False)]

        constant = np.nanmax(sample, axis=0) == np.nanmin(sample, axis=0)
        keep = ~constant
        self.input_features = list(feature_names)
        self.features = [f for f, k in zip(feature_names, keep) if k]
        self.dropped_constant = [f for f, k in zip(feature_names, keep) if not k]
        if not self.features:
            raise ValueError("Every feature is constant in the training data")

        med = np.nanmedian(sample, axis=0)
        self.median = {f: float(m) for f, m in zip(feature_names, med)}
        s = sample[:, keep]
        self.clip_low = np.nanquantile(s, self.lower_quantile, axis=0)
        self.clip_high = np.nanquantile(s, self.upper_quantile, axis=0)
        t = self._log(np.clip(s, self.clip_low, self.clip_high))
        self.mean = t.mean(axis=0)
        std = t.std(axis=0)
        std[std < 1e-12] = 1.0
        self.std = std
        if self.dropped_constant:
            logger.info(f"Dropped {len(self.dropped_constant)} constant feature(s): {self.dropped_constant}")
        return self

    @staticmethod
    def _log(x):
        return np.sign(x) * np.log1p(np.abs(x))

    # ------------------------------------------------------------------
    def select(self, X: np.ndarray) -> np.ndarray:
        """Drops the constant columns from a raw matrix in input_features order."""
        idx = [self.input_features.index(f) for f in self.features]
        return np.asarray(X)[:, idx]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Raw matrix (rows x input_features) -> model input (rows x features), float32."""
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(self.input_features):
            raise ValueError(
                f"Expected {len(self.input_features)} input features, got {X.shape[1]}"
            )
        Z = self.select(X)
        Z = np.clip(Z, self.clip_low, self.clip_high)
        Z = (self._log(Z) - self.mean) / self.std
        return Z.astype(np.float32)

    def out_of_range_fraction(self, X: np.ndarray) -> np.ndarray:
        """Per-row fraction of values outside the training [clip_low, clip_high] range."""
        self._check_fitted()
        Z = self.select(np.asarray(X, dtype=np.float64))
        outside = (Z < self.clip_low) | (Z > self.clip_high)
        return outside.mean(axis=1)

    def _check_fitted(self):
        if self.mean is None:
            raise RuntimeError("FeaturePreprocessor is not fitted")

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        self._check_fitted()
        return {
            "format": PREPROCESSING_FORMAT,
            "input_features": self.input_features,
            "features": self.features,
            "dropped_constant_features": self.dropped_constant,
            "median": self.median,
            "clip_quantiles": [self.lower_quantile, self.upper_quantile],
            "clip_low": [float(v) for v in self.clip_low],
            "clip_high": [float(v) for v in self.clip_high],
            "transform": "clip -> sign(x)*log1p(|x|) -> standardise",
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeaturePreprocessor":
        if data.get("format") != PREPROCESSING_FORMAT:
            raise ValueError(f"Unsupported preprocessing format: {data.get('format')!r}")
        p = cls()
        p.input_features = list(data["input_features"])
        p.features = list(data["features"])
        p.dropped_constant = list(data.get("dropped_constant_features", []))
        p.median = {k: float(v) for k, v in data["median"].items()}
        p.lower_quantile, p.upper_quantile = data["clip_quantiles"]
        p.clip_low = np.array(data["clip_low"], dtype=np.float64)
        p.clip_high = np.array(data["clip_high"], dtype=np.float64)
        p.mean = np.array(data["mean"], dtype=np.float64)
        p.std = np.array(data["std"], dtype=np.float64)
        n = len(p.features)
        if not (len(p.clip_low) == len(p.clip_high) == len(p.mean) == len(p.std) == n):
            raise ValueError("Preprocessing file is inconsistent (array lengths differ)")
        missing = [f for f in p.features if f not in p.input_features]
        if missing:
            raise ValueError(f"Preprocessing file is inconsistent: {missing} not in input_features")
        return p

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "FeaturePreprocessor":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))
