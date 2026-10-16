"""Unit tests for src/scaling.py: FeaturePreprocessor (fit on train only, JSON round-trip)."""

import json

import numpy as np
import pytest

from src.scaling import FeaturePreprocessor

pytestmark = pytest.mark.unit


def _data(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.lognormal(3, 2, n), rng.normal(0, 1, n), np.zeros(n), rng.integers(0, 65535, n)])
    return X, ["bytes", "signed", "constant", "port"]


def test_constant_features_are_dropped_and_recorded():
    X, names = _data()
    p = FeaturePreprocessor().fit(X, names)
    assert p.features == ["bytes", "signed", "port"]
    assert p.dropped_constant == ["constant"]
    assert p.transform(X).shape == (len(X), 3)


def test_training_data_is_standardised():
    X, names = _data()
    Z = FeaturePreprocessor().fit(X, names).transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=0.05)
    assert np.allclose(Z.std(axis=0), 1, atol=0.05)


def test_statistics_come_from_training_rows_only():
    X, names = _data()
    p = FeaturePreprocessor().fit(X[:500], names)
    extreme = X[:5].copy()
    extreme[:, 0] = 1e12                      # far above the training range
    Z = p.transform(extreme)
    assert np.isclose(Z[:, 0], p.transform(np.array([[p.clip_high[0], 0, 0, 0]]))[0, 0]).all()
    assert p.out_of_range_fraction(extreme).min() > 0


def test_json_round_trip_is_exact(tmp_path):
    X, names = _data()
    p = FeaturePreprocessor().fit(X, names)
    path = tmp_path / "pre.json"
    p.save(str(path))
    q = FeaturePreprocessor.load(str(path))
    assert np.array_equal(p.transform(X), q.transform(X))
    assert json.loads(path.read_text())["format"] == "deepshield-preprocessing-v1"


def test_inconsistent_json_is_rejected():
    X, names = _data()
    d = FeaturePreprocessor().fit(X, names).to_dict()
    d["mean"] = d["mean"][:-1]
    with pytest.raises(ValueError):
        FeaturePreprocessor.from_dict(d)
    with pytest.raises(ValueError):
        FeaturePreprocessor.from_dict({**d, "format": "something-else"})


def test_wrong_number_of_input_columns_is_rejected():
    X, names = _data()
    p = FeaturePreprocessor().fit(X, names)
    with pytest.raises(ValueError):
        p.transform(X[:, :3])
