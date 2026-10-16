"""Unit tests for src/sequence_builder.py."""

import numpy as np
import pytest

from src import sequence_builder

pytestmark = pytest.mark.unit


def _naive_build_sequences(X, y, timesteps, stride):
    """The original list-append implementation, used as the reference."""
    xs, ys = [], []
    for start in range(0, len(X) - timesteps + 1, stride):
        xs.append(X[start:start + timesteps])
        ys.append(y[start + timesteps - 1])
    return np.array(xs), np.array(ys)


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_build_sequences_matches_reference_implementation(stride):
    rng = np.random.default_rng(0)
    X = rng.random((57, 13))
    y = np.eye(6)[rng.integers(0, 6, 57)]

    X_seq, y_seq = sequence_builder.build_sequences(X, y, timesteps=10, stride=stride)
    X_ref, y_ref = _naive_build_sequences(X, y, 10, stride)

    assert X_seq.shape == X_ref.shape
    assert X_seq.dtype == np.float32
    np.testing.assert_allclose(X_seq, X_ref.astype(np.float32))
    np.testing.assert_array_equal(y_seq, y_ref)


def test_build_sequences_too_few_rows_returns_empty_arrays():
    X_seq, y_seq = sequence_builder.build_sequences(np.zeros((5, 13)), np.zeros((5, 6)), timesteps=10)
    assert X_seq.shape == (0, 10, 13)
    assert y_seq.shape == (0, 6)


def test_build_inference_windows_one_window_per_row_with_padding():
    X = np.arange(12, dtype=float).reshape(4, 3)  # 4 rows, 3 features
    windows = sequence_builder.build_inference_windows(X, timesteps=3)

    assert windows.shape == (4, 3, 3)
    # Each window ends with "its" row.
    np.testing.assert_array_equal(windows[:, -1, :], X)
    # First window is the first row repeated (padding, no zero rows).
    np.testing.assert_array_equal(windows[0], np.repeat(X[0:1], 3, axis=0))
    # Later windows are plain consecutive rows.
    np.testing.assert_array_equal(windows[3], X[1:4])


def test_build_inference_windows_rejects_empty_input():
    with pytest.raises(ValueError):
        sequence_builder.build_inference_windows(np.zeros((0, 13)))


def test_single_sequence_helper_unchanged():
    X = np.arange(30, dtype=float).reshape(15, 2)
    seq = sequence_builder.build_single_sequence_for_inference(X, timesteps=10)
    assert seq.shape == (1, 10, 2)
    np.testing.assert_array_equal(seq[0], X[-10:])


def test_class_capped_positions_keep_small_classes_whole():
    y = np.array([0] * 1000 + [1] * 30 + [2] * 5)
    pos = sequence_builder.class_capped_positions(y, 100, np.random.default_rng(0))
    counts = np.bincount(y[pos])
    assert counts.tolist() == [100, 30, 5]


def test_keras_dataset_batches_and_sample_weights():
    pytest.importorskip("keras")
    from src.splitting import Block

    X = np.random.default_rng(0).random((200, 3)).astype(np.float32)
    y = np.array([0] * 150 + [1] * 50)
    ws = sequence_builder.WindowedSplit([X], [y], [Block(0, 0, 200)], timesteps=5)
    ds = sequence_builder.make_keras_dataset(ws, 32, cap_per_class=60, class_weights={0: 0.5, 1: 2.0})
    xb, yb, wb = ds[0]
    assert xb.shape == (32, 5, 3) and xb.dtype == np.float32
    assert set(np.unique(wb)) <= {0.5, 2.0}
    assert len(ds.positions) == 110
