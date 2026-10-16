"""
sequence_builder.py
--------------------
Converts row-wise (2D) flow data into the 3D (samples, timesteps, features)
shape an LSTM requires, using a sliding window over consecutive rows.
Each window's label is taken from its LAST flow.

Windows are built with numpy's sliding_window_view (a zero-copy view)
and materialised once as float32 -- the dtype the Keras model computes
in anyway. The previous implementation appended one float64 slice per
window to a Python list and then copied them all into a new array,
which roughly doubled peak memory during training on the full
CIC-IDS-2017 dataset (a documented out-of-memory failure). The produced
windows/labels are identical; only memory use and speed change.
"""

import logging

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config

logger = logging.getLogger(__name__)


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    timesteps: int = config.TIMESTEPS,
    stride: int = config.SEQUENCE_STRIDE,
):
    """
    Slides a window of size `timesteps` across X (and matching y).

    Returns:
        X_seq: shape (num_sequences, timesteps, num_features), float32
        y_seq: shape (num_sequences, num_classes) — label of each window's last flow
    """
    X = np.asarray(X)
    y = np.asarray(y)
    num_rows, num_features = X.shape

    if num_rows < timesteps:
        logger.warning(
            f"Only {num_rows} rows available; at least {timesteps} are needed to "
            f"build one sequence. Returning an empty set."
        )
        return (
            np.empty((0, timesteps, num_features), dtype=np.float32),
            np.empty((0,) + y.shape[1:], dtype=y.dtype),
        )

    # (num_rows - timesteps + 1, num_features, timesteps) zero-copy view
    windows = sliding_window_view(X, window_shape=timesteps, axis=0)[::stride]
    X_seq = np.ascontiguousarray(np.transpose(windows, (0, 2, 1)), dtype=np.float32)
    last_row_indices = np.arange(timesteps - 1, num_rows, stride)
    y_seq = y[last_row_indices]

    logger.info(
        f"Built {X_seq.shape[0]} sequences of shape ({timesteps}, {num_features}) "
        f"from {num_rows} flows"
    )
    return X_seq, y_seq


def build_inference_windows(X: np.ndarray, timesteps: int = config.TIMESTEPS) -> np.ndarray:
    """
    Builds ONE window per row of an uploaded file, so every flow in the
    file is scored (each row is the LAST flow of exactly one window --
    the same "label = last flow" convention used in training).

    Rows near the start of the file don't have `timesteps - 1` earlier
    rows; for those, the first row is repeated as padding, the same
    padding strategy build_single_sequence_for_inference() has always
    used for short files (no fake all-zero flows are introduced).

    Returns:
        float32 array of shape (num_rows, timesteps, num_features)
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("No rows available to build inference windows.")

    padding = np.repeat(X[0:1], timesteps - 1, axis=0)
    padded = np.vstack([padding, X])
    windows = sliding_window_view(padded, window_shape=timesteps, axis=0)
    return np.ascontiguousarray(np.transpose(windows, (0, 2, 1)))


def build_single_sequence_for_inference(X: np.ndarray, timesteps: int = config.TIMESTEPS):
    """
    Prepares ONE window ending at the last row (kept for backward
    compatibility / single-window use). If fewer than `timesteps` flows
    are available, the earliest flow is repeated to pad the window
    (avoids introducing fake all-zero flows).

    Note: src/predict.py no longer uses this for file-level predictions,
    because it only looks at the last `timesteps` rows of a file; see
    build_inference_windows().
    """
    if len(X) < timesteps:
        pad_count = timesteps - len(X)
        padding = np.repeat(X[0:1], pad_count, axis=0)
        X = np.vstack([padding, X])
    else:
        X = X[-timesteps:]

    return np.expand_dims(X, axis=0)  # (1, timesteps, num_features)


# --------------------------------------------------------------------------
# Memory-efficient windows for training on the full dataset
# --------------------------------------------------------------------------
class WindowedSplit:
    """
    All rows of one split (train / val / test) stored ONCE as a padded,
    contiguous float32 array; a window is materialised only when a batch
    is requested. Each block of consecutive rows gets TIMESTEPS-1 padding
    rows in front (copies of its first row - the same padding used at
    inference time), so EVERY row is the last flow of exactly one window
    and no window ever crosses a block / split boundary.

    Materialising all windows up front would need TIMESTEPS (10x) the
    memory of the data itself (~9 GB for the full dataset).
    """

    def __init__(self, segments_X, segments_y, blocks, timesteps: int = config.TIMESTEPS,
                 segments_raw=None):
        pieces, ends, ys, raws = [], [], [], []
        offset = 0
        for b in blocks:
            rows = segments_X[b.segment][b.start:b.end]
            if len(rows) == 0:
                continue
            pad = np.repeat(rows[:1], timesteps - 1, axis=0)
            pieces.append(pad)
            pieces.append(rows)
            first = offset + timesteps - 1
            ends.append(np.arange(first, first + len(rows)))
            ys.append(segments_y[b.segment][b.start:b.end])
            if segments_raw is not None:
                raws.append(segments_raw[b.segment][b.start:b.end])
            offset += len(pad) + len(rows)
        n_feat = segments_X[0].shape[1] if segments_X else 0
        self.data = (np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
                     if pieces else np.empty((0, n_feat), np.float32))
        self.ends = np.concatenate(ends) if ends else np.empty(0, np.int64)
        self.y = np.concatenate(ys).astype(np.int64) if ys else np.empty(0, np.int64)
        self.raw = np.concatenate(raws) if raws else None
        self.timesteps = timesteps
        self._offsets = np.arange(-timesteps + 1, 1)

    def __len__(self):
        return len(self.ends)

    def windows(self, positions: np.ndarray) -> np.ndarray:
        """Windows (len(positions), timesteps, features) for the given row positions."""
        idx = self.ends[positions][:, None] + self._offsets[None, :]
        return self.data[idx]

    def iter_batches(self, batch_size: int):
        for start in range(0, len(self), batch_size):
            pos = np.arange(start, min(start + batch_size, len(self)))
            yield self.windows(pos)


def class_capped_positions(y: np.ndarray, cap: int, rng) -> np.ndarray:
    """Every row of classes with <= cap rows, a random `cap` rows of larger classes."""
    chosen = []
    for cls in np.unique(y):
        pos = np.flatnonzero(y == cls)
        if len(pos) > cap:
            pos = rng.choice(pos, size=cap, replace=False)
        chosen.append(pos)
    out = np.concatenate(chosen) if chosen else np.empty(0, np.int64)
    rng.shuffle(out)
    return out


def make_keras_dataset(split: WindowedSplit, batch_size: int, cap_per_class=None,
                       class_weights=None, seed: int = 0, shuffle: bool = True,
                       resample_each_epoch: bool = True):
    """
    keras.utils.PyDataset over a WindowedSplit. With `cap_per_class`, each
    epoch draws a fresh class-capped sample (all small-class windows +
    a new random subset of the large classes). Optional per-class weights
    are returned as sample weights.
    """
    import keras

    class _WindowDataset(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)
            self.rng = np.random.default_rng(seed)
            self.weights = None
            if class_weights is not None:
                self.weights = np.ones(int(split.y.max()) + 1 if len(split.y) else 1, np.float32)
                for k, v in class_weights.items():
                    if k < len(self.weights):
                        self.weights[k] = v
            self._resample()

        def _resample(self):
            if cap_per_class:
                self.positions = class_capped_positions(split.y, cap_per_class, self.rng)
            else:
                self.positions = np.arange(len(split))
                if shuffle:
                    self.rng.shuffle(self.positions)

        def __len__(self):
            return int(np.ceil(len(self.positions) / batch_size))

        def __getitem__(self, i):
            pos = self.positions[i * batch_size:(i + 1) * batch_size]
            x, y = split.windows(pos), split.y[pos]
            if self.weights is not None:
                return x, y, self.weights[y]
            return x, y

        def on_epoch_end(self):
            if resample_each_epoch and (cap_per_class or shuffle):
                self._resample()

    return _WindowDataset()
