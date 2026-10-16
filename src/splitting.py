"""
splitting.py
------------
Leakage-resistant train / validation / test split for consecutive-flow
LSTM windows.

The previous pipeline shuffled individual rows into train/val/test and
THEN built 10-row windows, so (a) a "sequence" was 10 random flows rather
than consecutive ones, and (b) neighbouring - often near-identical -
flows of the same attack burst landed in train and test.

Here every capture file is cut into contiguous blocks of
config.SPLIT_BLOCK_ROWS rows, and whole blocks are assigned to a split:

* windows are built only inside a block, so no flow (as target or as
  context) is shared between splits;
* blocks are stratified by the rarest class they contain, so every class
  that spans at least 3 blocks appears in train, validation AND test;
* the assignment is deterministic (seed) and stored in the model
  manifest, so `python -m src.evaluate` can rebuild the same test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src import config

SPLITS = ("train", "val", "test")


@dataclass
class Block:
    segment: int
    start: int
    end: int  # exclusive


def make_blocks(segment_lengths: List[int], block_rows: int, min_rows: int) -> List[Block]:
    """Cuts each segment into contiguous blocks; a short tail is merged into the previous block."""
    blocks = []
    for seg, n in enumerate(segment_lengths):
        start = 0
        while start < n:
            end = min(start + block_rows, n)
            if n - end < min_rows:  # avoid a tiny last block
                end = n
            blocks.append(Block(seg, start, end))
            start = end
    return blocks


def assign_blocks(blocks: List[Block], segment_labels: List[np.ndarray], class_order: List[str],
                  val_size: float, test_size: float, seed: int) -> Dict[str, List[Block]]:
    """
    Stratified block assignment. A block's stratum is the RAREST class it
    contains (global frequency), so blocks holding small attack classes
    are spread over the three splits instead of landing in one.
    """
    totals: Dict[str, int] = {}
    for labels in segment_labels:
        vals, cnt = np.unique(labels, return_counts=True)
        for v, c in zip(vals, cnt):
            totals[str(v)] = totals.get(str(v), 0) + int(c)

    strata: Dict[str, List[Block]] = {}
    for b in blocks:
        present = set(np.unique(segment_labels[b.segment][b.start:b.end]).astype(str))
        rarest = min(present, key=lambda c: (totals.get(c, 0), c))
        strata.setdefault(rarest, []).append(b)

    rng = np.random.default_rng(seed)
    out = {s: [] for s in SPLITS}
    for stratum in sorted(strata):
        group = strata[stratum]
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        n = len(group)
        if n >= 3:
            n_test = max(1, int(round(n * test_size)))
            n_val = max(1, int(round(n * val_size)))
            if n_test + n_val >= n:
                n_test, n_val = 1, 1
        elif n == 2:
            n_test, n_val = 1, 0
        else:
            n_test, n_val = 0, 0
        out["test"].extend(group[:n_test])
        out["val"].extend(group[n_test:n_test + n_val])
        out["train"].extend(group[n_test + n_val:])
    for s in SPLITS:
        out[s].sort(key=lambda b: (b.segment, b.start))
    return out


def split_dataset(segment_lengths, segment_labels, block_rows=None, val_size=None,
                  test_size=None, seed=None, timesteps=None) -> Dict[str, List[Block]]:
    block_rows = block_rows or config.SPLIT_BLOCK_ROWS
    val_size = config.VAL_SIZE if val_size is None else val_size
    test_size = config.TEST_SIZE if test_size is None else test_size
    seed = config.RANDOM_STATE if seed is None else seed
    timesteps = timesteps or config.TIMESTEPS
    blocks = make_blocks(segment_lengths, block_rows, min_rows=max(timesteps, block_rows // 4))
    return assign_blocks(blocks, segment_labels, config.TARGET_CLASSES, val_size, test_size, seed)


def blocks_to_json(split: Dict[str, List[Block]]) -> Dict[str, list]:
    return {s: [[b.segment, b.start, b.end] for b in blocks] for s, blocks in split.items()}
