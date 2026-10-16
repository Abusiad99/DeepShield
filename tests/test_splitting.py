"""Unit tests for src/splitting.py: leakage-resistant block split."""

import numpy as np
import pytest

from src import splitting
from src.sequence_builder import WindowedSplit

pytestmark = pytest.mark.unit


def _labels(n, rng, rare_every=None):
    lab = np.array(["Normal"] * n, dtype=object)
    for start in range(0, n, 900):
        lab[start + 100:start + 160] = "DDoS"
    if rare_every:
        for start in range(0, n, rare_every):
            lab[start + 5:start + 8] = "Bot"
    return lab


def test_blocks_do_not_overlap_and_cover_everything():
    rng = np.random.default_rng(0)
    segs = [_labels(5000, rng), _labels(3100, rng)]
    split = splitting.split_dataset([len(s) for s in segs], segs, block_rows=500, seed=1, timesteps=10)
    covered = {0: np.zeros(5000, int), 1: np.zeros(3100, int)}
    for blocks in split.values():
        for b in blocks:
            covered[b.segment][b.start:b.end] += 1
    assert all((c == 1).all() for c in covered.values())     # every row in exactly one split


def test_rare_class_appears_in_every_split_and_is_deterministic():
    rng = np.random.default_rng(0)
    segs = [_labels(20000, rng, rare_every=2000)]
    a = splitting.split_dataset([20000], segs, block_rows=500, seed=7, timesteps=10)
    b = splitting.split_dataset([20000], segs, block_rows=500, seed=7, timesteps=10)
    assert splitting.blocks_to_json(a) == splitting.blocks_to_json(b)
    for name in splitting.SPLITS:
        assert any("Bot" in set(segs[0][blk.start:blk.end]) for blk in a[name]), name


def test_windows_never_cross_block_boundaries():
    X = np.arange(30, dtype=np.float32).reshape(30, 1)
    y = np.zeros(30, dtype=int)
    blocks = [splitting.Block(0, 0, 10), splitting.Block(0, 20, 30)]
    ws = WindowedSplit([X], [y], blocks, timesteps=4)
    w = ws.windows(np.arange(len(ws)))[:, :, 0]
    assert len(ws) == 20
    assert w[0].tolist() == [0, 0, 0, 0]          # padded with the block's first row
    assert w[10].tolist() == [20, 20, 20, 20]     # second block starts fresh (no rows 7-9 leaking in)
    assert w[13].tolist() == [20, 21, 22, 23]
    assert w[-1].tolist() == [26, 27, 28, 29]
