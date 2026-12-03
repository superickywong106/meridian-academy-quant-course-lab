"""evalkit.splits: cross-validation splitters that respect label information windows.

Every sample i has an information window [t0[i], t1[i]]:
  t0 = the time the decision is made (the feature is known at the close of t0)
  t1 = the last time the label looks into (a 10-day forward return has t1 = t0 + 10 days)
Two samples LEAK into each other when their windows overlap. A splitter therefore purges (drops) training
samples whose window overlaps a test window, and can embargo (drop) training samples that START shortly
after a test window ends, in case the data are serially dependent beyond the label.

Conventions
  * Samples must be sorted by t0 (ascending). Folds are contiguous blocks of samples.
  * t0, t1 and embargo share the same units: integers (days, rows, ticks), floats, or datetime64 with a
    timedelta (np.timedelta64 / pandas.Timedelta) as the embargo.
  * Everything returns POSITIONAL indices into the sample arrays.
  * Purging is by label end-time (t1), never by row count: rows with long labels need wide purges.

Pure NumPy. No randomness except naive_kfold(shuffle=True, seed=...).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterator, Sequence

import numpy as np

__all__ = ["Split", "CPCVSplit", "CPCV", "naive_kfold", "purged_kfold", "label_windows", "train_mask_for_test_groups"]


@dataclass(frozen=True)
class Split:
    train: np.ndarray        # positional indices used for fitting
    test: np.ndarray         # positional indices used for scoring
    purged: int = 0          # training samples dropped because their window overlaps a test window
    embargoed: int = 0       # training samples dropped by the embargo after a test window


@dataclass(frozen=True)
class CPCVSplit:
    split_id: int
    test_groups: tuple[int, ...]
    train: np.ndarray
    test: np.ndarray         # test indices, group by group in test_groups order
    purged: int = 0
    embargoed: int = 0


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _num(a) -> np.ndarray:
    """Times as a numeric array (datetime64 becomes int64 nanoseconds)."""
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.datetime64):
        return a.astype("datetime64[ns]").astype("int64")
    return a.astype(float) if a.dtype.kind not in "iuf" else a


def _embargo_num(embargo, t0_raw) -> float:
    if embargo is None:
        return 0
    if hasattr(embargo, "to_timedelta64"):                     # pandas.Timedelta
        embargo = embargo.to_timedelta64()
    if isinstance(embargo, np.timedelta64):
        return float(embargo.astype("timedelta64[ns]").astype("int64"))
    if np.issubdtype(np.asarray(t0_raw).dtype, np.datetime64):
        raise ValueError("datetime64 times need a timedelta embargo (np.timedelta64 or pandas.Timedelta)")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    return embargo


def _prep(t0, t1) -> tuple[np.ndarray, np.ndarray]:
    a, b = _num(t0), _num(t1)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("t0 and t1 must be 1-D arrays of the same length")
    if len(a) < 2:
        raise ValueError("need at least 2 samples")
    if (b < a).any():
        raise ValueError("every label must end at or after it starts (t1 >= t0)")
    if (np.diff(a) < 0).any():
        raise ValueError("samples must be sorted by t0 (ascending)")
    return a, b


def label_windows(index, horizon_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """t0, t1 and a `complete` mask for a label that looks `horizon_rows` rows ahead.

    t1[i] is the time at row min(i + horizon_rows, n - 1). The last `horizon_rows` rows have no complete label:
    complete[i] is False there, and you must drop those rows before fitting or scoring.
    """
    idx = np.asarray(index)
    n = len(idx)
    if horizon_rows < 0:
        raise ValueError("horizon_rows must be >= 0")
    t1 = idx[np.minimum(np.arange(n) + horizon_rows, n - 1)]
    complete = np.arange(n) + horizon_rows <= n - 1
    return idx, t1, complete


def _blocks(n: int, k: int) -> list[np.ndarray]:
    if not 2 <= k <= n:
        raise ValueError(f"need 2 <= n_splits <= n_samples, got {k} for {n} samples")
    return np.array_split(np.arange(n), k)


def train_mask_for_test_groups(t0: np.ndarray, t1: np.ndarray, groups: Sequence[np.ndarray], embargo: float = 0
                               ) -> tuple[np.ndarray, int, int]:
    """Boolean mask of samples that may train when `groups` (each a contiguous block of positions) are the test set.

    Each test block is purged and embargoed on its own, so samples BETWEEN two separated test blocks survive.
    Returns (keep_mask, n_purged, n_embargoed).
    """
    n = len(t0)
    in_test = np.zeros(n, dtype=bool)
    for g in groups:
        in_test[g] = True
    overlap = np.zeros(n, dtype=bool)
    emb = np.zeros(n, dtype=bool)
    for g in groups:
        start, end = t0[g[0]], t1[g].max()                      # the block's information window
        overlap |= (t0 <= end) & (t1 >= start)
        if embargo > 0:
            emb |= (t0 > end) & (t0 <= end + embargo)           # AFTER the window only; the purge covers "before"
    overlap &= ~in_test
    emb &= ~in_test & ~overlap
    keep = ~in_test & ~overlap & ~emb
    return keep, int(overlap.sum()), int(emb.sum())


# ---------------------------------------------------------------------------------------------
# splitters
# ---------------------------------------------------------------------------------------------
def naive_kfold(n_samples: int, n_splits: int = 5, shuffle: bool = False, seed: int = 0) -> Iterator[Split]:
    """Plain K-fold with NO purge and NO embargo. shuffle=True is the classic leak with overlapping labels."""
    order = np.arange(n_samples)
    if shuffle:
        order = np.random.default_rng(seed).permutation(n_samples)
    for block in _blocks(n_samples, n_splits):
        test = np.sort(order[block])
        train = np.setdiff1d(np.arange(n_samples), test, assume_unique=True)
        yield Split(train=train, test=test)


def purged_kfold(t0, t1, n_splits: int = 5, embargo=0) -> Iterator[Split]:
    """Contiguous K-fold with purging by label end-time and an embargo after each test block.

    purge   : drop training samples whose window [t0, t1] overlaps the test block's window
    embargo : also drop training samples that start within `embargo` after the test block's window ends
    """
    a, b = _prep(t0, t1)
    emb = _embargo_num(embargo, t0)
    for test in _blocks(len(a), n_splits):
        keep, n_p, n_e = train_mask_for_test_groups(a, b, [test], emb)
        yield Split(train=np.flatnonzero(keep), test=test, purged=n_p, embargoed=n_e)


class CPCV:
    """Combinatorial purged cross-validation (N groups, k test groups per split).

    Cut the samples into n_groups contiguous groups. Every choice of k groups is a test set:
      n_splits = C(N, k)       n_paths = C(N-1, k-1) = n_splits * k / N
    Each group is tested in exactly n_paths splits, so each group has n_paths out-of-sample predictions; handing
    the j-th one of every group to path j rebuilds n_paths complete out-of-sample histories.
    """

    def __init__(self, t0, t1, n_groups: int = 6, k_test: int = 2, embargo=0):
        if not 1 <= k_test < n_groups:
            raise ValueError("need 1 <= k_test < n_groups")
        self._t0, self._t1 = _prep(t0, t1)
        self.n = len(self._t0)
        self.n_groups, self.k_test = n_groups, k_test
        self.groups = _blocks(self.n, n_groups)
        self.embargo = _embargo_num(embargo, t0)
        self.n_splits = comb(n_groups, k_test)
        self.n_paths = comb(n_groups - 1, k_test - 1)
        self.splits: list[CPCVSplit] = []
        for sid, combo in enumerate(combinations(range(n_groups), k_test)):
            blocks = [self.groups[g] for g in combo]
            keep, n_p, n_e = train_mask_for_test_groups(self._t0, self._t1, blocks, self.embargo)
            self.splits.append(CPCVSplit(sid, combo, np.flatnonzero(keep), np.concatenate(blocks), n_p, n_e))
        # path_table[s, g] = path that split s feeds for group g (-1 when g is a training group in split s)
        self.path_table = np.full((self.n_splits, n_groups), -1, dtype=int)
        seen = np.zeros(n_groups, dtype=int)
        for s in self.splits:
            for g in s.test_groups:
                self.path_table[s.split_id, g] = seen[g]
                seen[g] += 1
        assert (seen == self.n_paths).all()

    def assemble(self, oos: Sequence[np.ndarray]) -> np.ndarray:
        """Rebuild the backtest paths.

        oos[s] holds the out-of-sample values for splits[s].test (same order), shape (len(test),) or (len(test), m).
        Returns an array of shape (n_paths, n_samples[, m]): path p, sample i = the value predicted for sample i by
        the split that was assigned to (p, group of i).
        """
        if len(oos) != self.n_splits:
            raise ValueError(f"expected {self.n_splits} arrays, got {len(oos)}")
        first = np.asarray(oos[0])
        out = np.full((self.n_paths, self.n) + first.shape[1:], np.nan)
        for s, arr in zip(self.splits, oos):
            arr = np.asarray(arr)
            if len(arr) != len(s.test):
                raise ValueError(f"split {s.split_id}: expected {len(s.test)} values, got {len(arr)}")
            pos = 0
            for g in s.test_groups:
                idx = self.groups[g]
                out[self.path_table[s.split_id, g], idx] = arr[pos:pos + len(idx)]
                pos += len(idx)
        return out
