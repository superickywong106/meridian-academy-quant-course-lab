"""Tests for purged k-fold, embargo and CPCV (the synthetic overlapping-label test of lesson I2.1)."""
from math import comb

import numpy as np
import pytest

from evalkit import CPCV, label_windows, naive_kfold, purged_kfold


def overlapping(t0, t1, i, j):
    """Do the information windows of samples i and j overlap?"""
    return t0[i] <= t1[j] and t0[j] <= t1[i]


def make_labels(n=300, seed=0, variable=False):
    """Sample i starts at day i (sorted). Fixed 10-day labels, or variable 1..25-day labels (like barrier labels)."""
    t0 = np.arange(n)
    dur = np.random.default_rng(seed).integers(1, 26, n) if variable else np.full(n, 10)
    return t0, t0 + dur


# ---------------- the no-overlap law ----------------
@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("k", [3, 5, 10])
def test_no_train_window_overlaps_any_test_window(variable, k):
    t0, t1 = make_labels(variable=variable)
    for sp in purged_kfold(t0, t1, n_splits=k, embargo=0):
        for i in sp.test:
            hit = [j for j in sp.train if overlapping(t0, t1, i, j)]
            assert not hit, f"test sample {i} overlaps training samples {hit[:3]}"


def test_test_sets_partition_the_samples_and_never_touch_train():
    t0, t1 = make_labels()
    seen = np.concatenate([sp.test for sp in purged_kfold(t0, t1, 5, embargo=3)])
    assert sorted(seen) == list(range(len(t0)))
    for sp in purged_kfold(t0, t1, 5, embargo=3):
        assert np.intersect1d(sp.train, sp.test).size == 0


def test_zero_horizon_zero_embargo_is_plain_contiguous_kfold():
    t = np.arange(100)
    for a, b in zip(purged_kfold(t, t, 4), naive_kfold(100, 4)):
        assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)
        assert a.purged == 0 and a.embargoed == 0


def test_purge_width_equals_label_horizon_for_fixed_labels():
    t0, t1 = make_labels(n=200)                       # 10-day labels
    sp = list(purged_kfold(t0, t1, 4, embargo=0))[1]  # an interior fold
    assert sp.purged == 20                            # 10 rows BEFORE the block look into it; 10 rows AFTER start inside its window
    assert sp.embargoed == 0
    first = list(purged_kfold(t0, t1, 4, embargo=0))[0]
    assert first.purged == 10                         # the first fold has nothing before it


# ---------------- embargo: the right side ----------------
def test_embargo_removes_samples_after_the_test_block_only():
    t0, t1 = make_labels(n=200)
    sp = list(purged_kfold(t0, t1, 4, embargo=7))[1]
    test_start, test_last = sp.test[0], sp.test[-1]
    test_end = t1[test_last]                           # information window ends here
    # after: nothing that starts in (test_end, test_end + 7] may train
    after = np.arange(test_end + 1, test_end + 8)
    assert not np.isin(after, sp.train).any()
    assert np.isin(test_end + 8, sp.train)             # the first sample past the embargo is back
    assert sp.embargoed == 7
    # before: the embargo must NOT eat extra samples on the left. The purge alone decides there.
    assert np.isin(test_start - 11, sp.train)
    assert not np.isin(test_start - 1, sp.train)       # purged (its label looks into the test block)


# ---------------- the two classic AI bugs, caught ----------------
def naive_row_count_purge(t0, t1, n_splits, rows):
    """BUG 1: purge `rows` rows each side of the test block, ignoring label end-times."""
    from evalkit.splits import _blocks
    n = len(t0)
    for test in _blocks(n, n_splits):
        bad = np.zeros(n, bool)
        bad[max(0, test[0] - rows): test[-1] + rows + 1] = True
        yield np.flatnonzero(~bad), test


def test_row_count_purge_leaks_when_labels_have_variable_length():
    t0, t1 = make_labels(variable=True)               # labels last 1..25 days; the average is 13
    leaked = 0
    for train, test in naive_row_count_purge(t0, t1, 5, rows=10):
        leaked += sum(overlapping(t0, t1, i, j) for i in test for j in train)
    assert leaked > 0, "this test exists to prove row-count purging leaks: the interval purge must beat it"
    for sp in purged_kfold(t0, t1, 5):
        assert not any(overlapping(t0, t1, i, j) for i in sp.test for j in sp.train)


def test_embargo_on_the_wrong_side_leaves_the_after_block_untouched():
    """BUG 2: embargo placed BEFORE the test block. A correct embargo must change the 'after' side."""
    t0, t1 = make_labels(n=200)
    no_emb = list(purged_kfold(t0, t1, 4, embargo=0))[1]
    emb = list(purged_kfold(t0, t1, 4, embargo=5))[1]
    removed = np.setdiff1d(no_emb.train, emb.train)
    assert len(removed) == 5 and removed.min() > no_emb.test[-1]


# ---------------- shuffled / naive ----------------
def test_naive_shuffled_kfold_is_seeded_and_complete():
    a = [s.test.tolist() for s in naive_kfold(50, 5, shuffle=True, seed=1)]
    b = [s.test.tolist() for s in naive_kfold(50, 5, shuffle=True, seed=1)]
    assert a == b and sorted(sum(a, [])) == list(range(50))
    assert a != [s.test.tolist() for s in naive_kfold(50, 5, shuffle=False)]


def test_label_windows_flags_incomplete_tail():
    idx = np.arange(20) * 2
    t0, t1, complete = label_windows(idx, 5)
    assert t1[0] == idx[5] and t1[-1] == idx[-1]
    assert complete.sum() == 15 and not complete[-1]


def test_datetime_times_and_timedelta_embargo():
    t0 = np.arange("2020-01-01", "2020-03-01", dtype="datetime64[D]")
    t1 = t0 + np.timedelta64(5, "D")
    sp = list(purged_kfold(t0, t1, 4, embargo=np.timedelta64(3, "D")))[1]
    assert sp.purged == 10 and sp.embargoed == 3      # 5 days on each side of the block
    with pytest.raises(ValueError):
        list(purged_kfold(t0, t1, 4, embargo=3))      # a bare number has no unit for datetime64


def test_input_validation():
    with pytest.raises(ValueError):
        list(purged_kfold([3, 2, 1], [4, 3, 2]))       # not sorted
    with pytest.raises(ValueError):
        list(purged_kfold([1, 2, 3], [0, 3, 4]))       # t1 < t0


# ---------------- CPCV ----------------
@pytest.mark.parametrize("N,k", [(6, 2), (5, 3), (4, 1), (8, 2)])
def test_cpcv_counts_and_path_coverage(N, k):
    t0, t1 = make_labels(n=240)
    cv = CPCV(t0, t1, n_groups=N, k_test=k, embargo=2)
    assert cv.n_splits == comb(N, k) == len(cv.splits)
    assert cv.n_paths == comb(N - 1, k - 1) == cv.n_splits * k // N
    for g in range(N):                                         # each group is tested in exactly n_paths splits ...
        col = cv.path_table[:, g]
        assert sorted(col[col >= 0].tolist()) == list(range(cv.n_paths))   # ... and feeds each path exactly once


def test_cpcv_6_2_gives_15_splits_and_5_paths():
    cv = CPCV(*make_labels(n=240), n_groups=6, k_test=2)
    assert (cv.n_splits, cv.n_paths) == (15, 5)


def test_cpcv_train_never_overlaps_test_and_purges_each_group_separately():
    t0, t1 = make_labels(n=480, variable=True)
    cv = CPCV(t0, t1, n_groups=6, k_test=2, embargo=3)
    for s in cv.splits:
        for i in s.test:
            assert not any(overlapping(t0, t1, i, j) for j in s.train)
        assert np.intersect1d(s.train, s.test).size == 0
    # splits whose two test groups are far apart keep the samples between them
    far = next(s for s in cv.splits if s.test_groups == (0, 3))
    between = cv.groups[1]
    assert np.isin(between, far.train).sum() > 0.6 * len(between)      # only the edges of the gap are purged
    assert np.isin(between[len(between) // 2:], far.train).all()       # the far half of the gap is untouched


def test_cpcv_assemble_rebuilds_complete_paths():
    t0, t1 = make_labels(n=240)
    cv = CPCV(t0, t1, n_groups=6, k_test=2, embargo=2)
    group_of = np.empty(240, int)
    for g, idx in enumerate(cv.groups):
        group_of[idx] = g
    # an "oos prediction" that records WHICH split produced it
    oos = [np.full(len(s.test), s.split_id, float) for s in cv.splits]
    paths = cv.assemble(oos)
    assert paths.shape == (5, 240) and not np.isnan(paths).any()
    for p in range(5):                                         # every path uses one split per group, never two
        for g in range(6):
            vals = np.unique(paths[p, cv.groups[g]])
            assert len(vals) == 1 and g in cv.splits[int(vals[0])].test_groups
    # the five paths are genuinely different histories
    assert len({tuple(paths[p, ::40]) for p in range(5)}) == 5


def test_cpcv_assemble_handles_2d_values_and_checks_lengths():
    cv = CPCV(*make_labels(n=120), n_groups=4, k_test=2)
    oos = [np.ones((len(s.test), 3)) for s in cv.splits]
    assert cv.assemble(oos).shape == (cv.n_paths, 120, 3)
    oos[0] = oos[0][:-1]
    with pytest.raises(ValueError):
        cv.assemble(oos)
