"""I2.2 demo: how 6 groups with 2 test groups become 15 splits and 5 backtest paths.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/i2_2_cpcv_paths.py

Rows of the first table are splits (test groups marked T); the second table says WHICH PATH each test group feeds.
Each group is tested in 5 splits, so it has 5 out-of-sample predictions: one per path.
"""
import os
import sys
from math import comb

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalkit import CPCV  # noqa: E402

N, K = 6, 2
n = 600
cv = CPCV(np.arange(n), np.arange(n) + 5, n_groups=N, k_test=K, embargo=5)
print(f"N={N} groups, k={K} test groups: splits = C({N},{K}) = {comb(N, K)}, paths = C({N - 1},{K - 1}) = {comb(N - 1, K - 1)}  (also {comb(N, K)} x {K} / {N} = {comb(N, K) * K // N})")
print("\nsplit  groups: " + " ".join(f"G{g + 1}" for g in range(N)) + "   rows purged/embargoed   rows to train on")
for s in cv.splits:
    cells = " ".join(" T" if g in s.test_groups else " ." for g in range(N))
    print(f"  {s.split_id + 1:2d}          {cells}      {s.purged:3d} / {s.embargoed:<3d}              {len(s.train)}")
print("\nsplit  path fed by each test group")
for s in cv.splits:
    cells = " ".join(f" P{cv.path_table[s.split_id, g] + 1}" if g in s.test_groups else "  ." for g in range(N))
    print(f"  {s.split_id + 1:2d}           {cells}")
tested = [int((cv.path_table[:, g] >= 0).sum()) for g in range(N)]
print("\ntimes each group is tested:", tested)
print("every path uses each group exactly once:", all(sorted(cv.path_table[:, g][cv.path_table[:, g] >= 0]) == list(range(cv.n_paths)) for g in range(N)))
# an out-of-sample 'prediction' that records which split made it: each path is a different patchwork of splits
paths = cv.assemble([np.full(len(s.test), s.split_id + 1.0) for s in cv.splits])
print("\nsplit that produced each group in each path (rows = paths, columns = groups):")
for p in range(cv.n_paths):
    print(f"  path {p + 1}: " + " ".join(f"{int(paths[p, cv.groups[g][0]]):3d}" for g in range(N)))
