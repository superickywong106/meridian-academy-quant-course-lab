"""I2.1 demo: purge and embargo on a 40-sample toy, and the two bugs an AI coding assistant usually writes.

Run (numpy only; Python 3.12):
    python3 course_lab/demos/i2_1_purge_mechanics.py

Sample i is decided on day i and its label looks 5 days ahead (window [i, i+5]). Four contiguous folds; we print fold 2.
  X test   T train   p purged (its window overlaps the test window)   e embargo (starts just after the test window ends)
Then two buggy splitters, checked with the same overlap test that evalkit's test suite uses.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalkit import purged_kfold  # noqa: E402
from evalkit.splits import _blocks  # noqa: E402


def drawing(n, sp):
    s = np.full(n, "p")
    s[sp.train] = "T"
    s[sp.test] = "X"
    return "".join(s)


def overlapping_pairs(t0, t1, test, train):
    return sum(1 for i in test for j in train if t0[i] <= t1[j] and t0[j] <= t1[i])


n = 40
t0 = np.arange(n)
t1 = t0 + 5
print("A. fixed 5-day labels, 4 folds (fold 2 shown), embargo 3 days")
for emb in (0, 3):
    sp = list(purged_kfold(t0, t1, 4, embargo=emb))[1]
    row = list(drawing(n, sp))
    if emb:
        after = (t0 > t1[sp.test].max()) & (t0 <= t1[sp.test].max() + emb)
        for i in np.flatnonzero(after & (np.array(row) == "p")):
            row[i] = "e"
    print(f"  embargo {emb}:  {''.join(row)}   purged={sp.purged} embargoed={sp.embargoed} train={len(sp.train)} test={len(sp.test)}")
print("  index:        " + "".join(str(i % 10) for i in range(n)))

print("\nB. bug 1: purge by ROW COUNT (5 rows each side) when label lengths vary (1 to 25 days)")
rng = np.random.default_rng(0)
n2 = 300
a0 = np.arange(n2)
a1 = a0 + rng.integers(1, 26, n2)
leak_rows = leak_time = 0
for test in _blocks(n2, 5):
    bad = np.zeros(n2, bool)
    bad[max(0, test[0] - 5): test[-1] + 6] = True
    leak_rows += overlapping_pairs(a0, a1, test, np.flatnonzero(~bad))
for sp in purged_kfold(a0, a1, 5):
    leak_time += overlapping_pairs(a0, a1, sp.test, sp.train)
print(f"  overlapping train/test pairs left by the row-count purge : {leak_rows}")
print(f"  overlapping train/test pairs left by purging on t1       : {leak_time}")

print("\nC. bug 2: embargo on the WRONG side (before the test block instead of after it)")
t0c = np.arange(200)
t1c = t0c + 10
sp = list(purged_kfold(t0c, t1c, 4, embargo=0))[1]
end = t1c[sp.test].max()
wrong = np.setdiff1d(sp.train, np.arange(sp.test[0] - 5, sp.test[0]))
right = np.setdiff1d(sp.train, np.arange(end + 1, end + 6))
after_zone = np.arange(end + 1, end + 6)
print(f"  samples starting within 5 days AFTER the test window still in train: wrong side {np.isin(after_zone, wrong).sum()}, right side {np.isin(after_zone, right).sum()}")
