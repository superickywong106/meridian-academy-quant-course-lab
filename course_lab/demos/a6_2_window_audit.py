"""A6.2 desk trick: the window audit. No training sample's window or label may touch a test sample's label period.

Run (numpy only; Python 3.12; deterministic):
    python3 course_lab/demos/a6_2_window_audit.py
Toy: ONE stock, 2,000 days, a sample every 5th day; each sample's information interval is [t-59, t+22] (a 60-day input window and a 21-day label that starts at the next open).
The test sample's label period is [t+1, t+22]. A training sample VIOLATES the rule if its interval touches that period: t_train in [t_test-21, t_test+81].
Four splits of the same 380 samples into 5 folds: shuffled, contiguous without purge, contiguous with purge and embargo, walk-forward. ILLUSTRATIVE geometry, no market data.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evalkit import naive_kfold, purged_kfold

t = np.arange(120, 2000, 5)
n = len(t)


def violations(train, test):
    tt = t[train]
    return np.array([((tt >= t[j] - 21) & (tt <= t[j] + 81)).sum() for j in test])


def report(name, splits):
    v = np.concatenate([violations(s.train, s.test) for s in splits])
    print(f"{name:<34} test samples {len(v):>4}   with a violating training sample {np.mean(v > 0):>6.1%}   mean violators per test sample {v.mean():>5.1f}")


report("shuffled 5-fold", list(naive_kfold(n, 5, shuffle=True, seed=3)))
report("contiguous 5-fold, no purge", list(naive_kfold(n, 5)))
report("contiguous, purge + 21-day embargo", list(purged_kfold(t - 59, t + 22, 5, embargo=21)))


class S:
    def __init__(self, tr, te): self.train, self.test = tr, te


wf = []
for cut in (80, 160, 240, 320):
    te = np.arange(cut, min(cut + 60, n))
    tr = np.flatnonzero(t + 22 <= t[cut])                    # a training sample's label must have finished before the first test sample
    wf.append(S(tr, te))
report("walk-forward, label finished", wf)
assert all(violations(s.train, s.test).max() == 0 for s in wf), "audit failed"
print("\nassert passed: the walk-forward split has zero violations. Put this assert in the pipeline's tests.")
