"""I5.1 demo: triple-barrier labels in 20 lines, the label truncation test, and purging by each label's own end time.

Run (numpy + pandas + scipy via the factory; Python 3.12; about 25 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy python course_lab/demos/i5_1_barrier_labels.py

Part A  six seeded toy paths (a plain random walk, 1.8% a day): which barrier is touched first, and when. Illustrative, not the Ground-Truth Market.
Part B  on the Ground-Truth Market: a label may look ahead, but only as far as its own window. Delete everything after day CUT; every label whose window ends before CUT
        must be unchanged. A clean barrier (width from the trailing 20-day volatility) passes; an 'AI-written' barrier (width from the full-sample standard deviation) fails.
Part C  purged k-fold needs each row's REAL end time (t1 = the day the barrier was touched). Purging by a fixed horizon, by the real t1, and by a row count compared.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import evalkit  # noqa: E402
from factory.testing import truncate_panel  # noqa: E402
from i5_common import load_world  # noqa: E402

H, C = 20, 1.0


def triple_barrier(path, width):
    """path: cumulative return from the entry open at the close of day 1, 2, ...  Returns (label, days until the exit, which barrier)."""
    for k, r in enumerate(path[:H], start=1):
        if r >= width:
            return 1, k, "upper (profit target)"
        if r <= -width:
            return 0, k, "lower (stop)"
    return int(path[H - 1] > 0), H, "time exit"


print("PART A  six toy paths, barrier = +-1.0 x daily sigma x sqrt(20) = +-8.05%")
rng = np.random.default_rng(3)
sigma = 0.018
width = C * sigma * np.sqrt(H)
for i in range(6):
    path = np.cumprod(1 + sigma * rng.standard_normal(H)) - 1
    lab, k, which = triple_barrier(path, width)
    print(f"  path {i + 1}: label {lab}  exit after {k:>2} days  via {which:<22} (return at the H-th close {path[-1] * 100:+6.2f}%)")


def barrier_labels(g, dec, sigma_rows, H=H, c=C):
    """Vectorised over (decision day, stock slot). Entry = the next open; barriers are checked at each daily close; a time exit after H days."""
    T, N = g.r.shape
    D = len(dec)
    b = c * sigma_rows * np.sqrt(H)
    cum, alive, side = np.ones((D, N)), np.isfinite(b), np.zeros((D, N), int)
    for k in range(1, H + 1):
        day = np.minimum(dec + k, T - 1)
        same = (g.sid[day] == g.sid[dec]) & ((dec + k) <= T - 1)[:, None]
        r_k = np.nan_to_num((g.r_id if k == 1 else g.r)[day])
        cum = np.where(alive & same, cum * (1 + r_k), cum)
        up, dn = alive & same & (cum - 1 >= b), alive & same & (cum - 1 <= -b)
        side = np.where(up, 1, np.where(dn, -1, side))
        alive = alive & ~(up | dn) & same
    return np.where(side != 0, side > 0, cum > 1).astype(int)


W, panel = load_world()
CUT = 1500
g_full, g_cut = panel.g, truncate_panel(panel, CUT).g
dec = np.arange(130, CUT + 1, 5)
trailing = lambda g: pd.DataFrame(g.r).rolling(20).std().to_numpy()[dec]            # noqa: E731  (clean: known at each decision close)
fullsample = lambda g: np.broadcast_to(np.nanstd(g.r, axis=0), (len(dec), g.r.shape[1]))   # noqa: E731  (AI-written: uses every day of the stock's history)
ok_rows = dec + H + 1 <= CUT
print(f"\nPART B  label truncation test: delete all data after day {CUT}; labels whose window ended before it must not change")
for name, fn in (("clean (trailing 20-day volatility)", trailing), ("AI-written (full-sample standard deviation)", fullsample)):
    a, b = barrier_labels(g_full, dec, fn(g_full)), barrier_labels(g_cut, dec, fn(g_cut))
    m = ok_rows[:, None] & np.isfinite(fn(g_full)) & np.isfinite(fn(g_cut))
    changed = int(((a != b) & m).sum())
    print(f"  {name:<46} labels compared {int(m.sum()):>7,}   changed {changed:>6,}   ->  {'PASS' if changed == 0 else 'FAIL'}")

print("\nPART C  purged 5-fold on 307,881 stock-week rows: rows dropped from training per test fold (mean of 5 folds)")
tb = W.barrier(H, C)
t0 = W.rt.astype(float)
t1_exact = tb["t1"][W.d_idx, W.i_idx].astype(float)
for name, t1 in (("real t1 (day the barrier was touched, +1)", t1_exact), ("fixed horizon (t0 + 21 days)", t0 + H + 1)):
    purged = np.mean([s.purged for s in evalkit.purged_kfold(t0, t1, n_splits=5, embargo=5)])
    print(f"  {name:<46} purged {purged:>9,.0f}")
leak = []
for s in evalkit.naive_kfold(len(t0), 5):
    keep = s.train[(s.train < s.test.min() - 4) | (s.train > s.test.max() + 4)]               # 'purge' = skip 4 ROWS either side
    leak.append(int(((t0[keep] <= t1_exact[s.test].max()) & (t1_exact[keep] >= t0[s.test].min())).sum()))
print(f"  {'AI-written: purge by a row count (4 rows)':<46} purged {'4+4 rows':>9}   training rows whose label window still overlaps the test fold: {np.mean(leak):,.0f}")
