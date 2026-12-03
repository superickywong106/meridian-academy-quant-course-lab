"""I3.1 demo: a signal's fingerprint. Rank IC by lag, then the horizon trap, in about 40 lines you can paste into any project.

Run (numpy + pandas only, about 15 s):
    python3 course_lab/demos/i3_1_ic_by_lag.py

Part A  IC by lag k = 1, 2, 3, 5, 10, 20, 40: the correlation between the signal at the close of day t and the return earned on day t+k alone
        (k = 1 is the intraday return of t+1: the T+1 rule gives you the next open, not the close you used).
Part B  the horizon trap: IC against the compounded t+1..t+20 return, with the naive t-stat (ignores that consecutive windows overlap) beside
        the honest one (effective sample = dates / 20).
Ground-Truth Market, seed 3, evaluation years Y01-Y12. Matches outputs/L2/i3/horizons_ic_by_lag.csv and horizons_ic_by_horizon.csv.
Simulated data. Not investment advice.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402

warnings.filterwarnings("ignore")                              # empty cross-sections on the first dates
START = 252
g = gtm.generate()
idx = g.adjusted_index()
lag = lambda a, k: np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])           # row t holds the value k days ago
elig = (g.sid >= 0) & (g.age >= 130)
signals = {"momentum 120/5": np.where(elig, lag(idx, 5) / lag(idx, 125) - 1, np.nan),
           "reversal 5d": np.where(elig, -(idx / lag(idx, 5) - 1), np.nan),
           "noise": np.where(elig, np.random.default_rng(3).standard_normal(idx.shape), np.nan)}


def rank_ic(F, R):                                           # Spearman across stocks, one number per date
    ok = np.isfinite(F) & np.isfinite(R)
    a, b = pd.DataFrame(np.where(ok, F, np.nan)).rank(axis=1).to_numpy(), pd.DataFrame(np.where(ok, R, np.nan)).rank(axis=1).to_numpy()
    a, b = a - np.nanmean(a, axis=1, keepdims=True), b - np.nanmean(b, axis=1, keepdims=True)
    return np.nansum(a * b, axis=1) / np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))


def lead_ret(k):                                             # return earned on day t+k by the stock held at t (NaN if the stock is gone)
    arr = g.r_id if k == 1 else g.r
    same = np.vstack([g.sid[k:], np.full((k, g.sid.shape[1]), -2)]) == g.sid
    return np.where(same, np.vstack([arr[k:], np.full((k, arr.shape[1]), np.nan)]), np.nan)


print("Part A. IC by lag (x1e-3), mean over Y01-Y12")
print(f"{'lag':>4} " + " ".join(f"{n:>15}" for n in signals))
for k in (1, 2, 3, 5, 10, 20, 40):
    R = lead_ret(k)
    print(f"{k:>4} " + " ".join(f"{1e3 * np.nanmean(rank_ic(F, R)[START:]):>15.2f}" for F in signals.values()))

print("\nPart B. the horizon trap: momentum IC against the t+1..t+20 compounded return")
acc = np.zeros(idx.shape)
for k in range(1, 21):
    arr = g.r_id if k == 1 else g.r
    same = np.vstack([g.sid[k:], np.full((k, g.sid.shape[1]), -2)]) == g.sid
    acc += np.where(same, np.log1p(np.nan_to_num(np.vstack([arr[k:], np.zeros((k, arr.shape[1]))]))), 0.0)
fwd20 = np.expm1(acc)
ic = rank_ic(signals["momentum 120/5"], fwd20)[START:]
ic = ic[np.isfinite(ic)]
naive_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
honest_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic) / 20))
print(f"IC(20d) = {1e3 * ic.mean():.2f}e-3 | naive t = {naive_t:.2f} | honest t (overlap-adjusted) = {honest_t:.2f}")
