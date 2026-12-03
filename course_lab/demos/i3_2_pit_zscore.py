"""I3.2 demo: three z-scores of one trending series, and the truncation test that tells them apart.

Run (numpy + pandas only, under 2 s):
    python3 course_lab/demos/i3_2_pit_zscore.py

A seeded random walk with drift stands in for log price (nothing real). For day t we compute the z-score three ways and then do what the
truncation test does: delete every day after t, recompute, and compare. A point-in-time z-score cannot change; a full-sample one must.
Part A  what each z-score used (mean, std, last day of data)
Part B  the truncation test on each; the largest change in any z-score at or before the cut-off
Part C  the same trap with a GLOBAL scaler on a cross-section: a monotone transform cannot change a ranking, so it cannot leak into one
Simulated data. Not investment advice.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
x = pd.Series(np.cumsum(rng.normal(0.0004, 0.01, 1500)))              # 'log price': a random walk with drift
T = 400


def zscores(s: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"expanding": (s - s.expanding(60).mean()) / s.expanding(60).std(),
                         "rolling_252": (s - s.rolling(252).mean()) / s.rolling(252).std(),
                         "full_sample": (s - s.mean()) / s.std()})              # <- uses every day, the future included


full = zscores(x)
print("Part A. day", T, "of", len(x))
print(pd.DataFrame({"z on day t": full.loc[T], "mean used": [x[:T + 1].mean(), x[T - 251:T + 1].mean(), x.mean()],
                    "std used": [x[:T + 1].std(), x[T - 251:T + 1].std(), x.std()], "last day seen": [T, T, len(x) - 1]}).round(3))

cut = zscores(x[: T + 1])                                                       # the future deleted
gap = (full.loc[:T] - cut.loc[:T]).abs().max()
print("\nPart B. truncation test: largest change in any z-score on days <= t when the data after t is deleted")
print(gap.apply(lambda v: f"{v:.6f}  {'PASS' if v < 1e-12 else 'FAIL'}").to_string())

cs = rng.normal(size=500)                                                       # one date, 500 stocks
glob = (cs - cs.mean()) / cs.std()
same = (np.argsort(np.argsort(cs)) == np.argsort(np.argsort(glob))).all()
print("\nPart C. a global scaler on one cross-section keeps every rank:", same)
