"""I3.5 demo: an exposure tear sheet in about 50 lines. Holdings first, then a returns regression with HAC errors.

Run (Python 3.12 with statsmodels; about 15 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with statsmodels \
        python course_lab/demos/i3_5_exposure_report.py

Book: the LONG LEG of the course's 120/5 momentum (top decile, long-only, weekly, next open, gross of costs): the 'winner' whose Sharpe beats the market.
Part A  the alpha report: Sharpe and CAGR against the market
Part B  holdings view: net sector bet (% of capital) and beta (sum of weight x trailing 126-day beta)
Part C  returns view: gross daily returns on the market, nine sector excess returns and a size factor; ordinary versus Newey-West (HAC, 5 lags) t-stats
Factors are built from the simulator, point-in-time (see outputs/L2/i3/exposure.json). Matches exposure_regression.csv for book B1.
Simulated data. Not investment advice.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402

warnings.filterwarnings("ignore")
START = 252
g = gtm.generate()
idx = g.adjusted_index()
lag = lambda a, k: np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])
elig = (g.sid >= 0) & (g.age >= 1) & (g.age >= 130)
mom = np.where(elig, lag(idx, 5) / lag(idx, 125) - 1, np.nan)
W = S.decile_long_short(mom, elig, 0.1, 5)
W = np.where(W > 0, W, 0.0)                                                         # long leg only: sums to 1.0
gross = gtm.pnl_from_weights(g, W, "t+1_open")["gross"]

mk = qk.tear_sheet(g.mkt, start=START)
bk = qk.tear_sheet(gross, start=START)
print(f"Part A. long-only momentum: Sharpe {bk['sharpe']} CAGR {bk['cagr_pct']}%  |  market: Sharpe {mk['sharpe']} CAGR {mk['cagr_pct']}%   -> 'beats the market'")

R = pd.DataFrame(g.r)
beta = (R.rolling(126, min_periods=100).cov(pd.Series(g.mkt)) / pd.Series(g.mkt).rolling(126, min_periods=100).var().to_numpy()[:, None]).to_numpy()
rows = [t for t in range(START, len(W)) if t % 5 == 0 and W[t].sum() > 0]
sec_net = np.array([[W[t][g.sector[t] == s].sum() for s in range(10)] for t in rows])
print(f"Part B. holdings: beta {np.mean([np.nansum(W[t] * beta[t]) for t in rows]):.2f} | largest sector bet {100 * np.abs(sec_net).max(1).mean():.1f}% of capital on average, "
      f"{100 * np.abs(sec_net).max():.1f}% at worst")

r, ok = np.nan_to_num(g.r), elig & np.isfinite(g.r)
ew = np.where(ok, r, 0).sum(1) / ok.sum(1)
F = {"market": g.mkt}
for s in range(9):
    m = ok & (g.sector == s)
    F[f"sector_{s}"] = np.where(m, r, 0).sum(1) / np.maximum(m.sum(1), 1) - ew
cap = lag(g.cap_bn, 1)
lo, hi = (np.nanpercentile(np.where(ok, cap, np.nan), q, axis=1)[:, None] for q in (33.3, 66.7))
sm_, bg = ok & (cap <= lo), ok & (cap >= hi)
F["size_smb"] = np.where(sm_, r, 0).sum(1) / sm_.sum(1) - np.where(bg, r, 0).sum(1) / bg.sum(1)
X = sm.add_constant(pd.DataFrame(F).iloc[START:].to_numpy())
y = gross[START:]
ols, hac = sm.OLS(y, X).fit(), sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
names = ["alpha"] + list(F)
big = max(range(2, 11), key=lambda i: abs(hac.params[i]))
print("Part C. returns regression (gross daily returns)")
print(f"   alpha {hac.params[0] * 252 * 100:+.2f}%/yr | t (ordinary) {ols.tvalues[0]:.2f} | t (HAC) {hac.tvalues[0]:.2f}")
print(f"   market beta {hac.params[1]:.3f} (HAC t {hac.tvalues[1]:.1f}) | R-squared {ols.rsquared:.3f}")
print(f"   largest sector loading {names[big]} {hac.params[big]:+.3f} (HAC t {hac.tvalues[big]:.1f}) | size loading {hac.params[-1]:+.3f} (HAC t {hac.tvalues[-1]:.1f})")
