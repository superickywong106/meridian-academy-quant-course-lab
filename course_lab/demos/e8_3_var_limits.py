"""E8.3 demo: five ways to compute a 99% one-day VaR, a breach test, expected shortfall, and a stress that VaR cannot see.

Run (needs the `arch` library for Part C; numpy, pandas and scipy come with it):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with arch python course_lab/demos/e8_3_var_limits.py

Asset: the market factor return of the Ground-Truth Market, seed 3, evaluation Y01-Y12 (3,024 days).
Part A  normal VaR on the whole sample (reproduces outputs/L1/var_tails.json: 40 breaches vs 30.24 expected)
Part B  what a breach costs: expected shortfall, worst day, days beyond 4 sigma
Part C  five VaR lines, each tested the same way: breaches, likelihood-ratio p-value, average breach size
Part D  VaR next to a named stress, in the same units
Part E  the sign / horizon / look-ahead checks an AI coding assistant's VaR function should pass
Simulated data. Not investment advice.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats as st

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

START, Z99 = 252, 2.326
g = gtm.generate()
full = pd.Series(g.mkt)
x = full.iloc[START:].reset_index(drop=True)
ref = json.loads((LAB / "outputs" / "L1" / "var_tails.json").read_text())


def breach_test(returns: pd.Series, var_line, p: float = 0.01) -> dict:
    """Did the VaR line get broken as often as it promised? Likelihood-ratio test, p-value from chi-square(1)."""
    b = (returns < var_line).to_numpy()
    n, k = len(b), int(b.sum())
    ph = k / n
    ll0 = (n - k) * math.log(1 - p) + k * math.log(p)
    ll1 = (n - k) * math.log(1 - ph) + (k * math.log(ph) if k else 0.0)
    lr = -2 * (ll0 - ll1)
    size = float((returns[b] / pd.Series(np.asarray(var_line), index=returns.index)[b]).mean())
    return {"breaches": k, "expected": round(p * n, 1), "p_value": round(math.erfc(math.sqrt(lr / 2)), 4), "avg_breach_over_var": round(size, 2)}


# ----------------------------------------------------------------------------------------------
print("PART A: normal VaR = mean - 2.326 x std, one number for the whole sample")
var_n = x.mean() - Z99 * x.std(ddof=0)
a = breach_test(x, var_n)
print(f"  VaR99 = {var_n:.2%}   breaches {a['breaches']} vs {a['expected']} expected   (var_tails.json: {ref['normal_var99_pct']}%, {ref['breaches']} vs {ref['expected_breaches']})")

# ----------------------------------------------------------------------------------------------
print("\nPART B: VaR says WHERE the line is. It does not say how far past it a bad day goes.")
es = x[x < var_n].mean()
print(f"  expected shortfall (average return on the {a['breaches']} breach days): {es:.2%} = {es / var_n:.2f}x the VaR")
print(f"  worst day: {x.min():.2%} = {x.min() / var_n:.1f}x the VaR = {ref['worst_day_in_sigmas']} sigma;  days beyond 4 sigma: {(x < -4 * x.std(ddof=0)).sum()} (a normal distribution expects {ref['normal_expected_days_beyond_4_sigma']})")

# ----------------------------------------------------------------------------------------------
print("\nPART C: five VaR lines. Lines 2-5 use only data known at the previous close.")
lines = {}
lines["1 normal, whole sample (in-sample)"] = pd.Series(var_n, index=x.index)
lines["2 normal, rolling 252 days"] = (-Z99 * full.rolling(252).std().shift(1))[START:].reset_index(drop=True)
lines["3 historical, last 504 days"] = full.rolling(504).quantile(0.01).shift(1)[START:].reset_index(drop=True)
lines["4 EWMA 0.94 (normal)"] = (-Z99 * ((full ** 2).ewm(alpha=0.06, adjust=False).mean().shift(1) ** 0.5))[START:].reset_index(drop=True)
# 5: GARCH(1,1) with Student-t errors from the arch library; refit once a year on data to date, parameters then held fixed
pct = full * 100
T = len(full)
var_g, mu_g, nu_g = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
for t0 in range(START, T, 252):
    res = arch_model(pct.iloc[:t0], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    t1 = min(t0 + 252, T)
    fixed = arch_model(pct.iloc[:t1], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(res.params)
    var_g[t0:t1] = fixed.conditional_volatility.iloc[t0:t1].to_numpy()    # sigma_t uses information up to t-1
    mu_g[t0:t1], nu_g[t0:t1] = res.params["mu"], res.params["nu"]
q = mu_g + var_g * st.t.ppf(0.01, nu_g) * np.sqrt((nu_g - 2) / nu_g)      # standardised-t quantile, in percent
lines["5 GARCH(1,1)-t, refit yearly"] = pd.Series(q[START:] / 100)
print(f"  GARCH-t degrees of freedom the library recovers: {np.nanmean(nu_g):.2f}   (the market was built with Student-t shocks, df = 4)")
print(f"  {'VaR line':<38}{'breaches':>9}{'expected':>9}{'p-value':>9}{'avg breach / VaR':>18}")
table = {}
for name, line in lines.items():
    r = breach_test(x, line)
    table[name] = r
    print(f"  {name:<38}{r['breaches']:>9}{r['expected']:>9}{r['p_value']:>9.4f}{r['avg_breach_over_var']:>17.2f}x")
print("  p-value below 0.05 = the line is broken more (or less) often than it promised.")

# ----------------------------------------------------------------------------------------------
print("\nPART D: pair the VaR with a named stress, in the same units (loss as a multiple of the 1-day VaR)")
log = np.log1p(full)
r10 = np.expm1(log.rolling(10).sum())[START:]
crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year)
crash = float(np.prod(1 + g.mkt[crash0:crash0 + g.cfg.crash_days]) - 1)
wealth = np.cumprod(1 + x.to_numpy())
mdd = float((wealth / np.maximum.accumulate(wealth) - 1).min())
vol2 = 2 * (-var_n) * math.sqrt(10)                                     # [MATH] volatility doubles for ten days
scen = [("Worst day repeats", float(x.min())), ("Worst 10 days in the sample", float(r10.min())),
        ("Replay the Y05 crash window (45 days)", crash), ("Volatility x2 for 10 days  [MATH]", -vol2), ("Market peak-to-trough", mdd)]
print(f"  1-day 99% VaR = {var_n:.2%}")
for name, loss in scen:
    print(f"  {name:<40}{loss:>9.2%}   {loss / var_n:>5.1f}x VaR")
print(f"  10-day VaR by the square-root-of-time rule = {var_n * math.sqrt(10):.2%};  the worst 10 days were {r10.min() / (var_n * math.sqrt(10)):.2f}x that")

# ----------------------------------------------------------------------------------------------
print("\nPART E: three checks for any VaR function an AI coding assistant hands you")


def var99(returns, window=None, lag=1):
    """SKETCH of a correct signature: positive-loss convention, explicit window, explicit lag."""
    s = pd.Series(returns)
    sd = s.rolling(window).std() if window else pd.Series(s.std(ddof=0), index=s.index)
    mu = s.rolling(window).mean() if window else pd.Series(s.mean(), index=s.index)
    return (-(mu - Z99 * sd)).shift(lag if window else 0)                 # positive number = loss


v = var99(x.to_numpy(), window=252)
print("  1. sign: VaR is a positive loss number:", bool((v.dropna() > 0).all()))
v10 = v * math.sqrt(10)
print(f"  2. horizon: the 10-day number is {v10.dropna().iloc[-1] / v.dropna().iloc[-1]:.2f}x the 1-day number (sqrt(10) = {math.sqrt(10):.2f}), and says so in the name")
t = 1000
changed = x.copy()
changed.iloc[t] *= 3
print("  3. look-ahead: the line applied to day t does not move when day t's return changes:", bool(v.iloc[t] == var99(changed.to_numpy(), window=252).iloc[t]))
