"""E3.4 demo: three ways to measure volatility on the lab market, one trap (a centered window), and what `arch` adds.

Run (Python 3.12):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with arch python course_lab/demos/e3_4_vol_features.py
    (arch 8.0.0 was current on 2026-10-21; R1 lists it with an NCSA licence)

Uses the Ground-Truth Market's market-factor return `g.mkt` (Y01-Y12, 3,024 days). The lab builds volatility clustering in
(log-vol AR(1), persistence 0.985), so there is something to measure. Everything is [SIM].
Part 1  trailing-21-day, EWMA and GARCH(1,1) volatility: how much do they move, and does one predict tomorrow's |return| better?
        GARCH is fitted on Y01-Y06 and then FROZEN, so Y07-Y12 is a clean out-of-sample test.
Part 2  the trap: a centered 21-day window "predicts" tomorrow better because it contains tomorrow.
Part 3  cost in volatility units: how big is the half-spread next to a stock's daily move?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from arch import arch_model

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

START = 252
g = gtm.generate()
r = pd.Series(g.mkt[START:] * 100, name="mkt_pct")                       # daily market return in percent, Y01-Y12
nxt = r.abs().shift(-1)                                                   # tomorrow's absolute move: what a vol estimate should help with
half = len(r) // 2                                                        # Y01-Y06 | Y07-Y12

print("PART 1: three volatility estimates, all ending at t")
trail = r.rolling(21).std()                                               # window ends at t
ewma = np.sqrt((r ** 2).ewm(alpha=1 - 0.94, adjust=False).mean())          # decay 0.94 is a free parameter we chose
fit = arch_model(r.iloc[:half], vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
frozen = arch_model(r, vol="GARCH", p=1, q=1, dist="t").fix(fit.params)   # same parameters applied to Y07-Y12: no peeking
garch = frozen.conditional_volatility
p = fit.params
print(f"  GARCH(1,1)-t fitted on Y01-Y06: alpha {p['alpha[1]']:.3f}  beta {p['beta[1]']:.3f}  persistence {p['alpha[1]'] + p['beta[1]']:.3f}  tail df {p['nu']:.2f}")
print(f"  rolling 21-day volatility, annualised: min {trail.min() * np.sqrt(252):.1f}%  max {trail.max() * np.sqrt(252):.1f}%   (full-sample {r.std() * np.sqrt(252):.1f}%)")
oos = slice(half, len(r) - 1)
print("  correlation with tomorrow's |return|, Y07-Y12 (out of sample):")
for name, v in [("trailing 21-day", trail), ("EWMA (0.94)", ewma), ("GARCH(1,1), frozen", garch)]:
    print(f"    {name:<20}{v.iloc[oos].corr(nxt.iloc[oos]):.3f}")
print("  All three are within noise of each other here: the simple trailing number is hard to beat for next-day size.")

print("\nPART 2: the centered-window trap")
centered = r.rolling(21, center=True).std()                               # uses 10 FUTURE days
print(f"  correlation with tomorrow's |return|: trailing {trail.iloc[oos].corr(nxt.iloc[oos]):.3f}   centered {centered.iloc[oos].corr(nxt.iloc[oos]):.3f}  <- looks better, cannot be traded")

print("\nPART 3: the half-spread in units of a typical stock's daily move")
m = (g.sid >= 0) & (g.age >= 1)
m[:START] = False
daily_vol_bps = float(pd.DataFrame({"sid": g.sid[m], "r": g.r[m]}).groupby("sid")["r"].std().median()) * 1e4
sp = json.loads((LAB / "outputs" / "L1" / "e3" / "spread_by_cap_bucket.json").read_text())      # written by experiments/e3_microstructure.py
small, large = sp["buckets"][0], sp["buckets"][-1]
for label, hs in [(f"smallest bucket ({small['bucket']})", small["median_half_spread_bps"]),
                  ("all stock-days, median", sp["median_half_spread_bps_all_stock_days"]),
                  (f"largest bucket ({large['bucket']})", large["median_half_spread_bps"])]:
    print(f"  {label:<30} half-spread {hs:>5.1f} bps = {hs / daily_vol_bps:.3f} of a typical stock's daily move ({daily_vol_bps:.0f} bps)")
