"""E8.1 demo: volatility targeting, Kelly, and the leverage cap, on the Ground-Truth Market.

Run (numpy + pandas only, about 12 s):
    python3 course_lab/demos/e8_1_vol_target.py

Part A  vol_target(): reproduces outputs/L1/sizing.json (market 0.50 -> 0.63, max DD -46.9% -> -26.7%; momentum book 0.54 -> 0.53)
Part B  the same-day bug: scale today's return by a volatility that already contains today's return (what a lazy prompt writes)
Part C  Kelly: leverage = Sharpe / vol; growth versus Kelly fraction; the Monte Carlo of sizing.json replayed with the same seed
Part D  the leverage cap: the smallest of risk appetite, broker margin and the crash cap (crash cap in the market's own worst day)
Part E  the dial's lag: how long a 60-day window needs to notice that volatility has doubled, and what the window choice costs
Part F  the volatility floor: a very quiet name must not imply an absurd position

Everything here is simulated data except where a line says [MATH] or [ILLUSTRATIVE]. Not investment advice.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402

START = 252
SIZING = json.loads((LAB / "outputs" / "L1" / "sizing.json").read_text())


# ----------------------------------------------------------------------------------------------
def vol_target(r: pd.Series, target=0.10, window=60, cap=3.0, vol_floor=0.0, lag=1):
    """Leverage_t = target / (trailing vol known BEFORE day t), capped. Returns (scaled returns, leverage).

    lag=1 is the honest version: the volatility estimate stops at yesterday's close.
    lag=0 is the bug: the estimate includes the return it is about to scale."""
    vol = r.rolling(window).std().shift(lag) * math.sqrt(252)   # ◀ yesterday's volatility, not today's
    vol = vol.clip(lower=vol_floor)                             # ◀ the floor (desk trick, later)
    lev = (target / vol).clip(upper=cap).fillna(0.0)            # ◀ cap leverage; no estimate yet means no position
    return lev * r, lev


g = gtm.generate()
pit = (g.sid >= 0) & (g.age >= 1)
elig = pit & (g.age >= 130)
idx = g.adjusted_index()
past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
mom_w = S.decile_long_short(np.where(elig, skip / past - 1, np.nan), elig, 0.1, 5)
mom_net = gtm.pnl_from_weights(g, mom_w, "t+1_open")["net"]
streams = {"market": pd.Series(g.mkt), "momentum book (net)": pd.Series(mom_net)}

# ----------------------------------------------------------------------------------------------
print("PART A: vol_target(target 10%, 60-day window, lag 1, cap 3x) vs outputs/L1/sizing.json")
ref = {"market": SIZING["vol_targeting"]["market_long_only"], "momentum book (net)": SIZING["vol_targeting"]["momentum_longshort_net"]}
print(f"  {'stream':<22}{'':<10}{'Sharpe':>7}{'CAGR':>8}{'vol':>7}{'maxDD':>8}{'underwater':>12}   matches sizing.json")
for name, r in streams.items():
    y, lev = vol_target(r)
    for label, x, key in (("raw", r, "raw"), ("targeted", y, "vol_targeted_10pct")):
        ts = qk.tear_sheet(x.to_numpy(), start=START)
        print(f"  {name:<22}{label:<10}{ts['sharpe']:>7.2f}{ts['cagr_pct']:>7.1f}%{ts['vol_pct']:>6.1f}%{ts['max_dd_pct']:>7.1f}%{ts['longest_underwater_days']:>10} d   {ts == ref[name][key]}")
roll = lambda x: pd.Series(x[START:]).rolling(60).std().dropna() * math.sqrt(252) * 100
y, lev = vol_target(streams["market"])
rr, rt = roll(streams["market"].to_numpy()), roll(y.to_numpy())
print(f"  market rolling 60-day vol range: raw {rr.min():.1f}-{rr.max():.1f}%  ->  targeted {rt.min():.1f}-{rt.max():.1f}%   (sizing.json: {ref['market']['rolling_vol_range_raw_pct']} -> {ref['market']['rolling_vol_range_targeted_pct']})")
print(f"  market leverage used: mean {lev[START:].mean():.2f}x  min {lev[START:].min():.2f}x  max {lev[START:].max():.2f}x  days at the 3x cap {int((lev[START:] >= 3.0 - 1e-9).sum())}")

# ----------------------------------------------------------------------------------------------
print("\nPART B: the same-day bug (lag=0). Same function, one argument different.")
for name, r in streams.items():
    honest = qk.tear_sheet(vol_target(r, lag=1)[0].to_numpy(), start=START)
    bug = qk.tear_sheet(vol_target(r, lag=0)[0].to_numpy(), start=START)
    print(f"  {name:<22} honest lag=1: Sharpe {honest['sharpe']:.2f}, maxDD {honest['max_dd_pct']:.1f}%   |   same-day lag=0: Sharpe {bug['sharpe']:.2f}, maxDD {bug['max_dd_pct']:.1f}%")
print("  The bug barely moves the result here, so the result cannot warn you. A test can:")


def leverage_ignores_todays_return(r: pd.Series, t: int, lag: int) -> bool:
    """Change ONLY day t's return. The leverage applied to day t must not change."""
    changed = r.copy()
    changed.iloc[t] *= 3                                             # change ONLY day t's return
    return vol_target(r, lag=lag)[1].iloc[t] == vol_target(changed, lag=lag)[1].iloc[t]


mkt600 = pd.Series(g.mkt[:600])
print(f"  leverage_ignores_todays_return(lag=1): {leverage_ignores_todays_return(mkt600, 400, 1)}")
print(f"  leverage_ignores_todays_return(lag=0): {leverage_ignores_todays_return(mkt600, 400, 0)}")

# ----------------------------------------------------------------------------------------------
print("\nPART C: Kelly. For one asset with Sharpe SR and volatility vol, full-Kelly leverage f* = SR / vol  [MATH]")
sr, vol = SIZING["kelly"]["assumed_sharpe"], SIZING["kelly"]["assumed_vol_pct"] / 100
mu = sr * vol
f_star = mu / vol ** 2
print(f"  SR {sr}, vol {vol:.0%}: mu = {mu:.2%}/yr, f* = {f_star:.1f}x")
growth = {f"{m}x_kelly": round(100 * (m * f_star * mu - (m * f_star) ** 2 * vol ** 2 / 2), 2) for m in (0.25, 0.5, 1.0, 1.5, 2.0, 2.5)}
print("  growth rate g(f) = f*mu - (f*vol)^2/2, % per year:", growth, "  matches sizing.json:", growth == SIZING["kelly"]["analytic_growth_pct_per_year"])
rng = np.random.default_rng(9)                                       # the seed sizing.json used
mc = {}
for m in (0.5, 1.0, 2.0):
    lev_k, cagr, ruined = m * f_star, [], 0
    for _ in range(1000):
        x = mu / 252 + vol / math.sqrt(252) * rng.standard_t(4, 2520) / math.sqrt(2)       # fat-tailed daily returns, 10 years
        w = np.cumprod(np.maximum(1 + lev_k * x, 0.0))
        if w[-1] <= 0:
            cagr.append(-100.0); ruined += 1; continue
        cagr.append(100 * (w[-1] ** 0.1 - 1))
        ruined += (w / np.maximum.accumulate(w) - 1).min() < -0.5
    mc[f"{m}x_kelly"] = {"leverage": round(lev_k, 1), "median_cagr_pct": round(float(np.median(cagr)), 1), "prob_drawdown_over_50pct": round(100 * ruined / 1000, 1)}
    print(f"  {m}x Kelly = {lev_k:.0f}x leverage: median CAGR {mc[f'{m}x_kelly']['median_cagr_pct']}%, P(drawdown over 50% within 10 years) = {mc[f'{m}x_kelly']['prob_drawdown_over_50pct']}%")
print("  matches sizing.json Monte Carlo:", mc == SIZING["kelly"]["monte_carlo_10y_fat_tails"])
for name, r in streams.items():
    sr_b = qk.sharpe(r.to_numpy()[START:])
    vol_b = qk.annualized_vol(r.to_numpy()[START:])
    print(f"  naive Kelly from the {name} backtest: Sharpe {sr_b:.2f} / vol {vol_b:.1%} = {sr_b / vol_b:.1f}x leverage")
print("  [MATH] if the TRUE Sharpe is 0.5 but a 12-year backtest says 1.06 (the extremes of parallel_universes.json):")
f_meas, f_true = 1.06 / vol, 0.5 / vol
g_true = f_meas * 0.5 * vol - (f_meas * vol) ** 2 / 2
print(f"    Kelly on the measured Sharpe = {f_meas:.1f}x; Kelly on the true Sharpe = {f_true:.1f}x; you run {f_meas / f_true:.2f}x the true Kelly; true growth = {g_true * 100:.1f}% per year")

# ----------------------------------------------------------------------------------------------
print("\nPART D: the leverage cap is the smallest of three numbers  [MATH on a SIM input]")
def leverage_cap(appetite, broker_margin, worst_day, loss_budget=0.5, crash_multiple=2.0):
    crash_cap = loss_budget / (crash_multiple * abs(worst_day))      # a crash of k x the worst day must cost <= the loss budget
    caps = {"risk appetite": appetite, "broker margin": broker_margin, "crash cap": crash_cap}
    return min(caps.values()), caps
worst = float(g.mkt[START:].min())
cap, caps = leverage_cap(appetite=3.0, broker_margin=4.0, worst_day=worst)
print(f"  worst market day in the sample: {worst:.2%}  (var_tails.json: -10.83%)")
print("  caps:", {k: round(v, 2) for k, v in caps.items()}, "->", f"max leverage = {cap:.2f}x   (appetite and margin are ILLUSTRATIVE inputs)")
print(f"  loss budget 50% / (1.0 x worst day) = {0.5 / abs(worst):.2f}x ;  / (2.0 x worst day) = {0.5 / (2 * abs(worst)):.2f}x")
print(f"  textbook example [FACT-TBC, attribution and 23% input unverified]: 0.5 / 0.23 = {0.5 / 0.23:.2f}x")

# ----------------------------------------------------------------------------------------------
print("\nPART E: the dial's lag. Volatility doubles on day 1; what does the dial see?  [MATH + simulated check]")
sigma, window, lam = 0.01, 60, 0.94
calm = np.tile([sigma, -sigma], 100)                                  # exactly +/-1% a day: trailing std = 1%
wild = np.tile([2 * sigma, -2 * sigma], 100)                          # then exactly +/-2% a day
series = pd.Series(np.concatenate([calm, wild]))
roll_vol = series.rolling(window).std()
ewma_vol = (series ** 2).ewm(alpha=1 - lam, adjust=False).mean() ** 0.5
print(f"  {'days after the jump':>20}{'60-day std sees':>18}{'risk actually run':>20}{'EWMA 0.94 sees':>17}{'risk actually run':>20}")
for k in (1, 5, 10, 25, 60):
    t = len(calm) + k - 1
    sees, sees_e = roll_vol.iloc[t] / sigma, ewma_vol.iloc[t] / sigma
    closed = math.sqrt(((window - k) + 4 * k) / window)
    print(f"  {k:>20}{sees:>17.2f}x{2 / sees:>19.2f}x{sees_e:>16.2f}x{2 / sees_e:>19.2f}x     (closed form for the 60-day std: {closed:.2f}x)")
print("  'sees' = the dial's volatility estimate as a multiple of the old 1% a day; true volatility is 2.00x. 'risk actually run' = true vol / what the dial thinks, as a multiple of the target (1.00x = on target).")

print("\n  window choice (each row is a trial: write them all down). Market, target 10%, cap 3x, lag 1:")
for w in (5, 10, 20, 60):
    ts_w = qk.tear_sheet(vol_target(streams["market"], window=w)[0].to_numpy(), start=START)
    print(f"    {w:>2}-day window: Sharpe {ts_w['sharpe']:.2f}, max drawdown {ts_w['max_dd_pct']:.1f}%")

# ----------------------------------------------------------------------------------------------
print("\nPART F: the volatility floor  [ILLUSTRATIVE inputs, [MATH] arithmetic]")
risk_budget, quiet, normal, floor, gap = 0.001, 0.04, 0.30, 0.15, -0.20
for label, v in (("normal name, 30% vol", normal), ("quiet name, 4% vol, no floor", quiet), ("quiet name, 4% vol, floor 15%", max(quiet, floor))):
    daily = v / math.sqrt(252)
    weight = risk_budget / daily
    print(f"  {label:<32} weight = 0.1% daily risk budget / {daily:.4f} daily vol = {weight:>6.1%} of the book;  a {gap:.0%} overnight gap costs {weight * abs(gap):.1%} of the book")
