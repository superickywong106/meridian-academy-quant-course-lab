"""E8.2 demo: how many independent bets are in three strategies? Correlation, beta-removed correlation, effective bets, and two traps.

Run (numpy + pandas only, about 8 s):
    python3 course_lab/demos/e8_2_one_bet.py

Same basis as outputs/L1/correlation_illusion.json: daily GROSS returns, trade at the next open (T+1), point-in-time universe, Y01-Y12.
Part A  raw correlation and what the market explains
Part B  correlation after removing the market (reproduces correlation_illusion.json)
Part C  effective number of bets from the correlation matrix (PCA), and the one-line formula
Part D  the diversification you actually got
Part E  trap 1: correlating equity curves instead of returns, and a one-line test that catches it
Part F  trap 2: correlations wander; and they look different inside the crash window
Simulated data. Not investment advice.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
g = gtm.generate()
pit = (g.sid >= 0) & (g.age >= 1)
elig = pit & (g.age >= 130)
weights = {"breakout": S.breakout(g, 20, 10, pit), "ma_cross": S.ma_cross(g, 50, 200, pit), "ts_momentum": S.ts_momentum(g, 60, pit)}
rets = {k: gtm.pnl_from_weights(g, w, "t+1_open")["gross"] for k, w in weights.items()}
idx = g.adjusted_index()
past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
rets["momentum_book"] = gtm.pnl_from_weights(g, S.decile_long_short(np.where(elig, skip / past - 1, np.nan), elig, 0.1, 5), "t+1_open")["gross"]
rets["market"] = g.mkt
df = pd.DataFrame(rets).iloc[START:].reset_index(drop=True)
TREND = ["breakout", "ma_cross", "ts_momentum"]
ref = json.loads((LAB / "outputs" / "L1" / "correlation_illusion.json").read_text())

# ----------------------------------------------------------------------------------------------
print("PART A: raw correlation of daily returns")
print(df[TREND + ["market"]].corr().round(2).to_string())
m = df["market"].to_numpy()
for c in TREND:
    beta = np.cov(df[c], m)[0, 1] / m.var(ddof=1)
    print(f"  {c:<12} beta to market {beta:.2f}   share of its variance the market explains (corr squared): {df[c].corr(df['market']) ** 2:.0%}")


# ----------------------------------------------------------------------------------------------
def corr_after_removing_market(frame: pd.DataFrame, market: str = "market") -> pd.DataFrame:
    m = frame[market].to_numpy()
    resid = {}
    for c in frame.columns.drop(market):
        y = frame[c].to_numpy()
        beta = np.cov(y, m)[0, 1] / m.var(ddof=1)         # slope of the strategy on the market
        resid[c] = y - beta * m                           # what is left when the market is taken out
    return pd.DataFrame(resid, index=frame.index).corr()


def effective_bets(corr: np.ndarray) -> float:
    lam = np.linalg.eigvalsh(corr)                         # eigenvalues of the correlation matrix
    return float(lam.sum() ** 2 / (lam ** 2).sum())       # 1 = one bet, n = n independent bets


print("\nPART B: correlation after removing the market")
resid = corr_after_removing_market(df[TREND + ["market"]])
print(resid.round(2).to_string())
ref_name = {"breakout": "breakout_20_10", "ma_cross": "ma_cross_50_200", "ts_momentum": "ts_momentum_60"}
ref_resid = ref["after_removing_market_beta"]
same = all(abs(round(resid.loc[a, b], 2) - ref_resid[ref_name[a]][ref_name[b]]) < 1e-9 for a in TREND for b in TREND)
print("  reproduces correlation_illusion.json (0.69 / 0.79 / 0.80):", same)

# ----------------------------------------------------------------------------------------------
print("\nPART C: effective number of bets")
c3 = df[TREND].corr().to_numpy()
c3r = resid.to_numpy()
c4 = df[TREND + ["momentum_book"]].corr().to_numpy()
rho_bar = float(np.mean([c3[0, 1], c3[0, 2], c3[1, 2]]))
for label, c in (("three trend strategies, raw", c3), ("three trend strategies, market removed", c3r), ("three trend strategies + the momentum book", c4)):
    lam = np.sort(np.linalg.eigvalsh(c))[::-1]
    print(f"  {label:<46} first component {lam[0] / lam.sum():.1%} of the variance  ->  {effective_bets(c):.2f} bets")
print(f"  one-line check: n / (1 + (n-1) x average correlation) = 3 / (1 + 2 x {rho_bar:.3f}) = {3 / (1 + 2 * rho_bar):.2f}   [MATH]")
print("  momentum book's correlation with:", {k: round(float(df['momentum_book'].corr(df[k])), 2) for k in TREND + ["market"]})

# ----------------------------------------------------------------------------------------------
print("\nPART D: the diversification you got")
avg_vol = df[TREND].std().mean() * math.sqrt(252)
ew_vol = df[TREND].mean(axis=1).std() * math.sqrt(252)
print(f"  average single-strategy volatility {avg_vol:.2%};  equal-weight book of all three {ew_vol:.2%};  reduction {1 - ew_vol / avg_vol:.2%}")
print("  [MATH] book volatility as a share of one strategy's, n = 3:  sqrt((1 + (n-1) rho) / n)")
for rho in (0.0, 0.5, 0.9, round(rho_bar, 3)):
    print(f"    rho = {rho:<5} -> {math.sqrt((1 + 2 * rho) / 3):.3f}")

# ----------------------------------------------------------------------------------------------
print("\nPART E: trap 1. Correlating equity curves instead of returns")
wealth = (1 + df).cumprod()
pairs = [("momentum_book", "market"), ("momentum_book", "ma_cross"), ("breakout", "ma_cross")]
print(f"  {'pair':<28}{'correlation of RETURNS':>24}{'correlation of EQUITY CURVES':>30}")
for a, b in pairs:
    print(f"  {a + ' vs ' + b:<28}{df[a].corr(df[b]):>24.2f}{wealth[a].corr(wealth[b]):>30.2f}")


def corr_invariant_to_drift(corr_fn, frame: pd.DataFrame, a: str, b: str, drift=0.0005) -> bool:
    """Add a constant daily return to one strategy. A correlation of returns must not notice."""
    shifted = frame.copy()
    shifted[a] = shifted[a] + drift
    return abs(corr_fn(frame)[a][b] - corr_fn(shifted)[a][b]) < 1e-9


on_returns = lambda f: f.corr()
on_curves = lambda f: (1 + f).cumprod().corr()
print("  test: add +0.05% a day to the momentum book. Does its correlation with the market move?")
print("    on returns:       invariant =", corr_invariant_to_drift(on_returns, df, "momentum_book", "market"))
print("    on equity curves: invariant =", corr_invariant_to_drift(on_curves, df, "momentum_book", "market"),
      f"(moves from {on_curves(df)['momentum_book']['market']:.2f} to {on_curves(df.assign(momentum_book=df['momentum_book'] + 0.0005))['momentum_book']['market']:.2f})")

# ----------------------------------------------------------------------------------------------
print("\nPART F: trap 2. A correlation is an estimate, and it wanders")
for a, b in (("breakout", "ma_cross"), ("ma_cross", "market"), ("momentum_book", "market")):
    rc = df[a].rolling(252).corr(df[b]).dropna()
    print(f"  rolling 252-day correlation {a} vs {b}: {rc.min():.2f} to {rc.max():.2f}")
crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year) - START
cw = df.iloc[crash0:crash0 + g.cfg.crash_days]
print(f"  inside the 45-day crash window (only 45 days: noisy): ma_cross vs market {cw['ma_cross'].corr(cw['market']):.2f}, momentum_book vs market {cw['momentum_book'].corr(cw['market']):.2f}")
