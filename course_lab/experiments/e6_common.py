"""Shared helpers for the Module E6 experiments (first strategies on the Ground-Truth Market).

Not run directly. Imported by e6_trend.py, e6_reversion.py, e6_ranking.py, e6_baselines.py,
e6_sensitivity.py and e6_evaluate.py, which all run from the repo root, for example:

    python3 course_lab/experiments/e6_trend.py

Conventions (same as course_lab/l1_experiments.py):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days.
  * Y00 is warm-up; every statistic covers evaluation years Y01-Y12 (index 252 onward, START = 252).
  * Weights decided at close t trade at the next open (the T+1 rule): execution = "t+1_open".
  * Scores come from course_lab/toolkit/quantkit.py (252-day year, ddof=1, compounded CAGR,
    drawdown peak includes the starting $1), which reproduces gtm.stats on the course series.
  * gtm.py, strategies.py, l1_experiments.py, toolkit/* and the existing outputs are imported or read,
    never edited. Outputs of this module go to course_lab/outputs/L1/e6/.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402

START = 252                      # Y00 is the warm-up year
OUT = os.path.join(LAB, "outputs", "L1", "e6")
L1 = os.path.join(LAB, "outputs", "L1")
CRASH_START = 1335               # int(crash_start_year 5.3 * 252): first day of the synthetic crash
CRASH_END = 1380                 # crash_days = 45, so the crash window is [1335, 1380)


def setup():
    """Generate the market once. Returns (g, pit): pit[t, i] is True for stocks that really traded on day t."""
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    return g, pit


def save_json(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame, index: bool = True) -> None:
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=index, float_format="%.4f")


def load_l1(name: str):
    with open(os.path.join(L1, name)) as f:
        return json.load(f)


def tear(x, start: int = START) -> dict:
    """The six headline numbers (Sharpe, CAGR, vol, max drawdown, longest underwater, final wealth)."""
    return qk.tear_sheet(x, start=start)


def month_labels(n: int) -> list[str]:
    return [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(n)]


def monthly_curves(series: dict[str, np.ndarray]) -> pd.DataFrame:
    """Daily returns -> growth of $1 at the end of each 21-trading-day 'month' (12 per 252-day year)."""
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v)[START:]) for k, v in series.items()})
    ends = np.arange(20, len(df), 21)
    df = df.iloc[ends].reset_index(drop=True)
    df.index = month_labels(len(df))
    df.index.name = "month"
    return df


def monthly_worst_drawdown(series: dict[str, np.ndarray]) -> pd.DataFrame:
    """Worst drawdown reached inside each 21-day month (daily drawdown, so depth is not under-stated)."""
    cols = {}
    for k, v in series.items():
        w = np.cumprod(1 + np.asarray(v)[START:])
        dd = w / np.maximum.accumulate(np.concatenate(([1.0], w)))[1:] - 1
        n = len(dd) // 21
        cols[k] = dd[: n * 21].reshape(n, 21).min(axis=1)
    df = pd.DataFrame(cols)
    df.index = month_labels(len(df))
    df.index.name = "month"
    return df


def alpha_beta(x: np.ndarray, m: np.ndarray) -> dict:
    """Ordinary least squares of strategy returns on market returns (daily, then annualised).
    alpha_pct_per_year is the intercept x 252; t_alpha is intercept / its standard error."""
    x, m = np.asarray(x, float), np.asarray(m, float)
    X = np.column_stack([np.ones(len(m)), m])
    coef = np.linalg.lstsq(X, x, rcond=None)[0]
    resid = x - X @ coef
    s2 = resid @ resid / (len(x) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {
        "alpha_pct_per_year": round(float(coef[0] * 252 * 100), 2),
        "beta": round(float(coef[1]), 3),
        "t_alpha": round(float(coef[0] / se[0]), 2),
        "residual_vol_pct": round(float(resid.std(ddof=2) * math.sqrt(252) * 100), 1),
        "corr_with_market": round(float(np.corrcoef(x, m)[0, 1]), 3),
    }


def hold_between_rebalances(g, target: np.ndarray, every: int | None = None, flags: np.ndarray | None = None) -> np.ndarray:
    """Weights decided at close t. On a rebalance day take `target[t]`; on the other days keep the previous
    weights, but drop any stock that has been replaced in its slot (it delisted) to cash.
    Rebalance days: every `every` trading days (t % every == 0), or wherever `flags[t]` is True.
    Both rules look only at the day number, never at tomorrow's data (truncation-safe)."""
    T, N = target.shape
    if flags is None:
        flags = (np.arange(T) % every == 0)
    w = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        if flags[t]:
            cur = target[t].copy()
        elif t:
            cur = np.where(g.sid[t] == g.sid[t - 1], cur, 0.0)
        w[t] = cur
    return w


def month_end_flags(g) -> np.ndarray:
    """True on the last trading day of each calendar month (used only to reproduce the course's monkeys)."""
    d = pd.Series(g.dates)
    return (d.dt.month != d.shift(-1).dt.month).to_numpy()


def momentum_signal(g, pit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The course's 120/5 cross-sectional momentum: return from t-125 to t-5, eligible = tradable and age >= 130.
    Identical to exp_real_edge in l1_experiments.py."""
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    return np.where(elig, skip / past - 1, np.nan), elig


def reversal_signal(g, pit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The planted 5-day reversal: minus the last 5 days' return. Identical to main() in l1_experiments.py."""
    idx = g.adjusted_index()
    past5 = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    uni = pit & (g.age >= 6)
    return np.where(uni, -(idx / past5 - 1), np.nan), uni


def pct(x: float, nd: int = 1) -> float:
    return round(100 * float(x), nd)
