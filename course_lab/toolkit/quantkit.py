"""quantkit: a small, tested returns & drawdown toolkit (course lessons E2.4-E2.6).

One file, NumPy + pandas only. Every function takes simple periodic returns
(r_t = P_t / P_{t-1} - 1) as a list, NumPy array or pandas Series and refuses bad input
loudly: NaN, inf or a return below -100% raises ValueError. No silent fillna(0).

Conventions (they match course_lab/gtm.py::stats, so Strategy Zero reproduces exactly):
  * 252 trading periods per year. The SAME constant annualises vol, Sharpe and CAGR;
    pass periods_per_year=12 for monthly data, never 252.
  * Sharpe = mean / std * sqrt(periods_per_year), std with ddof=1, risk-free rate = 0
    (subtract your cash return first if you want an excess-return Sharpe).
    A constant return series has no volatility, so its Sharpe is NaN (not 1e16).
  * CAGR = final_wealth ** (periods_per_year / n) - 1. Compounded, never mean * 252.
  * wealth[t] = value of $1 after period t. Drawdown = wealth / running_peak - 1, and the
    running peak INCLUDES the starting $1. (gtm.stats starts its peak at the first day's
    wealth, which is identical unless the series opens with a loss. See E2.6.)
  * Longest underwater = longest run of consecutive periods with drawdown < 0 (trading days).
  * tear_sheet(..., start=252) drops the Y00 warm-up year, exactly as the course does.

Tested by test_quantkit.py:  uv run pytest course_lab/toolkit -q
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "TRADING_DAYS", "returns_from_prices", "wealth_index", "drawdown_series", "max_drawdown",
    "longest_underwater_days", "cagr", "annualized_vol", "sharpe", "tear_sheet",
]

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Input discipline: fail loudly, never fill silently
# ---------------------------------------------------------------------------
def _clean(returns, name: str = "returns") -> np.ndarray:
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {x.shape}")
    if x.size == 0:
        raise ValueError(f"{name} is empty")
    bad = ~np.isfinite(x)
    if bad.any():
        raise ValueError(f"{name} has NaN/inf at positions {np.flatnonzero(bad)[:5].tolist()}")
    if (x < -1.0).any():
        raise ValueError(f"{name} has a return below -100%: that is a data error, not a result")
    return x


def _like(returns, values: np.ndarray):
    """Hand back a Series (same index) if we were given one, else an array."""
    if isinstance(returns, pd.Series):
        return pd.Series(values, index=returns.index)
    return values


# ---------------------------------------------------------------------------
# Returns, wealth, drawdown
# ---------------------------------------------------------------------------
def returns_from_prices(prices, gaps: str = "raise"):
    """Simple returns from ONE price path. A missing price raises unless gaps="ffill".

    gaps="ffill" carries the last price forward, so the move shows up on the day the price
    comes back: the compounded total still equals last / first - 1. Leading gaps always raise.
    """
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("prices must be 1-D with at least 2 points")
    if np.isinf(p).any() or (p[~np.isnan(p)] <= 0).any():
        raise ValueError("prices must be finite and positive")
    if np.isnan(p).any():
        if gaps != "ffill":
            raise ValueError(f"prices has {int(np.isnan(p).sum())} missing value(s); fix the data or pass gaps='ffill'")
        last_valid = np.maximum.accumulate(np.where(np.isnan(p), 0, np.arange(p.size)))
        p = p[last_valid]
        if np.isnan(p[0]):
            raise ValueError("prices starts with a gap; there is no first price to compound from")
    r = p[1:] / p[:-1] - 1.0
    if isinstance(prices, pd.Series):
        return pd.Series(r, index=prices.index[1:])
    return r


def _wealth(x: np.ndarray) -> np.ndarray:
    """The ONE place wealth is compounded. Every statistic below calls this."""
    return np.cumprod(1.0 + x)


def wealth_index(returns):
    """Value of $1 after each period: cumprod(1 + r). Compounded, never 1 + sum(r)."""
    return _like(returns, _wealth(_clean(returns)))


def _drawdown(x: np.ndarray) -> np.ndarray:
    wealth = _wealth(x)
    peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]     # peak includes the starting $1
    return wealth / peak - 1.0


def drawdown_series(returns):
    """wealth / running_peak - 1. Always between -1 and 0. The peak includes the starting $1."""
    return _like(returns, _drawdown(_clean(returns)))


def max_drawdown(returns) -> float:
    """Worst peak-to-trough fall, as a negative fraction (-0.195 means -19.5%)."""
    return float(_drawdown(_clean(returns)).min())


def longest_underwater_days(returns) -> int:
    """Longest run of consecutive periods spent below a previous peak (trading days)."""
    under = _drawdown(_clean(returns)) < 0
    edges = np.diff(np.concatenate(([False], under, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


# ---------------------------------------------------------------------------
# Annualised statistics: one constant, used everywhere
# ---------------------------------------------------------------------------
def cagr(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate from the actual compounded wealth."""
    x = _clean(returns)
    final = float(_wealth(x)[-1])
    years = x.size / periods_per_year
    return final ** (1.0 / years) - 1.0 if final > 0 else -1.0


def annualized_vol(returns, periods_per_year: int = TRADING_DAYS) -> float:
    x = _clean(returns)
    if x.size < 2:
        return float("nan")
    return float(x.std(ddof=1) * math.sqrt(periods_per_year))


def sharpe(returns, periods_per_year: int = TRADING_DAYS) -> float:
    """mean / std * sqrt(periods_per_year); NaN if there is no variation to divide by."""
    x = _clean(returns)
    if x.size < 2 or np.ptp(x) == 0.0:     # constant series: float noise would give Sharpe ~ 1e16
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(periods_per_year))


def tear_sheet(returns, start: int = 0, periods_per_year: int = TRADING_DAYS) -> dict:
    """The six headline numbers, same keys and rounding as course_lab/gtm.py::stats."""
    x = _clean(np.asarray(returns, dtype=float)[start:])
    wealth = _wealth(x)
    return {
        "sharpe": round(sharpe(x, periods_per_year), 2),
        "cagr_pct": round(cagr(x, periods_per_year) * 100, 1),
        "vol_pct": round(annualized_vol(x, periods_per_year) * 100, 1),
        "max_dd_pct": round(max_drawdown(x) * 100, 1),
        "longest_underwater_days": longest_underwater_days(x),
        "final_wealth": round(float(wealth[-1]), 3),
    }
