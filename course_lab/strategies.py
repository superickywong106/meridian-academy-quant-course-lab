"""Strategy builders on the Ground-Truth Market. All return target-weight matrices w[t, i]
decided with information up to close t (execution timing is applied later in gtm.pnl_from_weights).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gtm import GTM


def _equal_weight(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(float)
    n = m.sum(axis=1, keepdims=True)
    return np.divide(m, n, out=np.zeros_like(m), where=n > 0)


def breakout(g: GTM, lookback: int, hold: int, universe: np.ndarray, price: np.ndarray | None = None) -> np.ndarray:
    """'Strategy Zero': buy any stock closing at a new `lookback`-day high; hold for `hold` days.
    Equal weight across active names, long-only, cash when nothing is active."""
    px = g.adjusted_index() if price is None else price
    df = pd.DataFrame(px)
    prior_max = df.shift(1).rolling(lookback, min_periods=lookback).max().to_numpy()
    valid = (g.age >= lookback + 1) & (g.sid >= 0)
    brk = valid & (px >= prior_max)
    brk_id = np.where(brk, g.sid, -1)
    active = np.zeros_like(brk)
    for k in range(hold):
        shifted = np.vstack([np.full((k, brk.shape[1]), -1), brk_id[: len(brk_id) - k]]) if k else brk_id
        active |= (shifted == g.sid) & (g.sid >= 0)
    return _equal_weight(active & universe)


def equal_weight_hold(g: GTM, universe: np.ndarray) -> np.ndarray:
    """Equal-weight every stock in the universe (daily target). gtm.pnl_from_weights charges costs only on
    changes in target weights; drift back to equal weight is not costed, so the cost is a floor."""
    return _equal_weight(universe & (g.age >= 1))


def decile_long_short(signal: np.ndarray, universe: np.ndarray, frac: float = 0.1, rebalance_every: int = 1,
                      gross: float = 2.0) -> np.ndarray:
    """Long top `frac`, short bottom `frac` of the cross-section; dollar-neutral; gross exposure `gross`."""
    T, N = signal.shape
    w = np.zeros((T, N))
    last = np.zeros(N)
    for t in range(T):
        if t % rebalance_every == 0:
            ok = universe[t] & np.isfinite(signal[t]) & (signal[t] != 0)
            n = ok.sum()
            last = np.zeros(N)
            if n >= 20:
                k = max(int(n * frac), 1)
                s = np.where(ok, signal[t], np.nan)
                order = np.argsort(s)  # nan last
                valid_order = order[: n]
                shorts = valid_order[:k]
                longs = valid_order[-k:]
                last[longs] = (gross / 2) / k
                last[shorts] = -(gross / 2) / k
        else:
            last = np.where(universe[t], last, 0.0)  # drop names that left the universe
        w[t] = last
    return w


def ma_cross(g: GTM, fast: int, slow: int, universe: np.ndarray) -> np.ndarray:
    px = pd.DataFrame(g.adjusted_index())
    f = px.rolling(fast, min_periods=fast).mean().to_numpy()
    s = px.rolling(slow, min_periods=slow).mean().to_numpy()
    on = (g.age >= slow) & (f > s)
    return _equal_weight(on & universe)


def ts_momentum(g: GTM, lookback: int, universe: np.ndarray) -> np.ndarray:
    px = g.adjusted_index()
    past = np.vstack([np.full((lookback, px.shape[1]), np.nan), px[:-lookback]])
    on = (g.age >= lookback + 1) & (px / past - 1 > 0)
    return _equal_weight(on & universe)
