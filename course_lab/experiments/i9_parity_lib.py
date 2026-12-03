"""I9.3 engine: a LIVE (incremental, day by day) feature engine, the replay harness, the parity comparison, and the incident triage.

Imported by i9_parity.py and by the demos i9_3_*.py. Not run directly. Needs numpy and pandas; the factory is imported READ-ONLY for the research side.

THE TWO PATHS
  research  factory.parts.Momentum / Reversal .compute(panel): vectorised over the whole (days x slots) grid. The reference.
  live      LiveRatioFeature.on_close(): sees ONE day at a time (that day's return row, age row and 'actually trading' row), keeps its own small state, and returns that
            day's feature row. It can never read tomorrow because tomorrow has not been given to it.
Both compute   value(t) = sign * ( idx[t - recent_lag] / idx[t - past_lag] - 1 ),  NaN unless the stock is trading and old enough,  idx = total-return index of the slot.
  momentum 120/5   recent_lag = 5,  past_lag = 125, min_age = 130, sign = +1       (factory.parts.Momentum)
  reversal 5       recent_lag = 0,  past_lag = 5,   min_age = 6,   sign = -1       (factory.parts.Reversal)

WHY THE INDEX ARITHMETIC MATTERS (index_mode)
  gtm.adjusted_index() builds the index as exp(cumsum(log1p(r)) - cumsum at the IPO). 'log' repeats exactly that arithmetic one day at a time, so the live value is
  BIT-IDENTICAL to research. 'cumprod' is what most people write for a live engine (idx = idx * (1 + r)): the same number to about 1e-15, not the same bits.

PLANTED BUGS (bug=)
  'stale_bar'   the one-bar timing mismatch: the engine reads its history BEFORE pushing today's row, so every value is yesterday's value
  'cold_start'  not a code bug but an operations one: the process restarts with an empty history (use warm_up() to avoid it)
"""
from __future__ import annotations

from collections import deque

import numpy as np

MOMENTUM = dict(recent_lag=5, past_lag=125, min_age=130, sign=1.0)
REVERSAL = dict(recent_lag=0, past_lag=5, min_age=6, sign=-1.0)


class LiveRatioFeature:
    def __init__(self, n_slots: int, recent_lag: int, past_lag: int, min_age: int, sign: float = 1.0, index_mode: str = "log", bug: str | None = None):
        self.n, self.recent_lag, self.past_lag, self.min_age, self.sign = n_slots, recent_lag, past_lag, min_age, sign
        self.index_mode, self.bug = index_mode, bug
        self.c = np.zeros(n_slots)                         # running sum of log1p(r)             ('log' mode)
        self.base = np.zeros(n_slots)                      # that sum on the slot's IPO day      ('log' mode)
        self.idx = np.ones(n_slots)                        # running index                       ('cumprod' mode)
        self.ring: deque = deque(maxlen=past_lag + 1)      # the last past_lag + 1 index rows, newest first

    def _update_index(self, r_row: np.ndarray, age_row: np.ndarray) -> np.ndarray:
        r = np.nan_to_num(r_row)
        if self.index_mode == "log":
            self.c = self.c + np.log1p(r)
            self.base = np.where(age_row == 0, self.c, self.base)
            return np.exp(self.c - self.base)
        self.idx = np.where(age_row == 0, 1.0, self.idx * (1.0 + r))
        return self.idx.copy()

    def on_close(self, r_row: np.ndarray, age_row: np.ndarray, trading_row: np.ndarray) -> np.ndarray:
        """One day in, one feature row out. trading_row = the slot holds a stock that really traded today (panel.pit)."""
        new_idx = self._update_index(r_row, age_row)
        if self.bug == "stale_bar":
            hist = list(self.ring)                         # yesterday and earlier: today's row is not in the buffer yet ...
            self.ring.appendleft(new_idx)                  # ... it is pushed AFTER the read (the one-line mistake)
            recent = hist[self.recent_lag] if len(hist) > self.recent_lag else None      # ... so position k now means 'k+1 days ago'
            past = hist[self.past_lag] if len(hist) > self.past_lag else None
        else:
            self.ring.appendleft(new_idx)
            recent = self.ring[self.recent_lag] if len(self.ring) > self.recent_lag else None
            past = self.ring[self.past_lag] if len(self.ring) > self.past_lag else None
        if recent is None or past is None:
            return np.full(self.n, np.nan)
        elig = trading_row & (age_row >= self.min_age)
        with np.errstate(all="ignore"):
            val = self.sign * (recent / past - 1.0)
        return np.where(elig, val, np.nan)

    def warm_up(self, r_rows: np.ndarray, age_rows: np.ndarray) -> None:
        """Feed history through the engine without keeping the output: what a restarted process must do before it is allowed to trade."""
        for r, a in zip(r_rows, age_rows):
            self.ring.appendleft(self._update_index(r, a))


def make_live(name: str, n_slots: int, **kw) -> LiveRatioFeature:
    return LiveRatioFeature(n_slots, **(MOMENTUM if name == "momentum" else REVERSAL), **kw)


def replay(engine: LiveRatioFeature, g, panel, start: int = 0, stop: int | None = None) -> np.ndarray:
    """Feed the market to the live engine one day at a time. Rows before `start` stay NaN (the process was not running)."""
    T = g.r.shape[0] if stop is None else stop
    out = np.full(g.r.shape, np.nan)
    for t in range(start, T):
        out[t] = engine.on_close(g.r[t], g.age[t], panel.pit[t])
    return out


ATOL, RTOL = 1e-12, 1e-9            # the tolerance policy for a float feature: |live - research| <= ATOL + RTOL * |research|  (numpy.allclose semantics)


def _bad_cells(research: np.ndarray, live: np.ndarray, rtol: float, atol: float):
    both = np.isfinite(research) & np.isfinite(live)
    nan_mismatch = np.isfinite(research) != np.isfinite(live)
    with np.errstate(all="ignore"):
        bad_val = both & (np.abs(live - research) > atol + rtol * np.abs(research))
    return both, nan_mismatch, bad_val


def compare(research: np.ndarray, live: np.ndarray, rtol: float = RTOL, atol: float = ATOL, rows: slice | None = None) -> dict:
    """The parity report: not 'is the Sharpe about the same' but 'is every cell the same'. A pure relative test is a trap for a feature that crosses zero
    (a tiny absolute difference on a value near 0 is a huge relative one), so the tolerance is atol + rtol * |research|."""
    rs, lv = (research, live) if rows is None else (research[rows], live[rows])
    both, nan_mismatch, bad_val = _bad_cells(rs, lv, rtol, atol)
    bad = nan_mismatch | bad_val
    first = None
    if bad.any():
        t, i = np.argwhere(bad)[0]
        base = 0 if rows is None or rows.start is None else rows.start
        first = (int(t + base), int(i))
    big = both & (np.abs(rs) >= 1e-4)
    with np.errstate(all="ignore"):
        rel = np.abs(lv - rs) / np.abs(rs)
    return {"cells_with_a_research_value": int(np.isfinite(rs).sum()), "bit_identical": bool(np.array_equal(rs, lv, equal_nan=True)),
            "nan_pattern_mismatch_cells": int(nan_mismatch.sum()), "value_mismatch_cells": int(bad_val.sum()), "mismatch_cells_total": int(bad.sum()),
            "mismatch_share_pct": round(100 * float(bad.sum()) / max(int(np.isfinite(rs).sum()), 1), 2),
            "max_abs_diff": float(np.max(np.abs(lv - rs)[both])) if both.any() else 0.0,
            "max_rel_diff_where_abs_ge_1e-4": float(np.max(rel[big])) if big.any() else 0.0, "first_mismatch_day_slot": first}


def triage(research: np.ndarray, live: np.ndarray, rtol: float = RTOL, atol: float = ATOL) -> dict:
    """Treat a parity diff like an incident: classify the mismatching cells by the usual causes BEFORE anyone opens the code."""
    both, nan_mismatch, bad_val = _bad_cells(research, live, rtol, atol)
    bad = nan_mismatch | bad_val
    n = int(bad.sum())
    if n == 0:
        return {"mismatching_cells": 0}
    lagged = np.vstack([np.full((1, research.shape[1]), np.nan), research[:-1]])
    one_bar = bad & np.isfinite(live) & np.isclose(live, lagged, rtol=1e-12, atol=1e-15, equal_nan=False)
    warm = bad & np.isfinite(research) & ~np.isfinite(live)
    return {"mismatching_cells": n, "equal_to_research_one_bar_earlier_pct": round(100 * float(one_bar.sum()) / n, 1),
            "live_is_nan_where_research_has_a_value_pct": round(100 * float(warm.sum()) / n, 1),
            "unexplained_pct": round(100 * float((bad & ~one_bar & ~warm).sum()) / n, 1)}
