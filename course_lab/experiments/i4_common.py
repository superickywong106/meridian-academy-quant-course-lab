"""Shared helpers for the Module I4 experiments (Course 2: classic strategy families at desk depth). Not run on its own.

Imported by i4_momentum.py, i4_value_carry.py, i4_stat_arb.py, i4_volatility.py, i4_events.py and i4_bakeoff.py, and by the demos
i4_*.py in course_lab/demos/. Run those from the repo root, for example:

    python3 course_lab/experiments/i4_momentum.py

Conventions (the same as Modules I1-I3)
  * Ground-Truth Market (GTM), seed 3, 13 synthetic years of 252 days. Y00 is warm-up; every statistic covers Y01-Y12 (index 252 onward).
  * EVERYTHING goes through course_lab/factory (harness v0, Module I1): features -> signal -> portfolio -> execution sim -> tear sheet,
    T+1 open, costs at 1x (and 2x in the sweep). factory/ and evalkit/ are imported READ-ONLY.
  * Every variant tried is one row in a TrialRegistry with a FIXED clock, so re-running regenerates the files byte for byte.
    One registry file per lesson (outputs/L2/i4/trials_i4_N.jsonl); the bake-off adds them up to get the module's true N.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are read, never edited.

SIMULATED EXTENSIONS. The GTM has planted momentum and 5-day reversal and nothing else: no fundamentals, carry, options or events.
Where a lesson needs one, the extension is built inside the experiment file, seeded, labelled, and applied to a COPY of the market
(dataclasses.replace, as Module I1's data-drift lesson did). The copy gets a new data version, so a registry row names the world it ran in.
This file holds the one shared extension (the 'snap-back' world of lesson I4.1) and the shared helpers.
"""
from __future__ import annotations

import dataclasses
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

import factory  # noqa: E402,F401  (puts gtm, strategies and quantkit on sys.path)
import evalkit  # noqa: E402,F401
from factory import FactoryConfig, TrialRegistry, panel_from_gtm  # noqa: E402

START = 252
OUT = os.path.join(LAB, "outputs", "L2", "i4")
L1 = os.path.join(LAB, "outputs", "L1")
L2 = os.path.join(LAB, "outputs", "L2")
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"   # noqa: E731  (registries written to outputs use a fixed clock so reruns are identical)
CRASH_START, CRASH_END = 1335, 1380            # the GTM's synthetic crash: days [1335, 1380) = inside Y05


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def save_csv(name: str, df: pd.DataFrame, index: bool = False, float_format: str = "%.4f") -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=index, float_format=float_format)
    return path


def fresh_registry(lesson: str) -> TrialRegistry:
    """A new, empty registry for this lesson's experiment (any old file is removed first), fixed clock."""
    path = os.path.join(OUT, f"trials_{lesson}.jsonl")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    return TrialRegistry(path, clock=FIXED_CLOCK)


def load_l1(*parts):
    with open(os.path.join(L1, *parts)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# small numerics
# ---------------------------------------------------------------------------
def lag(a: np.ndarray, k: int) -> np.ndarray:
    """Row t holds a[t-k]; the first k rows are NaN."""
    if k == 0:
        return a.astype(float)
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


def sharpe(x, start: int = 0) -> float:
    return float(evalkit.sharpe_ratio(np.asarray(x)[start:], 252))


def tear(x) -> dict:
    import quantkit as qk
    return qk.tear_sheet(np.asarray(x), start=0)


def monthly_growth(series: dict, step: int = 21) -> pd.DataFrame:
    """Month-end growth of $1 for each named daily return series (evaluation window, 21-day months)."""
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v)) for k, v in series.items()})
    df = df.iloc[np.arange(step - 1, len(df), step)].reset_index(drop=True)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    return df


def block_returns(x: np.ndarray, step: int = 21) -> np.ndarray:
    n = len(x) // step
    return np.prod(1 + np.asarray(x)[: n * step].reshape(n, step), axis=1) - 1


def max_dd_and_underwater(x: np.ndarray) -> tuple[float, int]:
    import quantkit as qk
    return qk.max_drawdown(x), qk.longest_underwater_days(x)


# ---------------------------------------------------------------------------
# panic states (lesson I4.1) and the snap-back world
# ---------------------------------------------------------------------------
def panic_state(mkt: np.ndarray, bear_days: int = 252, vol_days: int = 126, q: float = 0.70, min_hist: int = 252) -> np.ndarray:
    """CAUSAL 'panic' label, True at the close of day t when BOTH hold using data through t only:
       bear : the market factor's cumulative return over the last `bear_days` days is negative
       high : its `vol_days`-day realised volatility is above the q-quantile of the same measure over all days BEFORE t (expanding)
    A simplified, rule-based cousin of the bear-market + high-variance state in Daniel & Moskowitz [FACT-TBC]; not their estimator."""
    mkt = np.asarray(mkt, dtype=float)
    T = len(mkt)
    lw = np.cumsum(np.log1p(mkt))
    bear = np.zeros(T, bool)
    bear[bear_days:] = (lw[bear_days:] - lw[:-bear_days]) < 0
    vol = pd.Series(mkt).rolling(vol_days).std().to_numpy() * math.sqrt(252)
    high = np.zeros(T, bool)
    for t in range(vol_days + min_hist, T):
        high[t] = vol[t] > np.quantile(vol[vol_days - 1:t], q)
    return bear & high


def snapback_world(g, start: int = 1381, days: int = 60, u_day: float = 0.0035, spread: float = 0.5, a: float = 0.4):
    """SIMULATED EXTENSION (not in the Ground-Truth Market): a V-shaped rebound after the Y05 crash, with state-dependent betas.

    For `days` days from day `start` (the day after the GTM crash ends) every stock earns an extra market-wide move u_day times its
    beta to that move. The beta is 1 + spread * (2L - 1), where L in [0, 1] is the stock's percentile among past LOSERS (L = 1 is the
    worst 125-day return known at the previous close): past losers get beta 1 + spread, past winners 1 - spread. That is the mechanism
    Daniel & Moskowitz describe [FACT-TBC]: after declines the losers behave like options on the rebound. The size of `spread` and of
    the rebound are ASSUMPTIONS made for teaching, not estimates. spread = 0 is the control: it must leave momentum untouched.
    The extra move is split overnight / intraday with the market's 40/60 overnight share `a`. Returns a modified COPY of the market."""
    T, N = g.r.shape
    adj = g.adjusted_index()
    elig = (g.sid >= 0) & (g.age >= 130)
    form = adj / lag(adj, 125) - 1
    pct = pd.DataFrame(np.where(elig, lag(form, 1), np.nan)).rank(axis=1, pct=True).to_numpy()      # 1 = best past winner
    loser = 1.0 - pct
    beta_x = np.where(np.isfinite(loser), 1.0 + spread * (2 * loser - 1), 1.0)
    u = np.zeros(T)
    u[start:start + days] = u_day
    ext = beta_x * u[:, None]
    r_on = (1 + g.r_on) * (1 + a * ext) - 1
    r_id = (1 + g.r_id) * (1 + (1 - a) * ext) - 1
    r = (1 + r_on) * (1 + r_id) - 1
    mkt = (1 + g.mkt) * (1 + u) - 1
    return dataclasses.replace(g, r=r, r_on=r_on, r_id=r_id, mkt=mkt)


def world_panel(g):
    """Wrap a (possibly modified) GTM copy as a factory Panel. The Panel's content hash names the world."""
    return panel_from_gtm(g)
