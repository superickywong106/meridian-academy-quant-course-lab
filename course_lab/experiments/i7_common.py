"""Shared helpers for the Module I7 experiments (Execution Modeling and Costs at Your Size).

Not run directly. Imported by i7_capacity.py, i7_execution.py, i7_slippage.py, i7_turnover.py, i7_fees.py and
i7_capacity_report.py, and by the demos i7_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/i7_capacity.py

Conventions (same as the I3 and I4 experiments):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days. Y00 is warm-up; every
    statistic covers Y01-Y12 (index 252 onward, START = 252).
  * Weights decided at close t trade at the next open (the T+1 rule). The factory's GTMExecution is the only code
    that turns weights into P&L; this module adds one thing the simulator does not charge: MARKET IMPACT.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are imported or read, never edited.
    Outputs of this module go to course_lab/outputs/L2/i7/.

The impact model (the only new physics in Module I7):
    impact per unit traded (bps) = Y * sigma_daily * sqrt(order / ADV) * 1e4          [Toth et al. 2011; R3 section 2.1]
  * order = |change in weight| * AUM, in dollars. ADV = g.adv_musd of the PREVIOUS close (known at decision time).
  * sigma_daily = trailing 60-day standard deviation of g.r, lagged one day, floored 0.8% and capped 8%.
    A slot that changed stock inside the window mixes two stocks for at most 60 days: a known, small approximation.
  * We charge the full end-of-order displacement on every dollar traded. The average fill sits between zero and that
    number, so this is a conservative reading; Y in {0.5, 1.0} (R3 section 2.5 A) brackets it.
  * The square-root law is supported only between roughly 0.1% and 10% of daily volume (R3 section 2.1 #3). Outside
    that window the model is an extrapolation, and the outputs report how many traded dollars sit outside it.
  * ADV in the GTM is 0.4% of market cap per day (stylised, not measured). Dollars are SYNTHETIC dollars.
Spread costs are the factory's own (g.half_spread_bps); parity with the factory's Fills.cost is asserted.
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
import strategies as legacy  # noqa: E402
from factory import FactoryConfig, GTMExecution, panel_from_gtm  # noqa: E402
from factory.parts import Momentum  # noqa: E402

START = 252
PPY = 252
OUT = os.path.join(LAB, "outputs", "L2", "i7")
L1 = os.path.join(LAB, "outputs", "L1")
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"  # noqa: E731  (registries written to outputs are byte-identical on rerun)


def save_json(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")


def save_csv(name: str, df: pd.DataFrame) -> None:
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False, float_format="%.6g")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


# ---------------------------------------------------------------------------
# market, books, execution
# ---------------------------------------------------------------------------
def setup():
    """Generate the market once (seed 3, ~3 s). Returns (g, panel)."""
    g = gtm.generate()
    return g, panel_from_gtm(g)


def momentum_scores(panel, window: int = 120, skip: int = 5) -> np.ndarray:
    return Momentum(window, skip).compute(panel)


def decile_weights(panel, scores: np.ndarray, every: int, frac: float = 0.1, gross: float = 2.0) -> np.ndarray:
    """Exactly the factory's DecileLongShort on the pit universe (parity asserted by the callers)."""
    uni = panel.pit & np.isfinite(scores)
    return legacy.decile_long_short(scores, uni, frac, every, gross)


def run_fills(panel, w: np.ndarray, cost_mult: float = 1.0, execution: str = "t+1_open"):
    return GTMExecution().run(panel, w, FactoryConfig(cost_mult=cost_mult, execution=execution))


def sharpe(x: np.ndarray) -> float:
    return qk.sharpe(np.asarray(x)[START:])


def mean_annual_pct(x: np.ndarray) -> float:
    return float(np.asarray(x)[START:].mean() * PPY * 100)


# ---------------------------------------------------------------------------
# the impact-aware cost engine
# ---------------------------------------------------------------------------
def trailing_vol(g, window: int = 60, min_obs: int = 20) -> np.ndarray:
    """Daily volatility known at the decision time: trailing std of g.r, lagged one day (T x N)."""
    sd = pd.DataFrame(g.r).rolling(window, min_periods=min_obs).std().shift(1).to_numpy()
    with np.errstate(all="ignore"):
        med = np.nanmedian(sd, axis=1, keepdims=True)
    sd = np.where(np.isfinite(sd), sd, med)
    sd = np.where(np.isfinite(sd), sd, 0.02)
    return np.clip(sd, 0.008, 0.08)


def adv_prev(g) -> np.ndarray:
    """ADV in $m as known at the previous close (T x N); gaps filled with that day's cross-sectional median."""
    a = np.vstack([g.adv_musd[:1], g.adv_musd[:-1]])
    with np.errstate(all="ignore"):
        med = np.nanmedian(a, axis=1, keepdims=True)
    a = np.where(np.isfinite(a) & (a > 0), a, med)
    return np.where(np.isfinite(a) & (a > 0), a, 1.0)


class CostEngine:
    """Spread (the factory's) + square-root impact (ours) on a fixed set of executed weights.

    Build once per book (it caches sigma, ADV and the trade matrix), then call .costs(...) for any AUM / Y / stress."""

    def __init__(self, g, exec_w: np.ndarray):
        self.g = g
        prev = np.vstack([np.zeros((1, exec_w.shape[1])), exec_w[:-1]])
        self.traded = np.abs(exec_w - prev)                     # fraction of AUM traded per name-day
        self.sigma = trailing_vol(g)
        self.adv = adv_prev(g)
        self.hs = np.nan_to_num(g.half_spread_bps, nan=0.0)
        self.unit_traded_per_day = self.traded.sum(axis=1)

    def spread_cost(self, mult: float = 1.0) -> np.ndarray:
        return (self.traded * self.hs * mult).sum(axis=1) / 1e4

    def participation(self, aum_musd: float, part_mult: float = 1.0) -> np.ndarray:
        """Order size as a fraction of ADV (T x N)."""
        return part_mult * self.traded * aum_musd / self.adv

    def impact_cost(self, aum_musd: float, y: float, impact_mult: float = 1.0, part_mult: float = 1.0) -> np.ndarray:
        q = self.participation(aum_musd, part_mult)
        bps = y * impact_mult * self.sigma * np.sqrt(q) * 1e4
        return (self.traded * bps).sum(axis=1) / 1e4

    def total(self, aum_musd: float, y: float, cost_mult: float = 1.0, part_mult: float = 1.0, fee_bps: float = 0.0):
        """cost_mult scales BOTH spread and impact (the 2x stress); part_mult scales participation only."""
        s = self.spread_cost(cost_mult)
        i = self.impact_cost(aum_musd, y, cost_mult, part_mult)
        f = self.unit_traded_per_day * fee_bps / 1e4
        return s, i, f


def order_stats(engine: CostEngine, aum_musd: float, part_mult: float = 1.0, pov: float = 0.10) -> dict:
    """Participation facts for the orders actually traded in Y01-Y12 at a given AUM."""
    q = engine.participation(aum_musd, part_mult)[START:]
    tr = engine.traded[START:]
    m = tr > 1e-12
    qq, ww = q[m], tr[m]
    order = np.argsort(qq)
    cum = np.cumsum(ww[order]) / ww.sum()
    in_window = float(ww[(qq >= 0.001) & (qq <= 0.10)].sum() / ww.sum())
    return {
        "median_order_pct_adv": float(np.median(qq) * 100),
        "p95_order_pct_adv": float(np.percentile(qq, 95) * 100),
        "dollar_weighted_median_pct_adv": float(qq[order][np.searchsorted(cum, 0.5)] * 100),
        "share_dollars_above_10pct_adv": float(ww[qq > 0.10].sum() / ww.sum()),
        "share_dollars_inside_validity_window": in_window,
        "p95_days_to_complete_at_pov": float(np.percentile(qq, 95) / pov),
        "median_days_to_complete_at_pov": float(np.median(qq) / pov),
    }


def assert_spread_parity(engine: CostEngine, fills) -> None:
    """The engine's spread cost at 1x must equal the factory's Fills.cost to float precision."""
    d = float(np.abs(engine.spread_cost(1.0) - fills.cost).max())
    assert d < 1e-12, f"spread parity broken: {d}"
