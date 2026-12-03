"""Shared helpers for the Module A3 experiments (Ensembles & Multi-Strategy Allocation, Course 3). Not run directly.

Imported by a3_1_ensemble_bets.py ... a3_6_ensemble_book.py and by the demos a3_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a3_1_ensemble_bets.py

Conventions (same as the I8, A1 and A2 experiments)
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days. Statistics cover Y01-Y12 (index 252 onward, START = 252).
    The Y05 crash window is absolute days [1335, 1380).
  * desk/ (Module A1), factory/, evalkit/, toolkit/, gtm.py, strategies.py and every existing output are imported or read, NEVER edited.
    Course 3 imports only those; riskdesk/ (Module A2, still being written) is not used.
  * The three sleeves of the Desk's ensemble (the same three as Alex's book in lesson A2.2):
      mom    Course 2 momentum 120/5, decile long-short, rebalance every 21 days, exit buffer 1.0, gross 2.0 (desk.LiveBook's rule)
      trend  200-day time-series momentum, long-only equal weight
      mkt    equal-weight market hold, long-only
    All returns are daily NET returns (1x half-spread costs, trade at the next open), evaluation days Y01-Y12 (3,024 rows).
  * Moving one unit of capital between sleeves costs the sleeve's average gross exposure x the market's average half-spread (18.92 bps, read from
    outputs/L2/i8/streams_summary.json), the same convention as lesson I8.4.
  * Every registry written to outputs uses a FIXED clock: TrialRegistry(path, clock=lambda: "2026-10-27T00:00:00Z").
  * Deterministic: no unseeded randomness. Simulated data; illustrative inputs are labelled where used. Not investment advice.
"""
from __future__ import annotations

import json
import math
import os
import sys

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402
from desk import LiveBook, SimMarket  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402
from factory import panel_from_gtm  # noqa: E402
from factory.parts import Momentum  # noqa: E402

START = 252
PPY = 252
CRASH = (1335, 1380)
CRASH_EVAL = (CRASH[0] - START, CRASH[1] - START)
OUT = os.path.join(LAB, "outputs", "L3", "a3")
FIXED_CLOCK = lambda: "2026-10-27T00:00:00Z"   # noqa: E731
SLEEVES = ("mom", "trend", "mkt")


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}.json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False, default=_default)
        f.write("\n")
    return p


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> str:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}.csv")
    df.to_csv(p, index=index, float_format="%.6g")
    return p


def fresh_registry(name: str):
    """A new, empty TrialRegistry in outputs/L3/a3/trials_<name>.jsonl, FIXED clock."""
    from factory import TrialRegistry
    p = os.path.join(OUT, f"trials_{name}.jsonl")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(p):
        os.remove(p)
    return TrialRegistry(p, clock=FIXED_CLOCK)


def log_trial(reg, lesson: str, name: str, net_sharpe, **extra) -> dict:
    return reg.append(strategy=name, family="ensemble_allocation", lesson=lesson, status="ok",
                      net_sharpe=None if net_sharpe is None else round(float(net_sharpe), 4), **extra)


def sharpe(x, start: int = 0) -> float:
    x = np.asarray(x, dtype=float)[start:]
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(PPY)) if sd > 0 else float("nan")


def tear(x) -> dict:
    return qk.tear_sheet(np.asarray(x, dtype=float))


def enb_part(R: np.ndarray) -> float:
    """Effective bets = (sum lambda)^2 / sum lambda^2 on the eigenvalues of the CORRELATION matrix (participation ratio)."""
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(np.asarray(R, dtype=float), rowvar=False)), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def enb_weighted(w: np.ndarray, cov: np.ndarray) -> float:
    """Squared diversification ratio (lesson I8.4): (sum |w| sigma)^2 / (w' cov w)."""
    w = np.asarray(w, dtype=float)
    return float((np.abs(w) @ np.sqrt(np.diag(cov))) ** 2 / (w @ cov @ w))


def residual(x: np.ndarray, mkt: np.ndarray) -> np.ndarray:
    """Return with the market's contribution removed (full-sample beta; descriptive, not a tradable hedge)."""
    b = np.cov(x, mkt)[0, 1] / mkt.var(ddof=1)
    return x - b * mkt


class World:
    def __init__(self):
        self.g = gtm.generate()
        self.market = SimMarket(self.g)
        self.lb = LiveBook(self.market)
        self.panel = self.lb.panel
        self.pit = self.g.age >= 1
        self.mkt_eval = self.g.mkt[START:]
        self._w: dict = {}

    def mom_weights(self, window: int = 120, skip: int = 5, every: int = 21, buffer: float = 1.0) -> np.ndarray:
        key = ("mom", window, skip, every, buffer)
        if key not in self._w:
            sc = Momentum(window, skip).compute(self.panel)
            uni = self.panel.pit & np.isfinite(sc)

            class _C:
                universe = uni
            self._w[key] = BufferedDecile(0.1, every, buffer, 2.0).weights(_C, sc)
        return self._w[key]

    def score_weights(self, score: np.ndarray, every: int = 21, buffer: float = 1.0, gross: float = 2.0) -> np.ndarray:
        uni = self.panel.pit & np.isfinite(score)

        class _C:
            universe = uni
        return BufferedDecile(0.1, every, buffer, gross).weights(_C, score)

    def sleeve_weights(self) -> dict:
        return {"mom": self.mom_weights(), "trend": S.ts_momentum(self.g, 200, self.pit), "mkt": S.equal_weight_hold(self.g, self.pit)}

    def net(self, w: np.ndarray, cost_mult: float = 1.0, full: bool = False) -> np.ndarray:
        x = gtm.pnl_from_weights(self.g, w, "t+1_open", cost_mult)["net"]
        return x if full else x[START:]

    def sleeve_returns(self, cost_mult: float = 1.0, full: bool = False) -> pd.DataFrame:
        return pd.DataFrame({k: self.net(w, cost_mult, full) for k, w in self.sleeve_weights().items()})

    def realloc_cost_bps(self) -> dict:
        """bps of NAV charged per unit of capital moved into a sleeve = average gross exposure x average half-spread (I8.4 convention)."""
        hs = float(np.nanmean(self.g.half_spread_bps[self.pit]))
        return {k: float(np.abs(np.nan_to_num(w[START:])).sum(axis=1).mean() * hs) for k, w in self.sleeve_weights().items()}


_W = None


def world() -> World:
    global _W
    if _W is None:
        _W = World()
    return _W
