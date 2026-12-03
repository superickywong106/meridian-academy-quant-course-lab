"""Concrete contract implementations for the three Course 1 strategies.

Each class is a small, named piece: Strategy Zero (breakout) is AdjustedIndex + PriorMax features, a BreakoutFlag signal
and a HoldEqualWeight portfolio. The 120/5 momentum book is a Momentum feature, a PassThrough signal and DecileLongShort.
They reproduce course_lab/strategies.py bit for bit; the parity tests prove it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import _paths  # noqa: F401
import strategies as legacy  # noqa: E402  (course_lab/strategies.py, read-only)

from .contracts import Context, Panel


def _shift_down(a: np.ndarray, k: int) -> np.ndarray:
    """Row t gets row t-k (NaN for the first k rows). k=0 returns the array unchanged."""
    if k == 0:
        return a
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


# ------------------------------------------------------------------ features
@dataclass(frozen=True)
class AdjustedIndex:
    """The total-return index per slot. The base of every price-based feature."""
    name: str = "adjidx__asof_close_t"
    version: str = "1"
    params: Mapping[str, Any] = field(default_factory=dict)
    lookback: int = 0

    def compute(self, panel: Panel) -> np.ndarray:
        return panel.adj_index.copy()


@dataclass(frozen=True)
class PriorMax:
    """Highest index value over the `window` days BEFORE today (shifted one day, so today is never in its own window)."""
    window: int
    version: str = "1"

    @property
    def name(self) -> str:
        return f"priormax_{self.window}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window}

    @property
    def lookback(self) -> int:
        return self.window + 1

    def compute(self, panel: Panel) -> np.ndarray:
        df = pd.DataFrame(panel.adj_index)
        return df.shift(1).rolling(self.window, min_periods=self.window).max().to_numpy()


@dataclass(frozen=True)
class Momentum:
    """Return from t-(window+skip) to t-skip. The course's book is window=120, skip=5 (t-125 to t-5)."""
    window: int = 120
    skip: int = 5
    version: str = "1"

    @property
    def name(self) -> str:
        return f"mom_{self.window}_{self.skip}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window, "skip": self.skip}

    @property
    def lookback(self) -> int:
        return self.window + self.skip

    def compute(self, panel: Panel) -> np.ndarray:
        idx = panel.adj_index
        elig = panel.pit & (panel.g.age >= self.window + self.skip + 5)
        past = _shift_down(idx, self.window + self.skip)
        recent = _shift_down(idx, self.skip)
        return np.where(elig, recent / past - 1, np.nan)


@dataclass(frozen=True)
class Reversal:
    """Minus the last `window` days' return: long the losers. The planted 5-day reversal is window=5."""
    window: int = 5
    version: str = "1"

    @property
    def name(self) -> str:
        return f"rev_{self.window}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window}

    @property
    def lookback(self) -> int:
        return self.window

    def compute(self, panel: Panel) -> np.ndarray:
        idx = panel.adj_index
        uni = panel.pit & (panel.g.age >= self.window + 1)
        return np.where(uni, -(idx / _shift_down(idx, self.window) - 1), np.nan)


# ------------------------------------------------------------------ signals
@dataclass(frozen=True)
class PassThrough:
    """The score is one feature, unchanged. For rankers (momentum, reversal)."""
    feature_name: str

    def score(self, ctx: Context, features: Mapping[str, np.ndarray]) -> np.ndarray:
        return features[self.feature_name]


@dataclass(frozen=True)
class BreakoutFlag:
    """1.0 where a stock closes at a new `window`-day high and has enough history, else 0.0."""
    window: int

    def score(self, ctx: Context, features: Mapping[str, np.ndarray]) -> np.ndarray:
        g = ctx.panel.g
        px = features["adjidx__asof_close_t"]
        prior_max = features[f"priormax_{self.window}__asof_close_t"]
        valid = (g.age >= self.window + 1) & (g.sid >= 0)
        return (valid & (px >= prior_max)).astype(float)


# ------------------------------------------------------------------ portfolios
@dataclass(frozen=True)
class HoldEqualWeight:
    """Buy each flagged stock and hold it `hold` days; equal weight across active names, long-only, cash otherwise."""
    hold: int
    gross_cap: float = 1.0

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        g = ctx.panel.g
        brk = scores > 0
        brk_id = np.where(brk, g.sid, -1)
        active = np.zeros_like(brk)
        for k in range(self.hold):
            shifted = np.vstack([np.full((k, brk.shape[1]), -1), brk_id[: len(brk_id) - k]]) if k else brk_id
            active |= (shifted == g.sid) & (g.sid >= 0)
        m = (active & ctx.universe).astype(float)
        n = m.sum(axis=1, keepdims=True)
        return np.divide(m, n, out=np.zeros_like(m), where=n > 0)


@dataclass(frozen=True)
class DecileLongShort:
    """Long the top `frac`, short the bottom `frac` of the scores; dollar-neutral; rebalance every `every` days."""
    frac: float = 0.1
    every: int = 5
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        uni = ctx.universe & np.isfinite(scores)
        return legacy.decile_long_short(scores, uni, self.frac, self.every, self.gross)


@dataclass(frozen=True)
class LegacyWeights:
    """Migration step 1: wrap an old function weights(g, universe) -> W unchanged. Parity is then trivially exact."""
    fn: Any
    gross_cap: float = 2.0

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        return self.fn(ctx.panel.g, ctx.universe)


@dataclass(frozen=True)
class NoSignal:
    def score(self, ctx: Context, features: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.zeros(ctx.panel.shape)
