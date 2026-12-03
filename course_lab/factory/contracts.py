"""The five contracts of the research harness, plus the two small data objects they pass around.

    DataSource  -> Panel                       (a point-in-time panel; knows its own version)
    Feature     : Panel -> scores matrix       (row t uses data up to the close of day t, and says so)
    Signal      : (Context, features) -> scores  (the 'model'; may be a fitted model, may use ctx.rng)
    Portfolio   : (Context, scores) -> weights   (PROPOSES target weights decided at the close of day t)
    ExecutionSim: (Panel, weights, config) -> Fills  (T+1 open, costs; the only code that turns weights into P&L)

The evaluator never looks inside a strategy; it only calls these methods. That is what lets you swap a strategy
without touching the evaluator, and why a bug in one strategy cannot change another's tear sheet.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .config import FactoryConfig


class ContractError(ValueError):
    """A component broke its contract. The harness rejects the run instead of repairing it."""


@dataclass(frozen=True, eq=False)
class Panel:
    """A point-in-time panel of the Ground-Truth Market in 'slot space' (T days x N slots)."""
    g: Any                          # the gtm.GTM object. Read-only by convention.
    dates: pd.DatetimeIndex
    periods_per_year: int           # 252, declared by the data source and checked against the calendar
    pit: np.ndarray                 # True where a stock really traded that day (listed, age >= 1)
    survivors: np.ndarray           # True where the stock is still listed on the LAST day: the look-ahead universe

    @property
    def shape(self) -> tuple:
        return self.g.r.shape

    def universe(self, kind: str) -> np.ndarray:
        if kind == "pit":
            return self.pit
        if kind == "survivors":
            return self.survivors
        raise ContractError(f"unknown universe {kind!r}")

    @cached_property
    def adj_index(self) -> np.ndarray:
        """Total-return index per slot (restarts at 1.0 on each IPO). Computed once per panel."""
        return self.g.adjusted_index()

    @cached_property
    def version(self) -> str:
        """The data version: a content hash of every array the harness can read. Change one return, change the version."""
        import hashlib
        h = hashlib.sha256()
        for name in ("r", "r_on", "r_id", "close", "sid", "age", "half_spread_bps", "mkt"):
            a = np.ascontiguousarray(getattr(self.g, name))
            h.update(name.encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        h.update(self.dates.asi8.tobytes())
        h.update(str(self.periods_per_year).encode())
        return "d-" + h.hexdigest()[:12]


@dataclass(frozen=True)
class Context:
    """What a Signal or Portfolio may use besides its inputs: the panel, the config, the universe and the seeded rng."""
    panel: Panel
    config: FactoryConfig
    rng: np.random.Generator

    @property
    def universe(self) -> np.ndarray:
        return self.panel.universe(self.config.universe)


@dataclass(frozen=True)
class Fills:
    """What the execution simulator hands back. All arrays are length T (or T x N for exec_w)."""
    gross: np.ndarray
    net: np.ndarray
    cost: np.ndarray
    turnover: np.ndarray
    exec_w: np.ndarray


@runtime_checkable
class DataSource(Protocol):
    def load(self, config: FactoryConfig) -> Panel: ...


@runtime_checkable
class Feature(Protocol):
    name: str                       # carry the horizon and the as-of in the name: mom_120_5__asof_close_t
    version: str                    # bump when a helper this feature calls changes (the code hash cannot see helpers)
    params: Mapping[str, Any]       # everything that changes the output, JSON-serialisable
    lookback: int                   # days of history the value at t may use

    def compute(self, panel: Panel) -> np.ndarray:
        """T x N. Row t may use data up to and including the close of day t. Never row t+1."""
        ...


@runtime_checkable
class Signal(Protocol):
    def score(self, ctx: Context, features: Mapping[str, np.ndarray]) -> np.ndarray: ...


@runtime_checkable
class Portfolio(Protocol):
    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        """T x N target weights, decided at the close of day t. The harness checks them; it never fixes them."""
        ...


@runtime_checkable
class ExecutionSim(Protocol):
    def run(self, panel: Panel, weights: np.ndarray, config: FactoryConfig) -> Fills: ...


@dataclass(frozen=True)
class Strategy:
    """A strategy is a bundle of contract implementations. It is data, not a script."""
    name: str
    features: tuple
    signal: Signal
    portfolio: Portfolio
    family: str = ""                # which idea this variant belongs to (for counting); defaults to the name

    def __post_init__(self):
        if not self.family:
            object.__setattr__(self, "family", self.name)


def check_weights(w, panel: Panel, gross_cap: float, name: str = "weights") -> np.ndarray:
    """The conformance test every Portfolio must pass: right shape, no NaN, nothing on a stock that was not trading,
    gross exposure inside the cap. Raises ContractError. Used by evaluate() and by your own tests."""
    w = np.asarray(w)
    if w.shape != panel.shape:
        raise ContractError(f"{name}: shape {w.shape} != panel {panel.shape} (weights are indexed by decision day x slot)")
    if not np.issubdtype(w.dtype, np.number):
        raise ContractError(f"{name}: dtype {w.dtype} is not numeric")
    if not np.isfinite(w).all():
        bad = int((~np.isfinite(w)).sum())
        raise ContractError(f"{name}: {bad} NaN/inf weight(s). Decide a weight or write 0.0; never leave a hole")
    off = (w != 0) & ~panel.pit
    if off.any():
        raise ContractError(f"{name}: {int(off.sum())} weight(s) on stocks that were not trading that day")
    gross = np.abs(w).sum(axis=1)
    if gross.max() > gross_cap + 1e-9:
        raise ContractError(f"{name}: gross exposure {gross.max():.3f} on day {int(gross.argmax())} exceeds the cap {gross_cap}")
    return w.astype(float, copy=False)
