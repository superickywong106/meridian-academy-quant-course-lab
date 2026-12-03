"""FactoryConfig: everything that can change a result, in one frozen object.

Two rules make a run reproducible. (1) Every knob lives here, so the config hash names the run.
(2) Nothing random happens except through config.rng(), which is seeded from config.seed.

`cost_mult` has NO default on purpose: a backtest that quietly assumes free trading is the oldest lie there is.
Pass 0.0 if you really want gross, and the tear sheet will say so.

v0 uses a frozen dataclass so the package needs only numpy and pandas. A pydantic v2 model is the usual upgrade
when you want coercion and nested configs; validate at the boundary either way.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

HONEST_EXECUTION = ("t+1_close", "t+1_open", "t+2_open")
UNIVERSES = ("pit", "survivors")


def canonical_json(obj) -> str:
    """Stable text for hashing: sorted keys, no spaces, floats via repr."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON-serialisable: {type(o).__name__}")


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class FactoryConfig:
    cost_mult: float                              # REQUIRED. 1.0 = the model's half-spread costs, 2.0 = double (the stress test)
    market_seed: int = 3                          # which Ground-Truth Market (3 = the course's canonical one)
    seed: int = 0                                 # the only source of randomness: see rng()
    universe: str = "pit"                         # "pit" = stocks that really traded; "survivors" = the AI's look-ahead universe
    execution: str = "t+1_open"                   # the T+1 rule. "same_bar" is the bug and needs allow_bug=True
    allow_bug: bool = False
    start: int = 252                              # first evaluation row; the year before it is warm-up
    commission_bps: float = 0.0
    gross_cap: float = 2.0                        # the risk limit the portfolio must respect; the harness rejects, never rescales
    lags: tuple = HONEST_EXECUTION                # lag test: gross Sharpe under each honest timing. () switches it off
    cost_sweep: tuple = (0.0, 1.0, 2.0, 3.0)      # net Sharpe at these cost multiples. () switches it off
    monkeys: int = 0                              # random baseline: how many seeded 20-stock monkeys to run (0 = off). Same costs, same T+1 rule

    def __post_init__(self):
        if isinstance(self.cost_mult, bool) or not isinstance(self.cost_mult, (int, float)) or not self.cost_mult >= 0:
            raise ValueError(f"cost_mult must be a number >= 0, got {self.cost_mult!r}")
        if self.universe not in UNIVERSES:
            raise ValueError(f"universe must be one of {UNIVERSES}, got {self.universe!r}")
        if self.execution != "same_bar" and self.execution not in HONEST_EXECUTION:
            raise ValueError(f"unknown execution {self.execution!r}")
        if self.execution == "same_bar" and not self.allow_bug:
            raise ValueError("execution='same_bar' is the look-ahead bug; pass allow_bug=True only to reproduce or canary it")
        for lag in self.lags:
            if lag not in HONEST_EXECUTION:
                raise ValueError(f"lags may only contain honest timings {HONEST_EXECUTION}, got {lag!r}")
        if not (isinstance(self.start, int) and self.start >= 0):
            raise ValueError("start must be an int >= 0")
        if not (isinstance(self.monkeys, int) and not isinstance(self.monkeys, bool) and self.monkeys >= 0):
            raise ValueError("monkeys must be an int >= 0")
        if not self.gross_cap > 0:
            raise ValueError("gross_cap must be > 0")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        """12 hex characters naming this exact configuration."""
        return sha12(canonical_json(self.to_dict()))

    def rng(self) -> np.random.Generator:
        """A fresh generator seeded from `seed`. Components must use this and nothing else for randomness."""
        return np.random.default_rng(self.seed)
