"""The Course 1 strategies as factory Strategy objects, plus the legacy adapter used in parity-first migration."""
from __future__ import annotations

from .contracts import Strategy
from .parts import (AdjustedIndex, BreakoutFlag, DecileLongShort, HoldEqualWeight, LegacyWeights, Momentum, NoSignal,
                    PassThrough, PriorMax, Reversal)


def strategy_zero(lookback: int = 20, hold: int = 10) -> Strategy:
    """'Strategy Zero': buy a new `lookback`-day high, hold `hold` days, equal weight, long-only. Course 1's (20, 10)."""
    return Strategy(name=f"breakout_{lookback}_{hold}", family="breakout",
                    features=(AdjustedIndex(), PriorMax(lookback)),
                    signal=BreakoutFlag(lookback), portfolio=HoldEqualWeight(hold))


def momentum(window: int = 120, skip: int = 5) -> Strategy:
    """Cross-sectional momentum, weekly, long top 10% / short bottom 10%. (120, 5) is the planted real edge."""
    feat = Momentum(window, skip)
    return Strategy(name=f"momentum_{window}_{skip}", family="momentum", features=(feat,),
                    signal=PassThrough(feat.name), portfolio=DecileLongShort(0.1, 5))


def momentum_120_5() -> Strategy:
    return momentum(120, 5)


def reversal_5d() -> Strategy:
    """The planted 5-day reversal: long the 10% biggest losers, short the biggest winners, rebalanced daily."""
    feat = Reversal(5)
    return Strategy(name="reversal_5", family="reversal", features=(feat,),
                    signal=PassThrough(feat.name), portfolio=DecileLongShort(0.1, 1))


def legacy_strategy(name: str, fn, gross_cap: float = 2.0, family: str = "") -> Strategy:
    """Wrap an old `fn(g, universe) -> weights` as a Strategy, unchanged. Step 1 of a parity-first migration."""
    return Strategy(name=name, family=family or name, features=(), signal=NoSignal(), portfolio=LegacyWeights(fn, gross_cap))
