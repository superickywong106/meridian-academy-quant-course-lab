"""The shared world for every Module A2 experiment: the Ground-Truth Market (seed 3), the desk's broker-form market, and two books.

    World.g / .market          gtm.GTM and desk.SimMarket (symbols S00123, opens and closes, ADV in shares)
    World.sigma                trailing 60-day daily volatility known at the decision time (i7_common.trailing_vol, read-only)
    World.mom_book()           the desk's live candidate: Course 2 momentum, decile long-short, every 21 days, buffer 1.0, gross 2.0
    World.three_sleeve()       Alex's three-sleeve book (Course 1 E8.5/E8.6 idea): momentum, trend, market; equal capital
Weights are fractions of NAV decided at the close of day t (the T+1 rule applies when they are traded).
Everything here is deterministic. gtm.py, strategies.py, desk/ and i7_common.py are imported, never edited.
"""
from __future__ import annotations

import warnings
from functools import cached_property

import numpy as np

from . import _paths  # noqa: F401
import gtm  # noqa: E402
import strategies as legacy  # noqa: E402
from desk import LiveBook, SimMarket  # noqa: E402
import i7_common as I7  # noqa: E402  (only its read-only helpers; its save_* helpers write to L2/i7 and are never called)

START = 252
SYNTH_FACTOR_NAMES = ("market", "momentum")


class World:
    def __init__(self):
        self.g = gtm.generate()
        self.market = SimMarket(self.g)
        self.T, self.N = self.g.r.shape

    @cached_property
    def sigma(self) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # i7_common takes nanmedians of all-NaN rows (empty slots) on purpose
            return I7.trailing_vol(self.g)

    @cached_property
    def adv_usd(self) -> np.ndarray:
        """ADV in dollars known at the previous close (T x N)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return I7.adv_prev(self.g) * 1e6

    @cached_property
    def live(self) -> LiveBook:
        return LiveBook(self.market)

    @property
    def scores(self) -> np.ndarray:
        return self.live.scores

    @property
    def universe(self) -> np.ndarray:
        return self.live.uni

    def adv_shares(self, day: int, slot: int) -> float:
        return self.market.adv_shares(day, slot)

    # ---------------------------------------------------------------- books
    @cached_property
    def _mom_weights(self) -> np.ndarray:
        class _Ctx:
            universe = self.universe

        return self.live.rule.weights(_Ctx, self.scores)

    def mom_book(self) -> np.ndarray:
        """T x N weights decided at each close (fractions of NAV, gross 2.0)."""
        return self._mom_weights

    @cached_property
    def _trend(self) -> np.ndarray:
        return legacy.ts_momentum(self.g, 200, self.g.age >= 1)

    @cached_property
    def _market(self) -> np.ndarray:
        return legacy.equal_weight_hold(self.g, self.g.age >= 1)

    def three_sleeve(self, cap=(1 / 3, 1 / 3, 1 / 3)) -> dict:
        """Sleeve weight matrices (each a fraction of ITS OWN capital) and the combined book (a fraction of NAV)."""
        sl = {"momentum": self.mom_book(), "trend": self._trend, "market": self._market}
        book = sum(c * sl[k] for c, k in zip(cap, sl))
        return {"sleeves": sl, "cap": dict(zip(sl, cap)), "book": book}

    # ---------------------------------------------------------------- helpers
    def shares_from_weights(self, w_row: np.ndarray, t: int, nav: float) -> dict:
        """Signed share counts by symbol for one row of weights, priced at the close of day t."""
        out = {}
        for slot in np.flatnonzero(w_row):
            px = self.market.close[t, slot]
            if np.isfinite(px) and px > 0:
                q = int(np.rint(w_row[slot] * nav / px))
                if q:
                    out[self.market.sym(self.g.sid[t, slot])] = q
        return out

    def daily_net_returns(self, w: np.ndarray, cost_mult: float = 1.0) -> np.ndarray:
        return gtm.pnl_from_weights(self.g, w, "t+1_open", cost_mult)["net"]


_WORLD: World | None = None


def get_world() -> World:
    global _WORLD
    if _WORLD is None:
        _WORLD = World()
    return _WORLD
