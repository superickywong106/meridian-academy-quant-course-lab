"""The live candidate: the Course 2 momentum book with the I7.5 turnover control (read-only signal from course_lab/factory).

    score  = factory.parts.Momentum(120, 5)        return from t-125 to t-5, point-in-time universe
    book   = decile long-short, gross 2.0, REBALANCE EVERY 21 DAYS, EXIT BUFFER 1.0 (pre-registered in I7.5; pick: net Sharpe
             1.23 at 1x costs, 1.07 at 2x; see course_lab/outputs/L2/i7/turnover_grid.csv)
Between rebalances the desk holds SHARE COUNTS (it does not trade back to constant weights, which the vectorised model
does for free). BufferedDecile below is the I7.5 portfolio rule re-implemented here (the original lives in an experiment
file); tests/test_book.py proves it reproduces the recorded I7.5 numbers through the factory.
"""
from __future__ import annotations

import numpy as np

from . import _paths  # noqa: F401
from factory import Context, FactoryConfig, Strategy, panel_from_gtm  # noqa: E402
from factory.parts import Momentum, PassThrough  # noqa: E402


class BufferedDecile:
    """Decile long-short with an exit buffer (hysteresis). buffer=0 is plain decile long-short. Factory Portfolio contract."""

    def __init__(self, frac: float = 0.1, every: int = 21, buffer: float = 1.0, gross: float = 2.0):
        self.frac, self.every, self.buffer, self.gross = frac, every, buffer, gross

    @property
    def gross_cap(self) -> float:
        return self.gross

    @staticmethod
    def _keep(best_first, incumbent, s, line, k, up):
        inc = [i for i in best_first if incumbent[i] and ((s[i] >= line) if up else (s[i] <= line))][:k]
        chosen, have = list(inc), set(inc)
        for i in best_first:
            if len(chosen) >= k:
                break
            if i not in have:
                chosen.append(i)
        return np.array(chosen, dtype=int)

    def step(self, cur: np.ndarray, scores_t: np.ndarray, uni_t: np.ndarray) -> np.ndarray:
        """One rebalance: current weights + today's scores -> target weights."""
        N = len(cur)
        ok = uni_t & (scores_t != 0)
        n = int(ok.sum())
        tgt = np.zeros(N)
        if n >= 20:
            k = max(int(n * self.frac), 1)
            s = np.where(ok, scores_t, np.nan)
            order = np.argsort(s)[:n]
            longs, shorts = order[-k:], order[:k]
            if self.buffer > 0:
                sd = float(np.nanstd(s))
                longs = self._keep(order[::-1], cur > 0, s, s[order[-k]] - self.buffer * sd, k, True)
                shorts = self._keep(order, cur < 0, s, s[order[k - 1]] + self.buffer * sd, k, False)
            tgt[longs] = (self.gross / 2) / k
            tgt[shorts] = -(self.gross / 2) / k
        return tgt

    def weights(self, ctx, scores: np.ndarray) -> np.ndarray:
        uni = ctx.universe & np.isfinite(scores)
        T, N = scores.shape
        w, cur = np.zeros((T, N)), np.zeros(N)
        for t in range(T):
            cur = np.where(uni[t], cur, 0.0)
            if t % self.every == 0:
                cur = self.step(cur, scores[t], uni[t])
            w[t] = cur
        return w


def live_strategy(every: int = 21, buffer: float = 1.0) -> Strategy:
    feat = Momentum(120, 5)
    return Strategy(name=f"mom120_5_every{every}_buf{buffer:g}", family="momentum_turnover_control", features=(feat,),
                    signal=PassThrough(feat.name), portfolio=BufferedDecile(0.1, every, buffer))


class LiveBook:
    """Turns the signal into target SHARE COUNTS at each close. decide(t, nav) is called with data up to the close of day t.

    ramp: optional scale-in for the FIRST deployment from flat, e.g. (1/3, 2/3, 1.0): the book is built over three days
    (a small-live step), each day's targets being that fraction of the full book."""

    def __init__(self, market, every: int = 21, buffer: float = 1.0, frac: float = 0.1, gross: float = 2.0, ramp=None):
        self.market, self.g = market, market.g
        self.panel = panel_from_gtm(self.g)
        self.rule = BufferedDecile(frac, every, buffer, gross)
        self.scores = Momentum(120, 5).compute(self.panel)
        self.uni = self.panel.pit & np.isfinite(self.scores)
        self.cur = np.zeros(self.g.r.shape[1])
        self.targets: dict = {}
        self.last_rebalance: int | None = None
        self.ramp = tuple(ramp) if ramp else ()
        self._ramp_i = 0

    def fresh(self, ramp=None) -> "LiveBook":
        """A new book with no positions that shares this one's (read-only) signal arrays: cheap, for many seeded runs."""
        b = object.__new__(LiveBook)
        b.__dict__.update(self.__dict__)
        b.cur, b.targets, b.last_rebalance = np.zeros_like(self.cur), {}, None
        b.ramp = tuple(ramp) if ramp else (self.ramp if ramp is None else ())
        b._ramp_i = 0
        return b

    def _shares(self, t: int, nav: float, f: float, dead) -> dict:
        tg = {}
        for slot in np.flatnonzero(self.cur):
            sym = self.market.sym(self.g.sid[t, slot])
            if sym not in dead:
                q = int(np.rint(self.cur[slot] * f * nav / self.market.close[t, slot]))
                if q:
                    tg[sym] = q
        return tg

    def decide(self, t: int, nav: float) -> dict:
        """Target shares by symbol, decided at the close of day t, to be traded at the next open (the T+1 rule)."""
        self.cur = np.where(self.uni[t], self.cur, 0.0)
        dead = self.market.delisted(t)
        rebalance = t % self.rule.every == 0
        if rebalance:
            self.cur = self.rule.step(self.cur, self.scores[t], self.uni[t])
            self.last_rebalance = t
            self._ramp_i = 0 if (self.ramp and not self.targets) else len(self.ramp)
        ramping = self._ramp_i < len(self.ramp) and bool(self.cur.any())
        if ramping:
            self.targets = self._shares(t, nav, self.ramp[self._ramp_i], dead)
            self._ramp_i += 1
        elif rebalance:
            self.targets = self._shares(t, nav, 1.0, dead)
        else:
            self.targets = {s: q for s, q in self.targets.items() if s not in dead}
        return dict(self.targets)
