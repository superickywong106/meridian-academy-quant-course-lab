"""An independent, machinery-free reference for the desk with IDEAL execution: no OMS, no broker, just arrays.

Used by test_parity.py: the full desk (gate, router, OMS, simulated broker, reconciliation) with ideal fills must give the
same NAV path as this ~40-line loop. If it does not, the machinery changed the maths.
Conventions (same as the desk): decide at the close of day t, trade at the open of t+1 at open * (1 +/- half-spread);
hold SHARE COUNTS between rebalances; a delisting is cash-settled at the final close.
"""
from __future__ import annotations

import numpy as np

from desk.book import BufferedDecile
from desk.broker import SimMarket


def reference_nav(market: SimMarket, scores: np.ndarray, uni: np.ndarray, start: int, end: int, equity: float,
                  every: int = 21, buffer: float = 1.0, attribution: bool = False):
    g, rule = market.g, BufferedDecile(0.1, every, buffer)
    N = g.r.shape[1]
    cash, shares, target = float(equity), np.zeros(N), np.zeros(N)
    cur = np.zeros(N)
    dead = {d: set() for d in range(g.r.shape[0])}
    for d, syms in market._delist.items():
        for sym in syms:
            dead[d].add(market.slot(d, sym))
    nav, gross_pnl, delist_pnl = {}, np.zeros(end - start), np.zeros(end - start)
    prev_shares = np.zeros(N)
    for d in range(start, end):
        hs = market.hs[d] / 1e4
        old = shares.copy()
        trade = target - shares
        px = market.open[d] * (1 + np.sign(trade) * hs)
        cash -= float((trade * px).sum())
        shares = shares + trade
        if attribution:                                   # gross P&L before trading costs: overnight on the old book, daytime on the new one
            day_pnl = old * (market.open[d] - market.prev_close[d]) + shares * (market.close[d] - market.open[d])
            day_pnl = np.where(np.isfinite(day_pnl), day_pnl, 0.0)
            gross_pnl[d - start] = day_pnl.sum()
            delist_pnl[d - start] = sum(day_pnl[slot] for slot in dead[d])
        for slot in dead[d]:
            cash += shares[slot] * market.close[d, slot]
            shares[slot] = 0.0
        nav[d] = cash + float(np.nansum(shares * np.where(shares != 0, market.close[d], 0.0)))
        cur = np.where(uni[d], cur, 0.0)
        if d % every == 0:
            cur = rule.step(cur, scores[d], uni[d])
            target = np.zeros(N)
            for slot in np.flatnonzero(cur):
                if slot in dead[d]:
                    continue
                target[slot] = np.rint(cur[slot] * nav[d] / market.close[d, slot])
        else:
            for slot in dead[d]:
                target[slot] = 0.0
    out = np.array([nav[d] for d in range(start, end)])
    return (out, gross_pnl, delist_pnl) if attribution else out
