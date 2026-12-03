"""Shared helpers for the Module A4 experiments (Execution, TCA and Live Attribution).

Not run directly. Imported by a4_1_tca_attribution.py, a4_2_scheduling.py, a4_3_venues.py, a4_4_gap_report.py, a4_5_latency.py and
a4_6_attribution_pack.py, and by the demos a4_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a4_1_tca_attribution.py

Conventions (same as A1/A2 and I7):
  * Ground-Truth Market, seed 3, 13 synthetic years of 252 days; statistics from index 252 (START) unless a week is named.
  * Everything runs on the SIMULATED desk in course_lab/desk/ (read-only). Outputs go to course_lab/outputs/L3/a4/.
  * Any "as of" stamp written to an output uses FIXED_CLOCK, so reruns are byte-identical.

What this module adds (nothing in desk/, factory/ or toolkit/ is edited):
  * LedgerRunner: a DeskRunner subclass that keeps (a) the desk's own view of every fill, (b) the day's intended orders, (c) the broker's
    positions and cash at each close, (d) the desk's books BEFORE the end-of-day broker-first resync. The simulated broker is swapped for
    LedgerBroker (same class plus a ledger of every fill it really executed: the "administrator" record).
  * attribute_day(): Perold-style P&L attribution that ties out to the broker's P&L to the cent (see its docstring for the identity).
ILLUSTRATIVE execution assumptions are the A1 ones (latency lognormal median 40 ms, slices fill 50-100% of the remainder, 10% POV cap,
the desk job late on 30% of days). Dollars are SYNTHETIC dollars.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit"), os.path.join(LAB, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import desk.runner as _runner_mod  # noqa: E402
from desk import (DayMap, DeskRunner, FaultPlan, LiveBook, MsgKind, RunConfig, Side, SimBroker, SimConfig, SimMarket)  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L3", "a4")
START = 252
FIXED_CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
os.makedirs(OUT, exist_ok=True)


def save_json(name: str, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (date,)):
            return o.isoformat()
        raise TypeError(type(o).__name__)
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=default)
        fh.write("\n")


def save_csv(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, float_format="%.6g")


# ----------------------------------------------------------------------------------------------- ledger broker and runner
class LedgerBroker(SimBroker):
    """SimBroker plus a ledger of every fill it really executed (the independent record), including recall buy-ins."""

    def _emit(self, kind, t, cl="", boid="", exec_id="", symbol="", side="", qty=0, price=0.0, reason=""):
        if kind is MsgKind.FILL:       # every real execution passes here once; the duplicate / twin messages are made INSIDE super()._emit
            self.ledger.append({"exec_id": exec_id, "t": t, "cl": cl, "symbol": symbol, "side": side, "qty": int(qty), "price": float(price), "reason": reason})
        super()._emit(kind, t, cl, boid, exec_id, symbol, side, qty, price, reason)


class LedgerRunner(DeskRunner):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.broker.__class__ = LedgerBroker
        self.broker.ledger = []
        self.desk_fills: list = []          # what the desk's OMS counted (dedupe-aware), as DayLog counts them
        self.intended: dict = {}            # day -> {sym: signed shares} decided at the previous close
        self.eod: dict = {}                 # day -> (broker positions, broker cash) after the close and the delistings
        self.pre: dict = {}                 # day -> (desk positions, desk cash) BEFORE the end-of-day resync

    def _day(self, dt, last):
        day = self.daymap.day_of_date(dt)
        if day is not None:
            sig = defaultdict(int)
            for sym, side, qty, _ in self.pending:
                sig[sym] += side.sign * qty
            self.intended[day] = dict(sig)
        return super()._day(dt, last)

    def _account(self, m, notes, log):
        before = log.fills
        super()._account(m, notes, log)
        if log.fills > before and self._cur_day is not None:
            self.desk_fills.append({"day": self._cur_day, "exec_id": m.exec_id, "symbol": m.symbol, "side": m.side, "qty": int(m.qty), "price": float(m.price)})

    def _end_of_day(self, day, log, last, before_acc):
        orig = _runner_mod.reconcile

        def spy(oms, snap, *a, **k):
            self.pre[day] = (dict(oms.positions), float(oms.cash))
            return orig(oms, snap, *a, **k)
        _runner_mod.reconcile = spy
        try:
            super()._end_of_day(day, log, last, before_acc)
        finally:
            _runner_mod.reconcile = orig
        self.eod[day] = ({k: v for k, v in self.broker.pos.items() if v}, float(self.broker.cash))

    # -- helpers
    def nav_of(self, pos: dict, cash: float, day: int) -> float:
        return self._nav_of(pos, cash, day)

    def fills_by_day(self) -> dict:
        out = defaultdict(list)
        for e in self.broker.ledger:
            hit = self.daymap.session_at(e["t"])
            if hit is not None:
                out[hit[0]].append(e)
        return out


def trailing_beta(g, win: int = 252, minp: int = 60) -> np.ndarray:
    """Per-slot beta to the market factor g.mkt, estimated on returns up to the PREVIOUS close (shift 1). Clipped to [0.3, 2.0]; gaps = 1.0."""
    m = pd.Series(g.mkt)
    R = pd.DataFrame(g.r)
    beta = R.rolling(win, min_periods=minp).cov(m).div(m.rolling(win, min_periods=minp).var(), axis=0).shift(1).to_numpy()
    return np.clip(np.where(np.isfinite(beta), beta, 1.0), 0.3, 2.0)


def attribute_day(r: LedgerRunner, day: int, beta: np.ndarray, cost_mult: float = 1.0, equity0: float | None = None) -> dict:
    """Perold-style attribution of one day's broker P&L. The identity (exact, no fitting):

        dNAV = sum P0*(C1 - C0)  +  sum s*q*(C1 - px)               P0 = shares at the start of the day, fills (s=+1 buy, -1 sell, q shares, px)
             = sum (P0+F)*(C1 - C0)  -  sum s*q*(px - D)             D = decision price = previous close C0; F = signed shares filled
             = PAPER  -  opportunity  -  shortfall,                   PAPER = sum (P0+I)*(C1-C0)  (I = signed shares we MEANT to trade)
        opportunity = sum (I - F)*(C1 - C0)                           the move on shares we meant to trade and did not (or traded unasked)
        shortfall   = delay + timing + spread + forced buy-in
        delay  = sum s*q*(O - D)       the overnight gap between the decision close and the open
        timing = sum s*q*(M - O)       the drift between the open and the fill (M = mid at the fill)
        spread = sum s*q*(px - M)      the half-spread paid
        PAPER  = beta + alpha          beta = sum (P0+I)*C0*beta_i * market return;  alpha = the rest (stock-specific, hedged return)
    Fees and stamp are zero in the simulator (no fee model): the row stays in the template. Residual = broker dNAV - the sum of the lines.
    """
    mk = r.market
    prev_pos, prev_cash = r.eod.get(day - 1, ({}, equity0 if equity0 is not None else r.cfg.equity))
    pos1, cash1 = r.eod[day]
    nav0 = r.nav_of(prev_pos, prev_cash, day - 1)
    nav1 = r.nav_of(pos1, cash1, day)
    fills = r.fills_by_day().get(day, [])
    I = r.intended.get(day, {})
    F = defaultdict(int)
    delay = timing = spread = forced = 0.0
    for e in fills:
        sym, s, q, px = e["symbol"], (1 if e["side"] == Side.BUY.value else -1), e["qty"], e["price"]
        F[sym] += s * q
        slot = mk.slot(day, sym)
        D = mk.last_price(sym, day - 1)
        O = float(mk.open[day, slot]) if slot >= 0 else D
        hs = float(mk.hs[day, slot]) if slot >= 0 else 0.0
        if e["reason"] == "RECALL_BUYIN":
            forced += s * q * (px - D)
            continue
        M = px / (1.0 + s * hs * cost_mult / 1e4)
        delay += s * q * (O - D)
        timing += s * q * (M - O)
        spread += s * q * (px - M)
    syms = set(prev_pos) | set(I) | set(F)
    paper = opp = beta_pl = 0.0
    mret = float(np.nan_to_num(r.market.g.mkt[day]))
    for sym in sorted(syms):
        C0, C1 = mk.last_price(sym, day - 1), mk.last_price(sym, day)
        if not (np.isfinite(C0) and np.isfinite(C1)):
            C1 = C1 if np.isfinite(C1) else 0.0
            C0 = C0 if np.isfinite(C0) else C1
        dC = C1 - C0
        p_paper = prev_pos.get(sym, 0) + I.get(sym, 0)
        paper += p_paper * dC
        opp += (I.get(sym, 0) - F.get(sym, 0)) * dC
        slot = mk.slot(day, sym)
        b = float(beta[day, slot]) if slot >= 0 else 1.0
        beta_pl += p_paper * C0 * b * mret
    alpha = paper - beta_pl
    d_nav = nav1 - nav0
    lines = {"beta": beta_pl, "alpha": alpha, "not_filled": -opp, "delay": -delay, "timing": -timing, "spread": -spread, "forced_buyin": -forced, "fees_stamp": 0.0}
    resid = d_nav - sum(lines.values())
    return {"day": day, "nav0": nav0, "nav1": nav1, "pnl_broker": d_nav, **lines, "residual": resid, "paper_pnl": paper,
            "traded_notional": float(sum(abs(e["qty"] * e["price"]) for e in fills)), "n_fills": len(fills)}


def flash_vs_broker(r: LedgerRunner, day: int, equity0: float | None = None) -> dict:
    """The desk's own P&L (its books before the resync) against the broker's, and the part of the difference the two fill records explain."""
    mk = r.market
    prev_pos, prev_cash = r.eod.get(day - 1, ({}, equity0 if equity0 is not None else r.cfg.equity))
    nav0 = r.nav_of(prev_pos, prev_cash, day - 1)
    dp, dc = r.pre[day]
    flash = r.nav_of(dp, dc, day) - nav0
    broker = r.nav_of(*r.eod[day], day) - nav0
    broker_ids = {e["exec_id"] for e in r.broker.ledger if r.daymap.session_at(e["t"]) and r.daymap.session_at(e["t"])[0] == day}
    desk_ids = {f["exec_id"] for f in r.desk_fills if f["day"] == day}

    def val(side, q, px, sym):
        s = 1 if side == Side.BUY.value else -1
        return s * q * (mk.last_price(sym, day) - px)
    missing = sum(val(e["side"], e["qty"], e["price"], e["symbol"]) for e in r.broker.ledger
                  if e["exec_id"] not in desk_ids and r.daymap.session_at(e["t"]) and r.daymap.session_at(e["t"])[0] == day)
    extra = sum(val(f["side"], f["qty"], f["price"], f["symbol"]) for f in r.desk_fills if f["day"] == day and f["exec_id"] not in broker_ids)
    return {"day": day, "flash_pnl": flash, "broker_pnl": broker, "residual": flash - broker, "explained_missing_fills": -missing, "explained_extra_fills": extra,
            "unexplained": (flash - broker) - (extra - missing)}
