"""Reconciliation: do our books agree with the broker's? Daily, before the next open (lesson A1.4).

reconcile()  internal book (OMS) vs the broker's statement: positions, cash, working orders.
three_way()  internal vs broker vs an independent administrator: the odd one out is the likely culprit.

What reconciliation can and cannot see: it compares two records of what HAPPENED. It does not know what you MEANT to do.
A reject storm leaves both books agreeing on a position that is wrong; a double-send under a new ID leaves both books
agreeing on twice the position. Those are caught by intended-vs-sent and by pre-trade limits (Module A2), not here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .orders import OMS, TERMINAL


@dataclass(frozen=True)
class Break:
    kind: str            # POSITION_MISMATCH | MISSING_AT_BROKER | UNKNOWN_AT_US | CASH_MISMATCH | ORDER_MISSING_AT_BROKER | ORDER_UNKNOWN_AT_US
    symbol: str
    ours: float
    theirs: float
    note: str = ""

    @property
    def diff(self) -> float:
        return self.ours - self.theirs


@dataclass
class ReconReport:
    breaks: list = field(default_factory=list)
    n_checked: int = 0

    @property
    def clean(self) -> bool:
        return not self.breaks

    def kinds(self) -> Counter:
        return Counter(b.kind for b in self.breaks)


def reconcile(oms: OMS, snap, cash_tol: float = 0.01) -> ReconReport:
    rep = ReconReport()
    syms = set(oms.positions) | set(snap.positions)
    rep.n_checked = len(syms)
    for s in sorted(syms):
        ours, theirs = oms.positions.get(s, 0), snap.positions.get(s, 0)
        if ours == theirs:
            continue
        kind = "UNKNOWN_AT_US" if ours == 0 else "MISSING_AT_BROKER" if theirs == 0 else "POSITION_MISMATCH"
        rep.breaks.append(Break(kind, s, ours, theirs))
    if abs(oms.cash - snap.cash) > max(cash_tol, 1e-9 * abs(snap.cash)):
        rep.breaks.append(Break("CASH_MISMATCH", "", oms.cash, snap.cash))
    ours_open = {o.cl_ord_id for o in oms.orders.values() if o.state not in TERMINAL and o.acked}
    for cid in sorted(ours_open - set(snap.open_orders)):
        rep.breaks.append(Break("ORDER_MISSING_AT_BROKER", cid, 1, 0, oms.orders[cid].symbol))
    for cid in sorted(set(snap.open_orders) - {o.cl_ord_id for o in oms.orders.values() if o.state not in TERMINAL}):
        rep.breaks.append(Break("ORDER_UNKNOWN_AT_US", cid, 0, 1, snap.open_orders[cid][0]))
    return rep


@dataclass(frozen=True)
class ThreeWayBreak:
    symbol: str
    internal: int
    broker: int
    admin: int
    culprit: str         # "internal" | "broker" | "admin" | "all_differ"


def three_way(internal: dict, broker: dict, admin: dict) -> list:
    """Positions by symbol from three independent sources. If two agree and one differs, the one that differs is the suspect."""
    out = []
    for s in sorted(set(internal) | set(broker) | set(admin)):
        i, b, a = internal.get(s, 0), broker.get(s, 0), admin.get(s, 0)
        if i == b == a:
            continue
        if i == b:
            culprit = "admin"
        elif b == a:
            culprit = "internal"
        elif i == a:
            culprit = "broker"
        else:
            culprit = "all_differ"
        out.append(ThreeWayBreak(s, i, b, a, culprit))
    return out
