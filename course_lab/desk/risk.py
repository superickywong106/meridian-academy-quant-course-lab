"""The pre-trade risk gate: the ONLY path to the router (lesson A1.1). Module A2 extends this file's hooks.

    intent --> RiskGate.approve(intent, ctx) --> Approved | Refused
    Router.send() accepts only Approved, and an Approved can only be issued by a RiskGate.

Honest limit: Python cannot make a bypass impossible (anyone can import the module's private seal). What this does is
make the bypass loud: Router.send(raw_intent) raises TypeError, a hand-built Approved raises PermissionError, and every
decision, approval or refusal, lands in `gate.audit`. That is the "impossible or loudly audited" bar of lesson A2.1.

A check is any callable (intent, ctx) -> Breach | None. A hard breach refuses the order. A soft breach lets it through
with a warning attached (A2.1 is about why soft blocks that people can override are how Citigroup's US$444bn basket
got out; here they exist so you can see the difference).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Mapping

from .orders import OrderIntent, Side


@dataclass(frozen=True)
class Breach:
    code: str
    message: str
    hard: bool = True


@dataclass
class GateContext:
    now: datetime
    positions: Mapping            # symbol -> signed shares (the internal book)
    nav: float
    marks: Mapping                # symbol -> last known price
    quote_ts: Mapping | None = None      # symbol -> timestamp of the latest quote (for the stale-quote check)
    tradable: Callable | None = None     # symbol -> bool, from the symbol master


class _Seal:
    __slots__ = ()


_SEAL = _Seal()


@dataclass(frozen=True)
class Approved:
    intent: OrderIntent
    warnings: tuple = ()
    _seal: object = field(default=None, repr=False, compare=False)

    def verify(self) -> None:
        if self._seal is not _SEAL:
            raise PermissionError("Approved order not issued by a RiskGate: the router refuses it")


@dataclass(frozen=True)
class Refused:
    intent: OrderIntent
    breaches: tuple

    @property
    def codes(self) -> tuple:
        return tuple(b.code for b in self.breaches)


class KillSwitch:
    """modes: 'halt' refuses every order; 'reduce_only' lets through orders that shrink an existing position."""

    def __init__(self):
        self.engaged, self.mode, self.reason, self.who, self.at = False, "halt", "", "", None

    def engage(self, reason: str, who: str, now: datetime, mode: str = "halt") -> None:
        if mode not in ("halt", "reduce_only"):
            raise ValueError(mode)
        self.engaged, self.mode, self.reason, self.who, self.at = True, mode, reason, who, now

    def release(self, who: str, now: datetime) -> None:
        self.engaged, self.reason, self.who, self.at = False, f"released by {who}", who, now


Check = Callable[[OrderIntent, GateContext], "Breach | None"]


def max_order_qty(limit: int) -> Check:
    def check(i, ctx):
        return Breach("MAX_QTY", f"{i.qty} > {limit} shares") if i.qty > limit else None
    return check


def max_order_notional(limit: float) -> Check:
    def check(i, ctx):
        px = i.ref_price or ctx.marks.get(i.symbol)
        if px is None:
            return Breach("NO_PRICE", f"no reference price for {i.symbol}")
        return Breach("MAX_NOTIONAL", f"{i.qty * px:,.0f} > {limit:,.0f}") if i.qty * px > limit else None
    return check


def price_band(pct: float) -> Check:
    """Refuse when the price the order was sized on is more than `pct` away from the latest mark (fat finger, stale input)."""
    def check(i, ctx):
        mark, ref = ctx.marks.get(i.symbol), i.ref_price
        if mark and ref and abs(ref / mark - 1) > pct:
            return Breach("PRICE_BAND", f"ref {ref:.2f} vs mark {mark:.2f}")
        return None
    return check


def stale_quote(max_age_s: float) -> Check:
    def check(i, ctx):
        if ctx.quote_ts is None:
            return None
        ts = ctx.quote_ts.get(i.symbol)
        if ts is None or (ctx.now - ts).total_seconds() > max_age_s:
            return Breach("STALE_QUOTE", f"{i.symbol} quote age > {max_age_s:.0f}s")
        return None
    return check


def symbol_tradable() -> Check:
    def check(i, ctx):
        return Breach("NOT_TRADABLE", f"{i.symbol} is not tradable") if ctx.tradable and not ctx.tradable(i.symbol) else None
    return check


class RiskGate:
    def __init__(self, checks=(), kill: KillSwitch | None = None):
        self.checks = list(checks)
        self.kill = kill or KillSwitch()
        self.audit: list = []

    def add(self, check: Check) -> "RiskGate":
        self.checks.append(check)
        return self

    def _reduces(self, i: OrderIntent, ctx: GateContext) -> bool:
        pos = ctx.positions.get(i.symbol, 0)
        return (i.side is Side.SELL and pos > 0 and i.qty <= pos) or (i.side is Side.BUY and pos < 0 and i.qty <= -pos)

    def approve(self, intent: OrderIntent, ctx: GateContext):
        breaches = []
        if self.kill.engaged and not (self.kill.mode == "reduce_only" and self._reduces(intent, ctx)):
            breaches.append(Breach("KILL_SWITCH", f"{self.kill.reason} (by {self.kill.who})"))
        for c in self.checks:
            b = c(intent, ctx)
            if b is not None:
                breaches.append(b)
        hard = [b for b in breaches if b.hard]
        self.audit.append((ctx.now, intent.cl_ord_id, "REFUSED" if hard else "APPROVED", tuple(b.code for b in breaches)))
        if hard:
            return Refused(intent, tuple(breaches))
        return Approved(intent, tuple(b.message for b in breaches), _SEAL)
