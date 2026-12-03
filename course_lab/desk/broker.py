"""The broker boundary and a SIMULATED broker that replays the Ground-Truth Market day by day.

`Broker` is the protocol every adapter implements (the simulator here; ib_async, alpaca-py, futu-api, tigeropen, longbridge,
CCXT would each be a thin adapter with the same eight methods, written as `# sketch` in lesson A1.4: none is reachable
from this course container, so nothing here talks to a real broker).

SimBroker is deliberately a small, honest model, not a market microstructure engine:
  * Prices: the GTM has an open and a close per day. Intraday we draw a straight line from the open to the close
    (ILLUSTRATIVE synthetic path) and fill at the line, plus the day's half-spread against us. At the open, fills are at
    the open. Splits are out of scope: prices are the split-adjusted total-return series times the IPO price.
  * Execution: an accepted market order is worked in slices every `slice_minutes`; each slice fills a random share of what
    is left, capped at `pov_cap` of that slice's expected volume (ADV from the GTM). Whatever is left at the close expires.
  * Latency: lognormal, applied to arrival, ack and fill delivery separately, so messages can overtake each other.
  * Rejects: market closed, unknown/untradable symbol, no locate (short), no margin / no settled cash, duplicate client
    order ID, and any reject window the fault plan opens. Margin, locate and borrow numbers are ILLUSTRATIVE: R6 has no
    margin or borrow-fee rows (R6 sections 2.9 and 6), so none is presented as fact.
  * Faults: disconnects (with or without replay), reject storms, stale quotes, duplicate fills (same or new exec ID),
    reordered and randomly dropped messages, lost acks, recalls (forced buy-ins).
Delisting: a position in a stock that delists is cash-settled at its final close and announced by a CORP_ACTION message.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Callable, Iterable, Protocol

import numpy as np

from . import _paths  # noqa: F401
import gtm  # noqa: E402,F401

from .calendars import DayMap, ExchangeCalendar, Session
from .clock import SimClock
from .orders import BrokerMsg, MsgKind, Side, WireOrder


class BrokerDisconnected(ConnectionError):
    pass


class SubmitTimeout(TimeoutError):
    """The send raised but the order may have reached the broker. The one case where 'retry' is dangerous without an ID."""


@dataclass(frozen=True)
class Quote:
    symbol: str
    bid: float
    ask: float
    ts: datetime


@dataclass
class BrokerSnapshot:
    positions: dict
    cash: float
    open_orders: dict          # cl_ord_id -> (symbol, side, qty, cum_qty)
    ts: datetime
    seq: int = 0               # watermark: every message with seq <= this is already reflected in this snapshot


class Broker(Protocol):
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    @property
    def connected(self) -> bool: ...
    def server_time(self) -> datetime: ...
    def submit(self, wire: WireOrder) -> None: ...
    def cancel(self, cl_ord_id: str) -> None: ...
    def poll(self) -> list: ...
    def replay(self, seqs: Iterable[int] | None = None, cl_ord_id: str | None = None) -> list: ...
    def snapshot(self) -> BrokerSnapshot: ...
    def quote(self, symbol: str) -> Quote: ...


# ------------------------------------------------------------------------------------------------- market data
class SimMarket:
    """Prices, spreads and volumes of the Ground-Truth Market in broker form (symbols, opens, closes)."""

    def __init__(self, g):
        self.g = g
        self.T, self.N = g.r.shape
        ev = g.events
        ipo = ev[ev.event == "ipo"].drop_duplicates("stock_id").set_index("stock_id")["price"]
        lut = np.full(int(g.sid.max()) + 1, np.nan)
        lut[ipo.index.to_numpy()] = ipo.to_numpy()
        idx = g.adjusted_index()
        self.close = np.where(g.sid >= 0, lut[np.clip(g.sid, 0, None)] * idx, np.nan)
        prev = np.vstack([self.close[:1], self.close[:-1]])
        self.prev_close = prev
        self.open = np.where(g.age >= 1, prev * (1.0 + np.nan_to_num(g.r_on)), self.close)
        self.r_id = np.nan_to_num(g.r_id)
        self.hs = np.nan_to_num(g.half_spread_bps, nan=10.0)
        self._maps: dict = {}
        self._final: dict = {}
        self._delist: dict = {}
        for day, stock, kind in zip(ev.day.to_numpy(), ev.stock_id.to_numpy(), ev.event.to_numpy()):
            if kind.startswith("delist") and day < self.T:
                slot = int(np.flatnonzero(g.sid[int(day)] == stock)[0])
                sym = self.sym(stock)
                self._final[sym] = float(self.close[int(day), slot])
                self._delist.setdefault(int(day), {})[sym] = self._final[sym]

    @staticmethod
    def sym(sid) -> str:
        return f"S{int(sid):05d}"

    @staticmethod
    def sid_of(sym: str) -> int:
        return int(sym[1:])

    def _map(self, day: int) -> dict:
        m = self._maps.get(day)
        if m is None:
            if len(self._maps) > 6:
                self._maps.clear()
            m = self._maps[day] = {int(s): i for i, s in enumerate(self.g.sid[day])}
        return m

    def slot(self, day: int, sym: str) -> int:
        return self._map(day).get(self.sid_of(sym), -1)

    def tradable(self, day: int, sym: str) -> bool:
        i = self.slot(day, sym)
        return i >= 0 and self.g.age[day, i] >= 1

    def delisted(self, day: int) -> dict:
        return self._delist.get(day, {})

    def last_price(self, sym: str, day: int) -> float:
        i = self.slot(day, sym)
        if i >= 0 and np.isfinite(self.close[day, i]):
            return float(self.close[day, i])
        return self._final.get(sym, float("nan"))

    def adv_shares(self, day: int, slot: int) -> float:
        return float(self.g.adv_musd[day, slot]) * 1e6 / max(float(self.prev_close[day, slot]), 1e-9)

    def px_at(self, day: int, slot: int, frac: float) -> float:
        return float(self.open[day, slot]) * (1.0 + min(max(frac, 0.0), 1.0) * float(self.r_id[day, slot]))


# ------------------------------------------------------------------------------------------------- faults and config
@dataclass
class Outage:
    start: datetime
    end: datetime
    replay: bool = True          # True: messages held during the outage are delivered after it. False: they are lost.
    visible_gap: bool = True     # lost messages still consume sequence numbers (a gap you can detect) or vanish silently


@dataclass
class RejectWindow:
    start: datetime
    end: datetime
    reason: str = "SESSION_BLOCKED"


@dataclass
class StaleWindow:
    start: datetime
    end: datetime
    symbols: frozenset | None = None      # None = every symbol


@dataclass
class FaultPlan:
    outages: list = field(default_factory=list)
    reject_windows: list = field(default_factory=list)
    stale_windows: list = field(default_factory=list)
    recalls: list = field(default_factory=list)       # (datetime, symbol): forced buy-in of a short
    p_dup_fill: float = 0.0              # a fill is delivered twice (same exec_id and seq)
    p_dup_new_exec: float = 0.0          # the broker sends a SECOND fill with a new exec_id (a broker bug)
    p_reorder: float = 0.0               # adjacent messages in a poll are swapped
    p_drop: float = 0.0                  # a delivery is dropped but the message stays resendable (gap, then replay)
    p_ack_lost: float = 0.0              # submit() raises SubmitTimeout and the ack never arrives, but the order is live


@dataclass
class SimConfig:
    latency_ms: float = 40.0
    latency_sigma: float = 0.6
    pre_open_minutes: float = 60.0
    slice_minutes: float = 5.0
    fill_lo: float = 0.5
    pov_cap: float = 0.10
    cost_mult: float = 1.0
    account: str = "margin"              # "margin" | "cash"
    max_gross: float = 2.5               # ILLUSTRATIVE house limit: gross exposure / equity
    htb_share: float = 0.0               # ILLUSTRATIVE share of names with no locate (hash of the symbol decides)
    locate_fn: Callable | None = None    # (day, symbol) -> bool overrides htb_share
    calendar: ExchangeCalendar | None = None    # needed for cash-account settlement
    cancel_on_disconnect: bool = False


@dataclass
class _B:
    wire: WireOrder
    boid: str
    day: int
    slot: int
    session: Session
    cum: int = 0
    working: bool = True


def _hash01(sym: str) -> float:
    import hashlib
    return int(hashlib.sha1(sym.encode()).hexdigest()[:8], 16) / 2**32


class SimBroker:
    def __init__(self, market: SimMarket, daymap: DayMap, clock: SimClock, cfg: SimConfig | None = None,
                 faults: FaultPlan | None = None, seed: int = 0, cash: float = 0.0):
        self.market, self.daymap, self.clock = market, daymap, clock
        self.cfg, self.faults = cfg or SimConfig(), faults or FaultPlan()
        self.rng = np.random.default_rng([seed, 4242])
        self.cash, self.pos = float(cash), {}
        self.stats: Counter = Counter()
        self._orders: dict = {}
        self._heap: list = []
        self._outbox: list = []
        self._n = 0
        self._seq = 0
        self._exec_n = 0
        self._boid = 0
        self._log_seq: dict = {}
        self._log_cl: dict = {}
        self._ack_drop: set = set()
        self._unsettled: list = []
        self._day_ptr = 0
        self._recalled: set = set()
        self._no_locate: set = set()          # symbols recalled from us: the shares cannot be re-borrowed

    # ---------------------------------------------------------------- connection
    def _outage_at(self, t: datetime):
        for o in self.faults.outages:
            if o.start <= t < o.end:
                return o
        return None

    @property
    def connected(self) -> bool:
        return self._outage_at(self.clock.now()) is None

    def connect(self) -> None:           # the simulator reconnects by itself when an outage ends
        return None

    def disconnect(self) -> None:
        return None

    @property
    def session_epoch(self) -> int:
        """Number of outages that have ended: changes when the connection comes back (the cue to recover)."""
        now = self.clock.now()
        return sum(1 for o in self.faults.outages if o.end <= now)

    def server_time(self) -> datetime:
        return self.clock.now()

    def busy(self) -> bool:
        return bool(self._heap) or bool(self._outbox)

    # ---------------------------------------------------------------- internals
    def _push(self, t: datetime, kind: str, payload) -> None:
        self._n += 1
        heapq.heappush(self._heap, (t, self._n, kind, payload))

    def _lat(self) -> timedelta:
        if self.cfg.latency_ms <= 0:
            return timedelta(0)
        return timedelta(milliseconds=float(self.rng.lognormal(math.log(self.cfg.latency_ms), self.cfg.latency_sigma)))

    def _emit(self, kind: MsgKind, t: datetime, cl: str = "", boid: str = "", exec_id: str = "", symbol: str = "",
              side: str = "", qty: int = 0, price: float = 0.0, reason: str = "") -> None:
        deliver = t + self._lat()
        out = self._outage_at(deliver)
        silent = out is not None and not out.replay and not out.visible_gap
        if not silent:
            self._seq += 1
        msg = BrokerMsg(kind, 0 if silent else self._seq, t, cl, boid, exec_id, symbol, side, qty, price, reason)
        lost = out is not None and not out.replay
        if not lost:
            self._log_seq[msg.seq] = msg
            self._log_cl.setdefault(cl, []).append(msg)
        if lost:
            self.stats["msgs_lost"] += 1
            return
        if kind is MsgKind.ACK and cl in self._ack_drop:
            self.stats["acks_lost"] += 1
            return
        if out is not None:
            deliver = out.end + self._lat()
        if self.faults.p_drop and self.rng.random() < self.faults.p_drop:
            self.stats["msgs_dropped"] += 1
            return
        self._n += 1
        heapq.heappush(self._outbox, (deliver, self._n, msg))
        if kind is MsgKind.FILL:
            if self.faults.p_dup_fill and self.rng.random() < self.faults.p_dup_fill:
                self._n += 1
                heapq.heappush(self._outbox, (deliver + self._lat() + timedelta(milliseconds=5), self._n, msg))
                self.stats["dup_fills_sent"] += 1
            if self.faults.p_dup_new_exec and self.rng.random() < self.faults.p_dup_new_exec:
                self._exec_n += 1
                self._seq += 1
                twin = replace(msg, seq=self._seq, exec_id=f"X{self._exec_n}")
                self._log_seq[twin.seq] = twin
                self._n += 1
                heapq.heappush(self._outbox, (deliver + self._lat() + timedelta(milliseconds=5), self._n, twin))
                self.stats["dup_new_exec_sent"] += 1

    # ---------------------------------------------------------------- client API
    def submit(self, wire: WireOrder) -> None:
        now = self.clock.now()
        if self._outage_at(now) is not None:
            raise BrokerDisconnected("session down")
        self._push(now + self._lat(), "arrive", wire)
        if self.faults.p_ack_lost and self.rng.random() < self.faults.p_ack_lost:
            self._ack_drop.add(wire.cl_ord_id)
            raise SubmitTimeout("no response")

    def cancel(self, cl_ord_id: str) -> None:
        now = self.clock.now()
        if self._outage_at(now) is not None:
            raise BrokerDisconnected("session down")
        self._push(now + self._lat(), "cancel", cl_ord_id)

    def replace(self, cl_ord_id: str, qty: int) -> None:
        now = self.clock.now()
        if self._outage_at(now) is not None:
            raise BrokerDisconnected("session down")
        self._push(now + self._lat(), "replace", (cl_ord_id, qty))

    def poll(self) -> list:
        now = self.clock.now()
        if self._outage_at(now) is not None:
            return []
        out = []
        while self._outbox and self._outbox[0][0] <= now:
            out.append(heapq.heappop(self._outbox)[2])
        if self.faults.p_reorder and len(out) > 1:
            for i in range(len(out) - 1):
                if self.rng.random() < self.faults.p_reorder:
                    out[i], out[i + 1] = out[i + 1], out[i]
                    self.stats["reordered"] += 1
        return out

    def replay(self, seqs: Iterable[int] | None = None, cl_ord_id: str | None = None) -> list:
        """FIX-style resend: messages the broker still has. Messages it lost for good are not here."""
        if cl_ord_id is not None:
            return list(self._log_cl.get(cl_ord_id, []))
        return [self._log_seq[s] for s in (seqs or []) if s in self._log_seq]

    def snapshot(self) -> BrokerSnapshot:
        open_orders = {cl: (b.wire.symbol, b.wire.side.value, b.wire.qty, b.cum) for cl, b in self._orders.items() if b.working}
        return BrokerSnapshot({k: v for k, v in self.pos.items() if v}, self.cash, open_orders, self.clock.now(), self._seq)

    def quote(self, symbol: str) -> Quote:
        now = self.clock.now()
        for w in self.faults.stale_windows:
            if w.start <= now < w.end and (w.symbols is None or symbol in w.symbols):
                now = w.start                                  # the feed froze when the window opened
                break
        hit = self.daymap.session_at(now)
        if hit is None:                                        # outside a session: the last close we know
            day = self.daymap.last_closed(now)
            if day is None:
                day = self.daymap.first_day
                sess, frac = self.daymap.session(day), 0.0
            else:
                sess, frac = self.daymap.session(day), 1.0
        else:
            day, sess = hit
            span = (sess.close_utc - sess.open_utc).total_seconds()
            frac = max(0.0, (now - sess.open_utc).total_seconds() / span)
        slot = self.market.slot(day, symbol)
        if slot < 0:
            raise KeyError(symbol)
        mid, hs = self.market.px_at(day, slot, frac), self.market.hs[day, slot] / 1e4
        return Quote(symbol, mid * (1 - hs), mid * (1 + hs), now)

    # ---------------------------------------------------------------- simulation
    def advance(self) -> None:
        """Process everything that happens up to the clock's now()."""
        now = self.clock.now()
        n = len(self.daymap)
        while self._day_ptr < n:
            day = self.daymap.first_day + self._day_ptr
            close = self.daymap.session(day).close_utc
            if close > now:
                break
            self._push(close, "close", day)
            self._push(close + timedelta(minutes=1), "ca", day)
            self._day_ptr += 1
        for when, sym in self.faults.recalls:
            if when <= now and (when, sym) not in self._recalled:
                self._recalled.add((when, sym))
                self._push(when, "recall", sym)
        while self._heap and self._heap[0][0] <= now:
            t, _, kind, payload = heapq.heappop(self._heap)
            getattr(self, "_on_" + kind)(t, payload)

    def _locatable(self, day: int, sym: str) -> bool:
        if sym in self._no_locate:
            return False
        if self.cfg.locate_fn is not None:
            return bool(self.cfg.locate_fn(day, sym))
        return _hash01(sym) >= self.cfg.htb_share

    def _equity_gross(self, day: int):
        eq, gross = self.cash, 0.0
        for sym, q in self.pos.items():
            if q:
                px = self.market.last_price(sym, day - 1) if day > 0 else float("nan")
                px = px if np.isfinite(px) else self.market.last_price(sym, day)
                eq += q * px
                gross += abs(q) * px
        return eq, gross

    def _validate(self, t: datetime, w: WireOrder, hit):
        for rw in self.faults.reject_windows:
            if rw.start <= t < rw.end:
                return rw.reason
        if w.cl_ord_id in self._orders:
            return "DUP_CL_ORD_ID"
        if hit is None:
            return "MARKET_CLOSED"
        day, sess = hit
        if not self.market.tradable(day, w.symbol):
            return "NOT_TRADABLE"
        slot = self.market.slot(day, w.symbol)
        pos = self.pos.get(w.symbol, 0)
        px = float(self.market.prev_close[day, slot])
        if w.side is Side.SELL and w.qty > max(pos, 0):
            if self.cfg.account == "cash":
                return "SHORT_NOT_ALLOWED"
            if not self._locatable(day, w.symbol):
                return "NO_LOCATE"
        if self.cfg.account == "cash" and w.side is Side.BUY:
            unsettled = sum(a for sd, a in self._unsettled if sd > sess.date)
            if w.qty * px > self.cash - unsettled:
                return "INSUFFICIENT_SETTLED_CASH"
        if self.cfg.account == "margin":
            new_pos = pos + w.side.sign * w.qty
            if abs(new_pos) > abs(pos):
                eq, gross = self._equity_gross(day)
                if gross + (abs(new_pos) - abs(pos)) * px > self.cfg.max_gross * max(eq, 0.0):
                    return "INSUFFICIENT_MARGIN"
        return None

    def _on_arrive(self, t: datetime, w: WireOrder) -> None:
        self.stats["arrivals"] += 1
        hit = self.daymap.session_at(t, timedelta(minutes=self.cfg.pre_open_minutes))
        reason = self._validate(t, w, hit)
        if reason:
            self.stats["rejects_" + reason] += 1
            self._emit(MsgKind.REJECTED, t, w.cl_ord_id, symbol=w.symbol, side=w.side.value, qty=w.qty, reason=reason)
            return
        day, sess = hit
        self.stats["accepted_shares"] += w.qty
        self._boid += 1
        rec = _B(w, f"B{self._boid}", day, self.market.slot(day, w.symbol), sess)
        self._orders[w.cl_ord_id] = rec
        self._emit(MsgKind.ACK, t, w.cl_ord_id, rec.boid, symbol=w.symbol, side=w.side.value, qty=w.qty)
        self._push(max(t, sess.open_utc), "slice", w.cl_ord_id)

    def _on_slice(self, t: datetime, cl: str) -> None:
        rec = self._orders[cl]
        if not rec.working:
            return
        sess, w, day = rec.session, rec.wire, rec.day
        if not sess.is_open(t):                                 # lunch gap: wait for the next interval
            nxt = [a for a, b in sess.intervals if a > t]
            if nxt:
                self._push(nxt[0], "slice", cl)
            return
        remaining = w.qty - rec.cum
        span_min = sum((b - a).total_seconds() for a, b in sess.intervals) / 60.0
        cap = max(1, int(self.cfg.pov_cap * self.market.adv_shares(day, rec.slot) * self.cfg.slice_minutes / span_min))
        want = max(1, math.ceil(remaining * float(self.rng.uniform(self.cfg.fill_lo, 1.0))))
        q = min(remaining, cap, want)
        frac = (t - sess.open_utc).total_seconds() / max((sess.close_utc - sess.open_utc).total_seconds(), 1.0)
        sign = w.side.sign
        px = self.market.px_at(day, rec.slot, frac) * (1.0 + sign * self.market.hs[day, rec.slot] * self.cfg.cost_mult / 1e4)
        rec.cum += q
        self.pos[w.symbol] = self.pos.get(w.symbol, 0) + sign * q
        self.cash -= sign * q * px
        if self.cfg.account == "cash" and sign < 0:
            cal = self.cfg.calendar
            self._unsettled.append((cal.settlement_date(sess.date) if cal else sess.date, q * px))
        self._exec_n += 1
        self.stats["fills"] += 1
        self._emit(MsgKind.FILL, t, w.cl_ord_id, rec.boid, f"X{self._exec_n}", w.symbol, w.side.value, q, px)
        if rec.cum >= w.qty:
            rec.working = False
            return
        nxt = t + timedelta(minutes=self.cfg.slice_minutes)
        if nxt < sess.close_utc:
            self._push(nxt, "slice", cl)

    def _on_cancel(self, t: datetime, cl: str) -> None:
        rec = self._orders.get(cl)
        if rec is not None and rec.working:
            rec.working = False
            self._emit(MsgKind.CANCELLED, t, cl, rec.boid, symbol=rec.wire.symbol, side=rec.wire.side.value, qty=rec.wire.qty - rec.cum)
        else:
            self._emit(MsgKind.CANCEL_REJECTED, t, cl, reason="TOO_LATE" if rec else "UNKNOWN_ORDER")

    def _on_replace(self, t: datetime, payload) -> None:
        cl, qty = payload
        rec = self._orders.get(cl)
        if rec is not None and rec.working and qty >= rec.cum:
            rec.wire = replace(rec.wire, qty=qty)
            self._emit(MsgKind.REPLACED, t, cl, rec.boid, symbol=rec.wire.symbol, side=rec.wire.side.value, qty=qty)
            if qty == rec.cum:
                rec.working = False
        else:
            self._emit(MsgKind.CANCEL_REJECTED, t, cl, reason="REPLACE_TOO_LATE" if rec else "UNKNOWN_ORDER")

    def _on_close(self, t: datetime, day: int) -> None:
        for cl, rec in self._orders.items():
            if rec.working and rec.day == day:
                rec.working = False
                self._emit(MsgKind.CANCELLED, t, cl, rec.boid, symbol=rec.wire.symbol, side=rec.wire.side.value,
                           qty=rec.wire.qty - rec.cum, reason="EXPIRED")

    def _on_ca(self, t: datetime, day: int) -> None:
        for sym, final in self.market.delisted(day).items():
            q = self.pos.pop(sym, 0)
            if q:
                self.cash += q * final
                self._emit(MsgKind.CORP_ACTION, t, exec_id=f"CA{day}-{sym}", symbol=sym, qty=q, price=final, reason="DELIST")
                self.stats["corp_actions"] += 1

    def _on_recall(self, t: datetime, sym: str) -> None:
        q = self.pos.get(sym, 0)
        hit = self.daymap.session_at(t)
        if q >= 0 or hit is None:
            return
        day, sess = hit
        slot = self.market.slot(day, sym)
        frac = (t - sess.open_utc).total_seconds() / max((sess.close_utc - sess.open_utc).total_seconds(), 1.0)
        px = self.market.px_at(day, slot, frac) * (1.0 + self.market.hs[day, slot] / 1e4)
        self.pos[sym] = 0
        self.cash -= (-q) * px
        self._no_locate.add(sym)
        self._exec_n += 1
        self.stats["recalls"] += 1
        self._emit(MsgKind.FILL, t, "", "", f"RECALL{self._exec_n}", sym, Side.BUY.value, -q, px, "RECALL_BUYIN")
