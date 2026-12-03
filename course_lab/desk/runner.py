"""DeskRunner: one trading day at a time, signal -> risk gate -> router -> (simulated) broker -> reconcile.

The day, in true (exchange) time:
    open-45m   wake: connection housekeeping, replay any gaps, pre-flight clock check against the broker's clock
    open-1m    send the orders decided at yesterday's close (T+1 rule), sliced into `n_slices` children over the session
    ...        poll the broker while anything is working; optional top-up wave (a catch-up job)
    close+6m   final poll (the broker announces delistings at close+1m), mark to market, RECONCILE, resync broker-first
    close      decide tomorrow's targets from today's close (book.decide), as share counts minus positions
Scheduling is in LOCAL time (the desk's own clock, which can be skewed): a job meant for local time L fires at true time
L - skew. Client order IDs use business timestamps (decision close, wave time), never now().
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np

from .broker import SimBroker, SimConfig, FaultPlan, SimMarket
from .calendars import DayMap
from .clock import SimClock, SkewMonitor
from .orders import OMS, MessageTape, MsgKind, OrderIntent, OrderState, Side
from .recon import reconcile
from .risk import GateContext, RiskGate, Refused, symbol_tradable
from .router import Router


@dataclass
class RunConfig:
    equity: float = 50_000.0
    strategy: str = "mom"
    n_slices: int = 1
    submit_offset_min: float = -1.0              # minutes from the open for the first child (negative = pre-open)
    delay_minutes: Callable | None = None        # rng -> extra minutes the desk's job runs late (ILLUSTRATIVE)
    poll_minutes: float = 5.0
    top_up: str | None = None                    # None | "calendar" (close - top_up_before_close_min) | "fixed" (top_up_fixed local time)
    top_up_before_close_min: float = 30.0
    top_up_fixed: time = time(15, 30)
    skew_by_date: dict = field(default_factory=dict)       # date -> timedelta: local clock = true + skew
    naive_scheduler: bool = False                # fire the daily job on every weekday, holidays included
    restarts: list = field(default_factory=list)           # true datetimes of kill -9
    preflight_clock_check: bool = True
    auto_resync: bool = True
    replay_gaps: bool = True
    use_quotes: bool = False
    stale_max_age_s: float = 120.0
    gate_checks: list = field(default_factory=list)
    new_id_on_retry: bool = False
    dedupe: bool = True
    tape: bool = False
    seed: int = 0
    keep_orders: bool = False
    restart_mode: str = "broker_first"          # "broker_first" (adopt the broker's snapshot) | "empty" (a restart that forgets everything: the bug)


@dataclass
class DayLog:
    date: date
    day: int | None = None
    intended_shares: int = 0
    accepted_shares: int = 0
    children: int = 0
    fills: int = 0
    fill_shares: int = 0
    fill_notional: float = 0.0
    realised_cost_notional_bps: float = 0.0      # sum(notional * adverse bps vs the day's open)
    model_cost_notional_bps: float = 0.0         # sum(notional * the model's half-spread bps)
    rejects: Counter = field(default_factory=Counter)
    refused: Counter = field(default_factory=Counter)
    notes: Counter = field(default_factory=Counter)
    anomalies: Counter = field(default_factory=Counter)
    breaks: Counter = field(default_factory=Counter)      # reconciliation breaks found at end of day, before resync
    adjustments: int = 0
    gaps_found: int = 0
    gaps_unresolved: int = 0
    reconnects: int = 0
    restarts: int = 0
    halted: str = ""
    nav: float = float("nan")
    nav_broker: float = float("nan")
    exposure_err_shares: int = 0         # sum |broker position - the day's target| at the close, before tomorrow's decision
    target_shares: int = 0


class _Marks:
    def __init__(self, market: SimMarket, day: int):
        self.m, self.d = market, day

    def get(self, sym, default=None):
        v = self.m.last_price(sym, self.d - 1)
        return v if np.isfinite(v) else default


class _QuoteTs:
    def __init__(self, broker):
        self.b = broker

    def get(self, sym, default=None):
        try:
            return self.b.quote(sym).ts
        except KeyError:
            return default


class DeskRunner:
    def __init__(self, market: SimMarket, daymap: DayMap, book, cfg: RunConfig | None = None, sim: SimConfig | None = None,
                 faults: FaultPlan | None = None, gate: RiskGate | None = None):
        self.market, self.daymap, self.book = market, daymap, book
        self.cfg = cfg or RunConfig()
        first = daymap.session(daymap.first_day)
        self.clock = SimClock(first.open_utc - timedelta(hours=12))
        self.broker = SimBroker(market, daymap, self.clock, sim, faults, self.cfg.seed, cash=self.cfg.equity)
        self.tape = MessageTape() if self.cfg.tape else None
        self.oms = OMS(self.cfg.equity, self.tape, self.cfg.dedupe)
        self.router = Router(self.broker, self.oms, self.cfg.new_id_on_retry)
        self.gate = gate or RiskGate([symbol_tradable(), *self.cfg.gate_checks])
        self.monitor = SkewMonitor(2.0)
        self.rng = np.random.default_rng([self.cfg.seed, 777])
        self.pending: list = []              # [(sym, side, qty, ref_px)] decided at the last close
        self.pending_ts: datetime | None = None
        self.logs: list = []
        self.nav: dict = {}
        self._epoch = 0
        self._cur_day: int | None = None
        self._to_query: set = set()
        self._restarts_done: set = set()
        self._halt_reason = ""
        self._last_day = daymap.first_day - 1

    # ------------------------------------------------------------------ helpers
    def _ctx(self, day: int, now: datetime) -> GateContext:
        nav = self.nav.get(day - 1, self.cfg.equity)
        return GateContext(now, self.oms.positions, nav, _Marks(self.market, day), _QuoteTs(self.broker) if self.cfg.use_quotes else None,
                           lambda s: self.market.tradable(day, s))

    def _send(self, day: int, sym: str, side: Side, qty: int, ts: datetime, slice_no: int, log: DayLog, now: datetime) -> None:
        ref = self.market.last_price(sym, day - 1)
        attempt = 0
        while True:                                          # a REJECTED order is terminal: the retry is a new attempt, deterministic id
            intent = OrderIntent(self.cfg.strategy, sym, side, qty, ts, slice_no=slice_no + 100 * attempt, ref_price=ref if np.isfinite(ref) else None)
            o = self.oms.orders.get(intent.cl_ord_id)
            if o is not None and o.state is OrderState.REJECTED:
                attempt += 1
                continue
            break
        res = self.gate.approve(intent, self._ctx(day, now))
        if isinstance(res, Refused):
            for c in res.codes:
                log.refused[c] += 1
            return
        self.router.send(res)
        log.children += 1

    def _account(self, m, notes, log: DayLog) -> None:
        for n in notes:
            log.notes[n] += 1
        if m.kind is MsgKind.REJECTED and m.reason != "DUP_CL_ORD_ID":
            log.rejects[m.reason] += 1
        if "DUP_REJECT_IGNORED" in notes:
            self._to_query.add(m.cl_ord_id)
        if m.kind is MsgKind.FILL and self._cur_day is not None and not ({"DUP_SEQ", "DUP_EXEC", "BEFORE_WATERMARK"} & set(notes)):
            log.fills += 1
            log.fill_shares += m.qty
            notional = m.qty * m.price
            log.fill_notional += notional
            slot = self.market.slot(self._cur_day, m.symbol)
            if slot >= 0 and m.cl_ord_id:
                op = float(self.market.open[self._cur_day, slot])
                sign = Side(m.side).sign
                log.realised_cost_notional_bps += notional * sign * (m.price / op - 1.0) * 1e4
                log.model_cost_notional_bps += notional * float(self.market.hs[self._cur_day, slot])

    def _service(self, log: DayLog) -> None:
        self.broker.advance()
        for m in self.broker.poll():
            self._account(m, self.oms.on_message(m), log)
        ep = self.broker.session_epoch
        if ep != self._epoch:
            self._epoch = ep
            log.reconnects += 1
            self._recover(log)
        elif self._to_query and self.broker.connected:
            self._recover(log)
        if self.broker.connected and any(o.pending_send for o in self.oms.orders.values()):
            self.router.flush_pending()

    def _recover(self, log: DayLog) -> None:
        """After a reconnect: ask for missing sequence numbers, re-ask for orders whose duplicate-reject we ignored, resend pending."""
        if self.cfg.replay_gaps:
            gaps = self.oms.seq_gaps()
            log.gaps_found += len(gaps)
            for m in self.broker.replay(seqs=gaps):
                self._account(m, self.oms.on_message(m), log)
        for cid in sorted(self._to_query):
            for m in self.broker.replay(cl_ord_id=cid):
                self._account(m, self.oms.on_message(m), log)
        self._to_query.clear()
        if self.broker.connected:
            self.router.flush_pending()

    def _restart(self, log: DayLog) -> None:
        """kill -9 and restart: the in-memory OMS is gone. Broker-first: adopt the broker's snapshot (positions, cash, working
        orders) with its sequence watermark, then carry on. The intent journal (the router's sent ids) and the book survive."""
        snap = self.broker.snapshot()
        new = OMS(0.0, self.tape, self.cfg.dedupe)
        if self.cfg.restart_mode == "broker_first":
            new.adopt_broker_state(snap, "restart")
        self.oms = self.router.oms = new
        log.restarts += 1
        self._to_query.clear()

    # ------------------------------------------------------------------ one day
    def _local_to_true(self, local: datetime, skew: timedelta) -> datetime:
        return local - skew

    def run(self, dates=None, start_day: int | None = None) -> list:
        if dates is None:
            lo = self.daymap.first_day if start_day is None else start_day
            dates = [self.daymap.session(d).date for d in range(lo, self.daymap.first_day + len(self.daymap))]
        dates = list(dates)
        for i, dt in enumerate(dates):
            last = i == len(dates) - 1
            log = self._day(dt, last)
            if log is not None:
                self.logs.append(log)
        return self.logs

    def _ghost(self, dt: date) -> DayLog:
        """A weekday with no session (holiday). A calendar-blind scheduler fires anyway; the broker says MARKET_CLOSED."""
        log = DayLog(dt)
        tz = ZoneInfo("America/New_York")
        t = datetime.combine(dt, time(9, 29), tzinfo=tz).astimezone(self.clock.now().tzinfo)
        if t > self.clock.now():
            self.clock.set(t)
        self._service(log)
        self._cur_day = None
        ctx_day = min(self._last_day + 1, self.daymap.first_day + len(self.daymap) - 1)
        for sym, side, qty, ref in self.pending:
            self._send(ctx_day, sym, side, qty, self.pending_ts, 0, log, self.clock.now())
        self.clock.set(self.clock.now() + timedelta(minutes=10))
        self._service(log)
        log.notes["GHOST_DAY"] += 1
        return log

    def _day(self, dt: date, last: bool):
        cfg = self.cfg
        day = self.daymap.day_of_date(dt)
        if day is None:
            return self._ghost(dt) if cfg.naive_scheduler else None
        sess = self.daymap.session(day)
        self._cur_day = self._last_day = day
        log = DayLog(dt, day)
        log.intended_shares = sum(q for _, _, q, _ in self.pending)
        skew = cfg.skew_by_date.get(dt, timedelta(0))
        open_, close_ = sess.open_utc, sess.close_utc
        span = close_ - open_
        base_local = open_ + timedelta(minutes=cfg.submit_offset_min)
        if cfg.delay_minutes is not None:
            base_local += timedelta(minutes=float(cfg.delay_minutes(self.rng)))
        fires = []                                        # (true time, order, kind, payload)
        n = max(cfg.n_slices, 1)
        for k in range(n):
            fires.append((self._local_to_true(base_local + k * span / n, skew), k, "child", k))
        if cfg.top_up:
            if cfg.top_up == "calendar":
                w_local = close_ - timedelta(minutes=cfg.top_up_before_close_min)
            else:
                w_local = datetime.combine(dt, cfg.top_up_fixed, tzinfo=ZoneInfo("America/New_York")).astimezone(open_.tzinfo)
            fires.append((self._local_to_true(w_local, skew), 99, "wave", w_local))
        for r in cfg.restarts:
            if open_ - timedelta(hours=1) <= r <= close_ + timedelta(minutes=5) and r not in self._restarts_done:
                fires.append((r, 98, "restart", r))
        fires.sort(key=lambda f: (f[0], f[1]))
        t0 = min([open_ - timedelta(minutes=45), fires[0][0] - timedelta(minutes=1)])
        t0 = max(t0, self.clock.now())
        self.clock.set(t0)
        before_acc = self.broker.stats["accepted_shares"]
        self._service(log)
        end_t = max(close_, fires[-1][0]) + timedelta(minutes=6)          # a calendar-blind job may fire after the close
        self._halt_reason = ""
        if self.gate.kill.engaged and self.gate.kill.who == "skew-monitor":
            self.gate.kill.release("skew-monitor", self.clock.now())
        i = 0
        while True:
            now = self.clock.now()
            nxt = fires[i][0] if i < len(fires) else end_t
            busy = self.broker.busy() or bool(self.oms.open_orders())
            nt = min(nxt, end_t, now + timedelta(minutes=cfg.poll_minutes) if busy else end_t)
            self.clock.set(max(nt, now))
            self._service(log)
            while i < len(fires) and fires[i][0] <= self.clock.now():
                _, _, kind, payload = fires[i]
                i += 1
                self._fire(kind, payload, day, sess, skew, log, n)
            if self.clock.now() >= end_t:
                break
        self._end_of_day(day, log, last, before_acc)
        return log

    def _preflight(self, skew: timedelta, log: DayLog) -> bool:
        if not self.cfg.preflight_clock_check:
            return True
        self.monitor.reset()
        self.monitor.observe(self.clock.now() + skew, self.broker.server_time())
        r = self.monitor.reading()
        if r.ok:
            if self.gate.kill.engaged and self.gate.kill.who == "skew-monitor":
                self.gate.kill.release("skew-monitor", self.clock.now())
            return True
        self.gate.kill.engage(f"clock skew {r.offset_s:.0f}s", "skew-monitor", self.clock.now())
        log.halted = f"CLOCK_SKEW {r.offset_s:.0f}s"
        return False

    def _fire(self, kind: str, payload, day: int, sess, skew: timedelta, log: DayLog, n: int) -> None:
        now = self.clock.now()
        if kind == "restart":
            self._restarts_done.add(payload)
            self._restart(log)
            return
        self._preflight(skew, log)
        if kind == "child":
            k = payload
            for sym, side, qty, ref in self.pending:
                q = qty // n + (1 if k < qty % n else 0)
                if q > 0:
                    self._send(day, sym, side, q, self.pending_ts, k, log, now)
        elif kind == "wave":
            wave_ts = payload
            syms = set(self.book.targets) | {s for s, q in self.oms.positions.items() if q}
            for sym in sorted(syms):
                diff = self.book.targets.get(sym, 0) - self.oms.position(sym) - self.oms.working_net(sym)
                if diff:
                    self._send(day, sym, Side.BUY if diff > 0 else Side.SELL, abs(diff), wave_ts, 700, log, now)

    def _nav_of(self, positions: dict, cash: float, day: int) -> float:
        v = cash
        for sym, q in positions.items():
            if q:
                p = self.market.last_price(sym, day)
                v += q * (p if np.isfinite(p) else 0.0)
        return v

    def _end_of_day(self, day: int, log: DayLog, last: bool, before_acc: int) -> None:
        self._service(log)
        if self.cfg.replay_gaps:
            gaps = self.oms.seq_gaps()
            log.gaps_found += len(gaps)
            for m in self.broker.replay(seqs=gaps):
                self._account(m, self.oms.on_message(m), log)
            log.gaps_unresolved = len(self.oms.seq_gaps())
        for o in self.oms.orders.values():               # a DAY order that never left the building is dead at the close
            if o.pending_send:
                o.pending_send, o.cancel_confirmed = False, True
                log.notes["EXPIRED_UNSENT"] += 1
        log.accepted_shares = self.broker.stats["accepted_shares"] - before_acc
        snap = self.broker.snapshot()
        rep = reconcile(self.oms, snap)
        log.breaks.update(rep.kinds())
        log.nav_broker = self._nav_of(snap.positions, snap.cash, day)
        if rep.breaks and self.cfg.auto_resync:
            log.adjustments = len(self.oms.adopt_broker_state(snap, f"EOD day {day}"))
        for code, cnt in self.oms.counters.items():
            if code.startswith("anomaly_"):
                log.anomalies[code[8:]] = cnt
        nav = self._nav_of(self.oms.positions, self.oms.cash, day)
        log.nav = self.nav[day] = nav
        tg, bp = self.book.targets, self.broker.pos
        log.exposure_err_shares = int(sum(abs(tg.get(k, 0) - bp.get(k, 0)) for k in set(tg) | set(bp)))
        log.target_shares = int(sum(abs(v) for v in tg.values()))
        self.pending, self.pending_ts = [], self.daymap.session(day).close_utc
        if not last:
            targets = self.book.decide(day, nav)
            tradable_next = day + 1 < self.daymap.first_day + len(self.daymap)
            for sym in sorted(set(targets) | {s for s, q in self.oms.positions.items() if q}):
                diff = targets.get(sym, 0) - self.oms.position(sym)
                if diff and tradable_next:
                    self.pending.append((sym, Side.BUY if diff > 0 else Side.SELL, abs(diff), self.market.last_price(sym, day)))
        if not self.cfg.keep_orders:                     # forget finished orders to keep the OMS small in long runs
            for cid in [c for c, o in self.oms.orders.items() if o.state in (OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED)
                        and not o.pending_send]:
                del self.oms.orders[cid]


def summarize(logs: list) -> dict:
    """Run totals: the process metrics a promotion gate reads (lesson A1.3)."""
    t = Counter()
    for l in logs:
        t["intended_shares"] += l.intended_shares
        t["accepted_shares"] += l.accepted_shares
        t["fill_shares"] += l.fill_shares
        t["children"] += l.children
        t["fills"] += l.fills
        t["adjustments"] += l.adjustments
        t["gaps_found"] += l.gaps_found
        t["gaps_unresolved"] += l.gaps_unresolved
        t["break_days"] += 1 if l.breaks else 0
        t["breaks"] += sum(l.breaks.values())
        for k, v in l.rejects.items():
            t["reject_" + k] += v
        for k, v in l.refused.items():
            t["refused_" + k] += v
        for k, v in l.notes.items():
            t["note_" + k] += v
        for k, v in l.anomalies.items():
            t["anomaly_" + k] = max(t["anomaly_" + k], v)
    n = sum(l.fill_notional for l in logs)
    return {"days": len(logs), "fill_notional": n,
            "realised_cost_bps": (sum(l.realised_cost_notional_bps for l in logs) / n) if n else float("nan"),
            "model_cost_bps": (sum(l.model_cost_notional_bps for l in logs) / n) if n else float("nan"),
            **{k: int(v) for k, v in t.items()}}
