"""The runaway-algo replay (lesson A2.1). SIMULATED and illustrative: it is inspired by the Knight Capital facts in R5 F001-F006,
it is not a reconstruction of the firm's code (the SEC order's code-level detail is not in the research files).

The story the replay tells, in simulator terms:
    * A normal rebalance day for the desk's momentum book: ~100 parent orders, each worked as 5 child slices.
    * Orders are spread over 8 router servers. 7 run the released build. ONE runs a retired code path that was switched on again.
    * The retired path never counts fills against the parent ("no fill accounting"), so it keeps sending children, forever.
    * Every control is a plug-in on desk.RiskGate (riskdesk.checks). We run the same day with each control alone, then layered.

What is real here: the desk's RiskGate -> Router -> OMS path and the book's real order sizes. What is simulated: the broker
(fills at the touch after a few ms, square-root impact on the metaorder, Y = 0.5 like I7.3), the 8 servers, the bug.
Scale: the book is scaled to US$5m of NAV so a child order is ~100 shares, like the average implied by F001 (397m shares / 4m executions).
"""
from __future__ import annotations

import heapq
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from . import _paths  # noqa: F401
from desk import (OMS, Approved, BrokerMsg, MsgKind, OrderIntent, Router, Side, SimClock, WireOrder, max_order_notional,  # noqa: E402
                  max_order_qty)
from .checks import (DeployParity, DuplicateOrder, ExposureLedger, Heartbeat, HardenedGate, MessageRate, NodeContext,
                     NotionalPerWindow, ParentBudget, ParticipationCap, PositionLimits)
from .world import World

UTC = timezone.utc
T0 = datetime(2026, 12, 21, 14, 30, tzinfo=UTC)         # 09:30 New York in December: the open
RELEASED, STALE_BUILD = "rel-2026.12.18", "rel-2026.07.27"


@dataclass
class ReplayConfig:
    nav: float = 5_000_000.0
    rebalance_index: int = 3            # which 21-day rebalance after the first build (0 = initial build)
    n_servers: int = 8
    bad_servers: tuple = (3,)           # indexes of servers that run the retired build
    horizon_s: float = 60.0
    dt: float = 0.01
    parent_gap_s: float = 0.2
    n_slices: int = 5
    slice_gap_s: float = 0.2
    loop_s: float = 0.02                # the retired path's tight loop: one child every 20 ms per parent
    latency_s: float = 0.008
    y_impact: float = 0.5
    bug: bool = True                    # False = the same day with fill accounting restored (the fix)
    deploy_ok: bool = False             # True = all 8 servers run the released build
    jitter: bool = False                # the runaway cycles its quantity through 100 values (defeats exact-duplicate detection)
    broker_max_gross: float | None = None
    max_parents: int | None = None


# ------------------------------------------------------------------------------------------------ broker
class ReplayBroker:
    """Fills every accepted child at the touch plus square-root impact, a few ms later. Implements what desk.Router needs."""

    def __init__(self, w: World, day: int, cfg: ReplayConfig, positions: dict):
        self.w, self.day, self.cfg = w, day, cfg
        self.pos = dict(positions)
        self.now = T0
        self.heap: list = []
        self.n = 0
        self.cum: Counter = Counter()
        self.stats: Counter = Counter()
        self.slip_cost = 0.0
        self.slip_excess = 0.0
        self.excess_qty = 0
        self.excess_cum: Counter = Counter()
        self.excess_signed: Counter = Counter()
        self.excess_notional = 0.0
        self.gross = 0.0
        self.sent_ts: deque = deque()
        self.mid, self.adv, self.sig, self.hs = {}, {}, {}, {}
        for s in set(positions):
            self._load(s)
        self.gross = sum(abs(q) * self.mid[s] for s, q in self.pos.items() if s in self.mid)

    def _load(self, sym: str) -> bool:
        if sym in self.mid:
            return True
        slot = self.w.market.slot(self.day, sym)
        if slot < 0:
            return False
        self.mid[sym] = float(self.w.market.open[self.day, slot])
        self.adv[sym] = max(self.w.market.adv_shares(self.day, slot), 1.0)
        self.sig[sym] = float(self.w.sigma[self.day, slot])
        self.hs[sym] = float(self.w.market.hs[self.day, slot]) / 1e4
        return True

    def orders_in_last(self, now: datetime, window_s: float) -> int:
        while self.sent_ts and (now - self.sent_ts[0]).total_seconds() > window_s:
            self.sent_ts.popleft()
        return len(self.sent_ts)

    def _push(self, t, msg):
        self.n += 1
        heapq.heappush(self.heap, (t, self.n, msg))

    def submit(self, wire: WireOrder) -> None:
        now = self.now
        self.stats["received"] += 1
        self.sent_ts.append(now)
        sym = wire.symbol
        if not self._load(sym):
            self._push(now + timedelta(seconds=self.cfg.latency_s), BrokerMsg(MsgKind.REJECTED, 0, now, wire.cl_ord_id, reason="NOT_TRADABLE", symbol=sym))
            return
        mid = self.mid[sym]
        old = self.pos.get(sym, 0)
        new = old + wire.side.sign * wire.qty
        if self.cfg.broker_max_gross is not None and abs(new) > abs(old):
            if self.gross + (abs(new) - abs(old)) * mid > self.cfg.broker_max_gross * self.cfg.nav:
                self.stats["margin_rejects"] += 1
                self._push(now + timedelta(seconds=self.cfg.latency_s),
                           BrokerMsg(MsgKind.REJECTED, 0, now, wire.cl_ord_id, reason="INSUFFICIENT_MARGIN", symbol=sym))
                return
        self.cum[sym] += wire.qty
        disp = self.hs[sym] + self.cfg.y_impact * self.sig[sym] * math.sqrt(self.cum[sym] / self.adv[sym])
        px = mid * (1 + wire.side.sign * disp)
        self.slip_cost += wire.qty * mid * disp
        if self.excess_qty:
            ex = min(wire.qty, self.excess_qty)
            self.slip_excess += ex * mid * disp
            self.excess_cum[sym] += ex
            self.excess_signed[sym] += wire.side.sign * ex
            self.excess_notional += ex * mid
        self.pos[sym] = new
        self.gross += (abs(new) - abs(old)) * mid
        self.stats["accepted"] += 1
        self.stats["shares"] += wire.qty
        self.stats["notional"] += wire.qty * mid
        t1, t2 = now + timedelta(seconds=self.cfg.latency_s), now + timedelta(seconds=2 * self.cfg.latency_s)
        self._push(t1, BrokerMsg(MsgKind.ACK, 0, t1, wire.cl_ord_id, f"B{self.n}", symbol=sym, side=wire.side.value, qty=wire.qty))
        self._push(t2, BrokerMsg(MsgKind.FILL, 0, t2, wire.cl_ord_id, f"B{self.n}", f"X{self.n}", sym, wire.side.value, wire.qty, px))

    def cancel(self, cl_ord_id: str) -> None:
        self.stats["cancels"] += 1

    def deliver(self, now: datetime, oms: OMS) -> None:
        while self.heap and self.heap[0][0] <= now:
            oms.apply(heapq.heappop(self.heap)[2])


# ------------------------------------------------------------------------------------------------ gate construction
def build_stack(controls: set, limits: dict, cfg: ReplayConfig, positions: dict, marks: dict):
    """The gate for one scenario. `controls` picks which plug-ins are on; `limits` are the numbers (set from the healthy day)."""
    ledger = ExposureLedger(positions, marks)
    budget = ParentBudget() if "intent" in controls else None
    hb = Heartbeat(limits.get("heartbeat_timeout_s", 2.0)) if "heartbeat" in controls else None
    checks = []
    if "parity" in controls:
        checks.append(DeployParity(RELEASED))
    if "size" in controls:
        checks += [max_order_notional(limits["max_order_notional"]), max_order_qty(int(limits["max_order_qty"]))]
    if "rate" in controls:
        checks.append(MessageRate(int(limits["max_orders_per_s"]), 1.0))
    if "rate_node" in controls:
        checks.append(MessageRate(int(limits["max_orders_per_s"]), 1.0, key=lambda ctx: ctx.node))
    if "notional" in controls:
        checks.append(NotionalPerWindow(limits["max_notional_per_min"], 60.0))
    if "position" in controls:
        checks.append(PositionLimits(ledger, limits["max_name_notional"], limits["max_gross_notional"]))
    if "participation" in controls:
        checks.append(ParticipationCap(limits.get("max_pct_adv", 0.10)))
    if "duplicate" in controls:
        checks.append(DuplicateOrder(int(limits["max_repeats"]), 10.0))
    if budget is not None:
        checks.append(budget)
    if hb is not None:
        checks.append(hb)
    esc = (int(limits.get("escalate_n", 50)), 1.0, "kill") if "escalate" in controls else None
    if "quarantine" in controls:
        esc = (int(limits.get("escalate_n", 50)), 1.0, "node")
    gate = HardenedGate(checks, escalate=esc)
    return SimpleNamespace(gate=gate, budget=budget, hb=hb, ledger=ledger)


# ------------------------------------------------------------------------------------------------ parents
@dataclass
class Parent:
    idx: int
    sym: str
    side: Side
    qty: int
    t_arr: float
    node: str
    build: str
    mid: float
    decision_ts: datetime
    chunk: int
    attempted: int = 0
    approved: int = 0
    excess_approved: int = 0
    n_sent: int = 0


def make_parents(w: World, cfg: ReplayConfig) -> tuple:
    """Parents = the trades of a normal rebalance (target shares now minus target shares before), from the desk's LiveBook."""
    t_dec = 252 + 21 * cfg.rebalance_index
    # The book is a stateful object: decide() must be called on every close in order. Rebuild a fresh one.
    from desk import LiveBook
    lb = LiveBook(w.market)
    prev, tg = {}, {}
    for t in range(252, t_dec + 1):
        out = lb.decide(t, cfg.nav)
        if t == t_dec - 21:
            prev = out
        if t == t_dec:
            tg = out
    day = t_dec + 1
    deltas = {s: tg.get(s, 0) - prev.get(s, 0) for s in sorted(set(tg) | set(prev))}
    deltas = {s: q for s, q in deltas.items() if q and w.market.slot(day, s) >= 0 and w.market.tradable(day, s)}
    parents = []
    for k, (s, q) in enumerate(deltas.items()):
        if cfg.max_parents and k >= cfg.max_parents:
            break
        slot = w.market.slot(day, s)
        node = k % cfg.n_servers
        parents.append(Parent(k, s, Side.BUY if q > 0 else Side.SELL, abs(q), k * cfg.parent_gap_s, f"srv{node + 1}",
                              STALE_BUILD if (node in cfg.bad_servers and not cfg.deploy_ok) else RELEASED, float(w.market.open[day, slot]),
                              T0 + timedelta(seconds=k * cfg.parent_gap_s), max(1, math.ceil(abs(q) / cfg.n_slices))))
    prev_pos = {s: q for s, q in prev.items() if w.market.slot(day, s) >= 0}
    return parents, prev_pos, day


# ------------------------------------------------------------------------------------------------ the run
def run_replay(w: World, cfg: ReplayConfig, controls: set = frozenset(), limits: dict | None = None, label: str = "") -> dict:
    parents, prev_pos, day = make_parents(w, cfg)
    broker = ReplayBroker(w, day, cfg, prev_pos)
    for p in parents:
        broker._load(p.sym)
    oms = OMS(cfg.nav)
    oms.positions = dict(prev_pos)
    marks = broker.mid
    st = build_stack(set(controls), limits or {}, cfg, prev_pos, marks)
    router = Router(broker, oms)
    gate, budget, hb = st.gate, st.budget, st.hb
    if hb is not None:
        hb.beat(T0, "supervisor")
    n_ticks = int(round(cfg.horizon_s / cfg.dt))
    loop_ticks = max(1, int(round(cfg.loop_s / cfg.dt)))
    gap_ticks = max(1, int(round(cfg.slice_gap_s / cfg.dt)))
    sup = SimpleNamespace(max_gross_x=(limits or {}).get("sup_max_gross_x", 2.6), max_rate=(limits or {}).get("sup_max_rate", 75))
    arrive = {int(round(p.t_arr / cfg.dt)): p for p in parents}
    active: list = []
    timeline, first_excess_t, first_excess_refused_t, last_excess_ok_t = [], None, None, None
    attempts = approved = refused = legit_attempts = legit_refused = 0
    peak_rate = 0
    peak_notional_60 = 0.0
    per_s_orders: Counter = Counter()
    notional_win: deque = deque()
    notional_sum = 0.0
    max_child_notional, max_child_qty = 0.0, 0
    refusal_codes: Counter = Counter()
    kill_t = None
    excess_orders = 0
    legit_refused_good = 0
    for k in range(n_ticks):
        now = T0 + timedelta(seconds=k * cfg.dt)
        broker.now = now
        broker.deliver(now, oms)
        if k in arrive:
            p = arrive[k]
            active.append(p)
            if budget is not None:
                budget.register("mom", p.sym, p.side, p.decision_ts, p.qty, p.mid)
        if k % int(round(1 / cfg.dt)) == 0 and k > 0 and hb is not None:
            gross_x = broker.gross / cfg.nav
            rate = broker.orders_in_last(now, 1.0)
            if gross_x <= sup.max_gross_x and rate <= sup.max_rate:
                hb.beat(now, "supervisor")
        if k % int(round(1 / cfg.dt)) == 0:
            timeline.append({"t_s": k * cfg.dt, "attempts": attempts, "approved": approved, "refused": refused,
                             "excess_notional_x_nav": broker.excess_notional / cfg.nav,
                             "gross_x_nav": broker.gross / cfg.nav})
        for p in active:
            a = k - int(round(p.t_arr / cfg.dt))
            buggy = cfg.bug and p.build == STALE_BUILD
            if buggy:
                due = a % loop_ticks == 0
                n = a // loop_ticks
            else:
                due = a % gap_ticks == 0 and a // gap_ticks < cfg.n_slices
                n = a // gap_ticks
            if not due:
                continue
            q = p.chunk if (buggy or n < cfg.n_slices - 1) else max(1, p.qty - p.chunk * (cfg.n_slices - 1))
            if buggy and cfg.jitter:
                q += n % 100
            if not buggy:
                if p.attempted >= p.qty:
                    continue
                q = min(q, p.qty - p.attempted)
            is_excess = p.attempted + q > p.qty
            p.attempted += q
            intent = OrderIntent("mom", p.sym, p.side, q, p.decision_ts, slice_no=n, ref_price=p.mid)
            ctx = NodeContext(now, oms.positions, cfg.nav, marks, None, None, node=p.node, build=p.build, adv=broker.adv)
            res = gate.approve(intent, ctx)
            attempts += 1
            per_s_orders[int(k * cfg.dt)] += 1
            if is_excess and first_excess_t is None:
                first_excess_t = k * cfg.dt
            if isinstance(res, Approved):
                ex = max(0, min(q, p.approved + q - p.qty))      # shares beyond the parent's intent that actually got through
                broker.excess_qty = ex
                router.send(res)
                broker.excess_qty = 0
                approved += 1
                p.approved += q
                notional = q * p.mid
                max_child_notional, max_child_qty = max(max_child_notional, notional), max(max_child_qty, q)
                notional_win.append((now, notional))
                notional_sum += notional
                if ex:
                    p.excess_approved += ex
                    excess_orders += 1
                    last_excess_ok_t = k * cfg.dt
            else:
                refused += 1
                refusal_codes.update(res.codes)
                if is_excess and first_excess_refused_t is None:
                    first_excess_refused_t = k * cfg.dt
                if not is_excess:
                    legit_refused += 1
                    if p.build == RELEASED:
                        legit_refused_good += 1
            if not is_excess:
                legit_attempts += 1
            if kill_t is None and gate.kill.engaged:
                kill_t = k * cfg.dt
        while notional_win and (now - notional_win[0][0]).total_seconds() > 60:
            notional_sum -= notional_win.popleft()[1]
        peak_notional_60 = max(peak_notional_60, notional_sum)
    broker.deliver(T0 + timedelta(seconds=cfg.horizon_s + 1), oms)
    # ----- metrics
    peak_rate = max(per_s_orders.values()) if per_s_orders else 0
    unwind = 0.0
    excess_pos = broker.excess_signed
    for s, q in excess_pos.items():
        if q:
            d = broker.hs[s] + cfg.y_impact * broker.sig[s] * math.sqrt(abs(q) / broker.adv[s])
            unwind += abs(q) * broker.mid[s] * d
    names = sorted(s for s, q in excess_pos.items() if q)
    leaking_at_end = last_excess_ok_t is not None and last_excess_ok_t >= cfg.horizon_s - 5
    return {
        "label": label, "controls": sorted(controls), "bug": cfg.bug, "jitter": cfg.jitter, "nav": cfg.nav, "parents": len(parents),
        "bad_parents": sum(1 for p in parents if p.build == STALE_BUILD),
        "attempts": attempts, "approved": approved, "refused": refused,
        "legit_attempts": legit_attempts, "legit_refused": legit_refused, "legit_refused_on_healthy_servers": legit_refused_good,
        "excess_orders_approved": int(excess_orders),
        "excess_shares": int(sum(broker.excess_cum.values())),
        "excess_notional_x_nav": round(broker.excess_notional / cfg.nav, 4),
        "excess_gross_x_nav": round(sum(abs(q) * broker.mid[s] for s, q in excess_pos.items()) / cfg.nav, 4),
        "names_with_excess": len(names),
        "first_excess_attempt_s": first_excess_t,
        "first_excess_refused_s": first_excess_refused_t,
        "seconds_to_first_refusal": None if first_excess_refused_t is None or first_excess_t is None else round(first_excess_refused_t - first_excess_t, 2),
        "last_excess_approved_s": last_excess_ok_t,
        "still_leaking_at_horizon": bool(leaking_at_end),
        "seconds_to_stop": None if (last_excess_ok_t is None or leaking_at_end or first_excess_t is None) else round(max(last_excess_ok_t - first_excess_t, 0.0), 2),
        "slippage_pct_nav_day": round(100 * broker.slip_cost / cfg.nav, 4),
        "excess_slippage_pct_nav": round(100 * broker.slip_excess / cfg.nav, 4),
        "unwind_cost_pct_nav": round(100 * unwind / cfg.nav, 4),
        "modelled_loss_pct_nav": round(100 * (broker.slip_excess + unwind) / cfg.nav, 4),
        "max_excess_pct_of_adv": round(100 * max((broker.excess_cum[s] / broker.adv[s] for s in broker.excess_cum), default=0.0), 1),
        "share_excess_shares_in_names_beyond_10pct_adv": round(sum(v for s, v in broker.excess_cum.items() if v / broker.adv[s] > 0.10) / max(sum(broker.excess_cum.values()), 1), 3),
        "broker_gross_x_nav_end": round(broker.gross / cfg.nav, 3),
        "margin_rejects": int(broker.stats["margin_rejects"]),
        "kill_engaged_s": kill_t,
        "quarantined_nodes": {n: round((when - T0).total_seconds(), 2) for n, (when, _r) in gate.quarantine.nodes.items()},
        "median_child_qty": float(np.median([p.chunk for p in parents])) if parents else 0.0,
        "refusal_codes": dict(refusal_codes),
        "peak_orders_per_s": int(peak_rate),
        "max_participation_pct_adv": round(100 * max((broker.cum[s] / broker.adv[s] for s in broker.cum), default=0.0), 2),
        "peak_notional_60s": round(peak_notional_60, 2),
        "max_child_notional": round(max_child_notional, 2),
        "max_child_qty": int(max_child_qty),
        "oms_orders": len(oms.orders),
        "timeline": timeline,
        "_prev_pos": prev_pos, "_excess_pos": dict(excess_pos), "_day": day,
        "_broker_end_pos": dict(broker.pos), "_mid": dict(broker.mid), "_adv": dict(broker.adv), "_sig": dict(broker.sig),
        "_max_name_notional_end": max((abs(q) * broker.mid[s] for s, q in broker.pos.items()), default=0.0),
        "_audit_len": len(gate.audit),
    }


def calibrate_limits(w: World, cfg: ReplayConfig, k: float = 2.0) -> dict:
    """Limits from the NORMAL day, by one rule: k times the largest thing the healthy day does. Not tuned to the runaway."""
    import dataclasses
    healthy = run_replay(w, dataclasses.replace(cfg, bug=False), set(), None, "healthy")
    ends = healthy["_broker_end_pos"]
    mids = healthy["_mid"]
    max_name = max(abs(q) * mids[s] for s, q in ends.items() if s in mids)
    gross_end = sum(abs(q) * mids[s] for s, q in ends.items() if s in mids)
    return {
        "k": k, "healthy": {kk: healthy[kk] for kk in ("attempts", "peak_orders_per_s", "peak_notional_60s", "max_child_notional", "max_child_qty", "max_participation_pct_adv")},
        "max_order_notional": k * healthy["max_child_notional"], "max_order_qty": k * healthy["max_child_qty"],
        "max_orders_per_s": k * healthy["peak_orders_per_s"], "max_notional_per_min": k * healthy["peak_notional_60s"],
        "max_name_notional": k * max_name, "max_gross_notional": 2.5 * cfg.nav,
        "max_pct_adv": k * healthy["max_participation_pct_adv"] / 100.0,
        "max_repeats": cfg.n_slices + 1, "heartbeat_timeout_s": 2.0, "escalate_n": 50,
        "sup_max_gross_x": 2.6, "sup_max_rate": 3 * healthy["peak_orders_per_s"],
        "healthy_gross_x_nav": gross_end / cfg.nav, "healthy_max_name_x_nav": max_name / cfg.nav,
    }


def kill_drill(w: World, cfg: ReplayConfig, positions: dict, day: int, pov: float = 0.10, session_s: float = 23_400.0) -> dict:
    """The monthly drill (A2.1 desk trick). Engage the kill switch in reduce-only mode and check, through the real gate, that
    (a) every order that shrinks a position passes and (b) every order that adds to one is refused. Then the time to flat:
    SOFTWARE time is milliseconds; MARKET time is |position| / (pov x ADV), per name, in parallel. The log keeps both."""
    from desk import KillSwitch
    mids, advs = {}, {}
    for s in positions:
        slot = w.market.slot(day, s)
        if slot < 0:
            continue
        mids[s], advs[s] = float(w.market.open[day, slot]), max(w.market.adv_shares(day, slot), 1.0)
    gate = HardenedGate([], kill=KillSwitch())
    gate.kill.engage("monthly drill", "risk officer", T0, mode="reduce_only")
    ok = bad = adds_refused = adds_leaked = 0
    minutes = []
    for s, q in positions.items():
        if s not in mids or q == 0:
            continue
        ctx = NodeContext(T0, dict(positions), cfg.nav, mids, None, None, node="drill", build=RELEASED)
        side_out, side_in = (Side.SELL, Side.BUY) if q > 0 else (Side.BUY, Side.SELL)
        out = OrderIntent("kill", s, side_out, abs(q), T0, ref_price=mids[s])
        add = OrderIntent("kill", s, side_in, 1, T0, slice_no=1, ref_price=mids[s])
        res = gate.approve(out, ctx)
        ok += isinstance(res, Approved)
        bad += not isinstance(res, Approved)
        if isinstance(gate.approve(add, ctx), Approved):
            adds_leaked += 1
        else:
            adds_refused += 1
        minutes.append((abs(q) / (pov * advs[s] / session_s)) / 60.0)
    arr = np.sort(np.array(minutes)) if minutes else np.zeros(1)
    return {
        "positions": len(minutes), "reduce_orders_approved": int(ok), "reduce_orders_refused": int(bad),
        "add_orders_refused": int(adds_refused), "add_orders_leaked": int(adds_leaked),
        "pov": pov, "minutes_to_flat_p50": round(float(np.percentile(arr, 50)), 1), "minutes_to_flat_p95": round(float(np.percentile(arr, 95)), 1),
        "minutes_to_flat_max": round(float(arr.max()), 1), "trading_days_to_flat_max": round(float(arr.max() / (session_s / 60.0)), 2),
        "share_flat_within_60min": round(float((arr <= 60).mean()), 3), "share_flat_within_1_session": round(float((arr <= session_s / 60.0).mean()), 3),
    }
