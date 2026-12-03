"""A1.1 desk trick: draw the kill path first, then measure it.

Run:   python3 course_lab/demos/a1_1_kill_path.py        (numpy + pandas, about 5 seconds)

Wires the four stages (signal -> risk gate -> router -> broker) from course_lab/desk/ against the SIMULATED broker, builds 40 positions' worth
of market orders on the first deployment day (Mon 21 Dec 2026 stands in for GTM day 148; ILLUSTRATIVE mapping), then pulls each stage's kill
control in turn and prints who can pull it, how fast it acts in simulated time, and what happens to the orders already working.
The fill model is deliberately slow (2% of volume per 5-minute slice) so that orders are still working when the kill arrives.
"""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from a1_common import gtm  # noqa: E402
from desk import (OMS, US, DayMap, GateContext, LiveBook, MsgKind, OrderIntent, OrderState, RiskGate, Router, Side, SimBroker, SimClock,  # noqa: E402
                  SimConfig, SimMarket, Refused)


def main():
    g = gtm.generate()
    market = SimMarket(g)
    dm = DayMap.from_calendar(US, date(2026, 12, 14), 9, first_day=143)
    book = LiveBook(market)
    targets = {}
    for t in range(140, 148):
        targets = book.decide(t, 1_000_000.0)
    names = sorted(targets)[:40]
    sess = dm.session(148)
    clock = SimClock(sess.open_utc - timedelta(hours=12))
    broker = SimBroker(market, dm, clock, SimConfig(latency_ms=40, fill_lo=0.5, pov_cap=0.02, max_gross=1e9), seed=3, cash=1e6)
    oms, gate = OMS(1e6), RiskGate()
    router = Router(broker, oms)
    ctx = lambda: GateContext(clock.now(), oms.positions, 1e6, {})        # noqa: E731

    clock.set(sess.open_utc - timedelta(minutes=1))
    for sym in names:
        q = abs(targets[sym])
        side = Side.BUY if targets[sym] > 0 else Side.SELL
        router.send(gate.approve(OrderIntent("mom", sym, side, q, sess.open_utc - timedelta(hours=17)), ctx()))
    for minute in range(1, 21):
        clock.set(sess.open_utc + timedelta(minutes=minute))
        broker.advance()
        for m in broker.poll():
            oms.on_message(m)
    working = len(oms.open_orders())
    print(f"10:00 ET   orders sent {len(oms.orders)}   working {working}   shares held {sum(abs(q) for q in oms.positions.values()):,}")

    # ---- stage 1: the signal. Turning it off stops FUTURE decisions only.
    book.targets.clear()
    print("signal     who: PM or Alex, edit the book config.   Effect: no new targets at the next close.   Open orders: unchanged (still working)")

    # ---- stage 2: the risk gate. Refuse everything new.
    gate.kill.engage("drill", "morgan", clock.now(), mode="halt")
    refused = sum(isinstance(gate.approve(OrderIntent("mom", names[i], Side.BUY, 10, sess.open_utc, slice_no=9), ctx()), Refused) for i in range(5))
    print(f"gate       who: anyone on the rota, one call.   Effect: {refused}/5 new orders refused with KILL_SWITCH.   Open orders: unchanged ({len(oms.open_orders())} still working)")

    # ---- stage 3: the router. Cancel what is working. Cancels race fills.
    t_cancel = clock.now()
    n_cancel = router.cancel_all()
    msgs = []
    for sec in range(1, 6):
        clock.set(t_cancel + timedelta(seconds=sec))
        broker.advance()
        for m in broker.poll():
            msgs.append(m)
            oms.on_message(m)
    cancelled = [m for m in msgs if m.kind is MsgKind.CANCELLED]
    too_late = [m for m in msgs if m.kind is MsgKind.CANCEL_REJECTED]
    last = max((m.ts for m in cancelled + too_late), default=t_cancel)
    print(f"router     who: the kill script.   Effect: {n_cancel} cancels sent; {len(cancelled)} confirmed, {len(too_late)} too late (already filled), all answered within {(last - t_cancel).total_seconds():.1f} s of simulated time.")
    print(f"           Open orders now: {len(oms.open_orders())}. Positions are NOT flat: {sum(abs(q) for q in oms.positions.values()):,} shares remain.")

    # ---- stage 4: flatten with a reduce-only kill: closing orders pass the gate, new exposure does not.
    gate.kill.engage("flatten", "morgan", clock.now(), mode="reduce_only")
    sent = 0
    for sym, q in sorted(oms.positions.items()):
        if q:
            r = gate.approve(OrderIntent("flat", sym, Side.SELL if q > 0 else Side.BUY, abs(q), sess.open_utc, slice_no=1), ctx())
            if not isinstance(r, Refused):
                router.send(r)
                sent += 1
    adds = isinstance(gate.approve(OrderIntent("mom", names[0], Side.BUY if targets[names[0]] > 0 else Side.SELL, 50, sess.open_utc, slice_no=2), ctx()), Refused)
    t_flat0, flat_at = clock.now(), None
    for minute in range(1, 360):
        clock.set(t_flat0 + timedelta(minutes=minute))
        broker.advance()
        for m in broker.poll():
            oms.on_message(m)
        if not any(oms.positions.values()):
            flat_at = minute
            break
    left = sum(abs(q) for q in oms.positions.values())
    print(f"flatten    who: the PM, reduce-only mode.   Effect: {sent} closing orders sent; a new opening order is refused: {adds}.")
    print(f"           Time to flat: {flat_at} simulated minutes." if flat_at else f"           After 6 hours {left:,} shares are still open (the participation cap in this drill is 2% of volume).")
    print(f"broker     who: a human with the broker's app or phone.   Effect: outside our code, minutes not milliseconds.   NOT simulated.")
    print("books      broker and internal agree:", broker.snapshot().positions == {k: v for k, v in oms.positions.items() if v})


if __name__ == "__main__":
    main()
