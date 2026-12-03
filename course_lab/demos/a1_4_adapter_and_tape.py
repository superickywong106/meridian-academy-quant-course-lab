"""A1.4: a broker adapter against the simulator, with the raw-message tape, a read-only key and a safe retry.

Run:   python3 course_lab/demos/a1_4_adapter_and_tape.py        (numpy + pandas, about 3 seconds)

Everything below talks to the SIMULATED broker through the same `Broker` protocol a real adapter would implement (course_lab/desk/broker.py).
Real-API versions are written as `# sketch` in lesson A1.4; none can run in this course environment.
  1. ReadOnlyBroker: the research key. Reading works; submit and cancel raise.
  2. TapedBroker: every message is written to an append-only tape BEFORE the OMS parses it.
  3. A send times out although the broker got the order (lost ack). The retry reuses the client order ID: one order at the broker.
  4. The same bug with a fresh ID per retry: two orders at the broker, and reconciliation is clean (both books hold the double).
  5. The tape rebuilds the OMS after a crash.
"""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from a1_common import gtm  # noqa: E402
from desk import (OMS, US, DayMap, FaultPlan, GateContext, MessageTape, OrderIntent, RiskGate, Router, Side, SimBroker, SimClock, SimConfig,  # noqa: E402
                  SimMarket, reconcile, replay_tape)

DAY = 400


class ReadOnlyBroker:
    """Wraps any Broker. The research key may look, never touch."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name in ("submit", "cancel", "replace"):
            def refuse(*a, **k):
                raise PermissionError(f"read-only key: {name} is not allowed")
            return refuse
        return getattr(self._inner, name)


class TapedBroker:
    """Wraps any Broker. poll() hands the OMS raw JSON lines that have already been appended to the tape."""

    def __init__(self, inner, tape: MessageTape):
        self._inner, self.tape = inner, tape

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def poll(self):
        msgs = self._inner.poll()
        for m in msgs:
            self.tape.append(m.to_json())
        return msgs


def build(market, g, faults=None, new_id=False):          # retry_on_timeout=False: the client library surfaces the timeout, our code retries once
    dm = DayMap.from_calendar(US, date(2026, 12, 14), 5, first_day=DAY)
    clock = SimClock(dm.session(DAY + 1).open_utc - timedelta(hours=12))
    broker = SimBroker(market, dm, clock, SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9), faults, seed=2, cash=1e6)
    sym = market.sym(g.sid[DAY + 1, int(g.adv_musd[DAY + 1].argmax())])
    oms = OMS(1e6)
    return dm, clock, broker, oms, Router(broker, oms, new_id_on_retry=new_id, retry_on_timeout=False), sym


def day_over(clock, broker, oms, dm):
    clock.set(dm.session(DAY + 1).close_utc + timedelta(minutes=10))
    broker.advance()
    for m in broker.poll():
        oms.on_message(m)


def main():
    g = gtm.generate()
    market = SimMarket(g)

    dm, clock, broker, oms, router, sym = build(market, g)
    ro = ReadOnlyBroker(broker)
    print("1. read-only key: quote works:", ro.quote(sym).symbol == sym, "| submit ->", end=" ")
    try:
        ro.submit(None)
    except PermissionError as e:
        print("PermissionError:", e)

    tape = MessageTape()
    tb = TapedBroker(broker, tape)
    clock.set(dm.session(DAY + 1).open_utc - timedelta(minutes=1))
    gate, intent = RiskGate(), OrderIntent("mom", sym, Side.BUY, 100, dm.session(DAY).close_utc)
    Router(tb, oms).send(gate.approve(intent, GateContext(clock.now(), {}, 1e6, {})))
    clock.set(dm.session(DAY + 1).close_utc + timedelta(minutes=10))
    tb.advance()
    for m in tb.poll():
        oms.on_message(m)
    print(f"2. tape: {len(tape.lines)} raw lines stored before parsing; first line: {tape.lines[0][:96]}...")
    rebuilt = replay_tape(tape.lines, 1e6, [intent])
    print(f"5. rebuilt from the tape after a 'crash': positions {rebuilt.positions} == live {oms.positions}: {rebuilt.digest() == oms.digest()}")

    for label, new_id in (("3. same-ID retry", False), ("4. new-ID retry (bug)", True)):
        dm, clock, broker, oms, router, sym = build(market, g, FaultPlan(p_ack_lost=1.0), new_id)
        clock.set(dm.session(DAY + 1).open_utc - timedelta(minutes=1))
        router.send(RiskGate().approve(OrderIntent("mom", sym, Side.BUY, 100, dm.session(DAY).close_utc), GateContext(clock.now(), {}, 1e6, {})))
        broker.faults.p_ack_lost = 0.0
        router.flush_pending()
        day_over(clock, broker, oms, dm)
        print(f"{label}: orders at the broker {len(broker._orders)}, broker position {broker.pos.get(sym, 0)}, our position {oms.position(sym)}, "
              f"reconciliation clean: {reconcile(oms, broker.snapshot()).clean}, duplicate rejects ignored: {oms.counters['dup_reject_ignored']}")


if __name__ == "__main__":
    main()
