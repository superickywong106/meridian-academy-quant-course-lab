"""A1.2 desk trick: client order ID = hash(strategy, symbol, decision time, side), and the state machine on a messy broker.

Run:   python3 course_lab/demos/a1_2_client_ids.py        (python 3.12, numpy; about 1 second)

Part A: a retry three seconds later. An ID built from now() changes; an ID built from the decision does not.
Part B: one order, five broker messages delivered out of order and twice. The state machine's view after each one.
Part C: the same decision with a different quantity is a conflict, not a retry.
"""
from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
import a1_common  # noqa: E402,F401  (puts course_lab on sys.path)
from desk import OMS, BrokerMsg, IdConflict, MsgKind, OrderIntent, Side, client_order_id  # noqa: E402

CLOSE = datetime(2026, 12, 18, 21, 0, tzinfo=timezone.utc)          # the decision: Friday 18 Dec close, 16:00 New York


def id_from_now(now: datetime) -> str:                                # the tempting version
    return hashlib.sha256(f"mom|S00116|{now:%Y%m%dT%H%M%S}|BUY".encode()).hexdigest()[:12]


def main():
    print("A. a retry three seconds later")
    first, retry = datetime(2026, 12, 21, 14, 29, 0, tzinfo=timezone.utc), datetime(2026, 12, 21, 14, 29, 3, tzinfo=timezone.utc)
    print(f"   id from now():      {id_from_now(first)}  then  {id_from_now(retry)}   same order? {id_from_now(first) == id_from_now(retry)}")
    a, b = client_order_id("mom", "S00116", CLOSE, Side.BUY), client_order_id("mom", "S00116", CLOSE, Side.BUY)
    print(f"   id from the decision: {a}  then  {b}   same order? {a == b}")

    print("B. five messages, out of order, one of them twice")
    oms = OMS(0.0)
    i = OrderIntent("mom", "S00116", Side.BUY, 100, CLOSE)
    order = oms.register(i)
    t = CLOSE + timedelta(days=1)
    msgs = [("FILL  seq 3  40 sh  (arrives first)", BrokerMsg(MsgKind.FILL, 3, t, i.cl_ord_id, exec_id="x1", symbol="S00116", side="BUY", qty=40, price=10.0)),
            ("ACK   seq 1        (arrives late)", BrokerMsg(MsgKind.ACK, 1, t, i.cl_ord_id, symbol="S00116", side="BUY", qty=100)),
            ("FILL  seq 3  40 sh  (delivered twice)", BrokerMsg(MsgKind.FILL, 3, t, i.cl_ord_id, exec_id="x1", symbol="S00116", side="BUY", qty=40, price=10.0)),
            ("FILL  seq 4  60 sh", BrokerMsg(MsgKind.FILL, 4, t, i.cl_ord_id, exec_id="x2", symbol="S00116", side="BUY", qty=60, price=10.1)),
            ("CANCELLED seq 2 (stale, order is full)", BrokerMsg(MsgKind.CANCELLED, 2, t, i.cl_ord_id, symbol="S00116", side="BUY", qty=0))]
    for label, m in msgs:
        notes = oms.on_message(m)
        print(f"   {label:<42} -> {order.state.value:<17} filled {order.cum_qty:>3}  position {oms.position('S00116'):>3}  {notes}")
    print(f"   sequence gaps left open: {oms.seq_gaps()}   anomalies: {order.anomalies}")

    print("C. same decision, different quantity")
    try:
        oms.register(OrderIntent("mom", "S00116", Side.BUY, 250, CLOSE))
    except IdConflict as e:
        print("   IdConflict:", e)


if __name__ == "__main__":
    main()
