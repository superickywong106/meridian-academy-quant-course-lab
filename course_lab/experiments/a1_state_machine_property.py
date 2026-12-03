"""A1.2: property test of the order state machine under random duplicate and reordered broker messages.

Run:   python3 course_lab/experiments/a1_state_machine_property.py        (numpy only, about 10 s)

Design (written before the run): 2,000 seeded trials. Each trial builds 1-5 orders with legal broker stories (an ack, 1-4 fills
that never exceed the order quantity, then maybe a cancel). The facts are delivered in random order, each message 1-3 times.
Invariants checked after every trial against a reference OMS that saw each message once, in order:
  1. positions equal the sum of UNIQUE fills (never the sum of deliveries)
  2. no order's cum_qty exceeds its quantity
  3. every order's cum_qty equals the reference; its state equals the reference unless a fill raced a cancel
  4. no sequence gap is left open once everything has been delivered
The COUNTERFACTUAL feeds the same streams to an OMS with deduplication switched off (OMS(dedupe=False)): it exists to show the
property test is not vacuous. Outputs: course_lab/outputs/L3/a1/state_machine_property.json
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from a1_common import save_json
from desk import OMS, BrokerMsg, MsgKind, OrderIntent, Side

T0 = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)
TRIALS = 2000


def story(rng, k: int):
    """One order's facts, with seq numbers starting at 1 (offset later so the whole stream is one legal sequence)."""
    qty = int(rng.integers(5, 400))
    i = OrderIntent("mom", f"S{k:05d}", Side.BUY if rng.random() < 0.5 else Side.SELL, qty, T0)
    msgs = [BrokerMsg(MsgKind.ACK, 1, T0, i.cl_ord_id, symbol=i.symbol, side=i.side.value, qty=qty)]
    left, seq = qty, 1
    for n in range(int(rng.integers(1, 5))):
        q = int(rng.integers(1, left + 1))
        seq += 1
        msgs.append(BrokerMsg(MsgKind.FILL, seq, T0, i.cl_ord_id, exec_id=f"x{k}-{n}", symbol=i.symbol, side=i.side.value, qty=q,
                              price=float(rng.uniform(5, 50))))
        left -= q
        if left == 0:
            break
    if left and rng.random() < 0.6:
        seq += 1
        msgs.append(BrokerMsg(MsgKind.CANCELLED, seq, T0, i.cl_ord_id, symbol=i.symbol, side=i.side.value, qty=left))
    return i, msgs


def main():
    rng = np.random.default_rng(2026)
    tot = dict(trials=TRIALS, orders=0, facts=0, deliveries=0, duplicate_deliveries=0, out_of_order_pairs=0, fill_before_ack=0,
               violations={"position_vs_unique_fills": 0, "overfill": 0, "cum_qty_vs_reference": 0, "state_vs_reference": 0, "open_gap": 0},
               counterfactual_no_dedupe={"trials_with_wrong_position": 0, "extra_shares_total": 0}, fill_raced_cancel=0)
    for _ in range(TRIALS):
        stories, offset, flat, intents = [], 0, [], []
        for k in range(int(rng.integers(1, 6))):
            i, msgs = story(rng, k)
            intents.append(i)
            for m in msgs:
                flat.append(BrokerMsg(m.kind, m.seq + offset, m.ts, m.cl_ord_id, "", m.exec_id, m.symbol, m.side, m.qty, m.price))
            offset += len(msgs)
        ref = OMS()
        for i in intents:
            ref.register(i)
        for m in flat:
            ref.on_message(m)
        stream = [m for m in flat for _ in range(int(rng.integers(1, 4)))]
        order = rng.permutation(len(stream))
        seen_ack = set()
        oms, naive = OMS(), OMS(dedupe=False)
        for o in (oms, naive):
            for i in intents:
                o.register(i)
        for j in order:
            m = stream[j]
            if m.kind is MsgKind.FILL and m.cl_ord_id not in seen_ack:
                tot["fill_before_ack"] += 1
            if m.kind is MsgKind.ACK:
                seen_ack.add(m.cl_ord_id)
            oms.on_message(m)
            naive.on_message(m)
        pos = {}
        for m in flat:
            if m.kind is MsgKind.FILL:
                pos[m.symbol] = pos.get(m.symbol, 0) + (1 if m.side == "BUY" else -1) * m.qty
        pos = {k: v for k, v in pos.items() if v}
        tot["orders"] += len(intents)
        tot["facts"] += len(flat)
        tot["deliveries"] += len(stream)
        tot["duplicate_deliveries"] += len(stream) - len(flat)
        tot["out_of_order_pairs"] += int(sum(1 for a, b in zip(order[:-1], order[1:]) if stream[a].seq > stream[b].seq))
        if {k: v for k, v in oms.positions.items() if v} != pos:
            tot["violations"]["position_vs_unique_fills"] += 1
        for cid, o in oms.orders.items():
            r = ref.orders[cid]
            tot["violations"]["overfill"] += int(o.cum_qty > o.qty)
            tot["violations"]["cum_qty_vs_reference"] += int(o.cum_qty != r.cum_qty)
            raced = "FILL_AFTER_TERMINAL" in o.anomalies
            tot["fill_raced_cancel"] += int(raced)
            if not raced:
                tot["violations"]["state_vs_reference"] += int(o.state != r.state)
        tot["violations"]["open_gap"] += int(bool(oms.seq_gaps()))
        wrong = {k: v for k, v in naive.positions.items() if v} != pos
        tot["counterfactual_no_dedupe"]["trials_with_wrong_position"] += int(wrong)
        tot["counterfactual_no_dedupe"]["extra_shares_total"] += int(sum(abs(naive.positions.get(k, 0) - pos.get(k, 0)) for k in set(pos) | set(naive.positions)))
    save_json("state_machine_property", tot)
    print(tot)


if __name__ == "__main__":
    main()
