import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from desk import (OMS, BrokerMsg, IdConflict, MessageTape, MsgKind, OrderIntent, OrderState, Side, client_order_id, replay_tape)

T0 = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)


def intent(sym="S00001", side=Side.BUY, qty=100, ts=T0, slice_no=0):
    return OrderIntent("mom", sym, side, qty, ts, slice_no=slice_no)


def msg(kind, i, seq, **kw):
    base = dict(cl_ord_id=i.cl_ord_id, symbol=i.symbol, side=i.side.value, ts=T0 + timedelta(seconds=seq))
    base.update(kw)
    return BrokerMsg(kind, seq, **base)


def ack(i, seq=1):
    return msg(MsgKind.ACK, i, seq, qty=i.qty)


def fill(i, seq, exec_id, qty, px=10.0):
    return msg(MsgKind.FILL, i, seq, exec_id=exec_id, qty=qty, price=px)


# ---------------------------------------------------------------- client order ids
def test_client_order_id_is_a_function_of_the_decision():
    a = client_order_id("mom", "S1", T0, Side.BUY)
    assert a == client_order_id("mom", "S1", T0, "BUY")                                  # same decision, same id
    assert a == client_order_id("mom", "S1", T0.astimezone(timezone(timedelta(hours=-5))), Side.BUY)   # same instant, other zone
    for other in (client_order_id("mom2", "S1", T0, Side.BUY), client_order_id("mom", "S2", T0, Side.BUY),
                  client_order_id("mom", "S1", T0 + timedelta(seconds=1), Side.BUY), client_order_id("mom", "S1", T0, Side.SELL),
                  client_order_id("mom", "S1", T0, Side.BUY, 1)):
        assert other != a
    with pytest.raises(ValueError):
        client_order_id("mom", "S1", datetime(2026, 12, 21, 21, 0), Side.BUY)            # naive time


def test_register_is_idempotent_and_conflicts_are_loud():
    oms, i = OMS(), intent()
    assert oms.register(i) is oms.register(i) and len(oms.orders) == 1
    clash = OrderIntent("mom", "S00001", Side.BUY, 250, T0)                               # same id, different quantity
    assert clash.cl_ord_id == i.cl_ord_id
    with pytest.raises(IdConflict):
        oms.register(clash)
    with pytest.raises(ValueError):
        OrderIntent("mom", "S1", Side.BUY, 0, T0)
    with pytest.raises(ValueError):
        OrderIntent("mom", "S1", Side.BUY, 1.5, T0)


# ---------------------------------------------------------------- the state machine, one path at a time
def test_happy_path_new_ack_partial_filled():
    oms, i = OMS(1000.0), intent()
    o = oms.register(i)
    assert o.state is OrderState.NEW
    oms.on_message(ack(i, 1)); assert o.state is OrderState.ACKNOWLEDGED
    oms.on_message(fill(i, 2, "x1", 40)); assert o.state is OrderState.PARTIALLY_FILLED and o.leaves_qty == 60
    oms.on_message(fill(i, 3, "x2", 60, 11.0)); assert o.state is OrderState.FILLED and o.leaves_qty == 0
    assert oms.position("S00001") == 100 and o.avg_px == pytest.approx((40 * 10 + 60 * 11) / 100)
    assert oms.cash == pytest.approx(1000 - 400 - 660)


def test_fill_before_ack_is_normal_and_the_late_ack_is_harmless():
    oms, i = OMS(), intent()
    o = oms.register(i)
    notes = oms.on_message(fill(i, 2, "x1", 100))
    assert "FILL_BEFORE_ACK" in notes and o.state is OrderState.FILLED and o.implied_ack
    assert "LATE_ACK" in oms.on_message(ack(i, 1)) and o.state is OrderState.FILLED


def test_duplicate_fill_is_applied_once_by_seq_and_by_exec_id():
    oms, i = OMS(), intent()
    oms.register(i)
    f = fill(i, 2, "x1", 40)
    assert oms.on_message(f) == ["FILL_BEFORE_ACK"] and oms.on_message(f) == ["DUP_SEQ"]
    unsequenced = fill(i, 0, "x1", 40)                                                    # a broker that does not number its messages
    assert oms.on_message(unsequenced) == ["DUP_EXEC"]
    assert oms.position("S00001") == 40 and oms.counters["dup_seq"] == 1 and oms.counters["dup_exec"] == 1


def test_duplicate_fill_with_a_new_exec_id_is_an_overfill_anomaly():
    oms, i = OMS(), intent()
    o = oms.register(i)
    oms.on_message(fill(i, 1, "x1", 100)); oms.on_message(fill(i, 2, "x2", 100))
    assert oms.position("S00001") == 200 and "OVERFILL" in o.anomalies           # we cannot know it is a duplicate; we can know it is impossible


def test_cancel_after_partial_keeps_the_fills():
    oms, i = OMS(), intent()
    o = oms.register(i)
    oms.on_message(ack(i, 1)); oms.on_message(fill(i, 2, "x1", 30)); oms.on_message(msg(MsgKind.CANCELLED, i, 3, qty=70))
    assert o.state is OrderState.CANCELLED and o.cum_qty == 30 and oms.position("S00001") == 30 and o.leaves_qty == 0


def test_a_fill_that_wins_the_race_against_the_cancel_is_never_dropped():
    oms, i = OMS(), intent()
    o = oms.register(i)
    oms.on_message(ack(i, 1)); oms.on_message(msg(MsgKind.CANCELLED, i, 2, qty=100))
    oms.on_message(fill(i, 3, "x1", 25))
    assert oms.position("S00001") == 25 and "FILL_AFTER_TERMINAL" in o.anomalies and o.state is OrderState.CANCELLED


def test_reject_and_the_duplicate_id_reject_that_must_not_kill_a_live_order():
    oms = OMS()
    bad, good = intent("S00002"), intent("S00003")
    ob, og = oms.register(bad), oms.register(good)
    oms.on_message(msg(MsgKind.REJECTED, bad, 1, reason="NO_LOCATE"))
    assert ob.state is OrderState.REJECTED and ob.reject_reason == "NO_LOCATE"
    oms.on_message(ack(good, 2)); oms.on_message(fill(good, 3, "x1", 10))
    notes = oms.on_message(msg(MsgKind.REJECTED, good, 4, reason="DUP_CL_ORD_ID"))     # our retry bounced
    assert "DUP_REJECT_IGNORED" in notes and og.state is OrderState.PARTIALLY_FILLED


def test_cancel_reject_and_replace():
    oms, i = OMS(), intent()
    o = oms.register(i); o.cancel_requested = True
    oms.on_message(ack(i, 1)); oms.on_message(msg(MsgKind.CANCEL_REJECTED, i, 2, reason="TOO_LATE"))
    assert not o.cancel_requested and o.state is OrderState.ACKNOWLEDGED
    oms.on_message(msg(MsgKind.REPLACED, i, 4, qty=60)); oms.on_message(msg(MsgKind.REPLACED, i, 3, qty=80))   # stale replace arrives late
    assert o.qty == 60
    oms.on_message(fill(i, 5, "x1", 60)); assert o.state is OrderState.FILLED


def test_orphan_fill_from_an_order_we_never_sent_is_adopted_and_flagged():
    oms = OMS()
    m = BrokerMsg(MsgKind.FILL, 1, T0, "", "", "RECALL1", "S00009", "BUY", 50, 9.5, "RECALL_BUYIN")
    assert "ORPHAN_FILL" in oms.on_message(m) and oms.position("S00009") == 50 and oms.counters["anomaly_ORPHAN_FILL"] == 1


def test_corporate_action_cash_settles_and_is_idempotent():
    oms, i = OMS(0.0), intent(side=Side.SELL, qty=100)
    oms.register(i); oms.on_message(fill(i, 1, "x1", 100, 20.0))
    ca = BrokerMsg(MsgKind.CORP_ACTION, 2, T0, exec_id="CA1", symbol="S00001", qty=-100, price=10.0, reason="DELIST")
    oms.on_message(ca); oms.on_message(ca)
    assert oms.position("S00001") == 0 and oms.cash == pytest.approx(2000 - 1000)         # short 100 at 20, bought back at the final 10


def test_unparseable_line_is_kept_on_the_tape_and_reported():
    tape = MessageTape()
    oms = OMS(tape=tape)
    assert oms.on_raw("{not json") == ["UNPARSEABLE"] and tape.lines == ["{not json"] and oms.counters["anomaly_UNPARSEABLE"] == 1


def test_sequence_gaps_are_detected_and_close_when_the_message_arrives():
    oms, i = OMS(), intent()
    oms.register(i)
    oms.on_message(ack(i, 1)); oms.on_message(fill(i, 4, "x3", 10))
    assert oms.seq_gaps() == [2, 3]
    oms.on_message(fill(i, 2, "x1", 10)); oms.on_message(fill(i, 3, "x2", 10))
    assert oms.seq_gaps() == [] and oms.position("S00001") == 30


def test_tape_replay_rebuilds_the_same_book():
    tape = MessageTape()
    live = OMS(5000.0, tape)
    a, b = intent("S00001"), intent("S00002", Side.SELL, 50)
    for x in (a, b):
        live.register(x)
    for m in (ack(a, 1), fill(a, 2, "x1", 60), ack(b, 3), fill(b, 4, "x2", 50, 12.0), fill(a, 5, "x3", 40), fill(a, 5, "x3", 40)):
        live.on_message(m)
    rebuilt = replay_tape(tape.lines, 5000.0, [a, b])
    assert rebuilt.digest() == live.digest() and rebuilt.positions == live.positions


def test_tape_on_disk_is_append_only(tmp_path):
    path = tmp_path / "tape.jsonl"
    tape = MessageTape(str(path))
    oms, i = OMS(tape=tape), intent()
    oms.register(i); oms.on_message(ack(i, 1)); oms.on_message(fill(i, 2, "x1", 5))
    tape.close()
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["kind"] == "FILL"


def test_adopt_broker_state_logs_every_change_and_sets_a_watermark():
    from desk import BrokerSnapshot
    oms, i = OMS(100.0), intent()
    o = oms.register(i); oms.on_message(ack(i, 1)); oms.on_message(fill(i, 2, "x1", 40))
    snap = BrokerSnapshot({"S00001": 70, "S00005": -5}, 55.0, {}, T0, seq=9)
    adj = oms.adopt_broker_state(snap, "test")
    assert {(a.what, a.symbol) for a in adj} == {("position", "S00001"), ("position", "S00005"), ("cash", "")}
    assert oms.positions == {"S00001": 70, "S00005": -5} and oms.cash == 55.0 and o.state is OrderState.CANCELLED   # the broker has no such working order
    assert oms.on_message(fill(i, 7, "x9", 10)) == ["BEFORE_WATERMARK"] and oms.position("S00001") == 70
    assert len(oms.adjustments) == 3


# ---------------------------------------------------------------- property test: random duplication and reordering
def random_story(rng):
    """A legal broker story for one order, as a list of messages: ack, 1..4 fills, then (maybe) a cancel or nothing."""
    i = intent(qty=int(rng.integers(5, 400)))
    msgs, seq, left, n = [ack(i, 1)], 1, i.qty, 0
    for _ in range(int(rng.integers(1, 5))):
        q = int(rng.integers(1, left + 1))
        seq += 1; n += 1
        msgs.append(fill(i, seq, f"x{n}", q, float(rng.uniform(5, 50))))
        left -= q
        if left == 0:
            break
    if left and rng.random() < 0.6:
        seq += 1
        msgs.append(msg(MsgKind.CANCELLED, i, seq, qty=left))
    return i, msgs


def test_property_duplicates_and_reordering_never_change_positions_or_states():
    rng = np.random.default_rng(2026)
    for trial in range(300):
        stories = [random_story(rng) for _ in range(int(rng.integers(1, 6)))]
        # the stories use the same seq numbers: give each order its own range so the whole stream is one legal sequence
        offset, intents, flat = 0, [], []
        for k, (i, msgs) in enumerate(stories):
            i2 = OrderIntent("mom", f"S{k:05d}", i.side, i.qty, T0)
            intents.append(i2)
            for m in msgs:
                flat.append(BrokerMsg(m.kind, m.seq + offset, m.ts, i2.cl_ord_id, "", m.exec_id + f"-{k}", i2.symbol, i2.side.value, m.qty, m.price))
            offset += len(msgs)
        reference = OMS(0.0)
        for i2 in intents:
            reference.register(i2)
        for m in flat:
            reference.on_message(m)
        # now deliver the same facts shuffled, each message 1-3 times
        stream = [m for m in flat for _ in range(int(rng.integers(1, 4)))]
        order = rng.permutation(len(stream))
        shuffled = OMS(0.0)
        for i2 in intents:
            shuffled.register(i2)
        for j in order:
            shuffled.on_message(stream[j])
        # invariants
        assert shuffled.positions == reference.positions, trial
        for cid, o in shuffled.orders.items():
            r = reference.orders[cid]
            assert o.cum_qty <= o.qty, (trial, "cum_qty above order quantity")
            assert o.cum_qty == r.cum_qty
            if "FILL_AFTER_TERMINAL" not in o.anomalies:
                assert o.state == r.state, (trial, o.state, r.state)
        unique_fill_qty = {}
        for m in flat:
            if m.kind is MsgKind.FILL:
                unique_fill_qty[m.symbol] = unique_fill_qty.get(m.symbol, 0) + m.qty
        assert {k: v for k, v in shuffled.positions.items() if v} == unique_fill_qty      # position == sum of UNIQUE fills
        assert shuffled.seq_gaps() == []


def test_counterfactual_without_dedupe_double_counts_the_fill():
    """The control is what makes the property test pass: switch it off and a duplicate fill doubles the position."""
    naive, i = OMS(dedupe=False), intent()
    naive.register(i)
    f = fill(i, 2, "x1", 40)
    naive.on_message(f); naive.on_message(f)
    assert naive.position("S00001") == 80
