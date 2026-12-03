from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from desk import (HK, OMS, US, BrokerDisconnected, DayMap, FaultPlan, MsgKind, Outage, RejectWindow, Side, SimBroker, SimClock,
                  SimConfig, StaleWindow, SubmitTimeout, WireOrder, reconcile)

DAY = 400
MIN = timedelta(minutes=1)


@pytest.fixture(scope="module")
def liquid(market, g):
    """The most liquid stock alive on DAY and DAY+1 (symbol, slot)."""
    adv = np.where(g.age[DAY] >= 1, g.adv_musd[DAY], 0.0)
    slot = int(adv.argmax())
    return market.sym(g.sid[DAY, slot]), slot


def make(market, daymap, cfg=None, faults=None, seed=1, cash=1e6, first=DAY - 1):
    clock = SimClock(daymap.session(DAY).open_utc - 12 * 60 * MIN)
    return clock, SimBroker(market, daymap, clock, cfg or SimConfig(latency_ms=0), faults, seed, cash)


def ideal(**kw):
    return SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9, **kw)


def go(clock, broker, t):
    clock.set(t)
    broker.advance()
    return broker.poll()


def wire(sym, qty=100, side=Side.BUY, cid="c1"):
    return WireOrder(cid, sym, side, qty)


def test_market_order_acks_then_fills_at_the_open_plus_the_half_spread(market, daymap, liquid):
    sym, slot = liquid
    clock, b = make(market, daymap, ideal())
    s = daymap.session(DAY)
    clock.set(s.open_utc - 5 * MIN)
    b.submit(wire(sym, 100)); b.advance()
    msgs = go(clock, b, s.close_utc + 10 * MIN)
    kinds = [m.kind for m in msgs]
    assert kinds[0] is MsgKind.ACK and kinds.count(MsgKind.FILL) == 1
    fill = next(m for m in msgs if m.kind is MsgKind.FILL)
    assert fill.price == pytest.approx(market.open[DAY, slot] * (1 + market.hs[DAY, slot] / 1e4), rel=1e-12)
    assert b.pos[sym] == 100 and b.cash == pytest.approx(1e6 - 100 * fill.price)
    assert [m.seq for m in msgs] == sorted(m.seq for m in msgs) and msgs[0].seq == 1


def test_partial_fills_add_up_and_the_pov_cap_leaves_a_remainder_that_expires(market, daymap, liquid):
    sym, slot = liquid
    clock, b = make(market, daymap, SimConfig(latency_ms=0, fill_lo=0.5, pov_cap=0.10, max_gross=1e9), seed=3)
    s = daymap.session(DAY)
    clock.set(s.open_utc - MIN)
    b.submit(wire(sym, 200)); b.advance()
    msgs = go(clock, b, s.close_utc + 10 * MIN)
    fills = [m for m in msgs if m.kind is MsgKind.FILL]
    assert len(fills) >= 2 and sum(m.qty for m in fills) == 200                                 # random slices, all done
    # an order far bigger than 10% of the day's volume cannot finish: it fills what the cap allows and expires
    clock2, b2 = make(market, daymap, SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=0.10, max_gross=1e9), seed=3)
    huge = int(3 * market.adv_shares(DAY, slot))
    clock2.set(s.open_utc - MIN)
    b2.submit(wire(sym, huge)); b2.advance()
    msgs2 = go(clock2, b2, s.close_utc + 10 * MIN)
    filled = sum(m.qty for m in msgs2 if m.kind is MsgKind.FILL)
    assert 0 < filled < 0.5 * huge and msgs2[-1].kind is MsgKind.CANCELLED and msgs2[-1].reason == "EXPIRED"
    assert filled <= 0.10 * market.adv_shares(DAY, slot) * 1.02                                 # the participation cap held


def test_market_closed_duplicate_id_and_untradable_symbols_are_rejected(market, daymap, liquid):
    sym, _ = liquid
    clock, b = make(market, daymap, ideal())
    s = daymap.session(DAY)
    clock.set(s.open_utc - 120 * MIN)                                                           # before the 60-minute order-entry window
    b.submit(wire(sym, 10, cid="early")); b.advance()
    clock.set(s.open_utc - MIN)
    b.submit(wire(sym, 10, cid="ok")); b.submit(wire(sym, 10, cid="ok")); b.submit(wire("S99999", 10, cid="ghost")); b.advance()
    msgs = go(clock, b, s.open_utc)
    rej = {m.cl_ord_id: m.reason for m in msgs if m.kind is MsgKind.REJECTED}
    assert rej["early"] == "MARKET_CLOSED" and rej["ghost"] == "NOT_TRADABLE"
    assert [m.reason for m in msgs if m.cl_ord_id == "ok" and m.kind is MsgKind.REJECTED] == ["DUP_CL_ORD_ID"]
    go(clock, b, s.close_utc + 5 * MIN)
    b.submit(wire(sym, 10, cid="late")); b.advance()
    assert [m.reason for m in go(clock, b, clock.now() + MIN) if m.kind is MsgKind.REJECTED] == ["MARKET_CLOSED"]


def test_short_needs_a_locate_and_selling_what_you_hold_does_not(market, daymap, liquid):
    sym, _ = liquid
    clock, b = make(market, daymap, ideal(htb_share=1.0))                                       # nothing is locatable
    s = daymap.session(DAY)
    b.pos[sym] = 50
    clock.set(s.open_utc - MIN)
    b.submit(wire(sym, 50, Side.SELL, "sell_long")); b.submit(wire(sym, 60, Side.SELL, "short_more")); b.advance()
    msgs = go(clock, b, s.open_utc + MIN)
    assert [m.reason for m in msgs if m.kind is MsgKind.REJECTED] == ["NO_LOCATE"] and b.pos[sym] == 0
    clock2, b2 = make(market, daymap, ideal(account="cash"))
    clock2.set(s.open_utc - MIN)
    b2.submit(wire(sym, 5, Side.SELL, "naked")); b2.advance()
    assert [m.reason for m in go(clock2, b2, s.open_utc + MIN) if m.kind is MsgKind.REJECTED] == ["SHORT_NOT_ALLOWED"]


def test_margin_limit_rejects_orders_that_add_exposure_but_not_ones_that_reduce_it(market, daymap, liquid):
    sym, slot = liquid
    clock, b = make(market, daymap, SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1.0), cash=10_000.0)
    s = daymap.session(DAY)
    px = market.prev_close[DAY, slot]
    clock.set(s.open_utc - MIN)
    b.submit(wire(sym, int(5_000 / px), cid="fits")); b.submit(wire(sym, int(50_000 / px), cid="too_big")); b.advance()
    rej = {m.cl_ord_id: m.reason for m in go(clock, b, s.open_utc + MIN) if m.kind is MsgKind.REJECTED}
    assert rej == {"too_big": "INSUFFICIENT_MARGIN"}


def test_settled_cash_rotation_works_under_us_t_plus_1_and_fails_under_hk_t_plus_2(market, g):
    """Same trades, two markets: sell on Tue, buy with the proceeds on Wed (cash account)."""
    def rotation(cal):
        dm = DayMap.from_calendar(cal, date(2026, 12, 14), 5, first_day=DAY)       # Mon 14 .. Fri 18 Dec 2026
        clock = SimClock(dm.session(DAY).open_utc - 12 * 60 * MIN)
        adv = np.where(g.age[DAY + 1] >= 1, g.adv_musd[DAY + 1], 0.0)
        order = np.argsort(-adv)
        a, c = market.sym(g.sid[DAY + 1, order[0]]), market.sym(g.sid[DAY + 1, order[1]])
        b = SimBroker(market, dm, clock, SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, account="cash", calendar=cal), seed=1, cash=0.0)
        b.pos[a] = 100                                                              # a position we already hold (settled)
        sess = dm.session(DAY + 1)                                                  # Tuesday: sell it
        clock.set(sess.open_utc - MIN); b.submit(wire(a, 100, Side.SELL, "sell")); b.advance()
        go(clock, b, sess.close_utc + 10 * MIN)
        proceeds = b.cash
        sess = dm.session(DAY + 2)                                                  # Wednesday: buy something else with the proceeds
        clock.set(sess.open_utc - MIN)
        qty = int(0.5 * proceeds / market.prev_close[DAY + 2, market.slot(DAY + 2, c)])
        b.submit(wire(c, qty, Side.BUY, "buy")); b.advance()
        msgs = go(clock, b, sess.open_utc + MIN)
        return [m.reason for m in msgs if m.kind is MsgKind.REJECTED]
    assert rotation(US) == []
    assert rotation(HK) == ["INSUFFICIENT_SETTLED_CASH"]


def test_reject_window_is_a_reject_storm_and_the_same_id_works_afterwards(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    faults = FaultPlan(reject_windows=[RejectWindow(s.open_utc, s.open_utc + 30 * MIN, "SESSION_BLOCKED")])
    clock, b = make(market, daymap, ideal(), faults)
    clock.set(s.open_utc + 5 * MIN)
    b.submit(wire(sym, 10, cid="storm")); b.advance()
    assert [m.reason for m in go(clock, b, clock.now() + MIN) if m.kind is MsgKind.REJECTED] == ["SESSION_BLOCKED"]
    clock.set(s.open_utc + 40 * MIN)
    b.submit(wire(sym, 10, cid="storm")); b.advance()
    msgs = go(clock, b, clock.now() + MIN)
    assert [m.kind for m in msgs][:2] == [MsgKind.ACK, MsgKind.FILL]                            # a rejected id may be reused by the broker


def test_outage_with_replay_delivers_after_reconnect_without_a_gap(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    faults = FaultPlan(outages=[Outage(s.open_utc + 10 * MIN, s.open_utc + 40 * MIN, replay=True)])
    clock, b = make(market, daymap, SimConfig(latency_ms=0, fill_lo=0.5, pov_cap=0.1, max_gross=1e9), faults)
    clock.set(s.open_utc - MIN)
    b.submit(wire(sym, 400)); b.advance()
    clock.set(s.open_utc + 20 * MIN); b.advance()
    assert not b.connected and b.poll() == []
    with pytest.raises(BrokerDisconnected):
        b.submit(wire(sym, 5, cid="x"))
    assert b.session_epoch == 0
    clock.set(s.open_utc + 41 * MIN)
    b.advance()
    msgs = b.poll()
    assert b.connected and b.session_epoch == 1 and len(msgs) >= 3
    assert [m.seq for m in msgs] == list(range(1, len(msgs) + 1))                              # nothing lost, nothing missing
    assert all(m.ts < s.open_utc + 10 * MIN or m.ts >= s.open_utc + 10 * MIN for m in msgs) and sum(m.qty for m in msgs if m.kind is MsgKind.FILL) == b.pos[sym]


def test_lossy_outage_visible_gap_is_found_by_sequence_numbers_but_cannot_be_replayed(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    from desk import OrderIntent
    first, second = OrderIntent("mom", sym, Side.BUY, 100, s.open_utc), OrderIntent("mom", sym, Side.BUY, 50, s.open_utc, slice_no=1)
    out = Outage(s.open_utc - timedelta(seconds=30), s.open_utc + 60 * MIN, replay=False)       # the fill happens inside it
    clock, b = make(market, daymap, ideal(), FaultPlan(outages=[out]))
    oms = OMS(1e6); oms.register(first); oms.register(second)
    clock.set(s.open_utc - MIN); b.submit(WireOrder.from_intent(first)); b.advance()
    for m in go(clock, b, s.open_utc + 2 * MIN):
        oms.on_message(m)
    clock.set(s.open_utc + 61 * MIN); b.submit(WireOrder.from_intent(second)); b.advance()
    for m in go(clock, b, clock.now() + MIN):
        oms.on_message(m)
    gaps = oms.seq_gaps()
    assert gaps == [2] and b.replay(seqs=gaps) == []                                            # the gap is visible and unrecoverable
    assert b.pos[sym] == 150 and oms.position(sym) == 50 and b.stats["msgs_lost"] == 1


def test_lossy_outage_silent_loss_leaves_no_gap_only_reconciliation_sees_it(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    from desk import OrderIntent
    i = OrderIntent("mom", sym, Side.BUY, 100, s.open_utc)
    out = Outage(s.open_utc - timedelta(seconds=30), s.open_utc + 60 * MIN, replay=False, visible_gap=False)
    clock, b = make(market, daymap, ideal(), FaultPlan(outages=[out]))
    oms = OMS(1e6); oms.register(i)
    clock.set(s.open_utc - MIN); b.submit(WireOrder.from_intent(i)); b.advance()
    for m in go(clock, b, s.open_utc + 70 * MIN):
        oms.on_message(m)
    assert oms.seq_gaps() == [] and oms.position(sym) == 0 and b.pos[sym] == 100                # no gap to find: the fill never got a number
    rep = reconcile(oms, b.snapshot())
    assert any(x.kind == "UNKNOWN_AT_US" and x.symbol == sym for x in rep.breaks) and any(x.kind == "CASH_MISMATCH" for x in rep.breaks)
    assert any(x.kind == "ORDER_MISSING_AT_BROKER" for x in rep.breaks) or oms.orders[i.cl_ord_id].state.value == "ACKNOWLEDGED"
    oms.adopt_broker_state(b.snapshot(), "test")
    assert reconcile(oms, b.snapshot()).clean


def test_duplicate_and_reordered_deliveries(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    from desk import OrderIntent
    i = OrderIntent("mom", sym, Side.BUY, 300, s.open_utc)
    clock, b = make(market, daymap, SimConfig(latency_ms=40, fill_lo=0.5, pov_cap=0.1, max_gross=1e9), FaultPlan(p_dup_fill=1.0, p_reorder=1.0), seed=5)
    oms = OMS(1e6); oms.register(i)
    clock.set(s.open_utc - MIN)
    b.submit(WireOrder(i.cl_ord_id, sym, Side.BUY, 300)); b.advance()
    for m in go(clock, b, s.close_utc + 10 * MIN):
        oms.on_message(m)
    assert b.stats["dup_fills_sent"] > 0 and oms.counters["dup_seq"] == b.stats["dup_fills_sent"]
    assert oms.position(sym) == b.pos[sym] == 300 and reconcile(oms, b.snapshot()).clean


def test_duplicate_fill_with_a_new_exec_id_is_caught_by_overfill_and_by_reconciliation(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    from desk import OrderIntent
    i = OrderIntent("mom", sym, Side.BUY, 100, s.open_utc)
    clock, b = make(market, daymap, ideal(), FaultPlan(p_dup_new_exec=1.0))
    oms = OMS(1e6); o = oms.register(i)
    clock.set(s.open_utc - MIN)
    b.submit(WireOrder(i.cl_ord_id, sym, Side.BUY, 100)); b.advance()
    for m in go(clock, b, s.close_utc + 10 * MIN):
        oms.on_message(m)
    assert oms.position(sym) == 200 and "OVERFILL" in o.anomalies                               # the state machine knows 200 > 100 is impossible
    assert [x.kind for x in reconcile(oms, b.snapshot()).breaks if x.symbol == sym] == ["POSITION_MISMATCH"]


def test_lost_ack_then_retry_with_the_same_id_does_not_create_a_second_order(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    from desk import OrderIntent, RiskGate, Router
    i = OrderIntent("mom", sym, Side.BUY, 100, s.open_utc)
    clock, b = make(market, daymap, ideal(), FaultPlan(p_ack_lost=1.0))
    oms = OMS(1e6); router = Router(b, oms)
    clock.set(s.open_utc - MIN)
    router.send(RiskGate().approve(i, __import__("desk").GateContext(clock.now(), {}, 1e6, {})))   # raises SubmitTimeout inside, caught by the router
    assert oms.orders[i.cl_ord_id].pending_send
    b.faults.p_ack_lost = 0.0
    router.flush_pending()                                                                    # same id again
    for m in go(clock, b, s.close_utc + 10 * MIN):
        oms.on_message(m)
    o = oms.orders[i.cl_ord_id]
    assert b.pos[sym] == 100 == oms.position(sym) and o.state.value == "FILLED"
    assert oms.counters["dup_reject_ignored"] == 2 and o.implied_ack                              # two bounces (the immediate retry and the flush), both ignored; the fill implied the lost ack


def test_stale_quote_window_freezes_the_quote_and_its_timestamp(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    faults = FaultPlan(stale_windows=[StaleWindow(s.open_utc + 60 * MIN, s.open_utc + 180 * MIN)])
    clock, b = make(market, daymap, ideal(), faults)
    clock.set(s.open_utc + 59 * MIN); q0 = b.quote(sym)
    assert q0.ts == s.open_utc + 59 * MIN
    clock.set(s.open_utc + 120 * MIN); q1 = b.quote(sym)
    clock.set(s.open_utc + 200 * MIN); q2 = b.quote(sym)
    assert q1.ts == s.open_utc + 60 * MIN and q2.ts == s.open_utc + 200 * MIN and q2.bid != q1.bid


def test_delisting_cash_settles_a_short_and_announces_it(market, daymap, g):
    day = next(d for d in sorted(market._delist) if d > 300)
    sym, final = next(iter(market.delisted(day).items()))
    clock = SimClock(daymap.session(day).open_utc - 12 * 60 * MIN)
    b = SimBroker(market, daymap, clock, ideal(), None, 1, cash=1000.0)
    b.pos[sym] = -100
    msgs = go(clock, b, daymap.session(day).close_utc + 10 * MIN)
    ca = [m for m in msgs if m.kind is MsgKind.CORP_ACTION]
    assert len(ca) == 1 and ca[0].symbol == sym and ca[0].qty == -100 and ca[0].price == pytest.approx(final)
    assert sym not in b.pos and b.cash == pytest.approx(1000.0 - 100 * final)


def test_recall_forces_a_buy_in_that_arrives_as_an_orphan_fill(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    clock, b = make(market, daymap, ideal(), FaultPlan(recalls=[(s.open_utc + 30 * MIN, sym)]))
    b.pos[sym] = -80
    msgs = go(clock, b, s.open_utc + 31 * MIN)
    oms = OMS()
    for m in msgs:
        oms.on_message(m)
    assert b.pos[sym] == 0 and oms.position(sym) == 80 and oms.counters["anomaly_ORPHAN_FILL"] == 1


def test_the_simulator_is_deterministic(market, daymap, liquid):
    sym, _ = liquid
    s = daymap.session(DAY)
    outs = []
    for _ in range(2):
        clock, b = make(market, daymap, SimConfig(), FaultPlan(p_reorder=0.5, p_dup_fill=0.3), seed=11)
        clock.set(s.open_utc - MIN); b.submit(wire(sym, 500)); b.advance()
        outs.append([m.to_json() for m in go(clock, b, s.close_utc + 10 * MIN)])
    assert outs[0] == outs[1] and len(outs[0]) > 3
