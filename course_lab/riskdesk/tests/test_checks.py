"""A2.1: every pre-trade check, with the case it stops and the case it is blind to."""
import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings, strategies as st

from desk import Approved, KillSwitch, OMS, OrderIntent, Refused, Side
from riskdesk import (DeployParity, DuplicateOrder, ExposureLedger, HardenedGate, Heartbeat, MessageRate, NodeContext, NotionalPerWindow,
                      ParentBudget, PersistentKillSwitch, PositionLimits, SignedRouter)

T0 = datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc)


def ctx(t=0.0, positions=None, node="srv1", build="rel", marks=None):
    return NodeContext(T0 + timedelta(seconds=t), positions if positions is not None else {}, 1e6, marks or {"S1": 10.0}, None, None, node=node, build=build)


def it(qty=100, side=Side.BUY, sym="S1", slice_no=0, ts=T0, ref=10.0, strategy="mom"):
    return OrderIntent(strategy, sym, side, qty, ts, slice_no=slice_no, ref_price=ref)


def test_message_rate_trips_on_the_n_plus_1_th_and_clears_after_the_window():
    gate = HardenedGate([MessageRate(3, 1.0)])
    verdicts = [isinstance(gate.approve(it(slice_no=n), ctx(0.1 * n)), Approved) for n in range(5)]
    assert verdicts == [True, True, True, False, False]
    assert isinstance(gate.approve(it(slice_no=9), ctx(5.0)), Approved)


def test_message_rate_per_node_keeps_the_damage_local():
    gate = HardenedGate([MessageRate(2, 1.0, key=lambda c: c.node)])
    for n in range(5):
        gate.approve(it(slice_no=n), ctx(0.01 * n, node="bad"))
    assert isinstance(gate.approve(it(slice_no=50), ctx(0.1, node="good")), Approved)


def test_notional_per_window_counts_approved_orders_only():
    gate = HardenedGate([NotionalPerWindow(2_500, 60.0)])
    assert isinstance(gate.approve(it(qty=100, slice_no=0), ctx(0)), Approved)        # 1,000
    assert isinstance(gate.approve(it(qty=100, slice_no=1), ctx(1)), Approved)        # 2,000
    assert isinstance(gate.approve(it(qty=100, slice_no=2), ctx(2)), Refused)         # would be 3,000
    assert isinstance(gate.approve(it(qty=50, slice_no=3), ctx(3)), Approved)         # a refused order did not use the budget: 2,500
    assert isinstance(gate.approve(it(qty=10, slice_no=4), ctx(70)), Approved)        # the window slid


def test_duplicate_detection_stops_a_repeat_and_is_blind_to_a_changed_quantity():
    gate = HardenedGate([DuplicateOrder(max_repeats=3, window_s=10)])
    out = [isinstance(gate.approve(it(qty=100, slice_no=n), ctx(0.1 * n)), Approved) for n in range(5)]
    assert out == [True, True, True, False, False]
    assert isinstance(gate.approve(it(qty=101, slice_no=20), ctx(0.6)), Approved)     # one share different: a different key (A2.6 uses this)


def test_position_limits_block_adds_but_never_reduces():
    led = ExposureLedger({"S1": 900}, {"S1": 10.0})
    gate = HardenedGate([PositionLimits(led, name_notional=10_000, gross_notional=1e9)])
    assert isinstance(gate.approve(it(qty=200, slice_no=0), ctx()), Refused)          # 1,100 x 10 > 10,000
    assert isinstance(gate.approve(it(qty=100, slice_no=1), ctx()), Approved)         # exactly at the cap
    assert isinstance(gate.approve(it(qty=500, side=Side.SELL, slice_no=2), ctx()), Approved)   # reducing is always allowed
    assert led.committed["S1"] == 500


def test_gross_limit_counts_authorised_not_filled_exposure():
    led = ExposureLedger({}, {"S1": 10.0, "S2": 10.0})
    gate = HardenedGate([PositionLimits(led, name_notional=1e9, gross_notional=3_000)])
    assert isinstance(gate.approve(it(qty=200, sym="S1"), ctx(marks={"S1": 10.0, "S2": 10.0})), Approved)
    assert isinstance(gate.approve(it(qty=200, sym="S2"), ctx(marks={"S1": 10.0, "S2": 10.0})), Refused)     # nothing has filled; the gate still knows


def test_parent_budget_refuses_unknown_parents_and_anything_beyond_the_intent():
    pb = ParentBudget()
    gate = HardenedGate([pb])
    assert gate.approve(it(slice_no=0), ctx()).codes == ("UNKNOWN_PARENT",)
    pb.register("mom", "S1", Side.BUY, T0, 250)
    assert isinstance(gate.approve(it(qty=100, slice_no=0), ctx()), Approved)
    assert isinstance(gate.approve(it(qty=100, slice_no=1), ctx()), Approved)
    assert gate.approve(it(qty=100, slice_no=2), ctx()).codes == ("EXCEEDS_INTENT",)
    assert isinstance(gate.approve(it(qty=50, slice_no=3), ctx()), Approved)          # exactly to the intent


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(min_value=1, max_value=400), min_size=1, max_size=60), st.integers(min_value=1, max_value=1000))
def test_property_children_never_exceed_the_registered_intent(qtys, intended):
    pb = ParentBudget()
    gate = HardenedGate([pb])
    pb.register("mom", "S1", Side.BUY, T0, intended)
    got = sum(q for n, q in enumerate(qtys) if isinstance(gate.approve(it(qty=q, slice_no=n), ctx(0.01 * n)), Approved))
    assert got <= intended


def test_parent_budget_hard_ceiling_on_what_can_be_stated():
    pb = ParentBudget(max_parent_notional=10_000)
    with pytest.raises(ValueError, match="hard ceiling"):
        pb.register("mom", "S1", Side.BUY, T0, 10_000, 10.0)
    pb.register("mom", "S1", Side.BUY, T0, 500, 10.0)


def test_deploy_parity_stops_a_stale_server_on_its_first_order():
    gate = HardenedGate([DeployParity("rel-2")])
    assert isinstance(gate.approve(it(), ctx(build="rel-2")), Approved)
    r = gate.approve(it(slice_no=1), ctx(build="rel-1", node="srv4"))
    assert isinstance(r, Refused) and r.codes == ("BUILD_MISMATCH",)


def test_heartbeat_fails_closed_and_keyed_beats_need_the_key():
    hb = Heartbeat(2.0)
    gate = HardenedGate([hb])
    assert gate.approve(it(), ctx(0)).codes == ("HEARTBEAT_LOST",)                    # never started
    hb.beat(T0, "supervisor")
    assert isinstance(gate.approve(it(slice_no=1), ctx(1.9)), Approved)
    assert gate.approve(it(slice_no=2), ctx(2.1)).codes == ("HEARTBEAT_LOST",)
    keyed = Heartbeat(2.0, key=b"k")
    assert not keyed.beat(T0, "strategy")                                              # no token
    assert not keyed.beat(T0, "strategy", "forged")
    assert keyed.beat(T0, "supervisor", Heartbeat.token(b"k", "supervisor", T0))


def test_a_check_that_raises_is_a_refusal_not_a_pass():
    def boom(i, c):
        raise KeyError("symbol master unavailable")
    res = HardenedGate([boom]).approve(it(), ctx())
    assert isinstance(res, Refused) and res.codes == ("CHECK_ERROR",)


def test_escalator_quarantines_the_sender_not_the_desk():
    gate = HardenedGate([DuplicateOrder(1, 10.0)], escalate=(5, 1.0, "node"))
    for n in range(12):
        gate.approve(it(qty=100, slice_no=n), ctx(0.01 * n, node="srv4"))
    assert "srv4" in gate.quarantine.nodes
    assert gate.approve(it(qty=7, sym="S1", slice_no=99), ctx(0.5, node="srv4")).codes == ("NODE_QUARANTINED",)
    assert isinstance(gate.approve(it(qty=13, slice_no=100), ctx(0.5, node="srv1")), Approved)


def test_escalator_kill_scope_halts_everything():
    gate = HardenedGate([DuplicateOrder(1, 10.0)], escalate=(5, 1.0, "kill"))
    for n in range(10):
        gate.approve(it(qty=100, slice_no=n), ctx(0.01 * n))
    assert gate.kill.engaged and gate.approve(it(qty=3, slice_no=77), ctx(0.5, node="other")).codes[0] == "KILL_SWITCH"


def test_signed_router_refuses_an_approval_this_gate_never_issued():
    from desk.risk import _SEAL
    gate = HardenedGate([])
    gate2 = HardenedGate([])

    class B:
        def __init__(self):
            self.w = []

        def submit(self, w):
            self.w.append(w)

        def cancel(self, cl):
            pass
    b = B()
    router = SignedRouter(b, OMS(), gate)
    mine = gate.approve(it(), ctx())
    router.send(mine)
    assert len(b.w) == 1
    with pytest.raises(PermissionError):
        router.send(gate2.approve(it(slice_no=1), ctx()))                              # a real approval from another gate
    with pytest.raises(PermissionError):
        router.send(Approved(it(slice_no=2), (), _SEAL))                               # the imported private seal
    assert len(b.w) == 1


def test_persistent_kill_switch_survives_a_restart_and_fails_closed():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "kill.json")
        k = PersistentKillSwitch(path)
        assert not k.engaged
        k.engage("runaway", "alex", T0)
        assert PersistentKillSwitch(path).engaged                                       # a new process still sees it
        with pytest.raises(PermissionError):
            k.release("", T0)
        k.release("morgan", T0)
        assert not PersistentKillSwitch(path).engaged
        with open(path, "w") as f:
            f.write("{not json")
        assert PersistentKillSwitch(path).engaged                                       # unreadable state = engaged


def test_server_clock_means_an_order_cannot_claim_its_own_time():
    gate = HardenedGate([MessageRate(2, 1.0)], server_clock=lambda: T0)
    assert gate.approve(it(), ctx(0)).__class__ is Approved
    assert gate.approve(it(slice_no=1), ctx(61)).codes == ("CLOCK_SKEW",)
