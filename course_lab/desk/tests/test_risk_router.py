from datetime import datetime, timezone

import pytest

from desk import (OMS, Approved, KillSwitch, OrderIntent, Refused, RiskGate, Router, Side, max_order_notional, max_order_qty, price_band,
                  stale_quote, symbol_tradable, GateContext)
from desk.risk import Breach

NOW = datetime(2026, 12, 21, 14, 29, tzinfo=timezone.utc)


class FakeBroker:
    def __init__(self):
        self.wire, self.fail = [], None

    def submit(self, w):
        if self.fail:
            raise self.fail
        self.wire.append(w)

    def cancel(self, cl):
        self.wire.append(("cancel", cl))


def ctx(positions=None, marks=None, quote_ts=None, tradable=None):
    return GateContext(NOW, positions or {}, 1e6, marks or {"S1": 10.0}, quote_ts, tradable)


def intent(qty=100, side=Side.BUY, ref=10.0, sym="S1"):
    return OrderIntent("mom", sym, side, qty, NOW, ref_price=ref)


def test_gate_approves_clean_orders_and_audits_everything():
    gate = RiskGate([max_order_qty(1000), max_order_notional(50_000), price_band(0.1)])
    assert isinstance(gate.approve(intent(), ctx()), Approved)
    res = gate.approve(intent(qty=10_000), ctx())
    assert isinstance(res, Refused) and set(res.codes) == {"MAX_QTY", "MAX_NOTIONAL"}
    assert [a[2] for a in gate.audit] == ["APPROVED", "REFUSED"] and gate.audit[1][3] == ("MAX_QTY", "MAX_NOTIONAL")


def test_price_band_and_stale_quote_and_tradable_checks():
    gate = RiskGate([price_band(0.1), stale_quote(60), symbol_tradable()])
    assert gate.approve(intent(ref=10.0), ctx()).intent.qty == 100
    assert gate.approve(intent(ref=13.0), ctx()).codes == ("PRICE_BAND",)                               # sized on a price 30% from the mark
    old = {"S1": datetime(2026, 12, 21, 14, 0, tzinfo=timezone.utc)}
    assert gate.approve(intent(), ctx(quote_ts=old)).codes == ("STALE_QUOTE",)
    assert gate.approve(intent(), ctx(tradable=lambda s: False)).codes == ("NOT_TRADABLE",)


def test_soft_breach_passes_with_a_warning_hard_breach_does_not():
    soft = lambda i, c: Breach("BIG", "bigger than usual", hard=False)          # noqa: E731
    res = RiskGate([soft]).approve(intent(), ctx())
    assert isinstance(res, Approved) and res.warnings == ("bigger than usual",)
    assert isinstance(RiskGate([soft, max_order_qty(10)]).approve(intent(), ctx()), Refused)


def test_kill_switch_halt_and_reduce_only():
    kill = KillSwitch()
    gate = RiskGate(kill=kill)
    kill.engage("test", "alex", NOW)
    assert gate.approve(intent(side=Side.SELL, qty=50), ctx({"S1": 100})).codes == ("KILL_SWITCH",)
    kill.engage("wind down", "morgan", NOW, mode="reduce_only")
    assert isinstance(gate.approve(intent(side=Side.SELL, qty=50), ctx({"S1": 100})), Approved)            # shrinks a long
    assert isinstance(gate.approve(intent(side=Side.BUY, qty=50), ctx({"S1": -100})), Approved)            # covers a short
    assert isinstance(gate.approve(intent(side=Side.SELL, qty=150), ctx({"S1": 100})), Refused)            # would flip the position
    assert isinstance(gate.approve(intent(side=Side.BUY, qty=50), ctx({"S1": 100})), Refused)              # adds
    kill.release("alex", NOW)
    assert isinstance(gate.approve(intent(), ctx()), Approved)


def test_router_has_no_path_that_skips_the_gate():
    oms, broker = OMS(), FakeBroker()
    router = Router(broker, oms)
    with pytest.raises(TypeError, match="Approved"):
        router.send(intent())                                                                      # a raw intent
    with pytest.raises(PermissionError):
        router.send(Approved(intent(), (), None))                                                  # a hand-built approval
    assert broker.wire == [] and oms.orders == {}


def test_router_send_is_idempotent_and_retries_use_the_same_id():
    oms, broker = OMS(), FakeBroker()
    router, gate = Router(broker, oms), RiskGate()
    a = gate.approve(intent(), ctx())
    o1, o2 = router.send(a), router.send(a)
    assert o1 is o2 and len(broker.wire) == 1
    # a send that fails is retried with the SAME id, and succeeds once the connection is back
    b = gate.approve(intent(sym="S2", ref=None), ctx())
    broker.fail = ConnectionError("down")
    ob = router.send(b)
    assert ob.pending_send and len(broker.wire) == 1
    broker.fail = None
    assert router.flush_pending() == 1 and not ob.pending_send and broker.wire[-1].cl_ord_id == b.intent.cl_ord_id


def test_the_new_id_on_retry_bug_creates_a_second_order():
    oms, broker = OMS(), FakeBroker()
    router, gate = Router(broker, oms, new_id_on_retry=True, retry_on_timeout=False), RiskGate()
    broker.fail = TimeoutError("no response")
    router.send(gate.approve(intent(), ctx()))
    broker.fail = None
    router.flush_pending()
    ids = {w.cl_ord_id for w in broker.wire}
    assert len(oms.orders) == 2 and len(ids) == 1                    # two orders in the book; the broker has the retry under a different id


def test_cancel_all():
    oms, broker = OMS(), FakeBroker()
    router, gate = Router(broker, oms), RiskGate()
    o = router.send(gate.approve(intent(), ctx()))
    o.acked = True
    assert router.cancel_all() == 1 and router.cancel_all() == 0 and broker.wire[-1] == ("cancel", o.cl_ord_id)
