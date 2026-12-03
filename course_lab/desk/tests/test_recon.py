from datetime import datetime, timezone

from desk import OMS, BrokerSnapshot, three_way, reconcile

T0 = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)


def test_reconcile_classifies_every_kind_of_break():
    oms = OMS(1000.0)
    oms.positions = {"A": 100, "B": 50, "C": 10}
    snap = BrokerSnapshot({"A": 100, "B": 40, "D": 7}, 990.0, {"zz": ("D", "BUY", 5, 0)}, T0)
    rep = reconcile(oms, snap)
    kinds = {(b.kind, b.symbol) for b in rep.breaks}
    assert kinds == {("POSITION_MISMATCH", "B"), ("MISSING_AT_BROKER", "C"), ("UNKNOWN_AT_US", "D"), ("CASH_MISMATCH", ""),
                     ("ORDER_UNKNOWN_AT_US", "zz")}
    assert not rep.clean and rep.n_checked == 4 and rep.kinds()["POSITION_MISMATCH"] == 1


def test_reconcile_is_clean_when_the_books_agree():
    oms = OMS(1000.0)
    oms.positions = {"A": 100}
    assert reconcile(oms, BrokerSnapshot({"A": 100}, 1000.0, {}, T0)).clean


def test_reconcile_does_not_see_what_both_books_agree_on():
    """Both books say we hold 200: reconciliation passes, and 200 may be twice what we meant. That is not its job."""
    oms = OMS(0.0)
    oms.positions = {"A": 200}
    assert reconcile(oms, BrokerSnapshot({"A": 200}, 0.0, {}, T0)).clean


def test_three_way_points_at_the_odd_one_out():
    out = {b.symbol: b.culprit for b in three_way({"A": 100, "B": 5, "C": 1, "D": 9}, {"A": 100, "B": 6, "C": 1, "D": 8}, {"A": 100, "B": 6, "C": 2, "D": 7})}
    assert out == {"B": "internal", "C": "admin", "D": "all_differ"}
    assert three_way({"A": 1}, {"A": 1}, {"A": 1}) == []
    assert three_way({"A": 5}, {}, {"A": 5})[0].culprit == "broker"
