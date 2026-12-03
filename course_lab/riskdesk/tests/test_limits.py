"""A2.2: limits as data, severities with hysteresis, overrides, and a test that every breach has a documented action."""
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from desk import KillSwitch
from riskdesk.checks import HardenedGate, StrategyHalt
from riskdesk.limits import GateExecutor, LimitBook, LimitEngine, OverrideError, build_limit_book

T = datetime(2030, 1, 5, 14, 7, tzinfo=timezone.utc)
P99 = {"gross": 1.3, "net_abs": 0.7, "sector_net_abs_max": 0.2, "name_abs_max": 0.015}
LOSS = {("book", ""): (-0.02, -0.03, -0.04), ("strategy", "trend"): (-0.01, -0.015, -0.02), ("strategy", "momentum"): (-0.01, -0.015, -0.02)}


def book():
    doc = build_limit_book(P99, LOSS, "Alex", "2030-01-01", {"risk_officer": "r", "pm": "p"})
    return LimitBook.from_yaml(yaml.safe_dump(doc))


def test_the_book_round_trips_through_yaml_and_has_no_problems():
    assert book().problems() == []


def test_the_file_test_catches_the_ways_a_limit_book_goes_wrong():
    doc = build_limit_book(P99, LOSS, "Alex", "2030-01-01", {})
    bad = yaml.safe_load(yaml.safe_dump(doc))
    bad["limits"][0]["orange"], bad["limits"][0]["yellow"] = bad["limits"][0]["yellow"], bad["limits"][0]["orange"]
    bad["actions"]["red"]["discretion"] = True
    bad["overrides"]["red_overridable"] = True
    bad["signed_by"] = ""
    probs = " | ".join(LimitBook(bad).problems())
    assert "not ordered" in probs and "red: must be mechanical" in probs and "red must not be overridable" in probs and "unsigned" in probs


def test_every_breach_produces_its_documented_action():
    b = book()
    for spec in b.specs:
        for sev, line in zip(("yellow", "orange", "red"), spec.lines()):
            eng = LimitEngine(b)
            eng.evaluate(T, {spec.key: line})                                     # exactly on the line
            acts = [a for a in eng.actions_taken if a["key"] == spec.key]
            assert acts and acts[-1]["severity"] == sev
            assert acts[-1]["owner"] == b.actions[sev].owner and acts[-1]["do"] == b.actions[sev].do and acts[-1]["sla_min"] == b.actions[sev].sla_min


def test_hysteresis_stops_a_value_hovering_on_the_line_from_flapping():
    eng = LimitEngine(book())
    key = ("book", "", "gross")
    yellow = book().by_key[key].yellow
    vals = [yellow * x for x in (1.01, 0.99, 1.01, 0.98, 1.02, 0.97)]
    for n, v in enumerate(vals):
        eng.evaluate(T + timedelta(minutes=n), {key: v})
    assert sum(e.kind == "OPEN" for e in eng.events) == 1 and not any(e.kind == "CLEAR" for e in eng.events)
    eng.evaluate(T + timedelta(minutes=20), {key: yellow * 0.8})
    assert eng.events[-1].kind == "CLEAR"


def test_losses_are_breached_downward():
    eng = LimitEngine(book())
    key = ("book", "", "daily_loss")
    eng.evaluate(T, {key: -0.019})
    assert not eng.events
    eng.evaluate(T, {key: -0.021})
    assert eng.events[-1].severity == "yellow"
    eng.evaluate(T, {key: -0.045})
    assert eng.events[-1].kind == "ESCALATE" and eng.events[-1].severity == "red"


def test_a_strategy_kill_is_not_a_book_kill():
    gate, sh = HardenedGate([]), StrategyHalt()
    gate.checks.append(sh)
    eng = LimitEngine(book(), GateExecutor(gate, sh))
    eng.evaluate(T, {("strategy", "trend", "daily_loss"): -0.025})                  # red for the trend sleeve
    assert sh.halted == {"trend": "halt"} and not gate.kill.engaged
    eng.evaluate(T, {("book", "", "daily_loss"): -0.05})
    assert gate.kill.engaged and gate.kill.mode == "halt"


def test_orange_freezes_new_risk_but_lets_the_book_shrink():
    gate, sh = HardenedGate([]), StrategyHalt()
    eng = LimitEngine(book(), GateExecutor(gate, sh))
    eng.evaluate(T, {("book", "", "daily_loss"): -0.035})
    assert gate.kill.engaged and gate.kill.mode == "reduce_only"


def test_nobody_overrides_a_limit_alone():
    eng = LimitEngine(book())
    key = ("book", "", "gross")
    i = eng.request_override(key, "yellow", "alex", "rebalance day, known and temporary", T, hours=2)
    with pytest.raises(OverrideError):
        eng.approve_override(i, "alex")                                             # the requester cannot approve
    with pytest.raises(OverrideError):
        eng.approve_override(i, "intern")                                           # not on the roster
    eng.approve_override(i, "pm")
    with pytest.raises(OverrideError):
        eng.request_override(key, "red", "alex", "reason", T)                       # red cannot be overridden
    with pytest.raises(OverrideError):
        eng.request_override(key, "yellow", "alex", "", T)                          # a reason is mandatory
    with pytest.raises(OverrideError):
        eng.request_override(key, "yellow", "alex", "reason", T, hours=24)          # and an expiry inside the maximum


def test_an_override_suppresses_the_action_not_the_record_and_it_expires():
    gate, sh = HardenedGate([]), StrategyHalt()
    eng = LimitEngine(book(), GateExecutor(gate, sh))
    key = ("book", "", "daily_loss")
    i = eng.request_override(key, "orange", "alex", "known gap, flatten by hand", T, hours=1)
    eng.approve_override(i, "risk_officer")
    eng.evaluate(T, {key: -0.035})
    assert eng.actions_taken[-1]["overridden"] and not gate.kill.engaged and eng.events[-1].severity == "orange"       # logged, not executed
    eng2 = LimitEngine(book(), GateExecutor(HardenedGate([]), StrategyHalt()))
    j = eng2.request_override(key, "orange", "alex", "known gap", T, hours=1)
    eng2.approve_override(j, "pm")
    eng2.evaluate(T + timedelta(hours=2), {key: -0.035})
    assert not eng2.actions_taken[-1]["overridden"]                                 # expired: the action fires


def test_unacknowledged_breaches_escalate_when_the_sla_runs_out():
    eng = LimitEngine(book())
    key = ("book", "", "gross")
    eng.evaluate(T, {key: book().by_key[key].yellow * 1.01})
    assert eng.unacknowledged(T + timedelta(minutes=10)) == []
    late = eng.unacknowledged(T + timedelta(minutes=20))
    assert late and late[0][1] == "yellow"
    eng.ack(key, "risk_officer")
    assert eng.unacknowledged(T + timedelta(minutes=40)) == []
