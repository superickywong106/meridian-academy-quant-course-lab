"""A2.5: inventory, hashes, change control, retire-on-breach, prompt variation."""
from datetime import date, datetime, timezone

import pytest

from riskdesk.checks import StrategyHalt
from riskdesk.modelrisk import (ChangeRequest, Inventory, ModelEntry, apply_change, params_hash, prompt_variation_test, retire)

TODAY = date(2026, 10, 27)
NOW = datetime(2026, 10, 27, 7, 0, tzinfo=timezone.utc)
P = {"lookback": 120, "skip": 5}


def entry(**kw):
    base = dict(id="M01", name="momentum", kind="rule", owner="alex", tier=1, params=P, validator="morgan", last_validated=date(2026, 9, 14), kill_switch="halt")
    base.update(kw)
    return ModelEntry(**base)


def inv_with(*es):
    inv = Inventory()
    for e in es:
        inv.add(e)
    return inv


def codes(inv, **kw):
    return {f.code for f in inv.findings(TODAY, **kw)}


def test_hash_is_stable_and_sensitive_to_one_character():
    assert params_hash(P, "1") == params_hash(dict(reversed(list(P.items()))), "1")
    assert params_hash(P, "1") != params_hash({"lookback": 121, "skip": 5}, "1") != params_hash(P, "2")


def test_a_clean_inventory_passes_the_pre_open_gate():
    code, fs = inv_with(entry()).preopen_gate(TODAY, live_params={"M01": P})
    assert code == 0 and fs == []


def test_an_unreviewed_parameter_change_blocks_the_open():
    code, fs = inv_with(entry()).preopen_gate(TODAY, live_params={"M01": {"lookback": 60, "skip": 5}})
    assert code == 1 and [f.code for f in fs] == ["HASH_MISMATCH"]


def test_a_component_nobody_listed_blocks_the_open():
    code, fs = inv_with(entry()).preopen_gate(TODAY, running={"X99": "abc"}, live_params={"M01": P})
    assert code == 1 and "UNKNOWN_RUNNING" in {f.code for f in fs}


def test_independent_challenge_means_the_validator_is_not_the_owner():
    assert "SELF_VALIDATED" in codes(inv_with(entry(validator="alex")))


def test_validation_cadence_depends_on_the_tier():
    assert "VALIDATION_OVERDUE" in codes(inv_with(entry(last_validated=date(2026, 5, 1))))                         # tier 1, 179 days
    assert "VALIDATION_OVERDUE" not in codes(inv_with(entry(tier=2, last_validated=date(2026, 5, 1))))              # tier 2 cadence is 180
    assert "VALIDATION_OVERDUE" not in codes(inv_with(entry(tier=1, last_validated=date(2026, 8, 20))))


def test_no_kill_switch_is_hard_for_tier_one_and_soft_otherwise():
    f1 = {f.severity for f in inv_with(entry(kill_switch="")).findings(TODAY) if f.code == "NO_KILL_SWITCH"}
    f2 = {f.severity for f in inv_with(entry(tier=2, kill_switch="")).findings(TODAY) if f.code == "NO_KILL_SWITCH"}
    assert f1 == {"hard"} and f2 == {"soft"}


def test_a_shadow_model_does_not_block_the_open_even_with_findings():
    code, fs = inv_with(entry(status="shadow", validator="", last_validated=None, kill_switch="")).preopen_gate(TODAY)
    assert code == 0 and fs


def test_change_control_needs_a_ticket_and_a_second_person_and_reopens_validation():
    inv = inv_with(entry())
    with pytest.raises(PermissionError):
        apply_change(inv, ChangeRequest("M01", {"lookback": 60, "skip": 5}, "alex"), NOW)
    with pytest.raises(PermissionError):
        apply_change(inv, ChangeRequest("M01", {"lookback": 60, "skip": 5}, "alex", reviewer="alex", ticket="T-1"), NOW)
    apply_change(inv, ChangeRequest("M01", {"lookback": 60, "skip": 5}, "alex", reviewer="morgan", ticket="T-2"), NOW)
    code, fs = inv.preopen_gate(TODAY, live_params={"M01": {"lookback": 60, "skip": 5}})
    assert code == 1 and [f.code for f in fs] == ["NEVER_VALIDATED"]                                             # the hash matches; the validation is gone
    inv.entries["M01"].last_validated = TODAY
    assert inv.preopen_gate(TODAY, live_params={"M01": {"lookback": 60, "skip": 5}})[0] == 0


def test_retire_on_breach_halts_and_logs_who_and_why():
    inv, halt = inv_with(entry()), StrategyHalt()
    with pytest.raises(PermissionError):
        retire(inv, "M01", "", "morgan", NOW, halt)
    retire(inv, "M01", "validation failed", "morgan", NOW, halt)
    assert inv.entries["M01"].status == "retired" and halt.halted == {"M01": "halt"} and inv.log[-1][1] == "RETIRE"
    assert "RETIRED_STILL_RUNNING" in codes(inv, running={"M01": "x"})


def test_oneliner_has_the_five_fields():
    assert entry().oneliner() == "M01 · alex · tier 1 · validated 2026-09-14 · kill: halt"
    assert "validated never" in entry(last_validated=None).oneliner() and "kill: NONE" in entry(kill_switch="").oneliner()


def test_prompt_variation_test_catches_a_brittle_component():
    brittle = lambda t: "neg" if "weak" in t else "pos"                           # noqa: E731
    robust = lambda t: "neg" if ("weak" in t or "poor" in t or "soft" in t) else "pos"          # noqa: E731
    para = lambda t, k: t.replace("weak", ["poor", "soft", "weak", "poor", "soft"][k])           # noqa: E731
    xs = ["demand looks weak", "results were weak this quarter"]
    assert not prompt_variation_test(brittle, xs, para)["passes"]
    assert prompt_variation_test(robust, xs, para)["passes"]
