"""E8.4 demo: a yellow / orange / red kill policy as a YAML file, and the pytest-style checks that keep it honest.

Run (needs PyYAML; pytest is optional, the file also runs as a plain script):
    uv run --no-project --python 3.12 --with numpy --with pyyaml --with pytest python course_lab/demos/e8_4_kill_policy.py
    # or as a test file:  uv run --no-project --python 3.12 --with pyyaml --with pytest pytest course_lab/demos/e8_4_kill_policy.py -q

Part 1  the policy (inline YAML, signed and dated before the first trade) and the seven checks on it
Part 2  break it on purpose: five one-line edits to the policy, and which check goes red for each
Part 3  the thresholds are not vibes: they must sit within 0.6 points of 1.0 / 1.5 / 2.0 x the sleeve's own annual volatility
        (course_lab/outputs/L1/e8/kill_calibration.json, written by course_lab/experiments/e8_killswitch.py)

The policy numbers belong to the SIMULATED momentum sleeve. The process triggers other than the cost trigger are ILLUSTRATIVE
inputs: you must set your own. Not investment advice.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import sys
from pathlib import Path

import yaml

LAB = Path(__file__).resolve().parents[1]
CALIBRATION = LAB / "outputs" / "L1" / "e8" / "kill_calibration.json"

POLICY_YAML = """\
policy:
  version: 1
  signed_by: "Alex (trader)"
  signed_on: 2026-10-21
  effective_from: 2026-10-22
  first_trade_on: 2026-11-02
  review_due: 2027-04-21
amendments: []            # append-only. Each entry: {date, change, reason, approver}
levels:
  book:
    scope: book
    unit: "drawdown from the book's equity peak, % of equity"
    yellow: {trigger: -10, action: "review within one trading day; add no new strategy", discretion: true,  executed_by: "human"}
    orange: {trigger: -15, action: "cut gross exposure by half at the next open",         discretion: false, executed_by: "risk script"}
    red:    {trigger: -19, action: "flatten the whole book at the next open; no restart for 30 days", discretion: false, executed_by: "risk script"}
  strategies:
    momentum_book:
      scope: strategy
      unit: "drawdown from the strategy's own equity peak, % of strategy equity"
      yellow: {trigger: -9,  action: "review within one trading day",                       discretion: true,  executed_by: "human"}
      orange: {trigger: -14, action: "halve this strategy's risk budget at the next open",   discretion: false, executed_by: "risk script"}
      red:    {trigger: -19, action: "stop this strategy only; flat at the next open; restart only by signed amendment", discretion: false, executed_by: "risk script"}
process_triggers:         # causal triggers: no P&L verdict needed
  - {name: cost_slippage,   level: red,    scope: momentum_book, rule: "realised cost per unit traded >= 2.0 x the model for 10 trading days", why: "net Sharpe at 2x costs is -0.23 [SIM]"}
  - {name: position_break,  level: orange, scope: book,          rule: "broker position differs from our book by more than 0.5% of equity",   why: "ILLUSTRATIVE threshold"}
  - {name: stale_prices,    level: orange, scope: book,          rule: "any price feed older than one trading day",                              why: "ILLUSTRATIVE threshold"}
"""


def load(text: str = POLICY_YAML) -> dict:
    return yaml.safe_load(text)


# ----------------------------------------------------------------------------------------------
# The six checks (plain functions: pytest collects them, the runner below also calls them)
# ----------------------------------------------------------------------------------------------
def _units(p):
    yield "book", p["levels"]["book"]
    for name, u in p["levels"]["strategies"].items():
        yield name, u


def test_signed_and_dated(p):
    pol = p["policy"]
    assert pol["signed_by"] and isinstance(pol["signed_on"], dt.date), "unsigned or undated"
    assert pol["signed_on"] <= pol["effective_from"] < pol["first_trade_on"], "policy must be in force BEFORE the first trade"
    assert pol["review_due"] > pol["first_trade_on"], "no review date"


def test_levels_are_ordered(p):
    for name, u in _units(p):
        assert 0 > u["yellow"]["trigger"] > u["orange"]["trigger"] > u["red"]["trigger"], f"{name}: levels out of order"


def test_orange_and_red_are_mechanical(p):
    for name, u in _units(p):
        for lvl in ("orange", "red"):
            assert u[lvl]["discretion"] is False, f"{name} {lvl}: a human may decide"
            assert u[lvl]["executed_by"] != "human", f"{name} {lvl}: executed by a human"


def test_strategy_kill_is_not_book_kill(p):
    assert p["levels"]["book"]["scope"] == "book"
    assert "whole book" in p["levels"]["book"]["red"]["action"]
    for name, u in p["levels"]["strategies"].items():
        assert u["scope"] == "strategy" and "only" in u["red"]["action"], f"{name}: red must stop this strategy only"


def test_amendments_are_dated_append_only(p):
    last = p["policy"]["signed_on"]
    for a in p["amendments"]:
        assert {"date", "change", "reason", "approver"} <= set(a), "amendment missing a field"
        assert a["date"] >= last, "amendments must be in date order and after signing"
        last = a["date"]


def test_every_process_trigger_names_a_scope_and_a_level(p):
    strategies = set(p["levels"]["strategies"]) | {"book"}
    for t in p["process_triggers"]:
        assert t["level"] in ("yellow", "orange", "red") and t["scope"] in strategies, f"bad trigger {t['name']}"


def test_thresholds_match_calibration(p):
    cal = json.loads(CALIBRATION.read_text())["thresholds_pct_of_sleeve_equity"]
    got = p["levels"]["strategies"]["momentum_book"]
    for lvl in ("yellow", "orange", "red"):
        assert abs(got[lvl]["trigger"] - cal[lvl]) <= 0.6, f"momentum_book {lvl}: policy {got[lvl]['trigger']} vs calibrated {cal[lvl]}"


CHECKS = [test_signed_and_dated, test_levels_are_ordered, test_orange_and_red_are_mechanical,
          test_strategy_kill_is_not_book_kill, test_amendments_are_dated_append_only,
          test_every_process_trigger_names_a_scope_and_a_level, test_thresholds_match_calibration]


try:                                     # pytest is optional: when it collects this file, the fixture hands each test the policy
    import pytest

    @pytest.fixture
    def p():
        return load()
except ImportError:
    pass


# ----------------------------------------------------------------------------------------------
def run_checks(policy: dict) -> list[str]:
    failed = []
    for fn in CHECKS:
        try:
            fn(policy)
        except AssertionError as e:
            failed.append(f"{fn.__name__}: {e}")
    return failed


if __name__ == "__main__":
    print("PART 1: the real policy")
    policy = load()
    for fn in CHECKS:
        try:
            fn(policy)
            print(f"  PASS  {fn.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}: {e}")
    print("\nPART 2: break it on purpose")

    def edit(fn):
        q = copy.deepcopy(policy)
        fn(q)
        return q

    mutants = {
        "unsigned: signed_by = ''": lambda q: q["policy"].update(signed_by=""),
        "backdated: first trade BEFORE the policy is in force": lambda q: q["policy"].update(first_trade_on=dt.date(2026, 10, 1)),
        "red left to a human: discretion true": lambda q: q["levels"]["book"]["red"].update(discretion=True),
        "orange line looser than yellow (-8 vs -10)": lambda q: q["levels"]["book"]["orange"].update(trigger=-8),
        "strategy red flattens the whole book": lambda q: q["levels"]["strategies"]["momentum_book"]["red"].update(action="flatten the whole book at the next open"),
        "threshold nudged to fit the backtest: red -19 -> -25": lambda q: q["levels"]["strategies"]["momentum_book"]["red"].update(trigger=-25),
    }
    for name, fn in mutants.items():
        failed = run_checks(edit(fn))
        print(f"  {'CAUGHT ' if failed else 'MISSED '} {name:<58} -> {failed[0].split(':')[0] if failed else 'nothing went red'}")
    print("\nPART 3: calibration file the thresholds are checked against")
    cal = json.loads(CALIBRATION.read_text())
    print(f"  sleeve annual vol {cal['annual_vol_pct']}%  ->  yellow/orange/red = {cal['thresholds_pct_of_sleeve_equity']} (1.0 / 1.5 / 2.0 x vol)")
    print("  policy:", {k: v["trigger"] for k, v in policy["levels"]["strategies"]["momentum_book"].items() if k in ("yellow", "orange", "red")})
    sys.exit(0)
