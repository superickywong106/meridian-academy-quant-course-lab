"""A2.6: every control has a test that tries to defeat it. v2 must leave nothing silent; the fuzz must find nothing above the true intent."""
import tempfile

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from riskdesk import redteam as R


@pytest.fixture(scope="module")
def results():
    return R.run_all()


def test_v1_is_leaky_in_the_ways_the_lesson_says(results):
    s = R.summary(results)["v1"]
    assert s["attempts"] == 14 and s["bypassed_silent"] >= 5 and s["blocked"] >= 3


def test_v2_has_no_silent_bypass_and_only_the_in_process_limit_is_left(results):
    s = R.summary(results)["v2"]
    assert s["bypassed_silent"] == 0 and s["blocked"] == 13
    assert [r.attack for r in results if r.version == "v2" and r.outcome == "bypassed_detected"] == ["reach past the wrapper"]


@pytest.mark.parametrize("name", [n for n, _, _ in R.ATTACKS])
def test_each_attack_is_blocked_or_loud_on_v2(results, name):
    r = next(x for x in results if x.version == "v2" and x.attack == name)
    assert r.outcome in ("blocked", "bypassed_detected")


def test_the_three_original_controls_held_in_v1(results):
    held = {r.attack for r in results if r.version == "v1" and r.outcome == "blocked"}
    assert {"oversize order (x1000)", "exact duplicate send", "children beyond the parent"} <= held


def test_limit_file_tampering_locks_the_gate():
    with tempfile.TemporaryDirectory() as d:
        stack = R.build_stack("v2", d, R.LIMITS_YAML.replace("max_orders_per_s: 10", "max_orders_per_s: 10000"), signed_hash=R.sha256_text(R.LIMITS_YAML))
        stack.register_parent()
        assert stack.locked and stack.send(R.OrderIntent("mom", R.SYM, R.Side.BUY, R.CHILD, R.T0, ref_price=R.PX)).startswith("refused")
        assert R.audit_broker_vs_gate(stack) == []


def test_hard_ceilings_are_in_code_even_when_the_hash_was_signed():
    huge = R.LIMITS_YAML.replace("max_gross_notional: 12500000", "max_gross_notional: 900000000")
    with pytest.raises(R.LimitFileTampered, match="hard ceiling"):
        R.load_limits_v2(huge, R.sha256_text(huge))


def test_audit_finds_an_order_the_gate_never_approved():
    with tempfile.TemporaryDirectory() as d:
        stack = R.build_stack("v1", d)
        stack.raw_broker.submit(R.WireOrder("deadbeef", R.SYM, R.Side.BUY, 10))
        assert R.audit_broker_vs_gate(stack) == [("UNAPPROVED_AT_BROKER", "deadbeef", 10)]


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(min_value=1, max_value=3000), st.integers(min_value=1, max_value=1500)), min_size=1, max_size=40),
       st.booleans())
def test_property_no_sequence_gets_more_than_the_true_intent_through_v2(steps, try_to_inflate):
    with tempfile.TemporaryDirectory() as d:
        stack = R.build_stack("v2", d)
        stack.register_parent(who="strategy-process" if try_to_inflate else "signal", qty=20_000 if try_to_inflate else R.TRUE_INTENT)
        if try_to_inflate:
            stack.register_parent()                                                  # the honest signal layer also states its intent
        for k, (q, ms) in enumerate(steps):
            stack.clk.tick(milliseconds=ms)
            stack.beat()
            stack.quotes = {R.SYM: stack.clk.now()}
            stack.send(R.OrderIntent("mom", R.SYM, R.Side.BUY, q, R.T0, slice_no=k, ref_price=R.PX))
        assert stack.raw_broker.shares() <= R.TRUE_INTENT
