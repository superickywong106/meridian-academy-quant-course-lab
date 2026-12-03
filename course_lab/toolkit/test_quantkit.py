"""Tests for quantkit (lessons E2.4 and E2.6): examples, invariants, and a Strategy Zero reproduction.

Run:  uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with pytest --with hypothesis \
          python -m pytest course_lab/toolkit -q
Slower, wider search for new bugs:  HYPOTHESIS_PROFILE=explore  (same command).
If you copied these two files out of course_lab/, set COURSE_LAB=/path/to/course_lab to keep the
reproduction tests; without it they are skipped (and say so).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import quantkit as qk

pytestmark = pytest.mark.filterwarnings("error")        # a warning is a failed test (lesson E1.5)

settings.register_profile("course", max_examples=200, deadline=None, derandomize=True, database=None)
settings.register_profile("explore", max_examples=3000, deadline=None, database=None)
settings.load_profile(os.getenv("HYPOTHESIS_PROFILE", "course"))

COURSE_LAB = Path(os.getenv("COURSE_LAB", Path(__file__).resolve().parents[1]))


def _import_gtm():
    if not (COURSE_LAB / "gtm.py").exists():
        return None, None
    if str(COURSE_LAB) not in sys.path:
        sys.path.insert(0, str(COURSE_LAB))
    import gtm
    import strategies
    return gtm, strategies


gtm, strategies = _import_gtm()
needs_lab = pytest.mark.skipif(gtm is None, reason="course_lab not found: set COURSE_LAB=/path/to/course_lab")

# ---------------------------------------------------------------------------
# Generators: realistic daily returns, rounded to 0.0001 bp so floats stay sane
# ---------------------------------------------------------------------------
daily_return = st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6))
returns = st.lists(daily_return, min_size=1, max_size=300)
returns2 = st.lists(daily_return, min_size=2, max_size=300)
close = lambda a, b, rel=1e-9: math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)    # noqa: E731


def slow_longest_underwater(r):
    """Obviously-correct loop. The oracle for the fast, vectorised version."""
    wealth = peak = 1.0
    run = best = 0
    for x in r:
        wealth *= 1.0 + x
        peak = max(peak, wealth)
        run = run + 1 if wealth < peak else 0
        best = max(best, run)
    return best


# ===========================================================================
# 1. Known answers: worked by hand, no clever generators
# ===========================================================================
def test_wealth_known_answer():
    assert qk.wealth_index([0.10, -0.10]).tolist() == pytest.approx([1.10, 0.99])


def test_drawdown_known_answer():
    dd = qk.drawdown_series([0.10, -0.20, 0.05])         # wealth 1.10, 0.88, 0.924 -> peak 1.10
    assert dd.tolist() == pytest.approx([0.0, -0.20, -0.16])
    assert qk.max_drawdown([0.10, -0.20, 0.05]) == pytest.approx(-0.20)


def test_sharpe_hand_calculation():
    r = [0.01, -0.02, 0.03, 0.00]
    mean = sum(r) / len(r)
    sd = math.sqrt(sum((x - mean) ** 2 for x in r) / (len(r) - 1))      # ddof=1, written out by hand
    assert qk.sharpe(r) == pytest.approx(mean / sd * math.sqrt(252))


def test_cagr_of_a_steady_year():
    assert qk.cagr([0.001] * 252) == pytest.approx(1.001 ** 252 - 1)


def test_order_changes_drawdown_but_not_wealth():
    a, b = [-0.5, 1.0, -0.5], [1.0, -0.5, -0.5]          # same three returns, different order
    assert qk.wealth_index(a)[-1] == pytest.approx(qk.wealth_index(b)[-1])
    assert qk.max_drawdown(a) == pytest.approx(-0.50)
    assert qk.max_drawdown(b) == pytest.approx(-0.75)


def test_opening_loss_counts_as_drawdown():
    """The peak is your starting capital. A -10% first day is a -10% drawdown."""
    assert qk.max_drawdown([-0.10, 0.0, 0.0]) == pytest.approx(-0.10)
    assert qk.longest_underwater_days([-0.10, 0.0, 0.0]) == 3


@pytest.mark.parametrize("bad", [[], [0.01, float("nan")], [0.01, float("inf")], [0.01, -1.5], [[0.01, 0.02]]])
def test_bad_input_raises_instead_of_guessing(bad):
    with pytest.raises(ValueError):
        qk.wealth_index(bad)


def test_missing_price_raises_unless_you_choose_to_carry_forward():
    prices = [100, 101, float("nan"), 103, 104]
    with pytest.raises(ValueError, match="missing"):
        qk.returns_from_prices(prices)
    r = qk.returns_from_prices(prices, gaps="ffill")
    assert r.tolist() == pytest.approx([0.01, 0.0, 103 / 101 - 1, 104 / 103 - 1])
    assert qk.wealth_index(r)[-1] == pytest.approx(1.04)       # nothing vanished into the gap


def test_pandas_in_pandas_out():
    s = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2030-01-01", periods=3))
    assert isinstance(qk.wealth_index(s), pd.Series)
    assert qk.drawdown_series(s).index.equals(s.index)


# ===========================================================================
# 2. Invariants: laws that must hold for ANY returns. Hypothesis hunts for counterexamples.
# ===========================================================================
@given(returns)
def test_drawdown_is_never_positive_and_never_below_minus_100pct(r):
    dd = qk.drawdown_series(r)
    assert (dd <= 0).all() and (dd >= -1).all()
    assert len(dd) == len(r)


@given(st.integers(2, 400))
def test_zero_returns_mean_nothing_happened(n):
    z = [0.0] * n
    assert (qk.wealth_index(z) == 1.0).all()
    assert qk.max_drawdown(z) == 0.0 and qk.longest_underwater_days(z) == 0
    assert qk.cagr(z) == 0.0 and qk.annualized_vol(z) == 0.0
    assert math.isnan(qk.sharpe(z))                                 # no variation, no Sharpe


@given(returns2, st.floats(0.1, 4.9))
def test_sharpe_does_not_care_about_leverage(r, k):
    assume(max(r) != min(r))
    assert close(qk.sharpe([k * x for x in r]), qk.sharpe(r), rel=1e-6)


@given(st.integers(2, 60), daily_return)
def test_constant_returns_have_no_sharpe(n, c):
    """Found by Hypothesis: np.std([0.1]*3, ddof=1) is 1.7e-17, not 0, so Sharpe = 9e16."""
    assert math.isnan(qk.sharpe([c] * n))


@given(st.lists(st.floats(0, 0.2).map(lambda v: round(v, 6)), min_size=1, max_size=300))
def test_a_series_that_never_falls_has_no_drawdown(r):
    assert qk.max_drawdown(r) == 0.0
    assert qk.longest_underwater_days(r) == 0


@given(st.lists(st.floats(-0.2, 0).map(lambda v: round(v, 6)), min_size=1, max_size=300))
def test_a_series_that_only_falls_is_underwater_by_exactly_its_loss(r):
    """The peak is the starting $1, so drawdown == wealth - 1 at every step."""
    assert qk.drawdown_series(r).tolist() == pytest.approx((qk.wealth_index(r) - 1).tolist())


@given(returns, returns)
def test_concatenation_compounds(a, b):
    whole = qk.wealth_index(a + b)
    assert whole[: len(a)].tolist() == qk.wealth_index(a).tolist()          # the past never changes
    assert close(whole[-1], qk.wealth_index(a)[-1] * qk.wealth_index(b)[-1])


@given(returns, returns)
def test_gluing_series_together_can_only_deepen_the_worst_drawdown(a, b):
    assert qk.max_drawdown(a + b) <= min(qk.max_drawdown(a), qk.max_drawdown(b)) + 1e-12


@given(st.data(), returns)
def test_shuffling_keeps_final_wealth(data, r):
    shuffled = data.draw(st.permutations(r))
    assert close(qk.wealth_index(shuffled)[-1], qk.wealth_index(r)[-1])


@given(returns)
def test_fast_longest_underwater_matches_the_slow_loop(r):
    assert qk.longest_underwater_days(r) == slow_longest_underwater(r)


@given(returns)
def test_no_drawdown_means_no_time_underwater(r):
    assert (qk.max_drawdown(r) == 0.0) == (qk.longest_underwater_days(r) == 0)


@given(st.lists(st.floats(1.0, 1000.0), min_size=2, max_size=300))
def test_returns_compound_back_to_the_price_ratio(prices):
    assert close(qk.wealth_index(qk.returns_from_prices(prices))[-1], prices[-1] / prices[0])


@given(st.floats(1.0, 1000.0), st.lists(st.one_of(st.floats(1.0, 1000.0), st.just(float("nan"))), min_size=1, max_size=100))
def test_a_gap_in_prices_never_deletes_a_return(first, rest):
    prices = [first] + rest
    last_valid = [p for p in prices if not math.isnan(p)][-1]
    r = qk.returns_from_prices(prices, gaps="ffill")
    assert close(qk.wealth_index(r)[-1], last_valid / first)


@given(returns)
def test_cagr_is_the_geometric_rate_and_never_beats_compounding_the_average(r):
    final, n = qk.wealth_index(r)[-1], len(r)
    assert close(1 + qk.cagr(r), final ** (252 / n)) or final == 0                  # identity
    assert 1 + qk.cagr(r) <= (1 + sum(r) / n) ** 252 * (1 + 1e-9)                   # volatility drag


@given(returns2, st.sampled_from([12, 52, 252, 365]))
def test_annualisation_is_explicit_and_square_root_of_time(r, k):
    assert close(qk.annualized_vol(r, k), qk.annualized_vol(r, 252) * math.sqrt(k / 252))
    assume(max(r) != min(r))
    assert close(qk.sharpe(r, k), qk.sharpe(r, 252) * math.sqrt(k / 252))


@given(returns2, st.integers(0, 5))
def test_start_means_drop_the_warmup(r, k):
    assume(len(r) - k >= 2 and max(r[k:]) != min(r[k:]))        # NaN Sharpe never equals itself
    assert qk.tear_sheet(r, start=k) == qk.tear_sheet(r[k:])


# ===========================================================================
# 3. Differential test: the course's own gtm.stats() is a second opinion
# ===========================================================================
@needs_lab
@given(returns2)
def test_agrees_with_gtm_stats(r):
    assume(max(r) != min(r))
    mine, ref = qk.tear_sheet(r), gtm.stats(np.array(r))
    for key in ("sharpe", "cagr_pct", "vol_pct", "final_wealth"):
        assert mine[key] == ref[key], key
    # gtm.stats starts its peak at day-one wealth. Prepending a flat day makes that $1, our convention.
    ref_flat = gtm.stats(np.array([0.0] + list(r)))
    for key in ("max_dd_pct", "longest_underwater_days"):
        assert mine[key] == ref_flat[key], key


# ===========================================================================
# 4. The moment of truth: regenerate the Ground-Truth Market and reproduce Strategy Zero
# ===========================================================================
STAGES = ["A_as_built_by_AI", "B_fix_lookahead_T+1", "C_fix_survivorship_PIT", "D_add_costs",
          "baseline_market_buy_hold", "baseline_equal_weight_PIT_net"]


@pytest.fixture(scope="module")
def strategy_zero():
    g = gtm.generate()                                                       # seed 3, 500 slots, 13 years
    pit = (g.sid >= 0) & (g.age >= 1)
    surv = g.survivors_mask() & (g.age >= 1)
    w_surv, w_pit = strategies.breakout(g, 20, 10, surv), strategies.breakout(g, 20, 10, pit)
    c = gtm.pnl_from_weights(g, w_pit, "t+1_open")
    return {
        "A_as_built_by_AI": gtm.pnl_from_weights(g, w_surv, "same_bar")["gross"],
        "B_fix_lookahead_T+1": gtm.pnl_from_weights(g, w_surv, "t+1_open")["gross"],
        "C_fix_survivorship_PIT": c["gross"],
        "D_add_costs": c["net"],
        "baseline_market_buy_hold": g.mkt,
        "baseline_equal_weight_PIT_net": gtm.pnl_from_weights(g, strategies.equal_weight_hold(g, pit), "t+1_open")["net"],
    }


@pytest.fixture(scope="module")
def published():
    import json
    return json.loads((COURSE_LAB / "outputs" / "L1" / "strategy_zero.json").read_text())["stages"]


@needs_lab
def test_reproduces_strategy_zero_as_built(strategy_zero):
    ts = qk.tear_sheet(strategy_zero["A_as_built_by_AI"], start=252)       # start=252: Y00 is warm-up
    assert (ts["sharpe"], ts["cagr_pct"], ts["max_dd_pct"]) == (2.47, 56.8, -19.5)
    assert (ts["vol_pct"], ts["longest_underwater_days"], ts["final_wealth"]) == (19.0, 159, 221.427)


@needs_lab
@pytest.mark.parametrize("stage", STAGES)
def test_every_published_stage_matches_strategy_zero_json(strategy_zero, published, stage):
    assert qk.tear_sheet(strategy_zero[stage], start=252) == published[stage]


@needs_lab
def test_gtm_peak_convention_makes_no_difference_to_strategy_zero(strategy_zero):
    x = strategy_zero["A_as_built_by_AI"][252:]
    assert qk.max_drawdown(x) * 100 == pytest.approx(gtm.stats(x)["max_dd_pct"], abs=0.05)
