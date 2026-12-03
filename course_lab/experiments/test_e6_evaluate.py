"""Tests for the E6.6 lab evaluation function (course_lab/experiments/e6_evaluate.py).

    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with pytest \
        python -m pytest course_lab/experiments/test_e6_evaluate.py -q

Three kinds of test, as in lesson E2.4: golden numbers (the Lie Ledger and the momentum book must come out exactly), guard rails (the function
refuses to run without a trial count and refuses the same-bar bug unless asked), and canaries (the harness must catch the planted look-ahead).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_evaluate as ev  # noqa: E402
from e6_common import setup  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def g():
    return setup()[0]


def run(g, name, fn, tmp_path, **kw):
    kw.setdefault("n_tried", 1)
    return ev.evaluate(name, fn, g, trial_log=str(tmp_path / "trials.jsonl"), **kw)


# ---------- golden numbers ----------
def test_lie_ledger_reproduces_2_47_0_60_0_46_0_01(g, tmp_path):
    a = run(g, "A", ev.strategy_zero_survivors, tmp_path, execution="same_bar", allow_bug=True, check_truncation=False)
    b = run(g, "B", ev.strategy_zero_survivors, tmp_path, check_truncation=False)
    c = run(g, "C", ev.strategy_zero, tmp_path, check_truncation=False)
    assert (a["gross"]["sharpe"], b["gross"]["sharpe"], c["gross"]["sharpe"], c["net"]["sharpe"]) == (2.47, 0.60, 0.46, 0.01)


def test_momentum_book_gross_1_32_net_0_54(g, tmp_path):
    r = run(g, "momentum", ev.momentum_120_5, tmp_path, check_truncation=False)
    assert (r["gross"]["sharpe"], r["net"]["sharpe"]) == (1.32, 0.54)


# ---------- guard rails ----------
@pytest.mark.parametrize("bad", [None, 0, -3, 2.5, True, "1"])
def test_refuses_to_run_without_a_real_trial_count(g, tmp_path, bad):
    with pytest.raises(ValueError, match="n_tried"):
        run(g, "x", ev.strategy_zero, tmp_path, n_tried=bad, check_truncation=False)


def test_refuses_same_bar_unless_the_bug_is_asked_for(g, tmp_path):
    with pytest.raises(ValueError, match="look-ahead bug"):
        run(g, "x", ev.strategy_zero, tmp_path, execution="same_bar", check_truncation=False)


def test_a_claimed_n_below_the_logged_runs_is_flagged(g, tmp_path):
    first = run(g, "v1", ev.strategy_zero, tmp_path, n_tried=3, family="fam", check_truncation=False)
    second = run(g, "v2", ev.strategy_zero, tmp_path, n_tried=1, family="fam", check_truncation=False)
    assert "N_BELOW_LOGGED_RUNS" not in first["flags"]
    assert "N_BELOW_LOGGED_RUNS" in second["flags"] and second["logged_runs_of_this_family"] == 2


# ---------- canaries: the harness must catch what it was built to catch ----------
@pytest.mark.parametrize("fn", [ev.trend_ma200, ev.momentum_120_5, ev.strategy_zero])
def test_truncation_passes_on_honest_strategies(g, tmp_path, fn):
    assert run(g, fn.__name__, fn, tmp_path)["truncation"]["passed"]


def test_truncation_catches_the_survivors_only_universe(g, tmp_path):
    r = run(g, "survivors", ev.strategy_zero_survivors, tmp_path)       # the universe knows who is still listed on the LAST day
    assert not r["truncation"]["passed"] and "TRUNCATION_FAIL" in r["flags"]


def test_truncation_catches_a_centred_moving_average_even_when_the_result_looks_awful(g, tmp_path):
    r = run(g, "centred", ev.trend_centred_bug, tmp_path)
    assert "TRUNCATION_FAIL" in r["flags"]


def test_same_bar_canary_scores_far_above_the_honest_fill(g, tmp_path):
    bug = run(g, "bug", ev.strategy_zero_survivors, tmp_path, execution="same_bar", allow_bug=True, check_truncation=False)
    honest = run(g, "ok", ev.strategy_zero_survivors, tmp_path, check_truncation=False)
    assert bug["gross"]["sharpe"] - honest["gross"]["sharpe"] > 1.0 and "NOT_HONEST_EXECUTION" in bug["flags"]


def test_truncate_cuts_every_array_and_the_event_ledger(g):
    cut = ev.truncate(g, 500)
    assert cut.r.shape[0] == cut.sid.shape[0] == cut.mkt.shape[0] == len(cut.dates) == 501
    assert cut.events.day.max() <= 500
    assert np.array_equal(cut.r[:501], g.r[:501], equal_nan=True)


def test_more_cost_never_helps(g, tmp_path):
    cs = run(g, "mom", ev.momentum_120_5, tmp_path, check_truncation=False)["cost_sensitivity_net_sharpe"]
    assert cs["0x"] > cs["1x"] > cs["2x"] > cs["3x"]
