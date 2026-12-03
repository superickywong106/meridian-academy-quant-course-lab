"""Parity tests: the harness must reproduce Course 1's published numbers EXACTLY, not approximately.

Targets are the golden files in course_lab/outputs/L1/ (strategy_zero.json, real_edge_momentum.json, cost_sensitivity.json).
If an AI refactor "improves" any function in the pipeline, one of these goes red. Do not edit the targets; fix the code.
"""
import dataclasses
import json
import os

import numpy as np
import pytest

import strategies as legacy
from factory import FactoryConfig, evaluate, legacy_strategy, momentum_120_5, reversal_5d, strategy_zero
from factory import parts

L1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "L1")


def golden(name):
    with open(os.path.join(L1, name)) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def zero():
    return golden("strategy_zero.json")


def run(strategy, panel, **kw):
    return evaluate(strategy, FactoryConfig(**{"cost_mult": 1.0, **kw}), data=panel)


def test_strategy_zero_lie_ledger_stage_by_stage(panel, zero):
    stages = zero["stages"]
    a = run(strategy_zero(), panel, universe="survivors", execution="same_bar", allow_bug=True, lags=(), cost_sweep=())
    b = run(strategy_zero(), panel, universe="survivors", lags=(), cost_sweep=())
    c = run(strategy_zero(), panel)
    assert a.gross == stages["A_as_built_by_AI"]          # Sharpe 2.47, the lie
    assert b.gross == stages["B_fix_lookahead_T+1"]       # 0.60: lie #1 removed
    assert c.gross == stages["C_fix_survivorship_PIT"]    # 0.46: lie #2 removed
    assert c.net == stages["D_add_costs"]                 # 0.01: lie #3 removed
    assert c.market == stages["baseline_market_buy_hold"]  # 0.50
    assert [a.gross["sharpe"], b.gross["sharpe"], c.gross["sharpe"], c.net["sharpe"]] == [2.47, 0.60, 0.46, 0.01]
    assert c.turnover_x == zero["annual_turnover_x"] and c.cost_drag_pct == zero["annual_cost_drag_pct"]


def test_momentum_book_gross_and_net(panel):
    ref = golden("real_edge_momentum.json")
    ts = run(momentum_120_5(), panel)
    assert ts.gross == ref["gross"] and ts.net == ref["net"]          # 1.32 gross, 0.54 net
    assert ts.turnover_x == ref["annual_turnover_x"]


def test_reversal_sibling_matches_cost_sensitivity(panel):
    ref = golden("cost_sensitivity.json")["rows"]["reversal_5d_daily"]
    ts = run(reversal_5d(), panel)
    assert ts.gross["sharpe"] == ref["0x"]["sharpe"] and ts.net["sharpe"] == ref["1x"]["sharpe"]     # 0.66 and -8.37
    assert ts.gross["cagr_pct"] == ref["0x"]["cagr_pct"] and ts.net["cagr_pct"] == ref["1x"]["cagr_pct"]
    assert ts.turnover_x == ref["annual_turnover_x"]


def test_cost_sweep_matches_cost_sensitivity_for_all_three(panel):
    ref = golden("cost_sensitivity.json")["rows"]
    for strat, key in ((strategy_zero(), "strategy_zero_breakout"), (momentum_120_5(), "momentum_120_5_weekly"), (reversal_5d(), "reversal_5d_daily")):
        ts = run(strat, panel)
        assert ts.cost_net_sharpe == {f"{m}x": ref[key][f"{m}x"]["sharpe"] for m in range(4)}, key


# ---- weights-level parity: the migration is exact, not just close ----------------------------
def test_contract_pieces_rebuild_the_legacy_weights_exactly(panel):
    g = panel.g
    pit = panel.pit
    cfg = FactoryConfig(cost_mult=1.0)
    for strat, old in ((strategy_zero(), legacy.breakout(g, 20, 10, pit)),
                       (momentum_120_5(), legacy.decile_long_short(*_mom_args(panel)))):
        from factory import Context
        ctx = Context(panel, cfg, cfg.rng())
        feats = {f.name: f.compute(panel) for f in strat.features}
        new = strat.portfolio.weights(ctx, strat.signal.score(ctx, feats))
        assert np.array_equal(new, old), strat.name        # max |diff| == 0.0, far inside the 1e-9 migration rule


def _mom_args(panel):
    g = panel.g
    elig = panel.pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    return np.where(elig, skip / past - 1, np.nan), elig, 0.1, 5


def test_legacy_adapter_is_step_one_of_the_migration(panel):
    wrapped = legacy_strategy("zero_legacy", lambda g, uni: legacy.breakout(g, 20, 10, uni), gross_cap=1.0)
    a, b = run(wrapped, panel), run(strategy_zero(), panel)
    assert a.gross == b.gross and a.net == b.net


def test_an_off_by_one_refactor_breaks_parity(panel, zero):
    """The canary: a tidy-up of the hold loop that runs 9 days instead of 10. Parity must notice.
    (Changing `>=` to `>` in the breakout test would NOT: exact ties never happen in float prices. An equivalent mutant.)"""
    sloppy = dataclasses.replace(strategy_zero(), portfolio=parts.HoldEqualWeight(9))
    ts = run(sloppy, panel)
    assert ts.gross != zero["stages"]["C_fix_survivorship_PIT"] and ts.net != zero["stages"]["D_add_costs"]
