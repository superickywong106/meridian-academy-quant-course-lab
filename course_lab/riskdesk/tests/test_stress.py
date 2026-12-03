"""A2.3: one mechanism for historical and hypothetical stress."""
import numpy as np
import pytest

from riskdesk.stress import Scenario, StressEngine, build_exposures, crowd_pnl, factor_pnl, measure_window, trailing_beta

T_NOW = 3255


@pytest.fixture(scope="module")
def ex(world):
    return build_exposures(world, T_NOW, world.mom_book()[T_NOW])


def test_betas_centre_on_one_in_the_ground_truth_market(world):
    b = trailing_beta(world.g, T_NOW)
    assert 0.8 < np.median(b) < 1.2


def test_factor_pnl_is_linear_in_the_shock(ex):
    a = factor_pnl(ex, -0.05, {}, 0.0)["total"]
    b = factor_pnl(ex, -0.10, {}, 0.0)["total"]
    assert b == pytest.approx(2 * a)
    assert factor_pnl(ex, 0.0, {}, 0.0)["total"] == 0.0


def test_a_dollar_neutral_book_has_little_market_exposure_and_the_sleeve_book_has_a_lot(world):
    tb = world.three_sleeve()
    e1 = build_exposures(world, T_NOW, world.mom_book()[T_NOW])
    e2 = build_exposures(world, T_NOW, tb["book"][T_NOW])
    assert abs(factor_pnl(e1, -0.10, {}, 0)["total"]) < 0.3 * abs(factor_pnl(e2, -0.10, {}, 0)["total"])


def test_historical_replay_measures_a_negative_market_shock_in_the_crash_window(world):
    m = measure_window(world, 1335, 1380)
    assert m["market_window_return"] < -0.08 and m["M"] < -0.05 and 0 < m["r2"] < 1


def test_crowd_unwind_grows_with_crowd_size_and_with_the_share_sold(ex):
    small = crowd_pnl(ex, 5e7, 0.5e9, 0.10)["pnl"]
    big = crowd_pnl(ex, 5e7, 10e9, 0.10)["pnl"]
    more = crowd_pnl(ex, 5e7, 10e9, 0.20)["pnl"]
    assert 0 > small > big > more
    assert crowd_pnl(ex, 5e7, 10e9, 0.0)["pnl"] == 0.0
    assert crowd_pnl(ex, 5e7, 10e9, 0.10)["share_gross_beyond_10pct_adv"] > crowd_pnl(ex, 5e7, 0.5e9, 0.10)["share_gross_beyond_10pct_adv"]


def test_margin_multiple_creates_forced_selling_before_any_price_move(world, ex):
    eng = StressEngine(world, 5e7)
    calm = eng.run(ex, Scenario("none", "hypothetical"))
    call = eng.run(ex, Scenario("margin", "hypothetical", margin_mult=1.5))
    assert calm["forced_sale_x_nav"] == 0 and call["forced_sale_x_nav"] > 0 and call["pnl_pct"] == 0
    assert "margin would force" in eng.action(call)


def test_liquidity_legs_cost_money_even_when_prices_do_not_move(world, ex):
    eng = StressEngine(world, 5e7)
    base = eng.run(ex, Scenario("base", "hypothetical"))
    thin = eng.run(ex, Scenario("thin", "hypothetical", spread_mult=2.0, adv_mult=0.5))
    assert thin["pnl_pct"] == 0 and thin["exit_cost_pct_nav"] > base["exit_cost_pct_nav"]


def test_a_stress_number_names_an_action(world, ex):
    eng = StressEngine(world, 5e7, stress_limit=0.01)
    r = eng.run(ex, Scenario("big gap", "hypothetical", M=-0.5, F=-0.05))
    assert "cut gross by" in eng.action(r)
