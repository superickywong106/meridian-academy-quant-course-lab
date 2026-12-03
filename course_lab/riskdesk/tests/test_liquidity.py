"""A2.4: exit time, position caps, and the deleveraging spiral of R3 section 3.3, reproduced to the decimal."""
import numpy as np
import pytest

from riskdesk.liquidity import (days_to_exit, deleveraging_spiral, exit_cost, exit_table, impact_bps, implied_phi, loop_gain, position_cap, spiral_table)

R3 = {4.0: [-8.0, -9.3, -11.2, -14.0], 6.0: [-12.0, -15.6, -22.4, -40.3], 8.0: [-16.0, -23.2, -43.8, None]}


def test_spiral_reproduces_the_r3_table_exactly():
    for row in spiral_table():
        assert [row[f"phi_{p:.2f}"] for p in (0.0, 0.05, 0.10, 0.15)] == R3[row["leverage"]]


def test_spiral_rounds_to_converge_match_r3():
    assert [deleveraging_spiral(6.0, 0.02, p)["rounds"] for p in (0.0, 0.05, 0.10, 0.15)] == [1, 20, 39, 93]


def test_loop_gain_below_one_dies_out_and_above_one_wipes_out():
    assert loop_gain(6.0, 0.10) == pytest.approx(0.5)               # R3: "e.g. 0.50 at L = 6x, phi = 0.10"
    assert deleveraging_spiral(8.0, 0.02, 0.15)["wiped_out"] and not deleveraging_spiral(6.0, 0.02, 0.10)["wiped_out"]


def test_position_cap_matches_the_vendor_blog_example_in_r3():
    assert position_cap(25e6, 0.20, 5, 500e6) == pytest.approx(0.05)


def test_days_to_exit_formula():
    assert days_to_exit(np.array([-5e6]), np.array([25e6]), 0.20)[0] == pytest.approx(1.0)
    assert days_to_exit(np.array([5e6]), np.array([25e6]), 0.20, adv_mult=0.5)[0] == pytest.approx(2.0)


def test_halving_volume_and_participation_quadruples_every_exit_time():
    pos, adv = np.array([1e6, 4e6, 9e6]), np.array([50e6, 50e6, 50e6])
    calm = days_to_exit(pos, adv, 0.20)
    stressed = days_to_exit(pos, adv, 0.10, adv_mult=0.5)
    assert stressed / calm == pytest.approx(np.full(3, 4.0))


def test_exit_table_shares_rise_with_the_horizon_and_fall_in_stress():
    rng = np.random.default_rng(0)
    pos, adv = rng.uniform(1e5, 1e6, 60), rng.uniform(1e6, 5e7, 60)
    calm, stress = exit_table(pos, adv, 0.20), exit_table(pos, adv, 0.10, 0.5)
    assert calm["share_within_1d"] <= calm["share_within_5d"] <= calm["share_within_20d"]
    assert stress["share_within_1d"] <= calm["share_within_1d"]


def test_square_root_impact_quadruples_when_size_is_sixteen_times_bigger():
    assert impact_bps(0.5, 0.02, 0.16) / impact_bps(0.5, 0.02, 0.01) == pytest.approx(4.0)


def test_exit_cost_falls_with_time_and_rises_with_stress():
    rng = np.random.default_rng(1)
    pos, adv, sig, hs = rng.uniform(1e5, 1e6, 40), rng.uniform(1e7, 5e7, 40), np.full(40, 0.02), np.full(40, 8.0)
    fast, slow = exit_cost(pos, adv, sig, hs, 1)["cost_usd"], exit_cost(pos, adv, sig, hs, 10)["cost_usd"]
    assert slow < fast
    assert exit_cost(pos, adv, sig, hs, 5, spread_mult=2.0, adv_mult=0.5)["cost_usd"] > exit_cost(pos, adv, sig, hs, 5)["cost_usd"]


def test_implied_phi_is_the_price_move_per_share_of_gross_sold():
    assert implied_phi(0.0166, 0.10) == pytest.approx(0.166)
