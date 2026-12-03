"""A2.1: the runaway replay. The numbers asserted here are the ones the lesson shows."""
import dataclasses

import pytest

from riskdesk.replay import ReplayConfig, calibrate_limits, kill_drill, run_replay

LAYERS = {"size", "rate_node", "notional", "position", "participation", "duplicate", "intent", "heartbeat", "quarantine"}


@pytest.fixture(scope="module")
def cfg():
    return ReplayConfig()


@pytest.fixture(scope="module")
def lim(world, cfg):
    return calibrate_limits(world, cfg)


@pytest.fixture(scope="module")
def none(world, cfg, lim):
    return run_replay(world, cfg, set(), lim, "none")


def test_without_controls_the_leak_is_many_times_nav_and_still_running(none):
    assert none["excess_notional_x_nav"] > 10 and none["still_leaking_at_horizon"] and none["approved"] == none["attempts"]
    assert none["bad_parents"] == 14 and none["parents"] == 108


def test_the_replay_is_deterministic(world, cfg, lim, none):
    again = run_replay(world, cfg, set(), lim, "none")
    assert {k: v for k, v in again.items() if not k.startswith("_")} == {k: v for k, v in none.items() if not k.startswith("_")}


def test_child_orders_look_like_the_sec_average(none):
    assert 90 <= none["median_child_qty"] <= 110                       # F001: 397m shares / 4m executions is about 99 shares each


def test_max_order_size_is_blind_to_many_small_orders(world, cfg, lim, none):
    r = run_replay(world, cfg, {"size"}, lim)
    assert r["excess_shares"] == none["excess_shares"] and r["refused"] == 0


def test_sent_vs_intended_stops_the_leak_at_the_first_excess_order_even_under_jitter(world, cfg, lim):
    for jitter in (False, True):
        r = run_replay(world, dataclasses.replace(cfg, jitter=jitter), {"intent"}, lim)
        assert r["excess_shares"] == 0 and r["seconds_to_first_refusal"] == 0.0 and r["legit_refused"] == 0


def test_duplicate_detection_is_defeated_by_a_varying_quantity(world, cfg, lim):
    plain = run_replay(world, cfg, {"duplicate"}, lim)
    jittered = run_replay(world, dataclasses.replace(cfg, jitter=True), {"duplicate"}, lim)
    assert plain["excess_notional_x_nav"] < 0.1 and jittered["excess_notional_x_nav"] > 10


def test_notional_per_minute_bounds_the_speed_but_does_not_stop_it(world, cfg, lim):
    r = run_replay(world, dataclasses.replace(cfg, horizon_s=130.0), {"notional"}, lim)
    assert r["still_leaking_at_horizon"] and r["excess_notional_x_nav"] > 2


def test_build_parity_refuses_the_stale_server_at_its_first_order(world, cfg, lim):
    r = run_replay(world, cfg, {"parity"}, lim)
    assert r["excess_shares"] == 0 and r["seconds_to_first_refusal"] == 0.0 and r["legit_refused_on_healthy_servers"] == 0


def test_layered_stack_confines_the_damage_to_the_bad_server(world, cfg, lim):
    r = run_replay(world, cfg, LAYERS | {"parity"}, lim)
    assert r["excess_shares"] == 0 and r["legit_refused_on_healthy_servers"] == 0 and "srv4" in r["quarantined_nodes"] or r["refusal_codes"].get("BUILD_MISMATCH")


def test_a_healthy_day_through_every_layer_has_zero_false_refusals(world, cfg, lim):
    r = run_replay(world, dataclasses.replace(cfg, bug=False, deploy_ok=True), LAYERS | {"parity"}, lim)
    assert r["refused"] == 0 and r["attempts"] == 539


def test_kill_drill_lets_every_reducing_order_through_and_refuses_every_add(world, cfg, lim):
    h = run_replay(world, dataclasses.replace(cfg, bug=False, deploy_ok=True), set(), lim)
    d = kill_drill(world, cfg, h["_broker_end_pos"], h["_day"])
    assert d["reduce_orders_refused"] == 0 and d["add_orders_leaked"] == 0 and d["positions"] > 90
    assert d["minutes_to_flat_max"] > d["minutes_to_flat_p95"] > d["minutes_to_flat_p50"]       # the slowest name sets the time to flat
