"""A2.1 experiment: the runaway-algo replay (Knight-style) and which pre-trade check stops it, how fast.

Run (numpy + pandas only, about 30 s):
    python3 course_lab/experiments/a2_1_runaway.py

SIMULATED and illustrative. The replay is INSPIRED BY the facts in R5 F001-F006 (one of eight servers runs retired code; about 100 shares per
execution; the firm handled a few hundred parent orders); it is NOT a reconstruction of the firm's code. See course_lab/riskdesk/replay.py.
The day: a normal rebalance of the desk's momentum book (the desk's LiveBook), scaled to US$5m of NAV so a child order is about 100 shares.
~108 parent orders, 5 child slices each, spread over 8 servers. Server 4 runs the retired build, which never counts fills against the parent.
Limits are NOT tuned to the runaway: each is 2x the largest thing the healthy day does (calibrate_limits).

Outputs (course_lab/outputs/L3/a2/):
  runaway_summary.json   configuration, calibrated limits, every scenario's metrics, the kill drill, the [MATH] scale checks
  runaway_controls.csv   one row per scenario: first refusal, seconds to stop, leak in shares / x NAV / x gross, collateral refusals
  runaway_timeline.csv   seconds x scenario: cumulative unintended notional in multiples of NAV (the chart in lesson A2.1)
  kill_drill_log.csv     the monthly kill-switch drill: software result and minutes to flat, normal book vs the book a runaway leaves behind
"""
import dataclasses

import pandas as pd

import a2_common as C
from riskdesk.replay import ReplayConfig, calibrate_limits, kill_drill, run_replay
from riskdesk.world import get_world

LAYERS = {"size", "rate_node", "notional", "position", "participation", "duplicate", "intent", "heartbeat", "quarantine"}


def main():
    w = get_world()
    cfg = ReplayConfig()
    lim = calibrate_limits(w, cfg)
    h = dataclasses.replace(cfg, bug=False, deploy_ok=True)
    four = dataclasses.replace(cfg, bad_servers=(0, 2, 4, 6))
    S = [
        ("healthy_no_gate", h, set()),
        ("1_no_controls", cfg, set()),
        ("2_broker_margin_only", dataclasses.replace(cfg, broker_max_gross=2.5), set()),
        ("3_max_order_size", cfg, {"size"}),
        ("4_message_rate_global", cfg, {"rate"}),
        ("5_message_rate_per_server", cfg, {"rate_node"}),
        ("6_notional_per_minute", cfg, {"notional"}),
        ("6b_notional_per_minute_130s", dataclasses.replace(cfg, horizon_s=130.0), {"notional"}),
        ("7_position_limits", cfg, {"position"}),
        ("7b_position_limits_4_bad_servers", four, {"position"}),
        ("7c_participation_cap_calibrated", cfg, {"participation"}),
        ("8_duplicate_detection", cfg, {"duplicate"}),
        ("8b_duplicate_vs_jitter", dataclasses.replace(cfg, jitter=True), {"duplicate"}),
        ("9_sent_vs_intended", cfg, {"intent"}),
        ("9b_sent_vs_intended_vs_jitter", dataclasses.replace(cfg, jitter=True), {"intent"}),
        ("10_heartbeat_kill_only", cfg, {"heartbeat"}),
        ("11_build_parity_only", cfg, {"parity"}),
        ("12_layered_without_parity", cfg, set(LAYERS)),
        ("13_layered_with_parity", cfg, LAYERS | {"parity"}),
        ("14_layered_vs_jitter", dataclasses.replace(cfg, jitter=True), set(LAYERS)),
        ("15_healthy_day_layered", h, LAYERS | {"parity"}),
    ]
    results = {}
    for label, c, ctr in S:
        results[label] = run_replay(w, c, ctr, lim, label)
        r = results[label]
        print(f"{label:36s} excess {r['excess_notional_x_nav']:8.4f}xNAV  first refusal {str(r['seconds_to_first_refusal']):>5}s  stop {str(r['seconds_to_stop']):>6}  "
              f"leaking_at_end {str(r['still_leaking_at_horizon']):5s}  legit refused {r['legit_refused']:>3} (healthy servers {r['legit_refused_on_healthy_servers']})")
    base = results["1_no_controls"]
    # [MATH] scale checks against the SEC facts (F001): 397m shares / 4m executions
    scale = {"F001_shares_per_execution_upper_bound": round(397e6 / 4e6, 1), "replay_child_qty_median": base["median_child_qty"],
             "replay_parents": base["parents"], "replay_bad_parents": base["bad_parents"]}
    # kill drill: the normal book vs the book a runaway leaves behind
    healthy = results["healthy_no_gate"]
    drill_normal = kill_drill(w, cfg, healthy["_broker_end_pos"], healthy["_day"])
    drill_runaway = kill_drill(w, cfg, base["_broker_end_pos"], base["_day"])
    rows = [dict(book="normal book after a healthy rebalance", **drill_normal), dict(book="book after the runaway (no controls)", **drill_runaway)]
    save_csv_rows = pd.DataFrame(rows)
    C.save_csv("kill_drill_log", save_csv_rows)
    flat_days = max(abs(q) / (0.10 * base["_adv"][s]) for s, q in base["_excess_pos"].items() if q)
    cols = ["label", "controls", "attempts", "approved", "refused", "legit_refused", "legit_refused_on_healthy_servers", "excess_orders_approved",
            "excess_shares", "excess_notional_x_nav", "excess_gross_x_nav", "names_with_excess", "seconds_to_first_refusal", "seconds_to_stop",
            "still_leaking_at_horizon", "modelled_loss_pct_nav", "kill_engaged_s"]
    tab = pd.DataFrame([{k: (",".join(v[k]) if k == "controls" else v[k]) for k in cols} for v in results.values()])
    C.save_csv("runaway_controls", tab)
    t60 = {k: v["timeline"] for k, v in results.items() if k in
           ("1_no_controls", "2_broker_margin_only", "6_notional_per_minute", "7_position_limits", "10_heartbeat_kill_only", "9_sent_vs_intended", "12_layered_without_parity")}
    tl = pd.DataFrame({"t_s": [r["t_s"] for r in t60["1_no_controls"]]})
    for k, rows_ in t60.items():
        tl[k] = [r["excess_notional_x_nav"] for r in rows_]
    C.save_csv("runaway_timeline", tl)
    summary = {
        "label": "SIMULATED; inspired by R5 F001-F006, not a reconstruction",
        "config": dataclasses.asdict(cfg), "limits_rule": "each limit = 2.0 x the largest value the healthy day produces; gross cap 2.5 x NAV (the desk's max_gross)",
        "limits": lim, "scale_checks": scale,
        "no_controls_flatten_days_at_10pct_of_adv_max_name": round(flat_days, 1),
        "no_controls_max_excess_pct_of_adv": base["max_excess_pct_of_adv"],
        "no_controls_share_excess_shares_in_names_beyond_10pct_adv": base["share_excess_shares_in_names_beyond_10pct_adv"],
        "kill_drill": {"normal_book": drill_normal, "after_runaway": drill_runaway},
        "scenarios": {k: C.clean({kk: vv for kk, vv in v.items() if kk != "timeline"}) for k, v in results.items()},
    }
    C.save_json("runaway_summary", summary)
    print("\nlimits:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in lim.items() if k not in ("healthy",)})
    print("healthy day:", lim["healthy"])
    print("flatten the runaway book at 10% of ADV, slowest name:", round(flat_days, 1), "trading days")
    print("kill drill normal:", drill_normal)
    print("kill drill after runaway:", drill_runaway)


if __name__ == "__main__":
    main()
