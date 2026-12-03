"""A9.4 experiment: the incident clock. Controls buy seconds, people buy the rest. Where do the minutes go, and what does flatten-first change?

Run (numpy + pandas only; under 2 seconds, deterministic, seed 3):
    python3 course_lab/experiments/a9_4_incident_clock.py

Reads (never edits) the Module A1 and A2 outputs: chaos_matrix.csv (A1.6 faults), runaway_controls.csv / runaway_timeline.csv / kill_drill_log.csv (A2.1; a replay
INSPIRED BY R5 F001-F006, not a reconstruction of any firm's code) and stress_summary.json (the simulated market's calm-year daily volatility).

Part A  [ILLUSTRATIVE + SIM] total time to the first sell order = detection + decision, for three response protocols, 20,000 simulated incidents. The detection and
        decision distributions are TEACHING INPUTS (lognormal / exponential), NOT measurements of any firm. After the first sell order the market clock starts: the
        A2.1 kill drill measured minutes to flat for the book a runaway leaves behind (median 56.1, 95th percentile 5,288 at 10% of volume). So the human part of an
        incident is the decision latency; the market part is fixed by the book's liquidity.
Part B  [MATH] one-sigma P&L risk of holding an unintended exposure E (x NAV) for m minutes = E x sigma_day x sqrt(m / 390), with sigma_day = the simulated market's calm-year
        daily volatility (1.14%). Exposures E are the A2.1 leaks at the 60-second mark (e.g. 0.79 x NAV with position limits, 44.8 x NAV with no controls). The sqrt-time scaling
        is a stated assumption (390 trading minutes a day), not a measurement.
Part C  [SIM] the A1.6 chaos matrix: which faults the desk could NOT recover from without a person. These become the first rows of the runbook.

Outputs (course_lab/outputs/L3/a9/): a9_4_incident_clock.csv  a9_4_exposure_risk.csv  a9_4_manual_faults.csv  a9_4_summary.json
Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

import a9_common as C

A1, A2 = (os.path.join(C.LAB, "outputs", "L3", d) for d in ("a1", "a2"))
N, SEED = 20000, 3


def main():
    rng = np.random.default_rng(SEED)
    kd = pd.read_csv(os.path.join(A2, "kill_drill_log.csv")).set_index("book")
    run = kd.loc["book after the runaway (no controls)"]
    p50, p95 = float(run.minutes_to_flat_p50), float(run.minutes_to_flat_p95)
    # [ILLUSTRATIVE] teaching inputs, minutes
    email = rng.lognormal(np.log(25.0), 0.8, N)                    # someone notices a P&L line or the broker calls
    page = 2.0 + rng.exponential(1.0, N)                           # a page is acknowledged within a few minutes
    diag = rng.lognormal(np.log(30.0), 0.7, N)                     # diagnose first, decide when the cause is understood
    flat_first = 2.0 + rng.exponential(1.0, N)                     # pre-authorised rule: unexplained and outside the band -> flatten
    protos = {"1 inbox email, diagnose first": email + diag, "2 page, diagnose first": page + diag, "3 page, flatten first": page + flat_first}
    rows = []
    for k, v in protos.items():
        rows.append({"protocol": k, "first_sell_p50_min": np.percentile(v, 50), "first_sell_p90_min": np.percentile(v, 90),
                     "median_name_flat_p50_min": np.percentile(v, 50) + p50, "median_name_flat_p90_min": np.percentile(v, 90) + p50,
                     "share_selling_within_10_min_pct": 100 * (v <= 10).mean()})
    clock = pd.DataFrame(rows)
    C.save_csv("a9_4_incident_clock", clock)

    sig = json.load(open(os.path.join(A2, "stress_summary.json")))["market_daily_sigma_calm_years"]
    rc = pd.read_csv(os.path.join(A2, "runaway_controls.csv")).set_index("label")
    exp = {"no controls (60 s mark)": float(rc.loc["1_no_controls", "excess_notional_x_nav"]), "notional-per-minute cap": float(rc.loc["6_notional_per_minute", "excess_notional_x_nav"]),
           "position limits": float(rc.loc["7_position_limits", "excess_notional_x_nav"]), "heartbeat kill only": float(rc.loc["10_heartbeat_kill_only", "excess_notional_x_nav"])}
    er = []
    for name, E in exp.items():
        for m in (5, 20, 45, 120):
            er.append({"leak": name, "exposure_x_nav": E, "minutes": m, "one_sigma_loss_pct_nav": 100 * E * sig * np.sqrt(m / 390)})
    erd = pd.DataFrame(er)
    C.save_csv("a9_4_exposure_risk", erd)

    cm = pd.read_csv(os.path.join(A1, "chaos_matrix.csv"))
    man = cm[~cm.desk_recovered_without_manual_action.astype(bool)][["fault", "control_removed_in_naive", "injected_events", "desk_peak_exposure_error_pct", "desk_end_exposure_error_pct"]].copy()
    man["what_the_runbook_says"] = man.fault.map({
        "duplicate_fill_new_exec_id": "a duplicate fill arrives under a NEW execution id: reconcile against the broker's file, adjust by a logged correction, do not trade until the books agree",
        "lost_ack_new_id_retry_BUG": "a retry went out under a new client id after a lost ack: stop the retry loop, cancel the twin, count what was sent versus intended",
        "short_recall_buy_in": "the lender recalled a short: cover or locate a replacement at the next session, log the forced buy-in, check the borrow list"})
    C.save_csv("a9_4_manual_faults", man)

    base = clock.set_index("protocol")
    summ = {"label": "ILLUSTRATIVE timing inputs; SIM kill drill and chaos matrix; not a reconstruction of any firm", "n_incidents": N, "seed": SEED,
            "kill_drill_runaway_book": {"minutes_to_flat_p50": p50, "minutes_to_flat_p95": p95, "share_flat_within_60min": float(run.share_flat_within_60min),
                                        "share_flat_within_1_session": float(run.share_flat_within_1_session)},
            "calm_year_daily_sigma_pct": 100 * sig, "clock": json.loads(clock.to_json(orient="records")),
            "saving_first_sell_p50_min_flatten_vs_diagnose": float(base.loc["2 page, diagnose first", "first_sell_p50_min"] - base.loc["3 page, flatten first", "first_sell_p50_min"]),
            "saving_first_sell_p50_min_flatten_vs_email": float(base.loc["1 inbox email, diagnose first", "first_sell_p50_min"] - base.loc["3 page, flatten first", "first_sell_p50_min"]),
            "chaos": {"faults": int(len(cm) - 1), "needing_a_person": int(len(man)), "names": man.fault.tolist()},
            "runaway_leaks_x_nav_at_60s": exp}
    C.save_json("a9_4_summary", summ)
    pd.set_option("display.width", 250)
    print(clock.round(1).to_string())
    print(erd.round(3).to_string())
    print(man.to_string())
    print({k: v for k, v in summ.items() if k.startswith("saving")})


if __name__ == "__main__":
    main()
