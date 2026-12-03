"""A8.5: what a daily / weekly / monthly cadence sees in telemetry the course already produced, against a ping-on-everything desk.   [SIM]

Run:  python3 course_lab/experiments/a8_5_cadence.py        (numpy + pandas, about 2 s, deterministic)
Reads (never edits): outputs/L3/a3/book_telemetry_daily.csv (the A3.6 ensemble book's daily telemetry, 13 synthetic years) and outputs/L3/a1/chaos_matrix.csv (A1.6 fault matrix).
Part 1  the A3.6 alpha-family share has a 40-60% band. Desk 'ping': one alert on every day outside the band. Desk 'cadence': a daily digest line (no interrupt), a weekly review
        (5-day blocks) that raises an item when >= 3 days of the week are outside the band, a monthly pack (21-day blocks) with the month's mean and drift.
        We count interrupts per year and the delay from the first out-of-band day to the first review that notices (ILLUSTRATIVE rule: >= 3 of 5 days).
Part 2  which ritual catches which injected fault: each A1.6 fault is mapped to the first ritual whose check would trip (house mapping; counts from the matrix).
Outputs (course_lab/outputs/L3/a8/): a8_5_cadence_summary.json, a8_5_blocks.csv (weekly rows), a8_5_fault_map.csv.   Simulated data. Not investment advice.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a8_common import LAB, save_csv, save_json  # noqa: E402

L3 = os.path.join(LAB, "outputs", "L3")
tel = pd.read_csv(os.path.join(L3, "a3", "book_telemetry_daily.csv"))
tel["out"] = ((tel.alpha_family_share < 0.40) | (tel.alpha_family_share > 0.60)).astype(int)
tel["week"] = (tel.day - tel.day.min()) // 5
tel["month"] = (tel.day - tel.day.min()) // 21
years = len(tel) / 252
wk = tel.groupby("week").agg(first_day=("day", "min"), days_out=("out", "sum"), mean_share=("alpha_family_share", "mean"), drift=("alpha_share_drift_pts", "last")).reset_index()
wk["review_flag"] = (wk.days_out >= 3).astype(int)
mo = tel.groupby("month").agg(days_out=("out", "sum"), mean_share=("alpha_family_share", "mean"))
pings = int(tel.out.sum())
flags = int(wk.review_flag.sum())
# delay: for each episode (run of consecutive out days) the days from its first out-day to the end of the first flagged week touching it
episodes, delays, missed = 0, [], 0
d = tel.day.to_numpy()
o = tel.out.to_numpy()
i = 0
while i < len(o):
    if o[i]:
        j = i
        while j < len(o) and o[j]:
            j += 1
        episodes += 1
        weeks = sorted(set(tel.week.iloc[i:j]))
        hit = [w for w in weeks if wk.loc[wk.week == w, "review_flag"].iloc[0]]
        if hit:
            end_day = tel.loc[tel.week == hit[0], "day"].max()
            delays.append(int(end_day - d[i]))
        else:
            missed += 1
        i = j
    else:
        i += 1
cad_interrupts = flags            # a weekly review item is a scheduled agenda line, not an interrupt; we count it as one touch
summary = {"days": len(tel), "years": round(years, 2), "days_out_of_band": pings, "pct_days_out": round(100 * pings / len(tel), 1),
           "ping_alerts_per_year": round(pings / years, 1), "episodes_out_of_band": episodes, "episodes_never_flagged_by_weekly_rule": missed,
           "weekly_blocks": len(wk), "weekly_blocks_flagged": flags, "weekly_flags_per_year": round(flags / years, 1),
           "months": len(mo), "months_with_any_day_out": int((mo.days_out > 0).sum()),
           "median_delay_days_episode_start_to_flagged_week_end": float(np.median(delays)) if delays else None, "max_delay_days": int(max(delays)) if delays else None,
           "label": "SIMULATED telemetry (A3.6), ILLUSTRATIVE 40-60% band and 3-of-5 rule"}
save_json("a8_5_cadence_summary", summary)
save_csv("a8_5_blocks", [{k: r[k] for k in ("week", "first_day", "days_out", "mean_share", "drift", "review_flag")} for r in wk.to_dict("records")])

mx = pd.read_csv(os.path.join(L3, "a1", "chaos_matrix.csv"))
mx = mx[mx.fault != "clean"]


def first_ritual(r):
    if r.halted_days > 0 or r.gate_refusals > 0:
        return "intraday monitor"
    if r.recon_break_days > 0 or r.seq_gap_days > 0:
        return "daily reconciliation (pre-open)"
    if r.state_machine_flags > 0:
        return "weekly review (state-machine flags)"
    return "weekly review (exposure report)"


mx["first_ritual"] = mx.apply(first_ritual, axis=1)
fm = mx[["fault", "state_machine_flags", "seq_gap_days", "recon_break_days", "halted_days", "gate_refusals", "desk_recovered_without_manual_action", "first_ritual"]].to_dict("records")
save_csv("a8_5_fault_map", fm)
if __name__ == "__main__":
    print(summary)
    print(mx.first_ritual.value_counts().to_dict())
    print("not recovered without manual action:", mx[mx.desk_recovered_without_manual_action != True].fault.tolist())
