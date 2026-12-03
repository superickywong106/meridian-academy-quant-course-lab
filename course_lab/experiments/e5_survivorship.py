"""E5.2 experiment: what the survivors-only hole looks like, in what order the Lie Ledger lines come off, and what a missing delisting return does.

Run (system Python is enough: numpy + pandas only):
    python3 course_lab/experiments/e5_survivorship.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies read-only.
Outputs go to course_lab/outputs/L1/e5/ :

  survivorship_hole_by_month.csv      month, live_names, missing_from_survivor_list, missing_share_pct
        -> on each month-end: of the stocks actually trading that day, how many would a "today's list pushed back" file NOT contain?
  survivorship_order_of_fixes.json    Strategy Zero (T+1 open) on the 2 x 2 grid  universe {survivors only, point-in-time} x costs {gross, net}
        -> the four corners, plus the two possible paths from "as fixed for look-ahead" (0.60) to the honest end point (0.01).
           The ledger line sizes depend on the ORDER of the fixes; the end point does not.
  survivorship_delisting_returns.json  equal-weight all-stocks book (net, T+1 open): survivors only / point-in-time / point-in-time WITHOUT the delisting-day row
        -> splits the survivorship bias into "names missing" and "delisting return missing" (the Shumway point, in miniature).
  survivorship_universe_counts.json    names ever listed, on the last day, distress / takeover delistings, and the share of stock-days a survivors file drops.

Nothing here is a real-world number. The delisting returns (-50% distress, +30% takeover) are the simulator's own parameters.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB)
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e5")
START = 252


def save_json(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def main() -> None:
    g = gtm.generate()                                   # seed 3
    T, N = g.r.shape
    pit = (g.sid >= 0) & (g.age >= 1)                    # the universe as it stood on each day
    surv = g.survivors_mask() & (g.age >= 1)             # "today's list, pushed back"
    ev = g.events

    # ---------------- 1. counts ----------------
    n_ever = int(ev[ev.event == "ipo"].stock_id.nunique())
    n_last = int((g.sid[-1] >= 0).sum())
    counts = {
        "stocks_ever_listed": n_ever,
        "stocks_on_last_day": n_last,
        "missing_from_survivor_list": n_ever - n_last,
        "missing_share_pct": round(100 * (n_ever - n_last) / n_ever, 1),
        "delisted_distress": int((ev.event == "delist_distress").sum()),
        "delisted_takeover": int((ev.event == "delist_takeover").sum()),
        "stock_days_pit": int(pit[START:].sum()),
        "stock_days_survivors_only": int(surv[START:].sum()),
        "share_of_stock_days_dropped_pct": round(100 * (1 - surv[START:].sum() / pit[START:].sum()), 1),
    }
    save_json("survivorship_universe_counts.json", counts)

    # ---------------- 2. how big is the hole on each date? ----------------
    ends = np.arange(START + 20, T, 21)
    rows = []
    for i, t in enumerate(ends):
        live = int(pit[t].sum())
        have = int(surv[t].sum())
        rows.append({"month": f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}", "live_names": live,
                     "missing_from_survivor_list": live - have, "missing_share_pct": round(100 * (live - have) / live, 1)})
    hole = pd.DataFrame(rows).set_index("month")
    os.makedirs(OUT, exist_ok=True)
    hole.to_csv(os.path.join(OUT, "survivorship_hole_by_month.csv"), float_format="%.1f")

    # ---------------- 3. the order of the fixes (Strategy Zero, T+1 open) ----------------
    w_surv, w_pit = S.breakout(g, 20, 10, surv), S.breakout(g, 20, 10, pit)
    A = gtm.pnl_from_weights(g, w_surv, "t+1_open")
    B = gtm.pnl_from_weights(g, w_pit, "t+1_open")
    corner = {
        "survivors_gross": gtm.stats(A["gross"], start=START),
        "pit_gross": gtm.stats(B["gross"], start=START),
        "survivors_net": gtm.stats(A["net"], start=START),
        "pit_net": gtm.stats(B["net"], start=START),
    }
    sh = {k: v["sharpe"] for k, v in corner.items()}
    order = {
        "note": "Strategy Zero, T+1 open, 20-day-high breakout held 10 days. Universe fix = survivors -> point-in-time; cost fix = gross -> net of the half-spread model.",
        "corners": corner,
        "path_course_order": {"start": sh["survivors_gross"], "after_universe_fix": sh["pit_gross"], "after_cost_fix": sh["pit_net"],
                              "universe_step": round(sh["pit_gross"] - sh["survivors_gross"], 2), "cost_step": round(sh["pit_net"] - sh["pit_gross"], 2)},
        "path_costs_first": {"start": sh["survivors_gross"], "after_cost_fix": sh["survivors_net"], "after_universe_fix": sh["pit_net"],
                             "cost_step": round(sh["survivors_net"] - sh["survivors_gross"], 2), "universe_step": round(sh["pit_net"] - sh["survivors_net"], 2)},
        "end_point_sharpe_both_paths": sh["pit_net"],
        "annual_turnover_x_pit": round(float(B["turnover"][START:].mean() * 252), 1),
        "annual_cost_drag_pct_pit": round(float(B["cost"][START:].mean() * 252 * 100), 2),
        "annual_cost_drag_pct_survivors": round(float(A["cost"][START:].mean() * 252 * 100), 2),
    }
    save_json("survivorship_order_of_fixes.json", order)

    # ---------------- 4. delisting returns: names missing vs last print missing ----------------
    # variant: the vendor kept the delisted names but dropped each name's FINAL row (the delisting-day return is simply absent)
    r2, ron2, rid2 = g.r.copy(), g.r_on.copy(), g.r_id.copy()
    last_rows = ev[ev.event.str.startswith("delist")]
    kinds = {}
    for day, sid_, kind in zip(last_rows.day.to_numpy(), last_rows.stock_id.to_numpy(), last_rows.event.to_numpy()):
        slot = int(np.where(g.sid[int(day)] == sid_)[0][0])
        kinds.setdefault(kind, []).append(float(g.r[int(day), slot]))
        r2[int(day), slot] = 0.0
        ron2[int(day), slot] = 0.0
        rid2[int(day), slot] = 0.0
    g_nolast = dataclasses.replace(g, r=r2, r_on=ron2, r_id=rid2)

    ew_pit = gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")
    ew_surv = gtm.pnl_from_weights(g, S.equal_weight_hold(g, surv), "t+1_open")
    ew_nolast = gtm.pnl_from_weights(g_nolast, S.equal_weight_hold(g_nolast, pit), "t+1_open")
    s_pit, s_surv, s_nolast = (gtm.stats(x["net"], start=START) for x in (ew_pit, ew_surv, ew_nolast))
    total_bias = s_surv["cagr_pct"] - s_pit["cagr_pct"]
    bias_last = s_nolast["cagr_pct"] - s_pit["cagr_pct"]
    delist = {
        "note": "Equal-weight, all stocks, net of costs, T+1 open. 'no_last_row' keeps every delisted name but drops each name's final-day row (return = 0 that day).",
        "survivors_only": s_surv, "point_in_time": s_pit, "point_in_time_no_last_row": s_nolast,
        "cagr_bias_pct_per_year": {
            "survivors_only_vs_pit": round(total_bias, 1),
            "missing_last_row_vs_pit": round(bias_last, 1),
            "names_missing_part": round(total_bias - bias_last, 1),
        },
        "mean_final_day_return_pct": {k: round(100 * float(np.mean(v)), 1) for k, v in kinds.items()},
        "n_final_rows_dropped": int(sum(len(v) for v in kinds.values())),
    }
    save_json("survivorship_delisting_returns.json", delist)

    # ---------------- print ----------------
    print("COUNTS", json.dumps(counts))
    print("HOLE   first month", hole.iloc[0].to_dict(), "| Y06-M01", hole.loc["Y06-M01"].to_dict(), "| last month", hole.iloc[-1].to_dict())
    print("CORNERS (Sharpe)", sh)
    print("PATH course order", order["path_course_order"])
    print("PATH costs first ", order["path_costs_first"])
    print("CAGR/DD corners", {k: (v["cagr_pct"], v["max_dd_pct"], v["final_wealth"]) for k, v in corner.items()})
    print("DRAG pit/surv", order["annual_cost_drag_pct_pit"], order["annual_cost_drag_pct_survivors"], "turnover", order["annual_turnover_x_pit"])
    print("DELIST EW", {k: (v["cagr_pct"], v["sharpe"]) for k, v in (("surv", s_surv), ("pit", s_pit), ("no_last_row", s_nolast))})
    print("DELIST bias split", delist["cagr_bias_pct_per_year"], "mean final-day returns", delist["mean_final_day_return_pct"], "dropped", delist["n_final_rows_dropped"])


if __name__ == "__main__":
    main()
