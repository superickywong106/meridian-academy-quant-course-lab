"""I7.3 (and the cold open of I7.1): the capacity curve of the Course 1 momentum book.

Run:   python3 course_lab/experiments/i7_capacity.py      (numpy + pandas, about 15 s)

What it does
  1. Rebuilds the 120/5 weekly decile long-short book through the factory (parity with Course 1 is asserted:
     gross Sharpe 1.32, net 0.54, turnover 38.7x, cost drag 7.27%/yr).
  2. Adds square-root market impact (i7_common.CostEngine) on top of the factory's half-spread costs, for
     Y = 0.5 and Y = 1.0, over a grid of AUM. Dollars are SYNTHETIC dollars: the GTM's ADV is 0.4% of market cap.
  3. Finds break-even AUM and the dollar-P&L-maximising AUM. Because cost = spread + k * sqrt(AUM) exactly in this
     model, break-even AUM is ((gross - spread) / k)^2 and the dollar-maximising AUM is 4/9 of it (R3 section 2.5 B).
     The script checks both against a fine numerical grid.
  4. Reproduces R3 section 2.5 worked example B (alpha 4%/yr, 0.4%/yr cost at US$1bn) as a [MATH] table.
  5. Writes the participation facts (order size as % of ADV, days to complete at 10% POV) used by the I7.1 cold open.

Outputs (course_lab/outputs/L2/i7/)
  capacity_curve_wide.csv    chart-ready: AUM, spread-only Sharpe (size-blind), net Sharpe at Y=0.5 and Y=1.0
  capacity_curve.csv         one row per (Y, AUM): net Sharpe, net mean return %/yr, spread/impact drag, dollar P&L, participation
  capacity_summary.json      break-even AUM, dollar-maximising AUM, ratio, Sharpe at each, impact coefficient, parity checks
  capacity_participation.csv order-size facts per AUM (independent of Y)
  r3_worked_b.csv            R3 section 2.5 B table recomputed ([MATH])
  r3_worked_a.csv            R3 section 2.5 A table recomputed ([MATH])
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from i7_common import (L1, START, CostEngine, assert_spread_parity, decile_weights, mean_annual_pct, momentum_scores,
                       order_stats, run_fills, save_csv, save_json, setup, sharpe)

AUMS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]           # US$ m (synthetic dollars)
YS = [0.5, 1.0]


def main():
    g, panel = setup()
    scores = momentum_scores(panel)
    w = decile_weights(panel, scores, every=5)
    fills = run_fills(panel, w, 1.0)
    eng = CostEngine(g, fills.exec_w)
    assert_spread_parity(eng, fills)

    gross_sh, net_sh = sharpe(fills.gross), sharpe(fills.net)
    turnover = float(fills.turnover[START:].mean() * 252)
    drag = float(fills.cost[START:].mean() * 252 * 100)
    gross_mean = mean_annual_pct(fills.gross)
    assert (round(gross_sh, 2), round(net_sh, 2), round(turnover, 1), round(drag, 2)) == (1.32, 0.54, 38.7, 7.27), "Course 1 parity broken"
    import json
    ept = json.load(open(f"{L1}/edge_per_trade.json"))["rows"]["momentum_120_5_weekly"]
    break_even_mult = gross_mean / drag
    assert round(gross_mean, 2) == ept["gross_mean_return_pct_per_year"] and round(break_even_mult, 2) == ept["break_even_cost_multiple"], "edge_per_trade parity"
    spread_net_mean = gross_mean - drag

    rows, base = [], {}
    for y in YS:
        for aum in AUMS:
            s, i, _ = eng.total(aum, y)
            net = fills.gross - s - i
            st = order_stats(eng, aum)
            rows.append({"y": y, "aum_musd": aum, "net_sharpe": round(sharpe(net), 3), "net_mean_pct_per_yr": mean_annual_pct(net),
                         "spread_drag_pct": float(s[START:].mean() * 252 * 100), "impact_drag_pct": float(i[START:].mean() * 252 * 100),
                         "pnl_musd_per_yr": aum * mean_annual_pct(net) / 100,
                         "median_order_pct_adv": st["median_order_pct_adv"], "p95_order_pct_adv": st["p95_order_pct_adv"],
                         "share_dollars_above_10pct_adv": st["share_dollars_above_10pct_adv"],
                         "p95_days_to_complete_at_10pct_pov": st["p95_days_to_complete_at_pov"]})
        # sqrt scaling check and impact coefficient: impact drag at AUM = c * sqrt(AUM)
        d1 = eng.impact_cost(1.0, y)[START:].mean() * 252 * 100
        d400 = eng.impact_cost(400.0, y)[START:].mean() * 252 * 100
        assert abs(d400 / d1 - 20.0) < 1e-6, "impact drag does not scale with sqrt(AUM)"
        base[y] = d1                                                   # % per year per sqrt($m)
    cap = pd.DataFrame(rows)
    save_csv("capacity_curve", cap)
    wide = cap.pivot(index="aum_musd", columns="y", values="net_sharpe").reset_index()
    wide.columns = ["aum_musd", "net_sharpe_y05", "net_sharpe_y10"]
    wide.insert(1, "net_sharpe_spread_only_no_impact", round(net_sh, 3))
    save_csv("capacity_curve_wide", wide)

    summary = {"book": "120/5 weekly decile long-short (Course 1 book)", "gross_sharpe": gross_sh, "net_sharpe_spread_only": net_sh,
               "turnover_x": turnover, "spread_drag_pct": drag, "gross_mean_pct_per_yr": gross_mean,
               "net_mean_after_spread_pct": spread_net_mean, "break_even_cost_multiple": break_even_mult, "by_y": {}}
    for y in YS:
        k = base[y]                                                    # impact drag %/yr at AUM = 1 ($m)
        a_be = (spread_net_mean / k) ** 2
        a_star = 4.0 / 9.0 * a_be
        grid = np.geomspace(0.05, a_be * 3, 4000)
        pnl = grid * (spread_net_mean - k * np.sqrt(grid))
        a_num = float(grid[pnl.argmax()])
        assert abs(a_num / a_star - 1) < 0.01, "numerical dollar-maximising AUM disagrees with 4/9 of break-even"
        s_be, i_be, _ = eng.total(a_be, y)
        s_st, i_st, _ = eng.total(a_star, y)
        net_be, net_st = fills.gross - s_be - i_be, fills.gross - s_st - i_st
        summary["by_y"][str(y)] = {
            "impact_drag_pct_per_yr_at_1m": k, "break_even_aum_musd": a_be, "dollar_max_aum_musd": a_star, "ratio_max_over_break_even": a_star / a_be,
            "net_sharpe_at_dollar_max": sharpe(net_st), "net_mean_pct_at_dollar_max": mean_annual_pct(net_st),
            "share_of_after_spread_alpha_kept_at_dollar_max": mean_annual_pct(net_st) / spread_net_mean,
            "net_sharpe_at_break_even": sharpe(net_be), "net_mean_pct_at_break_even": mean_annual_pct(net_be),
            "dollar_pnl_at_dollar_max_musd": a_star * mean_annual_pct(net_st) / 100,
            "net_sharpe_at_5m": float(cap[(cap.y == y) & (cap.aum_musd == 5)].net_sharpe.iloc[0]),
            "net_sharpe_at_500m": float(cap[(cap.y == y) & (cap.aum_musd == 500)].net_sharpe.iloc[0])}
    # scale-free capacity: AUM divided by the ADV of what the book holds (position-weighted mean over Y01-Y12)
    absw = np.abs(fills.exec_w[START:])
    held_adv = float((absw * eng.adv[START:]).sum() / absw.sum())
    summary["held_name_adv_musd_position_weighted"] = held_adv
    summary["median_adv_musd_all_names"] = float(np.median(eng.adv[START:][panel.pit[START:]]))
    for y in YS:
        d = summary["by_y"][str(y)]
        d["break_even_aum_over_held_adv"] = d["break_even_aum_musd"] / held_adv
        d["dollar_max_aum_over_held_adv"] = d["dollar_max_aum_musd"] / held_adv
    save_json("capacity_summary", summary)

    part = pd.DataFrame([{"aum_musd": a, **order_stats(eng, a)} for a in (5, 50, 500)])
    save_csv("capacity_participation", part)

    # --- R3 section 2.5 B: three capacities under a pure square-root cost law (MATH) ---
    alpha, c0 = 4.0, 0.4                                               # % per year; cost at AUM0 = 1bn
    a_be_b = (alpha / c0) ** 2                                         # in $bn (AUM0 = 1)
    rows_b = []
    for a in (1, 10, 25, 4 / 9 * a_be_b, 60, a_be_b):
        cost = c0 * math.sqrt(a)
        rows_b.append({"aum_bn": round(a, 2), "annual_cost_pct": cost, "net_return_pct": alpha - cost, "net_dollar_pnl_musd": a * 1000 * (alpha - cost) / 100})
    save_csv("r3_worked_b", pd.DataFrame(rows_b))
    rows_a = [{"order_pct_adv": p, "impact_bps_y05": 0.5 * 0.02 * math.sqrt(p / 100) * 1e4, "impact_bps_y10": 1.0 * 0.02 * math.sqrt(p / 100) * 1e4}
              for p in (1, 5, 10, 20)]
    save_csv("r3_worked_a", pd.DataFrame(rows_a))

    print("held-name ADV (position-weighted) $m:", round(held_adv, 2), "| median ADV all names $m:", round(summary["median_adv_musd_all_names"], 2))
    print("book parity: gross", gross_sh, "net", net_sh, "turnover", round(turnover, 1), "drag", round(drag, 2),
          "| gross mean %/yr", round(gross_mean, 2), "| break-even multiple", round(break_even_mult, 2))
    for y in YS:
        d = summary["by_y"][str(y)]
        print(f"Y={y}: impact drag at $1m = {d['impact_drag_pct_per_yr_at_1m']:.4f} %/yr | break-even AUM ${d['break_even_aum_musd']:.1f}m | "
              f"dollar-max AUM ${d['dollar_max_aum_musd']:.1f}m (ratio {d['ratio_max_over_break_even']:.3f}) | Sharpe at max {d['net_sharpe_at_dollar_max']:.2f} "
              f"| kept {d['share_of_after_spread_alpha_kept_at_dollar_max']:.3f} of after-spread alpha | Sharpe @5m {d['net_sharpe_at_5m']} @500m {d['net_sharpe_at_500m']}")
    print(cap.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(part.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(rows_b).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
