"""I7.6 demo: the one-page capacity sheet (three AUM numbers plus KPIs) and a monitor that turns live numbers into green, amber or red.

Run (pandas only; reads the outputs of i7_capacity_report.py; about 1 s):
    python3 course_lab/experiments/i7_capacity_report.py && python3 course_lab/demos/i7_6_capacity_sheet.py

Part A  the sheet for the lab candidate (lab_mom_21d_neutral_tradable, policy-v1 verdict HOLD), in SYNTHETIC dollars (the Ground-Truth Market's ADV is 0.4% of market cap).
Part B  kpi_status(): the same thresholds as the sheet, applied to a made-up week of live numbers (ILLUSTRATIVE inputs, not fills).
Simulated data. Not investment advice.
"""
import json
import os

import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(LAB, "outputs", "L2", "i7")
s = json.load(open(os.path.join(OUT, "report_summary.json")))
caps = pd.read_csv(os.path.join(OUT, "report_capacities.csv"))

print("Part A. capacity sheet: lab_mom_21d_neutral_tradable (verdict:", s["policy_v1_verdict"] + ",", f"N = {s['n_trials_carried']})")
print(f"  1. break-even AUM, Y = 0.5, base costs        US${s['break_even_base_y05_musd']:>6.2f}m   <- last row of the table, not the one you run")
print(f"  2. dollar-P&L-maximising AUM (4/9 of it)      US${s['dollar_max_base_y05_musd']:>6.2f}m")
print(f"  3. what I would tell the allocator            US${s['tell_the_allocator_musd']:>6.2f}m   band US${s['band_musd'][0]:.2f}m to US${s['band_musd'][1]:.2f}m   (binding: {s['binding_constraint']})")
print("     the three break points behind number 3:", {k: round(v, 2) for k, v in s["tell_parts_musd"].items()})
print("     net Sharpe at the top of the band:", {k: round(v, 2) for k, v in s["net_sharpe_at_top_of_band"].items()})
print(f"     modelled cost there {s['modelled_cost_bps_per_unit_at_top_of_band']:.1f} bps per unit traded, drag {s['modelled_drag_pct_at_top_of_band']:.2f}% a year, break-even multiple {s['break_even_multiple_at_top_of_band']:.2f}x")
lv = s["lever_buffer_1.0"]
print(f"  lever (counted, N = {s['n_with_lever']}): I7.5 exit buffer 1.0 -> net Sharpe {lv['net_sharpe']}, 2x costs {lv['net_sharpe_2x']} (shipped {lv['shipped_net_sharpe_2x']}), turnover {lv['turnover_x']}x, "
      f"number 3 becomes US${lv['tell_musd']:.2f}m (binding: {lv['binding_constraint']})")
print()


def kpi_status(live: dict, be_multiple: float) -> dict:
    """Green, amber or red for each KPI. Thresholds are the sheet's; edit them in the sheet, not here."""
    def band(x, green, amber):
        return "green" if x <= green else ("amber" if x <= amber else "red")
    return {
        "AUM / top-of-band AUM": band(live["aum_musd"] / s["tell_the_allocator_musd"], 1.0, 1.5),
        "median order % ADV": band(live["median_order_pct_adv"], 1.0, 5.0),
        "p95 order % ADV": band(live["p95_order_pct_adv"], 5.0, 10.0),
        "realised / modelled cost": band(live["realised_over_modelled"], 1.25, 0.8 * be_multiple),
        "tracking gap vs paper book": band(live["tracking_gap_pct"], 5.0, 15.0),
    }


live = {"aum_musd": 0.30, "median_order_pct_adv": 0.04, "p95_order_pct_adv": 0.31, "realised_over_modelled": 1.4, "tracking_gap_pct": 2.0}
print("Part B. a made-up week of live numbers (illustrative):", live)
for k, v in kpi_status(live, s["break_even_multiple_at_top_of_band"]).items():
    print(f"  {k:<28} {v}")
live2 = dict(live, realised_over_modelled=1.7)
print("  ...and if realised cost runs at 1.7x the model:", kpi_status(live2, s["break_even_multiple_at_top_of_band"])["realised / modelled cost"],
      f"(red starts at {0.8 * s['break_even_multiple_at_top_of_band']:.1f}x, 80% of the break-even multiple {s['break_even_multiple_at_top_of_band']:.1f}x)")
