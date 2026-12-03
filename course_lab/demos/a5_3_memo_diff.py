"""A5.3 demo: capacity memo version n+1, with the diff.

Run:  python3 course_lab/demos/a5_3_memo_diff.py     (python3, numpy + pandas; <1 s; needs a5_3_capacity_refit.py outputs)
v1 = the research-stage assumptions (Y 0.5, exponent 0.5). v2 = refit on a SIMULATED fills log (true Y 0.8, exponent 0.6 built into the log; not a measurement).
"""
import json
import os
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a5")
sc = pd.read_csv(os.path.join(OUT, "capacity_scenarios.csv"))
memo = pd.read_csv(os.path.join(OUT, "capacity_memo.csv")).set_index("model")
fit = json.load(open(os.path.join(OUT, "capacity_fit.json")))
v1, v2 = "v1_assumed_Y0.5_d0.5", "v2_refit_free"
get = lambda m, s, c="break_even_aum_musd": float(sc[(sc.model == m) & (sc.scenario == s)][c].iloc[0])  # noqa: E731
print(f"CAPACITY MEMO v2 (diff against v1)      fixed clock 2026-11-04      synthetic US$m")
print(f"  impact constant Y        {0.5:.2f} -> {fit['fit_b_free_Y']:.2f}   (95% bootstrap {fit['fit_b_ci95_Y'][0]:.2f} to {fit['fit_b_ci95_Y'][1]:.2f})")
print(f"  exponent                 {0.5:.2f} -> {fit['fit_b_free_delta']:.2f}   (95% bootstrap {fit['fit_b_ci95_delta'][0]:.2f} to {fit['fit_b_ci95_delta'][1]:.2f})")
print(f"  R-squared of the fit     {fit['r2_in_window']:.3f}   orders above 10% ADV in the log: {fit['share_orders_above_10pct_adv']:.1%}")
for s in ("base", "costs_x2", "both_x2"):
    print(f"  break-even AUM, {s:<8} {get(v1, s):7.1f} -> {get(v2, s):7.1f}")
print(f"  tell number (band top)   {memo.loc[v1, 'tell_number_musd']:.2f} -> {memo.loc[v2, 'tell_number_musd']:.2f}   binding: {memo.loc[v2, 'binding']}")
print(f"  AUM today 15.0 vs tell number {memo.loc[v2, 'tell_number_musd']:.2f}: {15.0 / memo.loc[v2, 'tell_number_musd']:.1f}x over")
