"""A2.3 demo: stress with no news. Shock the factors, not the headlines.

Run (numpy + pandas; Python 3.12):
    python3 course_lab/experiments/a2_3_stress.py   # once
    python3 course_lab/demos/a2_3_stress_no_news.py
Part 1  the whole idea in 12 lines, on a toy six-name book (ILLUSTRATIVE numbers): P&L = sum of weight x (market beta x market shock + sector shock + score x factor shock)
Part 2  the engine's results on the two Ground-Truth Market books (course_lab/outputs/L3/a2/stress_results.csv): a historical replay, hypotheticals, the funding leg
Part 3  the crowd-unwind grid for the live momentum book, and where the square-root law stops being supported
Part 4  the replay validation: a factor-mapped replay of the crash window against what the book really did
Synthetic dollars, first-order (delta) P&L, templates not replays. Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "L3", "a2")

# ---- Part 1: the idea ----
w = np.array([0.40, 0.30, 0.30, -0.35, -0.35, -0.30])           # weights, fractions of NAV
beta = np.array([1.2, 1.0, 0.8, 1.1, 0.9, 1.0])
sector = np.array([0, 0, 1, 1, 2, 2])
z = np.array([1.5, 1.0, 0.5, -0.5, -1.0, -1.5])                # momentum score: we are long the winners, short the losers


def stress(market=0.0, sector_shock=None, factor=0.0):
    s = np.array([(sector_shock or {}).get(k, 0.0) for k in sector])
    return float((w * (beta * market + s + z * factor)).sum())


print("PART 1  toy book: long 3 winners (+1.0 weight), short 3 losers (-1.0)")
print(f"  market -10%, correlations to one          : {stress(market=-0.10):+.2%}")
print(f"  sector 0 -8%, nothing else                : {stress(sector_shock={0: -0.08}):+.2%}")
print(f"  momentum factor -2% per unit of score     : {stress(factor=-0.02):+.2%}   <- the beta-neutral book's real exposure")

res = pd.read_csv(os.path.join(OUT, "stress_results.csv"))
summ = json.load(open(os.path.join(OUT, "stress_summary.json")))
print("\nPART 2  engine results (NAV US$50m, synthetic; all-in = P&L minus the cost of getting out over >= 5 days)")
pd.set_option("display.width", 220, "display.max_colwidth", 62)
pick = ["Y05 crash window", "Worst 10 days", "Market gap", "Momentum snap-back", "Vol spike with thin", "Gap with a margin", "Crowd unwind: holders of the same trade sell 10% of US$0.5bn", "Costs x2"]
for book in ("momentum_book", "three_sleeve_book"):
    print(f"  --- {book} (gross {summ['book_gross'][book]}, net {summ['book_net'][book]})")
    sub = res[res.book == book]
    for p in pick:
        r = sub[sub.scenario.str.startswith(p)].iloc[0]
        print(f"   {r.scenario[:60]:60} pnl {r.pnl_pct:>6.2f}%  exit {r.exit_cost_pct_nav:>5.2f}%  all-in {r.all_in_pct:>6.2f}%  margin {r.margin_used:>5.2f}  forced sale {r.forced_sale_x_nav:>4.2f}x NAV")
act = res[(res.book == "momentum_book") & (res.forced_sale_x_nav > 0)]
print("  actions that are not 'no action':")
for _, r in act.iterrows():
    print(f"   {r.scenario[:60]} -> {r.action}")

print("\nPART 3  crowd unwind on the momentum book (P&L as % of NAV)")
g = pd.read_csv(os.path.join(OUT, "stress_crowd_grid.csv"))
print(g.pivot(index="crowd_gross_usd_bn", columns="share_sold", values="pnl_pct_nav").to_string())
print("  median participation in % of ADV (the square-root law is supported to about 10%):")
print(g.pivot(index="crowd_gross_usd_bn", columns="share_sold", values="median_participation_pct_adv").to_string())

print("\nPART 4  does the replay work? factor-mapped replay of the 45-day crash window, on the book as it stood the day before")
for k, v in summ["replay_validation_window_start_book"].items():
    print(f"  {k:18} predicted {v['predicted_pct']:+6.2f}%  realised {v['realised_pct']:+6.2f}%  gap {v['gap_pts']:+6.2f} points")
m = summ["crash_window_measured_shocks"]
print(f"  the regression behind it: market coefficient {m['market_beta_coefficient_M']:+.3f}, momentum factor {m['momentum_factor_F']:+.4f}, R-squared {m['r2']:.2f} on {m['names_in_regression']} stocks")
