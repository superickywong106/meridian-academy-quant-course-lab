"""A2.4 demo: the exit-time table and the deleveraging spiral.

Run (numpy + pandas; Python 3.12):
    python3 course_lab/experiments/a2_4_liquidity.py   # once
    python3 course_lab/demos/a2_4_exit_time_table.py
Part 1  days to exit and the position cap rule on toy numbers ([MATH]: days = position / (participation x ADV); cap = ADV x participation x days / fund)
Part 2  the exit-time table for the live momentum book (course_lab/outputs/L3/a2/liquidity_exit_table.csv): share of the book out in 1, 5 and 20 days
Part 3  the deleveraging spiral of R3 section 3.3, recomputed here (no random numbers) and checked against the table in R3
Part 4  the phi the square-root law implies for a crowd of the size in lesson A2.3, fed into the same spiral
Synthetic dollars. The square-root law (Y = 0.5, I7.3) is supported only between ~0.1% and 10% of volume. Simulated data. Not investment advice.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from riskdesk.liquidity import deleveraging_spiral, position_cap                        # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L3", "a2")
print("PART 1  [MATH]")
print(f"  US$5m position, ADV US$25m, 20% participation: {5 / (0.20 * 25):.2f} days     (calm Tuesday)")
print(f"  same position, 10% participation, volume halved: {5 / (0.10 * 0.5 * 25):.2f} days     (stressed: four times longer)")
print(f"  position cap: ADV 25m, 20%, 5 days, fund 500m -> {position_cap(25e6, 0.20, 5, 500e6):.1%} of the fund   (R3 section 2.3, a vendor blog's example)")

t = pd.read_csv(os.path.join(OUT, "liquidity_exit_table.csv"))
print("\nPART 2  share of the momentum book (gross) that can be fully out within 1 / 5 / 20 trading days")
for aum in (5, 50, 250, 1000):
    print(f"  AUM US${aum}m")
    for _, r in t[t.aum_musd == aum].iterrows():
        print(f"    {r.condition:46} 1d {r.share_within_1d:>6.1%}   5d {r.share_within_5d:>6.1%}   20d {r.share_within_20d:>6.1%}   90% out in {r.days_to_90pct:>6.1f} d   slowest name {r.days_to_100pct:>8.1f} d")

print("\nPART 3  the spiral, equity change after a 2% shock to a constant-leverage book (phi = how far the crowd's selling moves the rest of the book)")
R3 = {4.0: [-8.0, -9.3, -11.2, -14.0], 6.0: [-12.0, -15.6, -22.4, -40.3], 8.0: [-16.0, -23.2, -43.8, None]}
print(f"  {'leverage':>8} {'phi 0':>8} {'0.05':>8} {'0.10':>8} {'0.15':>8}   matches R3 section 3.3")
for L, want in R3.items():
    got = []
    for ph in (0.0, 0.05, 0.10, 0.15):
        r = deleveraging_spiral(L=L, phi=ph)
        got.append(None if r["wiped_out"] else round(r["equity_change_pct"], 1))
    print(f"  {L:>7.0f}x " + " ".join(f"{'wipe-out' if x is None else f'{x:.1f}%':>8}" for x in got) + f"   {got == want}")

print("\nPART 4  implied phi from the crowd of lesson A2.3 (the crowd sells 10% of its gross; US$50m momentum book)")
im = pd.read_csv(os.path.join(OUT, "liquidity_spiral_implied.csv"))
for _, r in im[(im.share_sold == 0.10)].iterrows():
    print(f"  crowd US${r.crowd_usd_bn:>4.1f}bn  median {r.median_participation_pct_adv:>6.1f}% of ADV  move {r.mean_move_bps:>6.1f} bps  phi {r.implied_phi:.3f}  "
          f"leverage {r.leverage:.0f}x  loop gain {r.loop_gain:.2f}  equity {r.equity_change_pct_from_2pct_shock:+.1f}% in {int(r.rounds)} rounds")
