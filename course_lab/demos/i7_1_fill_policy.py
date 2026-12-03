"""I7.1 demo: days to build, a POV schedule, and the fill-policy table.

Run (numpy + pandas only; reads one saved output of the I7 experiments; about 1 s):
    python3 course_lab/experiments/i7_capacity.py && python3 course_lab/demos/i7_1_fill_policy.py

Three things you can use today:
  1. days_to_build(position, adv, pov): how long a position takes to build at a participation cap. One line of arithmetic, no market model.
  2. pov_schedule(...): what a POV child-order schedule does on a day with a given volume curve (an ILLUSTRATIVE U-shaped curve here).
  3. fill_policy(): the strategy x urgency x participation-cap table you fix BEFORE you backtest execution.
The participation figures for the momentum book come from course_lab/outputs/L2/i7/capacity_participation.csv (Ground-Truth Market, synthetic dollars).
Simulated data and illustrative inputs. Not investment advice.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def days_to_build(position_usd: float, adv_usd: float, pov: float) -> float:
    """Trading days to build a position if you never trade more than `pov` of the day's volume."""
    return position_usd / (pov * adv_usd)


def pov_schedule(volume_share: np.ndarray, order_share: float, pov: float) -> np.ndarray:
    """Cumulative share of the parent order done after each bar. Child = pov x bar volume, until the order is done."""
    wanted = pov * volume_share
    done_before = np.concatenate([[0.0], np.cumsum(wanted)[:-1]])
    child = np.minimum(wanted, np.maximum(order_share - done_before, 0.0))
    return np.cumsum(child) / order_share


def fill_policy() -> pd.DataFrame:
    """Fix it before the backtest. urgency = how fast the signal's edge decays (read it off the I3.1 fingerprint).
    cap = the most you will trade of a name's daily volume. 10% is the Almgren-Chriss 'common rule of thumb'; 5% is the cap AQR's optimised
    portfolios used (R3 section 2.3). They are conventions, not laws: write down yours and why."""
    rows = [
        ("slow cross-sectional (momentum, value)", "low: ranking 80% unchanged after 21 days", "VWAP or POV over 1-3 days", "5%", "no rush: patience is cheap"),
        ("fast cross-sectional (5-day reversal)", "high: ranking unrelated to itself after 5 days", "marketable limit or short TWAP", "10%", "if it cannot be done inside a day at this cap, drop it"),
        ("event drift (earnings, filings)", "medium: edge lives for days", "VWAP over the first day", "10%", "the window opens at the timestamp, not the date"),
        ("rebalance to the close (index-style)", "set by the deadline", "MOC / LOC by the venue cut-off", "n/a", "check the cut-off for your venue [FACT-TBC]"),
    ]
    return pd.DataFrame(rows, columns=["strategy_family", "urgency", "style", "participation_cap", "note"])


if __name__ == "__main__":
    part = pd.read_csv(os.path.join(LAB, "outputs", "L2", "i7", "capacity_participation.csv"))
    print("Part A. the momentum book's orders at three account sizes (Ground-Truth Market, synthetic dollars)")
    print(part[["aum_musd", "median_order_pct_adv", "p95_order_pct_adv", "share_dollars_above_10pct_adv", "p95_days_to_complete_at_pov"]]
          .rename(columns={"p95_days_to_complete_at_pov": "p95_days_at_10pct_pov"}).round(2).to_string(index=False))
    print()
    print("Part B. days to build one position at a 10% cap (illustrative: position = 2% of AUM, stock ADV = US$8m)")
    for aum in (5e6, 50e6, 500e6):
        print(f"  AUM ${aum / 1e6:>5.0f}m  position ${0.02 * aum / 1e6:>5.2f}m  ->  {days_to_build(0.02 * aum, 8e6, 0.10):6.2f} days")
    print()
    K = 78
    x = (np.arange(K) - (K - 1) / 2) / ((K - 1) / 2)
    v = 1 + 3 * x ** 2
    v = v / v.sum()
    done = pov_schedule(v, order_share=0.06, pov=0.10)
    finish = int(np.argmax(done >= 1 - 1e-12)) + 1
    print(f"Part C. POV 10% on an illustrative U-shaped day: a parent order of 6% of the day's volume finishes in bar {finish} of {K} "
          f"({finish / K:.0%} of the day); the first and last 12 bars hold {100 * (v[:12].sum() + v[-12:].sum()):.0f}% of the volume")
    quiet = pov_schedule(0.5 * v, order_share=0.06, pov=0.10)       # a day with half the volume
    print(f"        on a day with HALF the volume it is {quiet[-1]:.0%} done at the close: POV never promises completion")
    print()
    print("Part D. the fill-policy table (fix it before you backtest execution)")
    print(fill_policy().to_string(index=False))
