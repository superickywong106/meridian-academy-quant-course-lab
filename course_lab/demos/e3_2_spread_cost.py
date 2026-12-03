"""E3.2 demo: the bid, the ask, the spread you pay, and what a bigger order does to the price you get.

Run (Python 3.12; numpy only, plus the course lab files read-only):
    python3 course_lab/demos/e3_2_spread_cost.py

Part 1  A SIMULATED order book (seeded, illustrative microstructure, NOT real quotes): mid 100.00, a 10-cent spread, depth that
        grows with distance from the touch. Market buys of different sizes walk up the ask side; we print the average price paid.
Part 2  The lab's half-spread cost model (gtm.py): a round trip pays two half-spreads = one full spread, per cap bucket.
Part 3  Filling at the mid is the "0x costs" column: the same books, read from outputs/L1/cost_sensitivity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]

TICK, MID = 0.01, 100.00


def make_book(seed: int = 7, levels: int = 40):
    """Bids below the mid, asks above. Level 1 is the touch (5 cents from the mid on each side)."""
    rng = np.random.default_rng(seed)
    base = 300                                                    # shares at the touch (before noise)
    sizes_ask = np.round(base * np.arange(1, levels + 1) * rng.lognormal(0, 0.35, levels)).astype(int)   # depth grows with distance
    sizes_bid = np.round(base * np.arange(1, levels + 1) * rng.lognormal(0, 0.35, levels)).astype(int)
    px_ask = MID + 0.05 + TICK * np.arange(levels)
    px_bid = MID - 0.05 - TICK * np.arange(levels)
    return px_bid, sizes_bid, px_ask, sizes_ask


def buy_market(px_ask, sizes_ask, qty: int):
    """Walk the ask side. Returns (average price, last level touched)."""
    remaining, cost = qty, 0.0
    for i, (p, s) in enumerate(zip(px_ask, sizes_ask)):
        take = min(remaining, int(s))
        cost += take * p
        remaining -= take
        if remaining == 0:
            return cost / qty, i + 1
    raise ValueError("order larger than the displayed book")


def part1():
    print("PART 1: SIMULATED order book (seeded; illustrative, not real quotes)")
    pb, sb, pa, sa = make_book()
    print("  ASKS (sell orders waiting)         BIDS (buy orders waiting)")
    for i in range(4, -1, -1):
        print(f"    {pa[i]:>7.2f} x {sa[i]:>6,}")
    print(f"    --- spread {pa[0] - pb[0]:.2f} = {1e4 * (pa[0] - pb[0]) / MID:.0f} bps of the mid {MID:.2f}; half-spread {1e4 * (pa[0] - pb[0]) / 2 / MID:.0f} bps ---")
    for i in range(5):
        print(f"                                       {pb[i]:>7.2f} x {sb[i]:>6,}")
    print("\n  A market BUY walks up the ask side:")
    print(f"  {'shares':>8}{'$ value':>11}{'avg price':>11}{'levels hit':>12}{'slippage vs mid':>17}{'beyond the half-spread':>24}")
    for q in (500, 2_000, 10_000, 50_000):
        avg, lv = buy_market(pa, sa, q)
        slip = 1e4 * (avg - MID) / MID
        beyond = slip - 5.0
        print(f"  {q:>8,}{q * avg:>11,.0f}{avg:>11.4f}{lv:>12}{slip:>14.1f} bps{beyond:>21.1f} bps")
    print("  Selling is the mirror image: you hit the bids and receive LESS than the mid. Buy and sell back at once: you pay the whole 10-cent spread.")


def part2():
    print("\nPART 2: the lab's half-spread model, per market-cap bucket (gtm.py: clip(2 + 20/sqrt(cap_bn), 1.5, 60))")
    print(f"  {'market cap':>12}{'half-spread':>13}{'round trip':>12}   cost of buying and selling $10,000 once")
    for cap in (0.3, 2.0, 18.0):
        hs = float(np.clip(2 + 20 / np.sqrt(cap), 1.5, 60))
        print(f"  {'$' + format(cap, 'g') + 'bn':>12}{hs:>10.1f} bps{2 * hs:>9.1f} bps   ${10_000 * 2 * hs / 1e4:>6.2f} of $10,000")


def part3():
    print("\nPART 3: 'fill at the mid' is the 0x column")
    rows = json.loads((LAB / "outputs" / "L1" / "cost_sensitivity.json").read_text())["rows"]
    print(f"  {'book':<26}{'Sharpe if filled at mid (0x)':>30}{'Sharpe paying the half-spread (1x)':>38}")
    for name, label in [("momentum_120_5_weekly", "momentum, weekly"), ("reversal_5d_daily", "5-day reversal, daily")]:
        print(f"  {label:<26}{rows[name]['0x']['sharpe']:>30.2f}{rows[name]['1x']['sharpe']:>38.2f}")
    print("  Strategy Zero row: full universe incl. delisted stocks (see E5.2)")
    print(f"  {'Strategy Zero (breakout)':<26}{rows['strategy_zero_breakout']['0x']['sharpe']:>30.2f}{rows['strategy_zero_breakout']['1x']['sharpe']:>38.2f}")


if __name__ == "__main__":
    part1()
    part2()
    part3()
