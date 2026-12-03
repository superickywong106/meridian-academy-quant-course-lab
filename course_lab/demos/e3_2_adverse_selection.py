"""E3.2 demo: why a limit order fills when you least want it to (adverse selection), in a toy you can read in one screen.

Run (Python 3.12; numpy only):
    python3 course_lab/demos/e3_2_adverse_selection.py

A SIMULATED toy with MADE-UP parameters. It shows the direction of the effects, not their size in any real market.
  * The mid is 0. The next move is +J or -J bps with equal probability.
  * Your signal says "buy" and is right (the move is +J) with probability a.
  * One market order arrives next. With probability pi it comes from an INFORMED trader who knows the move and trades with it
    (sells before a fall, buys before a rise). Otherwise it is a coin flip.
  * You can (1) buy at the ask with a market order, (2) rest a limit buy at the bid, which fills only if a SELL arrives,
    or (3) use a naive backtest rule that assumes a resting limit order is always filled.
  * Everything is marked to the mid one step later. Half-spread h = 5 bps, J = 10 bps, a = 0.55.
"""
from __future__ import annotations

import numpy as np

H, J, A = 5.0, 10.0, 0.55           # half-spread, size of the next move, signal accuracy (all in bps / probability)
N = 400_000
rng = np.random.default_rng(5)


def closed_form(pi: float):
    p_sell_down, p_sell_up = pi + (1 - pi) / 2, (1 - pi) / 2
    market = (2 * A - 1) * J - H
    naive = (2 * A - 1) * J + H
    real = A * p_sell_up * (J + H) + (1 - A) * p_sell_down * (-J + H)
    fill_rate = A * p_sell_up + (1 - A) * p_sell_down
    return market, naive, real, p_sell_up, p_sell_down, fill_rate


def simulate(pi: float):
    up = rng.random(N) < A                                  # the signal's "buy" is right
    delta = np.where(up, J, -J)                             # next move
    informed = rng.random(N) < pi
    coin_sell = rng.random(N) < 0.5
    sell = np.where(informed, ~up, coin_sell)               # informed traders sell before a fall
    fill = sell                                             # a resting bid fills only when a sell arrives
    pnl_market = delta - H
    pnl_naive = delta + H
    pnl_real = np.where(fill, delta + H, 0.0)
    return {
        "market": pnl_market.mean(), "naive": pnl_naive.mean(), "real": pnl_real.mean(),
        "fill_rate": fill.mean(), "fill_rate_when_right": fill[up].mean(), "fill_rate_when_wrong": fill[~up].mean(),
        "per_fill": pnl_real[fill].mean(),
        "missed_winners_share": float(((~fill) & up).sum() / up.sum()),
    }


print("Toy market: half-spread 5 bps, next move +/-10 bps, signal right 55% of the time. SIMULATED, made-up parameters.")
print("Average result per 'buy' signal, in bps, marked to the mid one step later:\n")
print(f"{'informed share':>15}{'market order':>14}{'naive limit':>13}{'real limit':>12}{'fill rate':>11}{'fills if RIGHT':>16}{'fills if WRONG':>16}{'per fill':>10}")
for pi in (0.0, 0.3, 0.6):
    s = simulate(pi)
    m, nv, rl, pu, pd_, fr = closed_form(pi)
    assert abs(s["market"] - m) < 0.08 and abs(s["naive"] - nv) < 0.08 and abs(s["real"] - rl) < 0.08, (pi, s, (m, nv, rl))
    print(f"{pi:>15.1f}{s['market']:>14.2f}{s['naive']:>13.2f}{s['real']:>12.2f}{100 * s['fill_rate']:>10.1f}%{100 * s['fill_rate_when_right']:>15.1f}%{100 * s['fill_rate_when_wrong']:>15.1f}%{s['per_fill']:>10.2f}")
print("\n[MATH] closed form (matches the simulation):")
print("  market order      = (2a - 1) * J - h")
print("  naive limit       = (2a - 1) * J + h              <- what a 'filled at the touch' backtest reports")
print("  real limit        = a * P(sell | up) * (J + h)  +  (1 - a) * P(sell | down) * (-J + h)")
print("  P(sell | down) = pi + (1 - pi)/2        P(sell | up) = (1 - pi)/2")
print("\nRead it: the limit order saves the spread, but it fills far more often when the price is about to fall.")
print("The naive rule credits you with the fills you did NOT get: the ones just before the price ran away.")
