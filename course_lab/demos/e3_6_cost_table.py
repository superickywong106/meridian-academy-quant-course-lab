"""E3.6 demo: the 0x / 1x / 2x / 3x cost table in one pass, three plausible cost-function bugs, and four tests that catch them.

Run (Python 3.12; numpy + pandas only, about 15 seconds):
    python3 course_lab/demos/e3_6_cost_table.py

Part 1  the desk trick: re-run every book at 0x, 1x, 2x and 3x the lab's costs and print ONE table (checked against cost_sensitivity.json)
Part 2  Strategy Zero's cost drag recomputed three wrong ways, as a first-draft cost function might write it
        (Strategy Zero row: full universe incl. delisted stocks, see E5.2. This demo does not print the Lie Ledger.)
Part 3  four invariants on a three-day, two-stock toy book (half-spreads 10 and 20 bps): which one catches which bug?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import gtm  # noqa: E402
import strategies as S  # noqa: E402
from e3_microstructure import build_books  # noqa: E402  (the same three books as lesson E1.4)

START, DAYS = 252, 252
g = gtm.generate()
pit = (g.sid >= 0) & (g.age >= 1)
books = build_books(g, pit)
NAMES = [("strategy_zero_breakout", "Strategy Zero (full universe incl. delisted stocks, see E5.2)"),
         ("momentum_120_5_weekly", "Slow momentum, weekly (planted, real)"),
         ("reversal_5d_daily", "5-day reversal, daily (planted, real)")]

# ---------------------------------------------------------------------------
print("PART 1: net Sharpe at 0x / 1x / 2x / 3x the lab's costs")
pub = json.loads((LAB / "outputs" / "L1" / "cost_sensitivity.json").read_text())["rows"]
print(f"  {'book':<62}{'0x':>7}{'1x':>7}{'2x':>7}{'3x':>7}{'turnover':>10}{'drag @1x':>10}{'matches file':>14}")
for key, label in NAMES:
    row = {}
    for cm in (0, 1, 2, 3):                                                     # ◀ the whole desk trick: one loop over the multiplier
        p = gtm.pnl_from_weights(g, books[key], "t+1_open", cost_mult=cm)
        row[cm] = (gtm.stats(p["net"], start=START)["sharpe"], float(p["cost"][START:].mean() * DAYS * 100), float(p["turnover"][START:].mean() * DAYS))
    ok = all(row[cm][0] == pub[key][f"{cm}x"]["sharpe"] for cm in (0, 1, 2, 3))
    print(f"  {label:<62}{row[0][0]:>7.2f}{row[1][0]:>7.2f}{row[2][0]:>7.2f}{row[3][0]:>7.2f}{row[1][2]:>9.1f}x{row[1][1]:>9.2f}%{str(ok):>14}")

# ---------------------------------------------------------------------------
print("\nPART 2: Strategy Zero's cost drag, right and three wrong ways (1x costs, % of capital per year)")
p = gtm.pnl_from_weights(g, books["strategy_zero_breakout"], "t+1_open")
ex = p["exec_w"]
prev = np.vstack([np.zeros((1, ex.shape[1])), ex[:-1]])
hs = np.nan_to_num(g.half_spread_bps)
traded = np.abs(ex - prev)


def sharpe_net(cost):
    return gtm.stats(p["gross"] - cost, start=START)["sharpe"]


variants = {
    "right: |change in weight| x half-spread": (traded * hs).sum(axis=1) / 1e4,
    "bug 1: charge the POSITION, not the trade": (np.abs(ex) * hs).sum(axis=1) / 1e4,
    "bug 2: one flat 5 bps for every stock": traded.sum(axis=1) * 5 / 1e4,
    "bug 3: charge buys only (sells are 'free')": (np.clip(ex - prev, 0, None) * hs).sum(axis=1) / 1e4,
}
print(f"  {'cost function':<50}{'drag %/yr':>11}{'net Sharpe':>12}")
for name, c in variants.items():
    print(f"  {name:<50}{c[START:].mean() * DAYS * 100:>11.2f}{sharpe_net(c):>12.2f}")

# ---------------------------------------------------------------------------
print("\nPART 3: four invariants on a toy book (stock A half-spread 10 bps, stock B 20 bps; weights are day-end targets)")
HS = np.array([10.0, 20.0])


def cost_right(w, hs):
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    return (np.abs(w - prev) * hs).sum(axis=1)


def cost_position(w, hs):
    return (np.abs(w) * hs).sum(axis=1)


def cost_flat(w, hs):
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    return (np.abs(w - prev) * 5.0).sum(axis=1)


def cost_buys_only(w, hs):
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    return (np.clip(w - prev, 0, None) * hs).sum(axis=1)


def t1_holding_is_free(f):          # buy A once and hold: pay the entry, then nothing
    return np.isclose(f(np.array([[1.0, 0], [1, 0], [1, 0]]), HS).sum(), 10.0)


def t2_round_trip_is_a_full_spread(f):   # buy A on day 1, sell it on day 2: two half-spreads = 20 bps
    return np.isclose(f(np.array([[1.0, 0], [0.0, 0], [0.0, 0]]), HS).sum(), 20.0)


def t3_same_trade_costs_more_in_the_wider_stock(f):
    a, b = f(np.array([[1.0, 0], [1, 0], [1, 0]]), HS).sum(), f(np.array([[0, 1.0], [0, 1], [0, 1]]), HS).sum()
    return np.isclose(b, 2 * a)


def t4_double_the_position_double_the_cost(f):
    w = np.array([[0.5, 0.2], [0.1, 0.4], [0.0, 0.0]])
    return np.isclose(f(2 * w, HS).sum(), 2 * f(w, HS).sum())


tests = [("holding is free after entry", t1_holding_is_free), ("a round trip pays a full spread (20 bps)", t2_round_trip_is_a_full_spread),
         ("same trade costs 2x in the 2x-wider stock", t3_same_trade_costs_more_in_the_wider_stock), ("double the position, double the cost", t4_double_the_position_double_the_cost)]
fns = [("right", cost_right), ("bug 1 position", cost_position), ("bug 2 flat 5 bps", cost_flat), ("bug 3 buys only", cost_buys_only)]
print(f"  {'invariant':<44}" + "".join(f"{n:>17}" for n, _ in fns))
for tname, t in tests:
    print(f"  {tname:<44}" + "".join(f"{('pass' if t(f) else 'FAIL'):>17}" for _, f in fns))
