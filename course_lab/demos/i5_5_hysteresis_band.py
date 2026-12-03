"""I5.5 demo: hysteresis on a probability, and what a per-side stamp duty does to the bill. Ten lines of logic, then arithmetic.

Run (numpy only; Python 3.12; about 2 s):
    uv run --no-project --python 3.12 --with numpy python course_lab/demos/i5_5_hysteresis_band.py
Part A  a seeded toy: three years of a noisy probability around a slow signal (p between about 0.49 and 0.51, like the Ground-Truth Market's calibrated model). One unit of capital, long / flat / short.
        Compare 'trade the sign of the edge' with hysteresis pairs (enter, leave). [ILLUSTRATIVE] toy, not the Ground-Truth Market.
Part B  [MATH] what 0.1% per side does to the cost per unit traded. Cost inputs: the Ground-Truth Market's half-spread cost (course_lab/outputs/L1/edge_per_trade.json), and
        Hong Kong stamp duty 0.1% on every bought and every sold note (research/quant/R6 section 1.6, tagged V; ETFs exempt). Check the rate on the filming date.
"""
import json
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]


def hysteresis(p, enter, leave):
    """+1 long / -1 short / 0 flat. Enter long at p >= enter, short at p <= 1 - enter; leave when the edge falls back through `leave`."""
    pos, cur = np.zeros(len(p)), 0
    for t, x in enumerate(p):
        if cur == 0:
            cur = 1 if x >= enter else (-1 if x <= 1 - enter else 0)
        elif cur == 1 and x < leave:
            cur = 0
        elif cur == -1 and x > 1 - leave:
            cur = 0
        pos[t] = cur
    return pos


rng = np.random.default_rng(3)
n = 252 * 3
s = np.zeros(n)
for t in range(1, n):
    s[t] = 0.97 * s[t - 1] + np.sqrt(1 - 0.97 ** 2) * rng.standard_normal()
p = 0.5 + 0.004 * s + 0.004 * rng.standard_normal(n)
print(f"PART A  toy probability: min {p.min():.3f}  median {np.median(p):.3f}  max {p.max():.3f}  (a P(up) of 0.55 never appears)")
print(f"  {'rule':<34}{'in market':>10}{'units traded / yr':>19}{'avg days per position':>23}")
for name, (enter, leave) in (("sign of the edge (0.500 / 0.500)", (0.5, 0.5)), ("enter 0.502, leave 0.500", (0.502, 0.5)), ("enter 0.504, leave 0.500", (0.504, 0.5)),
                             ("enter 0.504, leave 0.498", (0.504, 0.498)), ("enter 0.506, leave 0.498", (0.506, 0.498))):
    pos = hysteresis(p, enter, leave)
    traded = np.abs(np.diff(np.concatenate([[0], pos]))).sum() / (n / 252)
    entries = int(((pos != 0) & (np.concatenate([[0], pos[:-1]]) != pos)).sum())
    print(f"  {name:<34}{100 * np.mean(pos != 0):>9.0f}%{traded:>19.1f}{(np.sum(pos != 0) / max(entries, 1)):>23.1f}")

mom = json.load(open(LAB / "outputs" / "L1" / "edge_per_trade.json"))["rows"]["momentum_120_5_weekly"]
cost, edge = mom["cost_bps_per_unit_traded"], mom["gross_edge_bps_per_unit_traded"]
stamp = 10.0                                                                               # 0.1% = 10 bps, on every bought note and every sold note
levies = 0.00565 + 0.0027 + 0.00015 + 0.0042                                                # trading fee + SFC levy + AFRC levy + settlement fee, % per side (R6 1.6)
print(f"\nPART B  [MATH] per unit traded: market half-spread cost {cost} bps | stamp {stamp:.0f} bps | other levies {levies * 100:.2f} bps")
print(f"  stamp alone is {100 * stamp / cost:.0f}% of the market's whole cost per unit; the cost per unit goes {cost} -> {cost + stamp:.1f} bps (+{100 * stamp / cost:.0f}%)")
print(f"  momentum 120/5: edge {edge} bps per unit traded, so the break-even cost multiple goes {edge / cost:.2f}x -> {edge / (cost + stamp):.2f}x")
for tv in (40, 20, 10):
    print(f"  at {tv:>2}x turnover a year the stamp costs {tv * stamp / 100:.2f}% of capital a year;  an exchange-traded fund pays none")
