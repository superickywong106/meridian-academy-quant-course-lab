"""I7.3 demo: the square-root law, a Y fit from your own fills, and three capacities.

Run (numpy only; about 1 s):
    python3 course_lab/experiments/i7_capacity.py && python3 course_lab/demos/i7_3_sqrt_impact.py

Part A  [MATH]  impact of one order, Impact = Y x daily vol x sqrt(order / ADV), daily vol 2% (R3 section 2.5 A inputs).
Part B  [DEMO]  estimating Y and the exponent from FILLS. The fills are SIMULATED and seeded: true Y = 0.7, true exponent 0.5, and a lot of noise
                (single-order noise is ten times the average impact, so the regression R-squared is tiny, like real impact data). Made-up inputs.
Part C  [MATH]  three capacities under a pure square-root cost law (R3 section 2.5 B inputs: alpha 4%/yr, cost 0.4%/yr at US$1bn).
Part D  [SIM]   the same three capacities for the Course 1 momentum book in the Ground-Truth Market (synthetic dollars), read from capacity_summary.json.
Simulated data and illustrative inputs. Not investment advice.
"""
import json
import math
import os

import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(LAB, "outputs", "L2", "i7")


def impact_bps(y, vol, q):
    return y * vol * np.sqrt(q) * 1e4


def fit_y_fixed_exponent(q, vol, impact):
    """OLS through the origin of impact / vol on q**0.5. Returns Y_hat and its standard error."""
    x = np.sqrt(q)
    z = impact / vol
    y_hat = float((x * z).sum() / (x * x).sum())
    resid = z - y_hat * x
    se = float(math.sqrt((resid ** 2).sum() / (len(q) - 1) / (x * x).sum()))
    return y_hat, se


def fit_exponent(q, vol, impact, grid=np.linspace(0.2, 1.0, 161)):
    """Profile the exponent: for each delta fit Y by OLS, keep the sum of squared errors. 95% set: SSE within 1 + 3.84/(n-2) of the minimum."""
    z = impact / vol
    sse = []
    for d in grid:
        x = q ** d
        y_hat = (x * z).sum() / (x * x).sum()
        sse.append(((z - y_hat * x) ** 2).sum())
    sse = np.array(sse)
    ok = grid[sse <= sse.min() * (1 + 3.84 / (len(q) - 2))]
    return float(grid[sse.argmin()]), float(ok.min()), float(ok.max())


if __name__ == "__main__":
    print("Part A. impact of one order, daily vol 2% (bps)")
    print("  order % of ADV     Y=0.5     Y=1.0")
    for p in (1, 5, 10, 20):
        note = "   <- outside the validated 0.1%-10% window" if p > 10 else ""
        print(f"  {p:>10}%   {impact_bps(0.5, 0.02, p / 100):>7.0f}   {impact_bps(1.0, 0.02, p / 100):>7.0f}{note}")
    print()

    rng = np.random.default_rng(2026)
    print("Part B. fit Y from simulated fills (true Y 0.7, true exponent 0.5; single-order noise sd 100 bps)")
    for n in (200, 2000, 20000):
        q = 10 ** rng.uniform(-3, -1, n)                             # 0.1% to 10% of ADV: the validated window
        vol = 0.02 * np.exp(rng.normal(0, 0.3, n))
        true = impact_bps(0.7, vol, q)
        obs = true + rng.normal(0, 100.0, n)
        y_hat, se = fit_y_fixed_exponent(q, vol, obs / 1e4)
        r2 = 1 - ((obs - impact_bps(y_hat, vol, q)) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
        d_hat, d_lo, d_hi = fit_exponent(q, vol, obs / 1e4)
        print(f"  n = {n:>6} orders: Y = {y_hat:.2f} +/- {1.96 * se:.2f} (95%) | exponent best {d_hat:.2f}, 95% set {d_lo:.2f} to {d_hi:.2f} | R-squared {r2:.3f}")
    print()

    alpha, c0 = 4.0, 0.4
    a_be = (alpha / c0) ** 2
    a_star = 4 / 9 * a_be
    print("Part C. three capacities, pure square-root cost law (alpha 4%/yr, cost 0.4%/yr at US$1bn)")
    for a in (1, 10, 25, a_star, 60, a_be):
        c = c0 * math.sqrt(a)
        print(f"  AUM ${a:>6.1f}bn  cost {c:4.2f}%  net {alpha - c:4.2f}%  dollar P&L ${a * 1000 * (alpha - c) / 100:>5.0f}m")
    kept = (alpha - c0 * math.sqrt(a_star)) / alpha
    print(f"  break-even = (alpha / c0)^2 = ${a_be:.0f}bn | dollar-maximising = 4/9 of it = ${a_star:.1f}bn | share of gross alpha kept there = {kept:.3f}")
    print()

    s = json.load(open(os.path.join(OUT, "capacity_summary.json")))
    print("Part D. the Course 1 momentum book in the Ground-Truth Market (synthetic dollars)")
    for y, d in s["by_y"].items():
        print(f"  Y={y}: break-even ${d['break_even_aum_musd']:.1f}m | dollar-maximising ${d['dollar_max_aum_musd']:.1f}m (ratio {d['ratio_max_over_break_even']:.3f}) "
              f"| net Sharpe there {d['net_sharpe_at_dollar_max']:.2f} | at US$5m {d['net_sharpe_at_5m']:.2f}")
