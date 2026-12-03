"""E4.4 demo: simulate the drawdowns of a GOOD strategy before you live them.

Run (numpy only; about 5 s):
    python3 course_lab/demos/e4_4_drawdown_mc.py

Assumptions (stated on screen): normal i.i.d. daily returns, 15% annual volatility, 10 years of 252 days, 2,000 paths per
Sharpe, one generator seeded 5 and used for Sharpe 0.5, then 1.0, then 2.0. That is exactly how outputs/L1/sharpe_math.json
was made, and the demo checks its own numbers against that file before it prints "matches".
Normal returns understate tail risk (lesson E4.1), but for the multi-year drawdown at a given Sharpe and volatility the
difference was small in our test (outputs/L1/e4/drawdown_summary.json, fat_tails_and_clustering_sharpe1_15vol).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- the code on screen
def drawdown_mc(sharpe, rng, vol=0.15, years=10, paths=2000):
    n = years * 252
    r = sharpe * vol / 252 + vol / np.sqrt(252) * rng.standard_normal((paths, n))   # daily returns, true Sharpe known
    wealth = np.cumprod(1 + r, axis=1)
    peak = np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1)                    # the peak includes your starting $1
    dd = wealth / peak - 1                                                           # always between -1 and 0
    run = np.zeros(paths, dtype=int)
    longest = np.zeros(paths, dtype=int)
    for t in range(n):                                                               # longest stretch below a peak
        run = np.where(dd[:, t] < 0, run + 1, 0)
        longest = np.maximum(longest, run)
    worst = dd.min(axis=1)
    return {"median max drawdown": np.median(worst), "bad-luck (90th pct) drawdown": np.percentile(worst, 10),
            "chance of a 20%+ drawdown": (worst < -0.20).mean(), "median days under water": int(np.median(longest))}


def gain_to_recover(loss):
    return loss / (1 - loss)                      # after losing `loss`, the gain needed to get back to the peak
# ---------------------------------------------------------------- end of the code on screen


def main():
    ref = json.load(open(os.path.join(HERE, "..", "outputs", "L1", "sharpe_math.json")))["monte_carlo_10y_vol15"]
    rng = np.random.default_rng(5)
    print("true Sharpe | median max DD | bad-luck DD (90th) | chance of 20%+ DD | median days under water (years)")
    ok = True
    for s in (0.5, 1.0, 2.0):
        res = drawdown_mc(s, rng)
        print(f"{s:>11} | {res['median max drawdown']:>12.1%} | {res['bad-luck (90th pct) drawdown']:>18.1%} | {res['chance of a 20%+ drawdown']:>17.1%} |"
              f" {res['median days under water']:>5} days ({res['median days under water'] / 252:.1f} years)")
        r = ref[str(s)]
        ok &= (round(100 * res["median max drawdown"], 1) == r["median_max_dd_pct"] and res["median days under water"] == r["median_longest_underwater_days"]
               and round(100 * res["chance of a 20%+ drawdown"], 1) == r["prob_at_least_one_20pct_drawdown_pct"])
    print("matches outputs/L1/sharpe_math.json:", ok)
    print("\ngain needed to recover:", {f"{int(l * 100)}% loss": f"+{gain_to_recover(l):.0%}" for l in (0.10, 0.20, 0.33, 0.50, 0.70)})


if __name__ == "__main__":
    main()
