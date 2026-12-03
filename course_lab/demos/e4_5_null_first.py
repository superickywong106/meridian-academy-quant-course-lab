"""E4.5 demo: a two-state risk dial, and the two nulls it must beat before you believe it.

Run (numpy + pandas; about 10 s):
    python3 course_lab/demos/e4_5_null_first.py

Input: the Ground-Truth Market's daily return (g.mkt), seed 3, evaluation years Y01-Y12 (3,024 days; the first 252 days are
warm-up for the volatility history). The market has a real volatility regime and no directional predictability, by design.
The dial's settings (stress above the expanding 80th percentile of 20-day volatility, off below the 60th, half exposure in
stress) were fixed BEFORE looking at any result. The 3 x 3 grid of nearby settings is in outputs/L1/e4/regimes_grid.csv.
The demo ends by checking its headline numbers against outputs/L1/e4/regimes_summary.json (produced by
course_lab/experiments/e4_regimes.py).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "toolkit"))
import quantkit as qk  # noqa: E402


# ---------------------------------------------------------------- the code on screen
def stress_flag(r, enter=0.80, leave=0.60, window=20, min_hist=120):
    """True = stress. The thresholds use PAST volatility only (expanding window), and 'leave' < 'enter' stops flip-flopping."""
    vol = pd.Series(r).rolling(window).std().to_numpy() * np.sqrt(252)
    first = np.flatnonzero(~np.isnan(vol))[0]
    flag = np.zeros(len(r), dtype=bool)
    for t in range(first + min_hist, len(r)):
        hi, lo = np.quantile(vol[first:t], [enter, leave])       # days BEFORE t
        flag[t] = vol[t] > hi or (flag[t - 1] and vol[t] > lo)
    return flag


def dial(r, flag, stress_exposure=0.5):
    exposure = np.ones(len(r))
    exposure[1:] = np.where(flag[:-1], stress_exposure, 1.0)     # today's flag sizes TOMORROW (the T+1 rule)
    return exposure * r, exposure


def null_flat(r, exposure):
    return exposure.mean() * r                                    # same average risk, no regimes at all


def null_shifted(r, flag, n=2000, seed=31):
    """Rotate the flag sequence in time: same share of stress days, same persistence, alignment with returns destroyed."""
    rng = np.random.default_rng(seed)
    sharpes = [qk.sharpe(dial(r, np.roll(flag, int(k)))[0][252:]) for k in rng.integers(252, len(r) - 252, size=n)]
    return np.array(sharpes)
# ---------------------------------------------------------------- end of the code on screen


def main():
    import gtm
    full = gtm.generate().mkt
    flag = stress_flag(full)
    r_dial, expo = dial(full, flag)
    x, r_dial_e, expo_e = full[252:], r_dial[252:], expo[252:]
    print(f"stress days: {flag[252:].mean():.1%}   average exposure of the dial: {expo_e.mean():.2f}")
    print(f"{'':<34}{'Sharpe':>7}{'vol':>7}{'max DD':>9}")
    for label, r in [("buy-and-hold (one regime)", x), (f"flat null, constant {expo_e.mean():.2f}", null_flat(x, expo_e)), ("two-state dial", r_dial_e)]:
        print(f"{label:<34}{qk.sharpe(r):>7.2f}{qk.annualized_vol(r):>7.1%}{qk.max_drawdown(r):>9.1%}")
    nul = null_shifted(full, flag)
    print(f"2,000 shifted-label dials: Sharpe median {np.median(nul):.2f}, 90% range {np.percentile(nul, 5):.2f} to {np.percentile(nul, 95):.2f};"
          f" {100 * (nul >= qk.sharpe(r_dial_e)).mean():.0f}% do at least as well as the real dial")
    ref = json.load(open(os.path.join(HERE, "..", "outputs", "L1", "e4", "regimes_summary.json")))
    d = [r for r in ref["overlay_table"] if r["strategy"].startswith("Two-state DIAL")][0]
    print("matches outputs/L1/e4/regimes_summary.json:", d["sharpe"] == round(qk.sharpe(r_dial_e), 2) and d["max_dd_pct"] == round(qk.max_drawdown(r_dial_e) * 100, 1))


if __name__ == "__main__":
    main()
