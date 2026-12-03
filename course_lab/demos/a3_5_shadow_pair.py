"""A3.5 demo: the overlay-off / overlay-on pair, the truncation test for the overlay, and the pass rule.   (numpy + pandas; about 5 s)

    python3 course_lab/demos/a3_5_shadow_pair.py

Part A  a causal two-state dial (the E4.5 rule), the T+1 exposure, and a truncation test: cutting off the future must not change any past exposure
Part B  the pass rule fixed in advance: the 5th percentile of (overlay-on minus overlay-off) path Sharpe must be above zero
Part C  [SIM] the lesson's tables, read from course_lab/outputs/L3/a3/ (experiments/a3_5_overlays.py) and the Course 1 recaps (outputs/L1/sizing.json, ma_timing_grid.json)
Simulated data. Not investment advice.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, LAB)
OUT = os.path.join(LAB, "outputs", "L3", "a3")
import gtm  # noqa: E402


def dial_exposure(r, enter=0.8, leave=0.6, window=20, min_hist=120, stress=0.5):
    """Exposure for day t+1 decided at the close of t from PAST volatility only. exposure[t] is the exposure EARNED on day t (the T+1 rule)."""
    vol = pd.Series(r).rolling(window).std().to_numpy() * np.sqrt(252)
    first = np.flatnonzero(~np.isnan(vol))[0]
    flag = np.zeros(len(r), dtype=bool)
    for t in range(first + min_hist, len(r)):
        hi, lo = np.quantile(vol[first:t], [enter, leave])
        flag[t] = vol[t] > hi or (flag[t - 1] and vol[t] > lo)
    expo = np.ones(len(r))
    expo[1:] = np.where(flag[:-1], stress, 1.0)
    return expo


g = gtm.generate()
r = g.mkt
print("PART A  truncation test")
full = dial_exposure(r)
bad = []
for cut in (400, 1500, 2600):
    part = dial_exposure(r[:cut + 1])
    if not np.allclose(part[:cut + 1], full[:cut + 1]):
        bad.append(cut)
print("  exposure on days <= t identical when the future is cut off at t in (400, 1500, 2600):", not bad)
on, off = full * r, r
print(f"  market, Y01-Y12: overlay-off Sharpe {np.mean(off[252:]) / np.std(off[252:], ddof=1) * np.sqrt(252):.2f}, overlay-on {np.mean(on[252:]) / np.std(on[252:], ddof=1) * np.sqrt(252):.2f}, average exposure {full[252:].mean():.2f}  (E4.5: 0.50 vs 0.49)")


def passes(diff_paths, level=5.0):
    return bool(np.percentile(diff_paths, level) > 0)


print("\nPART B  the rule on made-up path differences")
print("  all 55 paths +0.02:", passes(np.full(55, 0.02)), "| 74% of paths positive but 5th percentile -0.015:", passes(np.r_[np.full(40, 0.06), np.full(15, -0.02)]))

print("\nPART C  [SIM]")
t = pd.read_csv(os.path.join(OUT, "ovl_table.csv"))
print(t[["target", "overlay", "overlay_off_sharpe", "net_sharpe", "flat_null_sharpe", "avg_exposure", "flips_per_year", "shifted_share_sharpe_at_least"]].round(2).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "ovl_cpcv.csv"))[["overlay", "target", "paths", "on_path_sharpe_mean", "off_path_sharpe_mean", "diff_mean", "diff_p05", "paths_where_overlay_wins_pct", "passes_rule"]].round(3).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "ovl_limits.csv")).round(2).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "ovl_crash.csv")).round(2).to_string(index=False))
sz = json.load(open(os.path.join(LAB, "outputs", "L1", "sizing.json")))["vol_targeting"]
ma = json.load(open(os.path.join(LAB, "outputs", "L1", "ma_timing_grid.json")))
print(f"  recap L1: vol targeting the market {sz['market_long_only']['raw']['sharpe']} -> {sz['market_long_only']['vol_targeted_10pct']['sharpe']}, max DD {sz['market_long_only']['raw']['max_dd_pct']} -> {sz['market_long_only']['vol_targeted_10pct']['max_dd_pct']};"
      f" the momentum book {sz['momentum_longshort_net']['raw']['sharpe']} -> {sz['momentum_longshort_net']['vol_targeted_10pct']['sharpe']}")
print(f"  recap L1: MA timing grid, {ma['share_beating_buy_hold_is_pct']}% of combos beat buy-and-hold in-sample vs {ma['share_beating_buy_hold_oos_pct']}% out-of-sample")
