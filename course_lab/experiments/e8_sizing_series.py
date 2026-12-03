"""E8.1 experiment: the curves behind "volatility targeting the market: Sharpe 0.50 -> 0.63, max drawdown -46.9% -> -26.7%".

Run (numpy + pandas only, about 6 s):
    python3 course_lab/experiments/e8_sizing_series.py

Reads gtm read-only. Seed 3, evaluation from index 252 (Y01-Y12, 3,024 days).
Writes to course_lab/outputs/L1/e8/ :
  vol_target_curves_monthly.csv   at each 21-day month end: growth of $1 raw vs vol-targeted, the rolling 60-day annualised
                                  volatility of each, the drawdown of each, and the leverage in force that day
  window_sweep.json               the dial with 5 / 10 / 20 / 60-day windows (4 trials: count them in your trial log)

The dial is exactly the one in outputs/L1/sizing.json (target 10% annual vol, trailing 60-day std LAGGED ONE DAY, leverage cap 3x);
the script asserts it reproduces sizing.json (Sharpe 0.50 -> 0.63, max drawdown -46.9% -> -26.7%, rolling vol ranges).
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [LAB, os.path.join(LAB, "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e8")
START = 252


def dial(x: np.ndarray, target=0.10, window=60, cap=3.0):
    rv = pd.Series(x).rolling(window).std().shift(1).to_numpy() * math.sqrt(252)
    with np.errstate(divide="ignore", invalid="ignore"):
        lev = np.clip(np.nan_to_num(target / rv, nan=0.0, posinf=0.0), 0.0, cap)
    return lev * x, lev


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    x = g.mkt
    y, lev = dial(x)
    ref = json.load(open(os.path.join(LAB, "outputs", "L1", "sizing.json")))["vol_targeting"]["market_long_only"]
    assert qk.tear_sheet(x, start=START) == ref["raw"] and qk.tear_sheet(y, start=START) == ref["vol_targeted_10pct"], "drifted from sizing.json"

    def roll(a):
        return pd.Series(a[START:]).rolling(60).std() * math.sqrt(252) * 100

    wr, wt = np.cumprod(1 + x[START:]), np.cumprod(1 + y[START:])
    ddr = wr / np.maximum.accumulate(wr) - 1
    ddt = wt / np.maximum.accumulate(wt) - 1
    df = pd.DataFrame({"raw_growth": wr, "targeted_growth": wt, "raw_rolling_vol_pct": roll(x).to_numpy(), "targeted_rolling_vol_pct": roll(y).to_numpy(),
                       "raw_drawdown_pct": ddr * 100, "targeted_drawdown_pct": ddt * 100, "leverage": lev[START:]})
    df = df.iloc[np.arange(20, len(df), 21)].reset_index(drop=True)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    df.to_csv(os.path.join(OUT, "vol_target_curves_monthly.csv"), float_format="%.4f")

    sweep = {}
    for w in (5, 10, 20, 60):
        yy, ll = dial(x, window=w)
        ts = qk.tear_sheet(yy, start=START)
        sweep[f"{w}d"] = {"sharpe": ts["sharpe"], "max_dd_pct": ts["max_dd_pct"], "cagr_pct": ts["cagr_pct"], "mean_leverage": round(float(ll[START:].mean()), 2)}
    out = {"asset": "market factor return, net of nothing (zero cost)", "raw": qk.tear_sheet(x, start=START), "window_sweep": sweep,
           "note": "4 windows tried = 4 trials. Only the 60-day row is the one sizing.json reports."}
    with open(os.path.join(OUT, "window_sweep.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("raw", out["raw"])
    for k, v in sweep.items():
        print(k, v)
    print("leverage: mean %.2f min %.2f max %.2f" % (lev[START:].mean(), lev[START:].min(), lev[START:].max()))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
