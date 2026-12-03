"""I6.5 demo: 'naive first'. Before a forecaster gets any more of your time it must beat tomorrow = 0, the historical mean and 'tomorrow = today' out of sample,
and its licence must allow the use you have in mind. Two gates, 60 lines.

Run (Python 3.12+, numpy + pandas; about 5 seconds; after `python3 course_lab/experiments/i6_tsfm_baselines.py` for the ceiling):
    python3 course_lab/demos/i6_5_naive_first.py

NO foundation model is run here. The candidate is a STAND-IN (the mean of the last 20 returns) so the gate has something to judge; swap in your own forecast
array to test a real model. Data: the Ground-Truth Market's daily market factor. Part 2 prints the licence facts from research/quant/R2 section C6 (README level, tag [P]);
re-read each licence file on filming day.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gtm  # noqa: E402

START = 252


def r2(y, f, ref):
    """Out-of-sample R2 against a reference forecast: 1 - SSE(model) / SSE(reference). Positive = beats the reference."""
    return 1 - float(((y - f) ** 2).sum()) / float(((y - ref) ** 2).sum())


def naive_first(y: np.ndarray, forecast: np.ndarray, hist_mean: np.ndarray, last_value: np.ndarray) -> dict:
    zero = np.zeros_like(y)
    res = {"vs_zero": r2(y, forecast, zero), "vs_hist_mean": r2(y, forecast, hist_mean), "vs_last_value": r2(y, forecast, last_value)}
    res["verdict"] = "CONTINUE" if all(v > 0 for v in (res["vs_zero"], res["vs_hist_mean"])) else "STOP: does not beat tomorrow = 0 / the historical mean"
    return res


g = gtm.generate()
m = g.mkt
y = m[1:][START:]                                           # tomorrow's market return, scored from Y01
hist_mean = (np.cumsum(m) / np.arange(1, len(m) + 1))[:-1][START:]
last_value = m[:-1][START:]
stand_in = np.convolve(m, np.ones(20) / 20, mode="full")[: len(m)][:-1][START:]      # mean of the last 20 returns (a smooth, plausible-looking forecast)
num = np.cumsum(m[:-1] * m[1:])
phi = np.concatenate([[0.0], num[:-1] / np.cumsum(m[:-1] ** 2)[:-1]])
print("PART 1  naive first (market factor, %d days scored; R2 values in percent)" % len(y))
for name, f in (("tomorrow = 0", np.zeros_like(y)), ("historical mean", hist_mean), ("tomorrow = today", last_value), ("AR(1), expanding", (phi * m[:-1])[START:]), ("stand-in: mean of last 20", stand_in)):
    out = naive_first(y, f, hist_mean, last_value)
    print(f"  {name:<28} vs zero {100 * out['vs_zero']:9.3f}   vs hist mean {100 * out['vs_hist_mean']:9.3f}   vs last value {100 * out['vs_last_value']:9.3f}   {out['verdict'] if name.startswith('stand') else ''}")
ceil = os.path.join(HERE, "..", "outputs", "L2", "i6", "tsfm_summary.json")
if os.path.exists(ceil):
    c = json.load(open(ceil))["ceiling"]
    print(f"  ceiling on the stock panel: a forecaster that KNOWS both planted effects explains {c['oracle_r2_vs_zero_pct']:.4f}% of tomorrow's variance; 1% would be {c['r2_of_1_pct_is_x_times_the_ceiling']:.0f}x that")

LICENCES = {  # (code, weights, use note) as recorded in research/quant/R2 C6, README level [P]
    "Chronos": ("Apache-2.0", "Apache-2.0", "README makes no statement about finance"),
    "TimesFM 2.5 and earlier": ("Apache-2.0", "Apache-2.0", "not an officially supported Google product"),
    "TimesFM 3.0": ("Apache-2.0", "NON-COMMERCIAL, non-production", "commercial use via authorized Google Cloud services"),
    "Moirai": ("Apache-2.0", "see README", "README: for research purposes only in support of an academic paper"),
}


def licence_gate(model: str, intended: str) -> str:
    code, weights, note = LICENCES[model]
    if intended == "production" and ("NON-COMMERCIAL" in weights.upper() or "research purposes only" in note):
        return "BLOCK for production: " + (weights if "NON" in weights.upper() else note)
    return "read the licence file before use (" + weights + ")"


print("\nPART 2  licence gate (R2 section C6, README level)")
for model in LICENCES:
    print(f"  {model:<26} production: {licence_gate(model, 'production')}")
