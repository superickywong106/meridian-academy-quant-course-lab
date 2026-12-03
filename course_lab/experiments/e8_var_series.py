"""E8.3 experiment: the daily series behind "the VaR says 2.5%, the worst day was four times that".

Run (numpy + pandas only, about 6 s):
    python3 course_lab/experiments/e8_var_series.py

Reads gtm read-only. Seed 3, evaluation from index 252 (Y01-Y12, 3,024 days). The asset is the market factor return g.mkt.
Writes to course_lab/outputs/L1/e8/ :
  var_series_daily.csv       one row per day: market return, the normal 99% VaR line, a breach flag, and two "smarter" lines
                             (EWMA and rolling-historical, both using data up to YESTERDAY only)
  var_breach_summary.json    the headline numbers, expected-shortfall multiples, the named-stress table

The script asserts that it reproduces outputs/L1/var_tails.json (40 breaches vs 30.24 expected, VaR -2.52%, worst day -10.83%).

Definitions
  normal 99% VaR     mean - 2.326 x standard deviation of the 3,024 daily returns (in-sample, one number for the whole sample;
                     exactly l1_experiments.exp_var). A "breach" is a day with a return below it.
  expected shortfall (ES) the average return on the breach days (what a breach costs on average).
  EWMA VaR           -2.326 x sigma_t where sigma_t^2 = 0.94 sigma_{t-1}^2 + 0.06 r_{t-1}^2 (RiskMetrics style; known at close t-1).
  historical VaR     the 1st percentile of the previous 504 daily returns (known at close t-1).
  named stress       a scenario with a name and a date range, stated in the same units as the VaR.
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
sys.path[:0] = [LAB]
import gtm  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e8")
START = 252
Z99 = 2.326


def lr_breach_test(breaches: np.ndarray, p: float = 0.01) -> dict:
    """Likelihood-ratio test that the breach frequency equals p (chi-square, 1 degree of freedom). p-value = erfc(sqrt(LR/2))."""
    n, k = len(breaches), int(breaches.sum())
    ph = k / n
    ll0 = (n - k) * math.log(1 - p) + k * math.log(p)
    ll1 = (n - k) * math.log(1 - ph) + (k * math.log(ph) if k else 0.0)
    lr = -2 * (ll0 - ll1)
    return {"breaches": k, "expected": round(p * n, 2), "lr": round(lr, 2), "p_value": round(math.erfc(math.sqrt(lr / 2)), 4)}


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    full = pd.Series(g.mkt)
    x = full.iloc[START:].reset_index(drop=True)
    var_n = float(-Z99 * x.std(ddof=0) + x.mean())                       # exp_var uses x.std() with ddof=0 (numpy default)
    br = (x < var_n)

    ref = json.load(open(os.path.join(LAB, "outputs", "L1", "var_tails.json")))
    assert round(100 * var_n, 2) == ref["normal_var99_pct"] and int(br.sum()) == ref["breaches"], "drifted from var_tails.json"
    assert round(100 * float(x.min()), 2) == ref["worst_day_pct"]

    ewma_sd = (full ** 2).ewm(alpha=0.06, adjust=False).mean().shift(1) ** 0.5
    var_ewma = (-Z99 * ewma_sd)[START:].reset_index(drop=True)
    var_hist = full.rolling(504).quantile(0.01).shift(1)[START:].reset_index(drop=True)
    b_ewma, b_hist = (x < var_ewma), (x < var_hist)

    daily = pd.DataFrame({"market_return_pct": x * 100, "normal_var99_pct": var_n * 100, "breach": br.astype(int),
                          "ewma_var99_pct": var_ewma * 100, "historical_var99_pct": var_hist * 100})
    daily.index = np.arange(1, len(x) + 1)
    daily.index.name = "day"
    daily.to_csv(os.path.join(OUT, "var_series_daily.csv"), float_format="%.4f")

    es = float(x[br].mean())
    log = np.log1p(full)
    r10 = np.expm1(log.rolling(10).sum())
    r10e = r10.iloc[START:]
    worst10_end = int(r10e.idxmin())
    crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year)
    crash_ret = float(np.prod(1 + g.mkt[crash0:crash0 + g.cfg.crash_days]) - 1)
    wealth = np.cumprod(1 + x.to_numpy())
    max_dd = float((wealth / np.maximum.accumulate(wealth) - 1).min())
    worst_day_idx = int(x.idxmin())
    stress = [
        {"name": "Worst day repeats", "when": f"evaluation day {worst_day_idx + 1} (full-sample index {worst_day_idx + START})", "loss_pct": round(100 * float(x.min()), 2)},
        {"name": "Worst 10 trading days in the sample", "when": f"the 10 days ending at full-sample index {worst10_end}", "loss_pct": round(100 * float(r10e.min()), 2)},
        {"name": "Replay of the synthetic crash window", "when": f"the {g.cfg.crash_days} days from full-sample index {crash0} (Y05)", "loss_pct": round(100 * crash_ret, 2)},
        {"name": "Market peak-to-trough", "when": "Y01-Y12", "loss_pct": round(100 * max_dd, 2)},
    ]
    for s in stress:
        s["multiple_of_1_day_var"] = round(s["loss_pct"] / (100 * var_n), 1)
    out = {
        "days": len(x), "normal_var99_pct": round(100 * var_n, 2), "breaches": int(br.sum()), "expected_breaches": round(0.01 * len(x), 2),
        "breach_test_normal_var": lr_breach_test(br.to_numpy()),
        "breach_test_ewma_var": lr_breach_test(b_ewma.to_numpy()),
        "breach_test_historical_504d_var": lr_breach_test(b_hist.to_numpy()),
        "expected_shortfall_pct": round(100 * es, 2), "expected_shortfall_over_var": round(es / var_n, 2),
        "worst_day_pct": round(100 * float(x.min()), 2), "worst_day_over_var": round(float(x.min()) / var_n, 2),
        "worst_day_in_sigmas": ref["worst_day_in_sigmas"], "days_beyond_4_sigma": ref["days_beyond_4_sigma"],
        "normal_expected_days_beyond_4_sigma": ref["normal_expected_days_beyond_4_sigma"],
        "ten_day": {"sqrt10_scaled_var_pct": round(100 * var_n * math.sqrt(10), 2), "worst_10_day_loss_pct": round(100 * float(r10e.min()), 2),
                    "worst_over_scaled_var": round(float(r10e.min()) / (var_n * math.sqrt(10)), 2)},
        "breaches_inside_the_45_day_synthetic_crash": int(br.iloc[crash0 - START: crash0 - START + g.cfg.crash_days].sum()),
        "worst_day_inside_the_synthetic_crash": bool(crash0 <= worst_day_idx + START < crash0 + g.cfg.crash_days),
        "named_stress_table": stress,
    }
    with open(os.path.join(OUT, "var_breach_summary.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "named_stress_table"}, indent=1))
    for s in stress:
        print(f"  stress: {s['name']:<38}{s['loss_pct']:>8.2f}%   {s['multiple_of_1_day_var']:>5.1f}x the 1-day VaR   ({s['when']})")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
