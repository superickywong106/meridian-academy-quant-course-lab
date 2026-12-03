"""E4.4 experiment: how deep and how long a GOOD strategy hurts, and what a drawdown tells you.

Run (numpy + pandas only, about 25 s):
    python3 course_lab/experiments/e4_drawdowns.py

Normal i.i.d. daily returns unless stated. Writes to course_lab/outputs/L1/e4/ :
  drawdown_summary.json        headline numbers
  drawdown_sample_paths.csv    20 simulated 10-year paths of a TRUE Sharpe-1, 15%-vol strategy (month-end wealth)
  drawdown_underwater_path.csv month-end drawdown of the path whose max drawdown is closest to the median
  drawdown_vol_scaling.csv     median and 90th-percentile worst drawdown vs volatility at Sharpe 1 (10 years)
  drawdown_by_horizon.csv      distribution of the worst drawdown vs track-record length (Sharpe 1, 15% vol)
  drawdown_as_evidence.csv     chance of a given worst drawdown in a 3-year record if the true Sharpe is 1, 0.5, 0
  drawdown_pod_touch.csv       chance a book touches a -5% / -7.5% drawdown within 1 and 3 years vs its volatility
                               (additive P&L on a fixed capital base, as in research/quant/R3 section 5.5)

Part 1 reproduces outputs/L1/sharpe_math.json (seed 5; asserted below), so the numbers in the lesson are the
same numbers the course already carries. Parts 2 to 6 are new.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")
L1 = os.path.join(HERE, "..", "outputs", "L1")


def paths(sr: float, vol: float, years: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
    d = years * 252
    mu, sd = sr * vol / 252, vol / math.sqrt(252)
    return mu + sd * rng.standard_normal((n_paths, d))


def dd_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Max drawdown (negative fraction) and longest time under water (days) for each row of daily returns."""
    w = np.cumprod(1 + x, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((x.shape[0], 1)), w], axis=1), axis=1)[:, 1:]
    dd = w / peak - 1
    under = dd < 0
    longest = np.zeros(x.shape[0], dtype=int)
    cur = np.zeros(x.shape[0], dtype=int)
    for t in range(x.shape[1]):
        cur = np.where(under[:, t], cur + 1, 0)
        longest = np.maximum(longest, cur)
    return dd.min(axis=1), longest


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    sm = json.load(open(os.path.join(L1, "sharpe_math.json")))["monte_carlo_10y_vol15"]

    # ---- 1. reproduce sharpe_math.json (seed 5, 2,000 paths per Sharpe, 10 years) -----------------
    rng = np.random.default_rng(5)
    base = {}
    for s in (0.5, 1.0, 2.0):
        x = paths(s, 0.15, 10, 2000, rng)
        mdd, uw = dd_stats(x)
        base[str(s)] = {"median_max_dd_pct": round(100 * float(np.median(mdd)), 1),
                        "p90_worst_max_dd_pct": round(100 * float(np.percentile(mdd, 10)), 1),
                        "p95_worst_max_dd_pct": round(100 * float(np.percentile(mdd, 5)), 1),
                        "median_longest_underwater_days": int(np.median(uw)),
                        "p90_longest_underwater_days": int(np.percentile(uw, 90)),
                        "prob_at_least_one_20pct_drawdown_pct": round(100 * float((mdd < -0.20).mean()), 1)}
        for key in ("median_max_dd_pct", "p90_worst_max_dd_pct", "median_longest_underwater_days", "prob_at_least_one_20pct_drawdown_pct"):
            assert base[str(s)][key] == sm[str(s)][key], (s, key, base[str(s)][key], sm[str(s)][key])
        if s == 1.0:
            x1, mdd1, uw1 = x, mdd, uw

    # ---- 2. sample paths and one underwater curve --------------------------------------------------
    w = np.cumprod(1 + x1[:20], axis=1)
    ends = np.arange(20, 2520, 21)
    cols = {f"path_{i + 1:02d}": w[i, ends] for i in range(20)}
    df = pd.DataFrame(cols)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    df.round(4).to_csv(os.path.join(OUT, "drawdown_sample_paths.csv"))
    med = float(np.median(mdd1))
    pick = int(np.argmin(np.abs(mdd1 - med)))
    wp = np.cumprod(1 + x1[pick])
    ddp = wp / np.maximum.accumulate(np.concatenate([[1.0], wp]))[1:] - 1
    und = pd.DataFrame({"wealth": wp[ends], "drawdown": ddp[ends]})
    und.index = df.index
    und.round(4).to_csv(os.path.join(OUT, "drawdown_underwater_path.csv"))
    # the in-range path: report its own numbers so the lesson can quote them
    example = {"path_index_in_2000": pick, "max_dd_pct": round(100 * float(ddp.min()), 1), "longest_underwater_days": int(uw1[pick]),
               "final_wealth": round(float(wp[-1]), 2)}

    # ---- 3. drawdown scales with volatility (Sharpe 1, 10 years) -----------------------------------
    rng3 = np.random.default_rng(8)
    scal = []
    for vol in (0.05, 0.10, 0.15, 0.20):
        x = paths(1.0, vol, 10, 2000, rng3)
        mdd, _ = dd_stats(x)
        p90 = 100 * float(np.percentile(mdd, 10))
        scal.append({"vol_pct": int(vol * 100), "median_max_dd_pct": round(100 * float(np.median(mdd)), 1), "p90_worst_max_dd_pct": round(p90, 1),
                     "p90_dd_per_point_of_vol": round(abs(p90) / (vol * 100), 2)})
    pd.DataFrame(scal).to_csv(os.path.join(OUT, "drawdown_vol_scaling.csv"), index=False)
    per_vol = abs(base["1.0"]["p90_worst_max_dd_pct"]) / 15.0                      # 32.6 / 15
    budget = {f"{b}pct": round(b / per_vol, 1) for b in (10, 15, 20)}                # vol that keeps the p90 drawdown inside b%

    # ---- 4. what the same strategy does with fat tails and volatility clustering --------------------
    rng4 = np.random.default_rng(9)
    P, D = 2000, 2520
    h = np.zeros((P, D))
    for t in range(1, D):
        h[:, t] = 0.985 * h[:, t - 1] + 0.06 * rng4.standard_normal(P)
    var_h = 0.06 ** 2 / (1 - 0.985 ** 2)
    vm = np.exp(h - var_h)                                                          # GTM-style volatility multiplier
    shock = rng4.standard_t(4, size=(P, D)) / math.sqrt(4 / 2)                       # unit-variance Student-t, 4 d.o.f.
    sd = 0.15 / math.sqrt(252)
    xc = 1.0 * 0.15 / 252 + sd * np.sqrt(vm) * shock
    mdd_c, uw_c = dd_stats(xc)
    clustered = {"median_max_dd_pct": round(100 * float(np.median(mdd_c)), 1), "p90_worst_max_dd_pct": round(100 * float(np.percentile(mdd_c, 10)), 1),
                 "median_longest_underwater_days": int(np.median(uw_c)),
                 "prob_at_least_one_20pct_drawdown_pct": round(100 * float((mdd_c < -0.20).mean()), 1),
                 "realised_sharpe_mean_of_paths": round(float(np.mean(xc.mean(axis=1) / xc.std(axis=1, ddof=1) * math.sqrt(252))), 2)}

    # ---- 5. a drawdown is evidence: worst drawdown in a 3-year record vs the true Sharpe -------------
    rng5 = np.random.default_rng(10)
    ev = []
    dist3 = {}
    for s in (1.0, 0.5, 0.0):
        x = paths(s, 0.15, 3, 10000, rng5)
        mdd, uw = dd_stats(x)
        dist3[s] = mdd
        for thr in (0.15, 0.20, 0.25, 0.30):
            ev.append({"true_sharpe": s, "worst_drawdown_at_least_pct": int(thr * 100), "chance_in_3y_record_pct": round(100 * float((mdd <= -thr).mean()), 1)})
    pd.DataFrame(ev).to_csv(os.path.join(OUT, "drawdown_as_evidence.csv"), index=False)
    horizon = []
    for yrs in (1, 3, 5, 10):
        x = paths(1.0, 0.15, yrs, 4000, np.random.default_rng(11 + yrs))
        mdd, uw = dd_stats(x)
        horizon.append({"years": yrs, "median_max_dd_pct": round(100 * float(np.median(mdd)), 1), "p90_pct": round(100 * float(np.percentile(mdd, 10)), 1),
                        "p95_pct": round(100 * float(np.percentile(mdd, 5)), 1), "p99_pct": round(100 * float(np.percentile(mdd, 1)), 1),
                        "median_longest_underwater_days": int(np.median(uw))})
    pd.DataFrame(horizon).to_csv(os.path.join(OUT, "drawdown_by_horizon.csv"), index=False)

    # ---- 6. pod-style limits: chance a book touches -5% / -7.5% (additive P&L on fixed capital) ------
    rng6 = np.random.default_rng(12)
    touch = []
    for vol in (0.03, 0.05, 0.08):
        for sr in (1.0,):
            for yrs in (1, 3):
                d = yrs * 252
                mu, sd = sr * vol / 252, vol / math.sqrt(252)
                res = {5: 0, 7.5: 0}
                n_paths = 20000
                x = mu + sd * rng6.standard_normal((n_paths, d))
                cum = np.cumsum(x, axis=1)
                peak = np.maximum.accumulate(np.concatenate([np.zeros((n_paths, 1)), cum], axis=1), axis=1)[:, 1:]
                depth = (peak - cum).max(axis=1)
                touch.append({"vol_pct": int(vol * 100), "sharpe": sr, "years": yrs,
                              "touch_5pct_dd_chance_pct": round(100 * float((depth >= 0.05).mean()), 1),
                              "touch_7p5pct_dd_chance_pct": round(100 * float((depth >= 0.075).mean()), 1)})
    pd.DataFrame(touch).to_csv(os.path.join(OUT, "drawdown_pod_touch.csv"), index=False)

    # ---- 7. recovery arithmetic [MATH] ------------------------------------------------------------------
    recovery = [{"loss_pct": d, "gain_needed_pct": round(100 * (d / 100) / (1 - d / 100), 1)} for d in (10, 20, 33, 50, 70)]

    summary = {
        "assumptions": "normal i.i.d. daily returns, 15% annual vol, 10 years, 2,000 paths per Sharpe, seed 5 (reproduces sharpe_math.json)",
        "base_case_by_true_sharpe": base,
        "median_path_example_sharpe1": example,
        "years_underwater_sharpe1_median": round(base["1.0"]["median_longest_underwater_days"] / 252, 1),
        "years_underwater_sharpe2_median": round(base["2.0"]["median_longest_underwater_days"] / 252, 1),
        "drawdown_per_point_of_vol_p90_sharpe1": round(per_vol, 2),
        "vol_that_keeps_p90_drawdown_inside_budget_pct": budget,
        "fat_tails_and_clustering_sharpe1_15vol": clustered,
        "recovery_arithmetic": recovery,
        "three_year_record_sharpe1_worst_dd_percentiles_pct": {k: round(100 * float(np.percentile(dist3[1.0], q)), 1)
                                                               for k, q in [("median", 50), ("p90", 10), ("p95", 5), ("p99", 1)]},
        "touch_table": touch,
    }
    with open(os.path.join(OUT, "drawdown_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print("base:", json.dumps(base, indent=1))
    print("example median path:", example)
    print(pd.DataFrame(scal).to_string(index=False))
    print("vol that keeps p90 DD inside budget:", budget, "per-vol", round(per_vol, 2))
    print("fat tails + clustering:", clustered)
    print(pd.DataFrame(ev).pivot(index="worst_drawdown_at_least_pct", columns="true_sharpe", values="chance_in_3y_record_pct"))
    print(pd.DataFrame(horizon).to_string(index=False))
    print(pd.DataFrame(touch).to_string(index=False))
    print(pd.DataFrame(recovery).to_string(index=False))


if __name__ == "__main__":
    main()
