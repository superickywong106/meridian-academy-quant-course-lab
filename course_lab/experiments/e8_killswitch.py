"""E8.4 experiment: what do yellow / orange / red drawdown lines cost, and what do they actually catch?

Run (numpy + pandas only, about 20 s):
    python3 course_lab/experiments/e8_killswitch.py

Reads gtm / strategies / toolkit.quantkit read-only (and the sleeve builder in e8_allocation.py). Seed 3, evaluation
from index 252 (Y01-Y12, 3,024 days). Writes to course_lab/outputs/L1/e8/ :
  kill_calibration.json   thresholds in units of the sleeve's own volatility, in-sample hits, healthy-vs-dead
                          bootstrap, the cost of the insurance (threshold sweep)
  kill_sweep.csv          the threshold sweep as a table
  momentum_drawdown_monthly.csv   the sleeve's drawdown from its peak: the worst day inside each 21-day month, and the three lines

SLEEVE UNDER TEST: the momentum long-short book, net of costs (Sharpe 0.54, vol 9.4%, max drawdown -16.0%).
In the Ground-Truth Market its edge is planted and NEVER decays, so every kill in the real-sample sweep is a FALSE kill by
construction. That is the point: a real strategy gives you no such certainty.

THRESHOLDS: drawdown from the sleeve's own equity peak, in multiples of its annual volatility (the E8.1 unit):
    yellow = -1.0 x vol, orange = -1.5 x vol, red = -2.0 x vol.   (a design choice; the experiment measures what it costs)

HEALTHY vs DEAD (block bootstrap, 21-day blocks drawn from the sleeve's own 3,024 net daily returns, 20,000 paths,
seeded). HEALTHY keeps the sleeve's real mean. DEAD subtracts the mean, so the edge is zero and everything else
(volatility, clustering, fat tails) is unchanged. For each path we ask: did the line get touched within 3 years? 6 years?
  trailing_12m_return trigger : the compounded last-252-day return is <= -1 x annual vol
  underwater trigger          : the equity curve has been below its peak for more than 1,008 days (4 years), 6-year horizon only

THRESHOLD SWEEP (real sample): flat after a kill for 63 days, then restart with the peak reset to the current equity.
The kill is evaluated at the close and takes effect the next day (no look-ahead).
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
sys.path[:0] = [LAB, os.path.join(LAB, "toolkit"), HERE]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import e8_allocation as alloc  # noqa: E402  (same momentum sleeve as the E8.5 / E8.6 book)

OUT = os.path.join(LAB, "outputs", "L1", "e8")
START = 252
MULTS = {"yellow": 1.0, "orange": 1.5, "red": 2.0}
N_PATHS, BLOCK, SEED = 20000, 21, 8
COOL = 63


def dd_paths(r: np.ndarray) -> np.ndarray:
    """Drawdown from the running peak (peak includes the starting 1.0) for every path; rows = paths."""
    w = np.cumprod(1.0 + r, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((r.shape[0], 1)), w], axis=1), axis=1)[:, 1:]
    return w / peak - 1.0


def boot(x: np.ndarray, days: int, rng) -> np.ndarray:
    nb = days // BLOCK
    starts = rng.integers(0, len(x) - BLOCK, (N_PATHS, nb))
    return x[(starts[:, :, None] + np.arange(BLOCK)).reshape(N_PATHS, nb * BLOCK)]


def longest_run(mask: np.ndarray) -> np.ndarray:
    """Longest consecutive run of True per row."""
    best = np.zeros(mask.shape[0], dtype=int)
    cur = np.zeros(mask.shape[0], dtype=int)
    for t in range(mask.shape[1]):
        cur = np.where(mask[:, t], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def trailing_return(r: np.ndarray, n=252) -> np.ndarray:
    w = np.cumprod(1.0 + r, axis=1)
    lag = np.concatenate([np.ones((r.shape[0], n)), w[:, :-n]], axis=1)
    return w / lag - 1.0


def touch_probs(r: np.ndarray, thr: dict, vol_a: float, with_underwater: bool) -> dict:
    dd = dd_paths(r)
    out = {k: round(float((dd.min(axis=1) <= t).mean() * 100), 1) for k, t in thr.items()}
    t12 = trailing_return(r)
    out["trailing_12m_return_below_minus_1_vol"] = round(float((t12.min(axis=1) <= -vol_a).mean() * 100), 1)
    if with_underwater:
        out["underwater_more_than_1008_days"] = round(float((longest_run(dd < 0) > 1008).mean() * 100), 1)
    return out


def kill_sweep(x: np.ndarray, thr: float, cool=COOL):
    out = np.zeros_like(x)
    wealth = peak = 1.0
    off_until, kills = -1, 0
    for t in range(len(x)):
        if t < off_until:
            continue                                                   # flat: the kill is on
        if t == off_until:
            peak = wealth                                              # restart with a fresh peak
        out[t] = x[t]
        wealth *= 1.0 + x[t]
        peak = max(peak, wealth)
        if wealth / peak - 1.0 <= thr:                                 # seen at the close, acted on from the next day
            off_until, kills = t + 1 + cool, kills + 1
    return out, kills


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    pnl = alloc.build_sleeves(g)
    net, _, _ = alloc.sleeve_frames(g, pnl[1])
    x = net["momentum"].fillna(0.0).to_numpy()[START:]
    vol_a = float(x.std(ddof=1) * math.sqrt(252))
    thr = {k: -m * vol_a for k, m in MULTS.items()}

    # ---- in-sample: where would the lines have been touched? ----
    wealth = np.cumprod(1 + x)
    dd = wealth / np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:] - 1
    ins = {k: {"threshold_pct": round(t * 100, 1), "touched": bool(dd.min() <= t),
               "days_below": int((dd <= t).sum()),
               "first_day_index": (int(np.argmax(dd <= t)) if (dd <= t).any() else None)} for k, t in thr.items()}

    dd_month = pd.Series(dd * 100).groupby(np.arange(len(dd)) // 21).min().iloc[:len(dd) // 21]
    dm = pd.DataFrame({"worst_drawdown_pct": dd_month.to_numpy(), "yellow_pct": thr["yellow"] * 100, "orange_pct": thr["orange"] * 100, "red_pct": thr["red"] * 100})
    dm.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(dm))]
    dm.index.name = "month"
    dm.to_csv(os.path.join(OUT, "momentum_drawdown_monthly.csv"), float_format="%.2f")

    # ---- healthy vs dead, bootstrap ----
    rng = np.random.default_rng(SEED)
    res = {"healthy": {}, "dead": {}}
    for label, series in (("healthy", x), ("dead", x - x.mean())):
        for years in (3, 6):
            paths = boot(series, 252 * years, rng)
            res[label][f"{years}_years"] = touch_probs(paths, thr, vol_a, with_underwater=(years == 6))
    # how long does the red line take on a dead strategy?
    dead6 = boot(x - x.mean(), 252 * 6, np.random.default_rng(SEED + 1))
    hit = dd_paths(dead6) <= thr["red"]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    detect = {"p_red_within_6_years_pct": round(float((first >= 0).mean() * 100), 1),
              "median_day_of_first_red_among_those_that_fire": int(np.median(first[first >= 0])),
              "median_years_of_first_red_among_those_that_fire": round(float(np.median(first[first >= 0])) / 252, 1)}

    # ---- the price of the insurance (real sample) ----
    rows = []
    base = qk.tear_sheet(x)
    for pct in (6, 8, 10, 12, 14, 16, 18, 20):
        o, k = kill_sweep(x, -pct / 100)
        ts = qk.tear_sheet(o)
        rows.append({"kill_at_drawdown_pct": -pct, "kills": k, "sharpe": ts["sharpe"], "cagr_pct": ts["cagr_pct"], "max_dd_pct": ts["max_dd_pct"],
                     "days_flat": int((o == 0).sum())})
    sweep = pd.DataFrame(rows).set_index("kill_at_drawdown_pct")
    sweep.to_csv(os.path.join(OUT, "kill_sweep.csv"), float_format="%.4f")
    best = sweep.sort_values("sharpe", ascending=False).iloc[0]

    cost_ref = json.load(open(os.path.join(LAB, "outputs", "L1", "cost_sensitivity.json")))["rows"]["momentum_120_5_weekly"]
    out = {
        "sleeve": "momentum 120/5 long-short, net of 1x costs, Y01-Y12",
        "sleeve_tear_sheet": base,
        "annual_vol_pct": round(vol_a * 100, 1),
        "thresholds_pct_of_sleeve_equity": {k: round(t * 100, 1) for k, t in thr.items()},
        "threshold_multiples_of_annual_vol": MULTS,
        "in_sample": ins,
        "bootstrap_probability_of_touching_pct": res,
        "dead_strategy_detection_by_red_line": detect,
        "insurance_cost_sweep": {"rule": f"flat for {COOL} days after a kill, then restart with a fresh peak",
                                 "never_kill": base, "rows": json.loads(sweep.reset_index().to_json(orient="records")),
                                 "best_sharpe_row": {"kill_at_drawdown_pct": int(best.name), "sharpe": float(best["sharpe"])}},
        "cost_slippage_reference": {"momentum_net_sharpe_at_1x_costs": cost_ref["1x"]["sharpe"],
                                    "momentum_net_sharpe_at_2x_costs": cost_ref["2x"]["sharpe"], "source": "outputs/L1/cost_sensitivity.json"},
        "settings": {"paths": N_PATHS, "block_days": BLOCK, "seed": SEED},
    }
    with open(os.path.join(OUT, "kill_calibration.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)

    print(f"momentum sleeve: vol {vol_a*100:.2f}%  thresholds {out['thresholds_pct_of_sleeve_equity']}  max DD {base['max_dd_pct']}%")
    print("in-sample:", json.dumps(ins))
    for label in ("healthy", "dead"):
        for y in ("3_years", "6_years"):
            print(f"P(touch within {y}) {label}:", res[label][y])
    print("dead strategy, red line:", detect)
    print(sweep.to_string())
    print("never kill:", base)
    print("best Sharpe row:", int(best.name), float(best["sharpe"]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
