"""E4.3 experiment: five ways one Sharpe number lies.

Run (numpy + pandas only, about 10 s):
    python3 course_lab/experiments/e4_sharpe_games.py

Uses gtm (read-only) and the course toolkit quantkit (read-only). Seed 3, evaluation from index 252.
Writes to course_lab/outputs/L1/e4/ :
  sharpe_games_summary.json    headline numbers for all five lies
  sharpe_se_table.csv          standard error and 95% interval of a Sharpe vs years of data [MATH]
  sharpe_by_horizon.csv        Sharpe measured at 1, 5, 21-day horizons: raw vs smoothed marks [SIM]
  sharpe_shuffle_paths.csv     month-end wealth of the real order and of two shuffled orders [SIM]

The five lies (lesson E4.3):
  1 Too few years        SE(Sharpe) ~ sqrt((1 + SR^2/2) / years)                           [MATH, i.i.d. approximation]
  2 The wrong clock      smoothed / stale marks inflate the daily Sharpe by about sqrt(k)  [SIM: k-day average of the market]
  3 Blind to tails       a seller of insurance shows a lovely Sharpe until the claim day   [toy simulation, NOT the GTM]
  4 Blind to the path    the same returns in another order: same Sharpe, other drawdown   [SIM: shuffles of the market]
  5 Blind to costs       gross Sharpe with no turnover next to it                          [SIM: cost_sensitivity.json]

The option-seller in lie 3 is a small synthetic extension defined in this file (seed 7). It is labelled
"toy option-seller, illustrative" everywhere it appears.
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
sys.path.insert(0, os.path.join(HERE, "..", "toolkit"))
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")
L1 = os.path.join(HERE, "..", "outputs", "L1")
START = 252


def sharpe_at_horizon(x: np.ndarray, h: int) -> float:
    """Sharpe from non-overlapping h-day compounded blocks, annualised with sqrt(252/h)."""
    n = len(x) // h
    blocks = np.prod(1 + x[: n * h].reshape(n, h), axis=1) - 1
    return float(blocks.mean() / blocks.std(ddof=1) * math.sqrt(252 / h))


def lag1_autocorr(x: np.ndarray) -> float:
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def sortino(x: np.ndarray) -> float:
    down = math.sqrt(float((np.minimum(x, 0.0) ** 2).mean()))
    return float(x.mean() / down * math.sqrt(252)) if down > 0 else float("inf")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    x = g.mkt[START:]
    n = len(x)
    years = n / 252
    sr = qk.sharpe(x)
    base = gtm.stats(x)
    assert base["sharpe"] == 0.5 and base["max_dd_pct"] == -46.9 and base["longest_underwater_days"] == 922

    # ---- lie 1: error bars -----------------------------------------------------------------
    rows = []
    for s in (0.5, 1.0):
        for y in (1, 3, 5, 12):
            se = math.sqrt((1 + s * s / 2) / y)
            rows.append({"true_sharpe": s, "years": y, "standard_error": round(se, 2),
                         "ci95_low": round(s - 1.96 * se, 2), "ci95_high": round(s + 1.96 * se, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sharpe_se_table.csv"), index=False)
    se_mkt = math.sqrt((1 + sr * sr / 2) / years)
    sm = json.load(open(os.path.join(L1, "sharpe_math.json")))
    year_ret = [float(np.prod(1 + x[i * 252:(i + 1) * 252]) - 1) for i in range(12)]
    losing_years = [f"Y{i + 1:02d}" for i, r in enumerate(year_ret) if r < 0]

    # ---- lie 2: wrong clock (smoothing) ----------------------------------------------------
    def smooth(k: int) -> np.ndarray:
        # k-day average of daily returns: the mean is unchanged, the daily noise is averaged away
        return pd.Series(x).rolling(k).mean().dropna().to_numpy()

    hz = []
    for label, series in [("raw daily returns", x), ("5-day average marks", smooth(5)), ("21-day average marks", smooth(21))]:
        hz.append({"series": label, "sharpe_daily_clock": round(qk.sharpe(series), 2), "sharpe_5day_clock": round(sharpe_at_horizon(series, 5), 2),
                   "sharpe_21day_clock": round(sharpe_at_horizon(series, 21), 2), "lag1_autocorr": round(lag1_autocorr(series), 2),
                   "sortino": round(sortino(series), 2)})
    pd.DataFrame(hz).to_csv(os.path.join(OUT, "sharpe_by_horizon.csv"), index=False)

    # ---- lie 3: blind to tails (toy option-seller) -----------------------------------------
    rng = np.random.default_rng(7)
    gain, noise, p_claim, claim = 0.0005, 0.0015, 1 / 750, -0.06
    N_REC, DAYS = 10000, 756                                           # 10,000 three-year records
    r = gain + noise * rng.standard_normal((N_REC, DAYS))
    hit = rng.random((N_REC, DAYS)) < p_claim
    r = np.where(hit, claim, r)
    no_event = ~hit.any(axis=1)
    sr_rec = r.mean(axis=1) / r.std(axis=1, ddof=1) * math.sqrt(252)
    mean_d = gain * (1 - p_claim) + claim * p_claim
    var_d = (noise ** 2 + gain ** 2) * (1 - p_claim) + claim ** 2 * p_claim - mean_d ** 2
    true_sr = mean_d / math.sqrt(var_d) * math.sqrt(252)
    q_rec = np.array([qk.max_drawdown(row) for row in r[:2000]])
    seller = {
        "toy_rules": "earn +0.05%/day +- 0.15% noise; with probability 1/750 per day a claim of -6%",
        "true_long_run_sharpe": round(true_sr, 2),
        "records": N_REC, "record_length_years": 3,
        "share_of_records_with_no_claim_day": round(float(no_event.mean()), 3),
        "median_sharpe_of_claim_free_records": round(float(np.median(sr_rec[no_event])), 2),
        "median_sharpe_of_records_with_a_claim": round(float(np.median(sr_rec[~no_event])), 2),
        "median_sharpe_all_records": round(float(np.median(sr_rec)), 2),
        "share_of_claim_free_records_with_zero_down_months": None,
        "claim_day_in_quiet_sigmas": round(abs(claim) / noise, 0),
        "median_max_drawdown_pct_3y": round(float(np.median(q_rec)) * 100, 1),
        "sortino_of_a_claim_free_record_median": round(float(np.median([sortino(row) for row in r[no_event][:300]])), 1),
    }
    # down months in claim-free records (21-day blocks)
    blocks = r[no_event][:1000].reshape(-1, 36, 21)
    month = np.prod(1 + blocks, axis=2) - 1
    seller["share_of_claim_free_records_with_zero_down_months"] = round(float(((month < 0).sum(axis=1) == 0).mean()), 2)
    seller["avg_down_months_in_claim_free_36"] = round(float((month < 0).sum(axis=1).mean()), 2)

    # ---- lie 4: blind to the path ------------------------------------------------------------
    rng4 = np.random.default_rng(13)
    dd, uw = [], []
    paths = {}
    for i in range(1000):
        sh = rng4.permutation(x)
        dd.append(qk.max_drawdown(sh))
        uw.append(qk.longest_underwater_days(sh))
        if i < 2:
            paths[f"shuffle_{i + 1}"] = (np.cumprod(1 + sh), qk.sharpe(sh), qk.max_drawdown(sh), qk.longest_underwater_days(sh))
    dd, uw = np.array(dd), np.array(uw)
    real_dd, real_uw = qk.max_drawdown(x), qk.longest_underwater_days(x)
    wealth = np.cumprod(1 + x)
    ends = np.arange(20, n, 21)
    curves = pd.DataFrame({"real_order": wealth[ends], "shuffle_1": paths["shuffle_1"][0][ends], "shuffle_2": paths["shuffle_2"][0][ends]})
    curves.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(curves))]
    curves.index.name = "month"
    curves.round(4).to_csv(os.path.join(OUT, "sharpe_shuffle_paths.csv"))
    lev = {}
    for L in (1, 2, 3):
        y = L * x
        lev[f"{L}x"] = {"sharpe": round(qk.sharpe(y), 2), "max_dd_pct": round(qk.max_drawdown(y) * 100, 1)}
    # shuffle with the largest and smallest drawdown among first 1000 are not used: the two shown are the first two draws
    path4 = {
        "sharpe_real_order": round(sr, 2), "max_dd_real_order_pct": round(real_dd * 100, 1), "longest_underwater_real_order_days": real_uw,
        "shuffles": 1000, "sharpe_every_shuffle": "identical (same numbers, different order)",
        "max_dd_shuffled_median_pct": round(float(np.median(dd)) * 100, 1),
        "max_dd_shuffled_p5_p95_pct": [round(float(np.percentile(dd, 5)) * 100, 1), round(float(np.percentile(dd, 95)) * 100, 1)],
        "longest_underwater_shuffled_median_days": int(np.median(uw)),
        "longest_underwater_shuffled_p5_p95_days": [int(np.percentile(uw, 5)), int(np.percentile(uw, 95))],
        "share_of_shuffles_with_dd_at_least_as_deep_as_real_pct": round(float((dd <= real_dd).mean()) * 100, 1),
        "shuffle_1": {"sharpe": round(paths["shuffle_1"][1], 2), "max_dd_pct": round(paths["shuffle_1"][2] * 100, 1), "longest_underwater_days": paths["shuffle_1"][3]},
        "shuffle_2": {"sharpe": round(paths["shuffle_2"][1], 2), "max_dd_pct": round(paths["shuffle_2"][2] * 100, 1), "longest_underwater_days": paths["shuffle_2"][3]},
        "leverage": lev,
    }

    # ---- lie 5: blind to costs ----------------------------------------------------------------
    cs = json.load(open(os.path.join(L1, "cost_sensitivity.json")))["rows"]
    costs = {k: {"gross_sharpe": v["0x"]["sharpe"], "net_sharpe": v["1x"]["sharpe"], "turnover_x_per_year": v["annual_turnover_x"]} for k, v in cs.items()}

    summary = {
        "market": {"sharpe": round(sr, 2), "years": round(years, 1), "standard_error": round(se_mkt, 2),
                   "ci95": [round(sr - 1.96 * se_mkt, 2), round(sr + 1.96 * se_mkt, 2)], "sortino": round(sortino(x), 2),
                   "annual_returns_pct": [round(r * 100, 1) for r in year_ret], "losing_years": losing_years,
                   "losing_years_count": len(losing_years)},
        "p_losing_year_pct_by_sharpe": sm["prob_losing_year_pct_by_sharpe"],
        "lie1_error_bars": rows,
        "lie2_wrong_clock": hz,
        "lie3_toy_option_seller": seller,
        "lie4_same_sharpe_other_path": path4,
        "lie5_gross_vs_net": costs,
    }
    with open(os.path.join(OUT, "sharpe_games_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"market Sharpe {sr:.2f} over {years:.0f} years: SE {se_mkt:.2f}, 95% interval {sr - 1.96 * se_mkt:.2f} to {sr + 1.96 * se_mkt:.2f}; Sortino {sortino(x):.2f}")
    print("annual returns %:", [round(r * 100, 1) for r in year_ret], "losing years:", losing_years)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(hz).to_string(index=False))
    print(json.dumps(seller, indent=1))
    print(json.dumps(path4, indent=1))
    print(json.dumps(costs, indent=1))


if __name__ == "__main__":
    main()
