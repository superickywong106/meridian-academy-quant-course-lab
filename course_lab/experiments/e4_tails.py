"""E4.1 experiment: fat tails in the Ground-Truth Market.

Run (numpy + pandas only, about 5 s):
    python3 course_lab/experiments/e4_tails.py

Reads gtm / strategies read-only. Seed 3, evaluation from index 252 (Y01-Y12, 3,024 days).
Writes to course_lab/outputs/L1/e4/ :
  tails_summary.json          headline numbers (kurtosis, worst day in sigmas, leverage arithmetic,
                              diversification, correlation by trailing-vol tenth)
  tails_table.csv             days below -k sigma: actual vs what a normal distribution expects
  tails_hist.csv              histogram of daily market returns in sigma units vs the normal curve
  tails_days_beyond_4sigma.csv  the seven days that fell more than 4 sigma

Definitions (same as l1_experiments.exp_var, so the 7-day / 0.096 / -9.9 sigma numbers match
outputs/L1/var_tails.json):
  sigma   = standard deviation of the 3,024 daily market returns (ddof = 0), i.e. UNCONDITIONAL
  k sigma = k * sigma below zero. "Beyond 4 sigma" counts the DOWN side only, as var_tails.json does.
  Normal expectation = N * Phi(-k), Phi computed with math.erfc so it stays accurate far out in the tail.
  Conditional sigma = RiskMetrics-style EWMA (lambda 0.94) of squared returns through t-1 only.

The Ground-Truth Market's tails are PLANTED (Student-t, 4 degrees of freedom shocks plus volatility
clustering plus one crash in Y05). Nothing here is a statement about real markets.
"""
from __future__ import annotations

import json
import math
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import gtm  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")
START = 252
ND = NormalDist()


def phi(z: float) -> float:
    """Standard normal CDF that stays accurate far out in the tail (erfc, not 1 + erf)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    full = g.mkt
    x = full[START:]
    n = len(x)
    sd = float(x.std())
    ann_vol = sd * math.sqrt(252)

    # ---- 1. tail count table: actual vs normal ------------------------------------------
    var_tails = json.load(open(os.path.join(HERE, "..", "outputs", "L1", "var_tails.json")))
    rows = []
    for k in range(1, 7):
        actual_dn = int((x < -k * sd).sum())
        actual_up = int((x > k * sd).sum())
        expected = n * phi(-k)
        rows.append({"k_sigma": k, "days_down_actual": actual_dn, "days_up_actual": actual_up,
                     "normal_expects_one_side": round(expected, 4),
                     "actual_over_normal_down": round(actual_dn / expected, 2)})
    assert rows[3]["days_down_actual"] == var_tails["days_beyond_4_sigma"] == 7
    assert round(rows[3]["normal_expects_one_side"], 3) == var_tails["normal_expected_days_beyond_4_sigma"]

    # ---- 2. conditional sigma (EWMA through t-1) ----------------------------------------
    lam = 0.94
    var = np.zeros(len(full))
    var[0] = float(full[:20].var())
    for t in range(1, len(full)):
        var[t] = lam * var[t - 1] + (1 - lam) * full[t - 1] ** 2
    sig = np.sqrt(var)
    z_cond = (full / sig)[START:]
    cond = {int(k): int((z_cond < -k).sum()) for k in range(2, 6)}
    for r in rows:
        r["days_down_after_scaling_by_ewma_vol"] = cond.get(r["k_sigma"], "")

    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tails_table.csv"), index=False)

    # ---- 3. histogram in sigma units vs normal ------------------------------------------
    edges = np.arange(-10.0, 8.01, 0.5)
    counts, _ = np.histogram(x / sd, bins=edges)
    norm_exp = [n * (phi(b) - phi(a)) for a, b in zip(edges[:-1], edges[1:])]
    pd.DataFrame({"bin_lo_sigma": edges[:-1], "bin_hi_sigma": edges[1:], "days": counts,
                  "normal_expects": np.round(norm_exp, 4)}).to_csv(os.path.join(OUT, "tails_hist.csv"), index=False)

    # ---- 4. the days beyond -4 sigma -----------------------------------------------------
    crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year) - START
    crash1 = crash0 + g.cfg.crash_days
    idx = np.where(x < -4 * sd)[0]
    days = []
    for i in idx:
        days.append({"eval_year": f"Y{i // 252 + 1:02d}", "day_of_year": int(i % 252 + 1), "return_pct": round(float(x[i] * 100), 2),
                     "sigma_multiple": round(float(x[i] / sd), 1),
                     "multiple_of_ewma_vol": round(float(z_cond[i]), 1), "inside_crash_window": bool(crash0 <= i < crash1)})
    pd.DataFrame(days).to_csv(os.path.join(OUT, "tails_days_beyond_4sigma.csv"), index=False)
    worst_i = int(x.argmin())

    # ---- 5. the normal model's verdict on the worst day, and leverage arithmetic [MATH] --
    worst = float(x.min())
    p_normal = phi(worst / sd)
    years_between = 1 / p_normal / 252
    lev_wipeout = 1 / abs(worst)
    loss_budget = 0.5
    cap = loss_budget / abs(worst)
    cap_15 = loss_budget / (1.5 * abs(worst))
    cap_20 = loss_budget / (2.0 * abs(worst))
    normal_worst_expected_sigma = ND.inv_cdf(1 / n)

    # ---- 6. diversification and correlation ---------------------------------------------
    never = [i for i in range(g.sid.shape[1]) if (g.sid[:, i] == g.sid[0, i]).all()]
    rng = np.random.default_rng(4)
    pick = rng.choice(never, 100, replace=False)
    R = g.r[START:, pick]
    assert not np.isnan(R).any()
    port = R.mean(axis=1)
    order = np.argsort(x)
    worst5 = order[: int(round(0.05 * n))]

    def avg_corr(m: np.ndarray) -> float:
        c = np.corrcoef(m.T)
        k = c.shape[0]
        return float((c.sum() - k) / (k * (k - 1)))

    tv = pd.Series(full).rolling(20).std().shift(1).to_numpy()[START:]   # information through t-1 only
    tv_order = np.argsort(tv)
    tenth = int(round(0.10 * n))
    div = {
        "stocks_in_basket": 100,
        "avg_pairwise_corr_all_days": round(avg_corr(R), 2),
        "avg_pairwise_corr_calmest_tenth_by_trailing_vol": round(avg_corr(R[tv_order[:tenth]]), 2),
        "avg_pairwise_corr_stormiest_tenth_by_trailing_vol": round(avg_corr(R[tv_order[-tenth:]]), 2),
        "portfolio_move_over_avg_stock_move_all_days": round(float(np.abs(port).mean() / np.abs(R).mean()), 2),
        "portfolio_move_over_avg_stock_move_worst5pct_days": round(float(np.abs(port[worst5]).mean() / np.abs(R[worst5]).mean()), 2),
        "share_of_stocks_down_all_days": round(float((R < 0).mean()), 3),
        "share_of_stocks_down_worst5pct_days": round(float((R[worst5] < 0).mean()), 3),
        "stocks_down_on_the_worst_day": int((R[worst_i] < 0).sum()),
        "avg_stock_return_on_worst_day_pct": round(float(R[worst_i].mean() * 100), 2),
    }

    summary = {
        "days": n, "daily_sigma_pct": round(sd * 100, 3), "annual_vol_pct": round(ann_vol * 100, 1),
        "excess_kurtosis": round(float(pd.Series(x).kurt()), 2), "skew": round(float(pd.Series(x).skew()), 2),
        "worst_day_pct": round(worst * 100, 2), "worst_day_sigma": round(worst / sd, 1),
        "worst_day_year": f"Y{worst_i // 252 + 1:02d}", "worst_day_day_of_year": int(worst_i % 252 + 1),
        "worst_day_inside_crash_window": bool(crash0 <= worst_i < crash1),
        "worst_day_ewma_vol_annual_pct": round(float(sig[worst_i + START] * math.sqrt(252) * 100), 1),
        "worst_day_in_ewma_sigmas": round(float(z_cond[worst_i]), 1),
        "best_day_pct": round(float(x.max() * 100), 2),
        "year_of_worst_day_market_return_pct": round(float(np.prod(1 + x[worst_i // 252 * 252:(worst_i // 252 + 1) * 252] ) * 100 - 100), 1),
        "days_beyond_minus_4_sigma": int(len(idx)), "of_which_inside_crash_window": int(sum(d["inside_crash_window"] for d in days)),
        "days_beyond_plus_4_sigma": rows[3]["days_up_actual"],
        "days_beyond_minus_4_ewma_sigma": cond[4],
        "normal_expected_worst_day_in_sigma_over_12y": round(normal_worst_expected_sigma, 2),
        "normal_expected_worst_day_pct_over_12y": round(normal_worst_expected_sigma * sd * 100, 2),
        "normal_probability_of_worst_day_or_worse": p_normal,
        "normal_years_between_such_days": years_between,
        "rolling_60d_vol_range_annual_pct": json.load(open(os.path.join(HERE, "..", "outputs", "L1", "sizing.json")))
        ["vol_targeting"]["market_long_only"]["rolling_vol_range_raw_pct"],
        "leverage_that_one_worst_day_wipes_out_x": round(lev_wipeout, 1),
        "leverage_cap_50pct_loss_budget_x": round(cap, 1),
        "leverage_cap_if_next_worst_is_1p5x_sample_worst_x": round(cap_15, 1),
        "leverage_cap_if_next_worst_is_2x_sample_worst_x": round(cap_20, 1),
        "var99_normal_pct": var_tails["normal_var99_pct"], "var99_breaches": var_tails["breaches"],
        "var99_expected_breaches": var_tails["expected_breaches"], "empirical_q01_pct": var_tails["empirical_q01_pct"],
        "diversification": div,
        "note": "Tails are planted (Student-t df=4 shocks, volatility clustering, one crash in Y05). [SIM] only.",
    }
    with open(os.path.join(OUT, "tails_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"sigma {sd * 100:.3f}%/day = {ann_vol * 100:.1f}%/yr; excess kurtosis {summary['excess_kurtosis']}")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"worst day {summary['worst_day_pct']}% = {summary['worst_day_sigma']} sigma in {summary['worst_day_year']} day {summary['worst_day_day_of_year']}"
          f" (in crash window: {summary['worst_day_inside_crash_window']}); that year the market returned {summary['year_of_worst_day_market_return_pct']}%")
    print(f"normal: P(worst or worse) = {p_normal:.2e}; one such day every {years_between:.2e} years; normal expects worst of 3,024 days at {normal_worst_expected_sigma:.2f} sigma = {summary['normal_expected_worst_day_pct_over_12y']}%")
    print("days beyond -4 sigma:")
    print(pd.DataFrame(days).to_string(index=False))
    print(f"leverage: wipe-out at {lev_wipeout:.1f}x; 50% budget cap {cap:.1f}x; at 1.5x worst {cap_15:.1f}x; at 2x worst {cap_20:.1f}x")
    print("diversification:", json.dumps(div))


if __name__ == "__main__":
    main()
