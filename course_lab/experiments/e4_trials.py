"""E4.2 experiment: p-values, trial counts and the hurdle a searched-for result must clear.

Run (numpy + pandas only, about 8 s):
    python3 course_lab/experiments/e4_trials.py

Reproduces the 1,000 zero-skill coin-flip timing strategies of outputs/L1/random_strategies.json
EXACTLY (same seed 11, same construction as l1_experiments.exp_random; asserted below) and then adds
the statistics that file does not contain. Writes to course_lab/outputs/L1/e4/ :
  trials_summary.json      headline numbers (t-stat and p-value of the best of 1,000, how many of 1,000
                           look "significant", the best of the first 20, false-discovery arithmetic,
                           t-stats of the planted momentum and reversal books)
  trials_best_of_n.csv     expected best Sharpe of N zero-skill strategies (bootstrap from the 1,000), with 5th-95th percentile
  trials_hurdle.csv        t and Sharpe needed to beat N tries (Bonferroni, two-sided 5%), 5-year record
  trials_coinflip_sharpes.csv  the 1,000 Sharpes and t-stats

Definitions
  years       = number of daily returns / 252 (4.996 here)
  t           = Sharpe * sqrt(years)         [MATH: mean / (sd / sqrt(n)) for i.i.d. returns]
  p (2-sided) = erfc(|t| / sqrt(2))
  hurdle(N)   = Phi^-1(1 - 0.025 / N)        [MATH: Bonferroni, family-wise 5%, two-sided]
  best-of-N   = bootstrap: draw N of the 1,000 Sharpes with replacement, keep the maximum, average 3,000 times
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
L1 = os.path.join(HERE, "..", "outputs", "L1")
ND = NormalDist()


def p_two_sided(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2.0))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()

    # ---- 1. reproduce the 1,000 coin-flip strategies exactly -----------------------------
    rng = np.random.default_rng(11)
    T = len(g.mkt)
    m = g.mkt[T - 5 * 252:T]
    sharpes = []
    for _ in range(1000):
        flips = rng.random(len(m)) < 1 / 20                    # a regime flip about every 20 days: zero skill
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        x = side[:-1] * m[1:]                                  # position set yesterday, earns today
        sharpes.append(x.mean() / x.std() * math.sqrt(252))
    sh = np.array(sharpes)
    n_days = len(m) - 1
    years = n_days / 252
    ref = json.load(open(os.path.join(L1, "random_strategies.json")))["coin_flip_timing_5y"]
    assert round(float(sh.max()), 2) == ref["best_sharpe"] == 1.69
    assert int((sh > 1).sum()) == ref["count_sharpe_above_1"] == 16
    assert int((sh > 0.5).sum()) == ref["count_sharpe_above_0_5"] == 155
    assert round(float(np.median(sh)), 2) == ref["median_sharpe"]

    t_all = sh * math.sqrt(years)
    best = float(sh.max())
    t_best = best * math.sqrt(years)
    sig_two_sided = int((np.abs(t_all) > 1.96).sum())
    sig_positive = int((t_all > 1.96).sum())
    sd_cross = float(sh.std())

    pd.DataFrame({"strategy": np.arange(1, 1001), "sharpe": np.round(sh, 4), "t_stat": np.round(t_all, 4)}).to_csv(
        os.path.join(OUT, "trials_coinflip_sharpes.csv"), index=False)

    # ---- 2. what a lab notebook sees if it only tried 20 ideas ---------------------------
    first20 = sh[:20]
    best20 = float(first20.max())
    t20 = best20 * math.sqrt(years)
    rng2 = np.random.default_rng(21)
    best20_draws = np.array([rng2.choice(sh, 20, replace=False).max() for _ in range(4000)])

    # ---- 3. expected best-of-N: bootstrap vs formula -------------------------------------
    rng3 = np.random.default_rng(22)
    curve = []
    for N in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]:
        draws = np.array([rng3.choice(sh, N, replace=True).max() for _ in range(3000)])
        curve.append({"n_tries": N, "expected_best_sharpe_simulated": round(float(draws.mean()), 2),
                      "p5": round(float(np.percentile(draws, 5)), 2), "p95": round(float(np.percentile(draws, 95)), 2)})
    pd.DataFrame(curve).to_csv(os.path.join(OUT, "trials_best_of_n.csv"), index=False)

    # ---- 4. the hurdle for N tries (Bonferroni, two-sided 5%) ----------------------------
    hurdle = []
    for N in [1, 5, 10, 20, 50, 100, 500, 1000]:
        tN = ND.inv_cdf(1 - 0.025 / N)
        hurdle.append({"n_tries": N, "required_t": round(tN, 2), "required_sharpe_5y_record": round(tN / math.sqrt(years), 2),
                       "required_sharpe_12y_record": round(tN / math.sqrt(12), 2)})
    pd.DataFrame(hurdle).to_csv(os.path.join(OUT, "trials_hurdle.csv"), index=False)
    h1000 = ND.inv_cdf(1 - 0.025 / 1000)
    p_t3 = p_two_sided(3.0)
    n_for_t3 = 0.05 / p_t3

    # ---- 5. false-discovery arithmetic [MATH, illustrative base rates] --------------------
    alpha, power = 0.05, 0.80
    fdr = []
    for base in [0.01, 0.05, 0.10, 0.25]:
        real_sig = base * power
        fake_sig = (1 - base) * alpha
        fdr.append({"share_of_ideas_that_are_real": base, "share_of_significant_results_that_are_real": round(real_sig / (real_sig + fake_sig), 3)})

    # ---- 6. significant is not profitable: the planted books ------------------------------
    cs = json.load(open(os.path.join(L1, "cost_sensitivity.json")))["rows"]
    yrs12 = 12.0
    books = {}
    for key, label in [("reversal_5d_daily", "reversal_5d"), ("momentum_120_5_weekly", "momentum_120_5")]:
        gross, net = cs[key]["0x"]["sharpe"], cs[key]["1x"]["sharpe"]
        books[label] = {"gross_sharpe": gross, "gross_t": round(gross * math.sqrt(yrs12), 2), "gross_p_two_sided": round(p_two_sided(gross * math.sqrt(yrs12)), 4),
                        "net_sharpe": net, "net_t": round(net * math.sqrt(yrs12), 2), "net_p_two_sided": round(p_two_sided(net * math.sqrt(yrs12)), 4)}

    summary = {
        "n_strategies": 1000, "true_skill": 0, "years_per_strategy": round(years, 3), "days_per_strategy": n_days,
        "best_sharpe": round(best, 2), "best_t": round(t_best, 2), "best_p_two_sided": p_two_sided(t_best),
        "best_one_in": round(1 / p_two_sided(t_best)),
        "sharpe_sd_across_strategies": round(sd_cross, 3), "one_over_sqrt_years": round(1 / math.sqrt(years), 3),
        "count_abs_t_above_1p96": sig_two_sided, "count_t_above_1p96_positive_side": sig_positive,
        "share_abs_t_above_1p96_pct": round(sig_two_sided / 10, 1),
        "count_sharpe_above_1": int((sh > 1).sum()), "count_sharpe_above_0_5": int((sh > 0.5).sum()),
        "hurdle_t_for_1000_tries": round(h1000, 2), "hurdle_sharpe_for_1000_tries_5y": round(h1000 / math.sqrt(years), 2),
        "strategies_clearing_1000_try_hurdle": int((t_all > h1000).sum()),
        "first_20_best_sharpe": round(best20, 2), "first_20_best_t": round(t20, 2), "first_20_best_p_two_sided": round(p_two_sided(t20), 4),
        "first_20_best_index": int(first20.argmax() + 1),
        "random_20_best_sharpe_median": round(float(np.median(best20_draws)), 2),
        "t_equal_3_two_sided_p": round(p_t3, 5), "t_equal_3_is_bonferroni_n": round(n_for_t3, 1),
        "false_discovery_table_alpha5_power80": fdr,
        "planted_books_t_stats_12y": books,
        "note": "Zero-skill strategies by construction. [SIM] + [MATH]. Base rates in false_discovery_table are illustrative assumptions.",
    }
    with open(os.path.join(OUT, "trials_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"years {years:.3f}; best Sharpe {best:.2f}, t {t_best:.2f}, p {p_two_sided(t_best):.5f} (one in {1 / p_two_sided(t_best):,.0f})")
    print(f"|t|>1.96: {sig_two_sided} of 1000 ({sig_two_sided / 10:.1f}%), positive side {sig_positive}; Sharpe sd {sd_cross:.3f} vs 1/sqrt(years) {1 / math.sqrt(years):.3f}")
    print(f"first 20: best Sharpe {best20:.2f} (strategy #{first20.argmax() + 1}), t {t20:.2f}, p {p_two_sided(t20):.4f}; median best-of-20 over random subsets {np.median(best20_draws):.2f}")
    print(pd.DataFrame(curve).to_string(index=False))
    print(pd.DataFrame(hurdle).to_string(index=False))
    print(f"t=3 -> p {p_t3:.5f} -> Bonferroni N = {n_for_t3:.1f}; hurdle for 1000 tries t {h1000:.2f}; clearing it: {summary['strategies_clearing_1000_try_hurdle']}")
    print(pd.DataFrame(fdr).to_string(index=False))
    print(json.dumps(books, indent=1))


if __name__ == "__main__":
    main()
