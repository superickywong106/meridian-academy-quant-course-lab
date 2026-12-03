"""I2.3 multiple testing and the deflated Sharpe ratio: haircut your best result.

Run (numpy + pandas only, about 1 minute, deterministic):
    python3 course_lab/experiments/i2_deflated_sharpe.py

Every case below is "the best of N things we tried":
  coin_flips     the best of 1,000 zero-skill timing strategies, 5 years (Course 1, outputs/L1/random_strategies.json)
  breakout_60    the best IN-SAMPLE (Y01-Y06) of Course 1's 60 breakout settings: published 0.17  (parameter_mining.json)
  ma_50          the best IN-SAMPLE (Y01-Y06) of Course 1's 50 moving-average timing rules: published 0.83  (ma_timing_grid.json)
  ma_50_active   the same 50 rules scored on their ACTIVE return over buy-and-hold (the right bar for a long/flat market timer)
  momentum_28    the best FULL-PERIOD (Y01-Y12) of E10's 28 momentum cells: published 0.78  (e10/trial_counter.json)
  momentum_n89   the same winner, with N = 89 taken from E10's trial registry (capstone_trials.csv) and the spread of Sharpes
                 taken from the 28 momentum cells
For each: observed Sharpe, expected best Sharpe of N skill-free trials (SR0), the deflated Sharpe ratio (DSR), the t-statistic.
Two choices of the cross-trial spread are shown: the spread measured across the trials (the paper's V[SR_n]) and the pure
sampling-noise spread sqrt(252/T). Where trials differ by real cost drag, the measured spread overstates noise, so the DSR is conservative.
DSR is a probability that the true Sharpe exceeds SR0; read 0.95 as the usual bar. [MATH]: formulas live in evalkit/sharpe_stats.py.

Outputs (course_lab/outputs/L2/i2/):
  dsr_summary.json              everything below in one place
  dsr_cases.csv                 one row per case (chart table)
  dsr_expected_max_vs_n.csv     expected best Sharpe of N skill-free trials: formula vs simulated best-of-N from the 1,000 coin flips
  dsr_haircut_curve.csv         observed Sharpe -> SR0, DSR and the share of the Sharpe that is expected luck (5 years, N = 60 and 1,000)
  dsr_hurdle_table.csv          Sharpe needed for t = 3 by years of data [MATH]
  dsr_false_positive.csv        share of skill-free searches whose best result 'passes' at 0.95: raw vs deflated
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import (deflated_sharpe, deflated_sharpe_report, effective_n, expected_max_sharpe, moments, null_sharpe_std,  # noqa: E402
                     probabilistic_sharpe, sharpe_for_t, sharpe_ratio)

SPLIT_ROW = C.SPLIT - C.START                                       # first out-of-sample row (Y07)


def sr_all(M: np.ndarray) -> np.ndarray:
    return M.mean(0) / M.std(0, ddof=1) * np.sqrt(252)


def case(label: str, best: np.ndarray, trials: np.ndarray, n: int, matrix: np.ndarray | None, published: float) -> dict:
    r = deflated_sharpe_report(best, sr_all(trials), n_trials=n)
    pp = np.sqrt(252)
    noise_sd_pp = null_sharpe_std(len(best), 252) / pp
    sr_pp = sharpe_ratio(best)
    sk, ku = moments(best)
    sr0_noise = expected_max_sharpe(n, noise_sd_pp) * pp
    dsr_noise = deflated_sharpe(sr_pp, len(best), n, noise_sd_pp, sk, ku)
    out = {"label": label, "published_best_sharpe": published, "n_trials": n, "years": round(r["years"], 2), "observed_sharpe": round(r["sr_annual"], 2),
           "cross_trial_sd": round(r["sr_std_annual"], 2), "sr0_expected_best_of_n": round(r["sr0_annual"], 2), "dsr": round(r["dsr"], 3),
           "psr_vs_zero": round(r["psr_vs_zero"], 3), "t_stat": round(r["t_stat"], 2), "skew": round(r["skew"], 2), "kurtosis": round(r["kurt"], 2),
           "noise_only_sd": round(noise_sd_pp * pp, 2), "sr0_noise_only": round(sr0_noise, 2), "dsr_noise_only": round(dsr_noise, 3)}
    if matrix is not None:
        ne = effective_n(matrix)
        ne_n = max(1, int(round(ne)))
        out["effective_n"] = round(ne, 1)
        out["dsr_at_effective_n"] = round(deflated_sharpe(sr_pp, len(best), ne_n, r["sr_std_annual"] / pp, sk, ku), 3)
    return out


def main() -> None:
    t_start = time.time()
    g, pit = C.load_gtm()
    grids = C.build_grids(g, pit)
    C.verify_grids(grids)
    flips = C.coin_flip_returns(g)                                   # (1259, 1000)
    bo, ma, mo = grids["breakout"], grids["ma"], grids["momentum"]
    reg = pd.read_csv(os.path.join(C.L1, "e10", "capstone_trials.csv"))
    n_registry = len(reg)
    assert n_registry == 89

    cases = []
    # 1. best coin flip
    j = int(np.argmax(sr_all(flips)))
    cases.append(case("Best of 1,000 coin flips (5 years, zero skill)", flips[:, j], flips, 1000, flips, 1.69))
    # 2. breakout, in-sample
    B = bo.to_numpy()[:SPLIT_ROW]
    j = int(np.argmax(sr_all(B)))
    c = case("Best of 60 breakout settings, in-sample Y01-Y06", B[:, j], B, 60, B, 0.17)
    c["winner"] = bo.columns[j]
    cases.append(c)
    # 3. MA timing, in-sample
    A = ma.to_numpy()[:SPLIT_ROW]
    j = int(np.argmax(sr_all(A)))
    c = case("Best of 50 MA-timing rules, in-sample Y01-Y06", A[:, j], A, 50, A, 0.83)
    c["winner"] = ma.columns[j]
    c["oos_sharpe_y07_y12_of_winner"] = round(sharpe_ratio(ma.to_numpy()[SPLIT_ROW:, j], 252), 2)
    c["buy_hold_oos_sharpe_y07_y12"] = round(sharpe_ratio(g.mkt[C.SPLIT:], 252), 2)
    cases.append(c)
    # 3b. the same 50 rules judged against the right bar for a long/flat market timer: ACTIVE return over buy-and-hold
    bh = g.mkt[C.START:]
    Aact = A - bh[:SPLIT_ROW, None]
    j2 = int(np.argmax(sr_all(Aact)))
    c = case("Best of 50 MA-timing rules, ACTIVE vs buy-and-hold, in-sample", Aact[:, j2], Aact, 50, Aact, float(round(sr_all(Aact)[j2], 2)))
    c["winner"] = ma.columns[j2]
    c["oos_active_sharpe_y07_y12_of_winner"] = round(sharpe_ratio(ma.to_numpy()[SPLIT_ROW:, j2] - bh[SPLIT_ROW:], 252), 2)
    cases.append(c)
    # 4. momentum, full period, N = 28 and N = registry 89
    M = mo.to_numpy()
    j = int(np.argmax(sr_all(M)))
    c = case("Best of 28 momentum cells, 12 years", M[:, j], M, 28, M, 0.78)
    c["winner"] = mo.columns[j]
    cases.append(c)
    c = case("Same winner, N = 89 from the E10 registry", M[:, j], M, n_registry, M, 0.78)
    c["winner"] = mo.columns[j]
    cases.append(c)
    # 5. worst case for the spread: all 89 registry rows
    allsr = reg.net_sharpe_full.to_numpy()
    r_all = deflated_sharpe_report(M[:, j], allsr, n_trials=n_registry)
    registry_case = {"cross_trial_sd_all_89": round(r_all["sr_std_annual"], 2), "sr0": round(r_all["sr0_annual"], 2), "dsr": round(r_all["dsr"], 3),
                     "note": "SD across all 89 rows mixes families (reversal -8.37, short-hold breakouts): a conservative upper bound on the spread"}

    # --- expected max vs N: formula vs simulated best-of-N from the 1,000 coin flips
    sr_c = sr_all(flips)
    sd_c = float(sr_c.std(ddof=1))
    rng = np.random.default_rng(5)
    rows = []
    for n in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        best = np.array([sr_c[rng.choice(1000, n, replace=False)].max() for _ in range(2000)]) if n < 1000 else np.array([sr_c.max()])
        rows.append({"n_trials": n, "formula_expected_best": expected_max_sharpe(n, sd_c), "simulated_mean_best": float(best.mean()),
                     "simulated_p5": float(np.percentile(best, 5)), "simulated_p95": float(np.percentile(best, 95))})
    emx = pd.DataFrame(rows)

    # --- haircut curve (5 years of daily data, null spread, normal returns)
    curve = []
    T5 = 5 * 252
    for n in (60, 1000):
        sd_pp = null_sharpe_std(T5, 252) / np.sqrt(252)
        sr0 = expected_max_sharpe(n, sd_pp) * np.sqrt(252)
        for s in np.arange(0.5, 4.01, 0.25):
            d = deflated_sharpe(s / np.sqrt(252), T5, n, sd_pp)
            curve.append({"n_trials": n, "years": 5, "observed_sharpe": round(float(s), 2), "sr0": sr0, "dsr": d,
                          "sharpe_minus_sr0": s - sr0, "luck_share_of_sharpe_pct": 100 * min(sr0 / s, 1.0)})
    curve = pd.DataFrame(curve)

    hurdle = pd.DataFrame([{"years": y, "sharpe_for_t3": sharpe_for_t(3.0, y), "sharpe_for_t2": sharpe_for_t(2.0, y)} for y in (1, 2, 3, 5, 10, 12, 16)])

    # --- false positives: skill-free searches of N coin flips; does the BEST one 'pass' at 0.95?
    fp = []
    rng = np.random.default_rng(21)
    for n in (10, 50, 200):
        raw = dsr_hits = 0
        reps = 1500
        for _ in range(reps):
            pick = rng.choice(1000, n, replace=False)
            sub = flips[:, pick]
            sr_pp = sub.mean(0) / sub.std(0, ddof=1)
            k = int(np.argmax(sr_pp))
            sk, ku = moments(sub[:, k])
            raw += probabilistic_sharpe(sr_pp[k], 0.0, len(sub), sk, ku) > 0.95
            dsr_hits += deflated_sharpe(sr_pp[k], len(sub), n, float(sr_pp.std(ddof=1)), sk, ku) > 0.95
        fp.append({"n_trials_in_search": n, "searches": reps, "best_passes_raw_pct": 100 * raw / reps, "best_passes_dsr_pct": 100 * dsr_hits / reps})
    fp = pd.DataFrame(fp)

    cases_df = pd.DataFrame(cases)
    summary = {"cases": cases, "registry_all_89_spread": registry_case, "n_registry": n_registry,
               "coin_flip_sharpe_sd_across_1000": round(sd_c, 3), "coin_flip_sharpe_one_over_sqrt_years": round(null_sharpe_std(1259, 252), 3),
               "expected_max_vs_n": emx.round(3).to_dict("records"), "hurdle_table": hurdle.round(2).to_dict("records"),
               "haircut_curve_5y": curve.round(3).to_dict("records"), "false_positives": fp.round(1).to_dict("records"),
               "course1_references": {"best_in_sample_to_oos": {"breakout": [0.17, 0.36], "ma_timing": [0.83, 0.73], "momentum_blind_grid": [1.22, 0.26]}}}
    C.save_csv("dsr_cases.csv", cases_df.drop(columns=[c for c in ("winner",) if c in cases_df]).assign(winner=cases_df.get("winner")))
    C.save_csv("dsr_expected_max_vs_n.csv", emx)
    C.save_csv("dsr_haircut_curve.csv", curve)
    C.save_csv("dsr_hurdle_table.csv", hurdle)
    C.save_csv("dsr_false_positive.csv", fp)
    C.save_json("dsr_summary.json", summary)
    pd.set_option("display.width", 250)
    print(cases_df.to_string(index=False))
    print(registry_case)
    print(emx.round(2).to_string(index=False))
    print(curve[curve.observed_sharpe.isin([1.0, 1.5, 2.0, 3.0, 4.0])].round(2).to_string(index=False))
    print(hurdle.round(2).to_string(index=False))
    print(fp.round(1).to_string(index=False))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
