"""I2.5 bootstrap and reality checks: put error bars on your Sharpe.

Run (numpy + pandas only, about 1 minute, deterministic; seed fixed in the code):
    python3 course_lab/experiments/i2_bootstrap.py

  * 95% confidence intervals for annualised Sharpe from the stationary block bootstrap (evalkit.sharpe_ci, 5,000 resamples,
    mean block length = round(T^(1/3)) = 14 days unless stated) for: the 120/5 momentum book (net 0.54), Strategy Zero's
    point-in-time net result (0.01), the market (0.50) and E10's best momentum cell (0.78).
  * Block-length sensitivity for the momentum book (1 day = the naive iid bootstrap, up to 126 days).
  * The three stresses of Course 1 on the momentum book (2x costs, one more day of lag, without the crash year Y05), each with its own
    interval. The point values are asserted against E10 (autopsy.json): 2x = -0.23, +1 day = 0.61, without Y05 = 0.39.
  * White's reality check per family (best of K rules vs the family's natural benchmark; 2,000 resamples): is the BEST rule's edge
    more than the luck of having tried K rules?  momentum 28 vs cash; breakout 60 and MA-timing 50 vs buy-and-hold.
  * The 'sign-off row' for each of the three headline strategies: point estimate, 95% CI, N trials, DSR, PBO.

Outputs (course_lab/outputs/L2/i2/):
  bootstrap_summary.json, bootstrap_cases.csv, bootstrap_block_sensitivity.csv, bootstrap_dist_momentum.csv (histogram of 5,000 resampled Sharpes),
  bootstrap_stress.csv, bootstrap_reality_check.csv, signoff_rows.csv
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import bootstrap_sharpes, deflated_sharpe_report, pbo_cscv, reality_check, sharpe_ci, sharpe_ratio  # noqa: E402

N_BOOT, N_RC = 5000, 2000
SEED = 20261026                            # same seed as policy-v1 so every lesson shows the same interval
Y05 = slice(4 * 252, 5 * 252)


def sr(x):
    return sharpe_ratio(x, 252)


def sr_all(M):
    return M.mean(0) / M.std(0, ddof=1) * np.sqrt(252)


def main() -> None:
    t_start = time.time()
    g, pit = C.load_gtm()
    grids = C.build_grids(g, pit)
    C.verify_grids(grids)
    bo, ma, mo = grids["breakout"], grids["ma"], grids["momentum"]
    mom = mo["mom120_skip5"].to_numpy()
    sz = bo["high20_hold10"].to_numpy()
    mkt = g.mkt[C.START:]
    best_mom = mo["mom200_skip0"].to_numpy()
    T = len(mom)
    assert round(sr(sz), 2) == 0.01 and round(sr(mom), 2) == 0.54

    # ---- intervals
    cases = []
    for label, x in (("Momentum 120/5, net", mom), ("Strategy Zero (20/10), point-in-time, net", sz), ("Market buy-and-hold", mkt),
                     ("Best momentum cell 200/0 (picked from 28)", best_mom)):
        ci = sharpe_ci(x, n_boot=N_BOOT, seed=SEED)
        cases.append({"case": label, "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "se": ci["se"], "block_len": ci["block_len"],
                      "p_boot_sharpe_below_zero": ci["p_below_zero"], "years": T / 252, "t_stat": ci["point"] * np.sqrt(T / 252)})
    cases = pd.DataFrame(cases)

    # ---- block-length sensitivity (momentum book) + serial dependence
    sens = []
    for L in (1, 5, 10, 14, 21, 42, 63, 126):
        ci = sharpe_ci(mom, block_len=L, n_boot=N_BOOT, seed=SEED)
        sens.append({"block_len": L, "lo": ci["lo"], "hi": ci["hi"], "width": ci["hi"] - ci["lo"], "se": ci["se"]})
    sens = pd.DataFrame(sens)
    ac1 = float(np.corrcoef(mom[:-1], mom[1:])[0, 1])
    b = bootstrap_sharpes(mom, 14, N_BOOT, SEED)
    h, edges = np.histogram(b, bins=np.arange(-0.8, 1.81, 0.1))
    dist = pd.DataFrame({"bin_lo": edges[:-1], "bin_hi": edges[1:], "count": h, "share": h / len(b)})

    # ---- stresses on the momentum book (asserted against E10's autopsy)
    w = C.momentum_weights(g, pit, 120, 5)
    p2x = C.gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=2.0)["net"][C.START:]
    plag = C.gtm.pnl_from_weights(g, w, "t+2_open", cost_mult=1.0)["net"][C.START:]
    noy5 = np.delete(mom, np.arange(Y05.start, Y05.stop))
    assert (round(sr(p2x), 2), round(sr(plag), 2), round(sr(noy5), 2)) == (-0.23, 0.61, 0.39), (sr(p2x), sr(plag), sr(noy5))
    stress = []
    for label, x in (("1x costs (the headline)", mom), ("2x costs", p2x), ("one more day of lag (T+2 open)", plag), ("without the crash year (Y05)", noy5)):
        ci = sharpe_ci(x, n_boot=N_BOOT, seed=SEED)
        stress.append({"stress": label, "point": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "p_boot_sharpe_below_zero": ci["p_below_zero"]})
    stress = pd.DataFrame(stress)

    # ---- reality checks
    rc = []
    for fam, df, bench, bname in (("Momentum, 28 cells", mo, None, "cash (0)"),
                                  ("Breakout, 60 settings", bo, mkt, "buy-and-hold market"),
                                  ("MA timing, 50 rules", ma, mkt, "buy-and-hold market")):
        M = df.to_numpy()
        r = reality_check(M, benchmark=bench, n_boot=N_RC, seed=SEED)
        rc.append({"family": fam, "n_rules": r["n_rules"], "benchmark": bname, "best_rule": df.columns[r["best"]],
                   "best_mean_excess_bp_per_day": r["best_mean_excess_per_period"] * 1e4, "best_rule_sharpe": sr(M[:, r["best"]]),
                   "p_value": r["p_value"], "block_len": r["block_len"]})
    rc = pd.DataFrame(rc)

    # ---- sign-off rows: point | 95% CI | N | DSR | PBO
    reg = pd.read_csv(os.path.join(C.L1, "e10", "capstone_trials.csv"))
    n_reg = len(reg)
    pbo_mom = pbo_cscv(mo.to_numpy(), 16).pbo
    pbo_bo = pbo_cscv(bo.to_numpy(), 16).pbo
    rows = []
    for label, x, trials, n, pbo in (("Momentum 120/5, net", mom, mo.to_numpy(), n_reg, pbo_mom),
                                     ("Strategy Zero 20/10, point-in-time, net", sz, bo.to_numpy(), n_reg, pbo_bo)):
        d = deflated_sharpe_report(x, sr_all(trials), n_trials=n)
        ci = sharpe_ci(x, n_boot=N_BOOT, seed=SEED)
        rows.append({"strategy": label, "sharpe": d["sr_annual"], "ci_lo": ci["lo"], "ci_hi": ci["hi"], "n_trials": n, "sr0": d["sr0_annual"], "dsr": d["dsr"],
                     "t_stat": d["t_stat"], "pbo": pbo})
    sign = pd.DataFrame(rows)

    sm = json.load(open(os.path.join(C.L1, "sharpe_math.json")))
    summary = {
        "settings": {"n_boot": N_BOOT, "seed": SEED, "default_block_len_days": int(cases.block_len.iloc[0]), "rule": "round(T^(1/3)) with T = 3,024 days", "n_boot_reality_check": N_RC},
        "intervals": cases.round(3).to_dict("records"), "block_sensitivity": sens.round(3).to_dict("records"),
        "momentum_lag1_autocorrelation_of_daily_returns": round(ac1, 3),
        "momentum_bootstrap_share_of_resamples_below_zero": round(float((b <= 0).mean()), 3),
        "momentum_bootstrap_share_of_resamples_above_market_0_50": round(float((b >= 0.50).mean()), 3),
        "stress": stress.round(3).to_dict("records"), "reality_check": rc.round(4).to_dict("records"),
        "signoff_rows": sign.round(3).to_dict("records"),
        "n_from_registry": n_reg,
        "sharpe_math_reference": {"years_for_t2_at_sharpe_0_5": sm.get("years_for_t2", sm).get("0.5") if isinstance(sm.get("years_for_t2", None), dict) else None},
    }
    C.save_csv("bootstrap_cases.csv", cases)
    C.save_csv("bootstrap_block_sensitivity.csv", sens)
    C.save_csv("bootstrap_dist_momentum.csv", dist)
    C.save_csv("bootstrap_stress.csv", stress)
    C.save_csv("bootstrap_reality_check.csv", rc)
    C.save_csv("signoff_rows.csv", sign)
    C.save_json("bootstrap_summary.json", summary)
    pd.set_option("display.width", 220)
    print(cases.round(2).to_string(index=False))
    print(sens.round(2).to_string(index=False))
    print("lag-1 autocorr", round(ac1, 3), "| share<0", summary["momentum_bootstrap_share_of_resamples_below_zero"], "| share>=0.50", summary["momentum_bootstrap_share_of_resamples_above_market_0_50"])
    print(stress.round(2).to_string(index=False))
    print(rc.round(4).to_string(index=False))
    print(sign.round(3).to_string(index=False))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
