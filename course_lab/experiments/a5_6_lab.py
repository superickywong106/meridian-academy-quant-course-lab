"""A5.6 Lab: retire or resize with evidence. One decaying strategy, one decision, one evidence pack.

Run (about 40 seconds; needs the A5.1 and A5.3 outputs; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/experiments/a5_6_lab.py

The case: the A1 live candidate (momentum 120/5, 21-day rebalance, buffer 1.0) on the seed-3 Ground-Truth Market, with the SIMULATED EXTENSION from
A5.1 (planted momentum coefficient decays after day 1764; "halve" / "dies" / "null" are all built, and the pack does NOT know which one it is
looking at). AUM follows the A5.3 path (US$5m -> US$15m, synthetic dollars). The decision date is day 2772 (start of Y11).
Rules WRITTEN FIRST (the file `lab_rules` below is the pre-registration; it never reads the latest month):
  RETIRE  if an A5.1 'decomposed' alarm is on (ic_cusum_x or sharpe_gap_x above its calibration threshold) AND the trailing 504-day ex-delisting
          net Sharpe is below zero.
  RESIZE  if AUM exceeds the A5.3 tell number (the smaller of three break points) OR more than 5% of traded dollars sit above 10% of ADV:
          size to the tell number (band top), never above it.
  HOLD    otherwise.
Then the forward 504 days (day 2772-3275) are scored under each option with the refit cost model (Y, delta from capacity_fit.json): hold at the
current AUM, resize, retire. One path per scenario: this is an illustration of the procedure, NOT a statistical test.
Outputs (course_lab/outputs/L3/a5/): lab_pack.json lab_pack_table.csv lab_forward.csv lab_rules.json
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a5_common import *  # noqa: E402,F401,F403
from a5_1_decay_detect import stats_for, SCEN  # noqa: E402
from a5_3_capacity_refit import impact_series, AUM0, AUM1  # noqa: E402
from i7_common import CostEngine, order_stats  # noqa: E402

E = 2772
RULES = {"written_on": "2026-11-04", "retire": "ic_cusum_x OR sharpe_gap_x above the A5.1 calibration threshold AND trailing-504d ex-delisting net Sharpe < 0",
         "resize": "AUM > tell number OR share of traded dollars above 10% of ADV > 5%  -> size to the tell number", "hold": "otherwise",
         "not_in_the_rules": ["last month's P&L", "last quarter's P&L"],
         "would_change_my_mind": ["ex-delisting 504d IC z-score below -2 for two consecutive monthly checks -> retire review",
                                  "refit Y outside 0.3-1.4 (the A5.3 bootstrap band) -> redo the capacity memo before any size increase",
                                  "p95 order above 10% of ADV after resizing -> resize again, not retire"]}


def main():
    summ = json.load(open(os.path.join(OUT, "decay_detect_summary.json")))
    fit = json.load(open(os.path.join(OUT, "capacity_fit.json")))
    memo = pd.read_csv(os.path.join(OUT, "capacity_memo.csv"))
    tell = float(memo[memo.model == "v2_refit_free"].tell_number_musd.iloc[0])
    thr = summ["thresholds"]
    y_hat, d_hat = fit["fit_b_free_Y"], fit["fit_b_free_delta"]
    save_json("lab_rules", RULES)
    T = 3276
    aum_t = AUM0 * (AUM1 / AUM0) ** (np.clip(np.arange(T) - START, 0, None) / (T - 1 - START))
    aum_E = float(aum_t[E])
    rows, fwd, pack = [], [], {}
    for sc, fin in SCEN.items():
        g = decayed_market(fin, seed=3)
        d = book_series(g)
        st = stats_for(d, thr)
        eng = CostEngine(g, d["fills"].exec_w)
        oc = order_stats(eng, aum_E)
        sr504 = sharpe(d["net"], E - 504, E)
        sr504x = sharpe(d["net_x"], E - 504, E)
        icx = d["ic_x"][E - 504:E]
        base_mu, base_sd = summ["baseline_seed3"]["ic_mu"], summ["baseline_seed3"]["ic_sd"]
        z_icx = float((np.nanmean(icx) - np.nanmean(d["ic_x"][CALIB[0]:CALIB[1]])) / (np.nanstd(d["ic_x"][CALIB[0]:CALIB[1]]) / np.sqrt(np.isfinite(icx).sum())))
        alarm_x = bool(np.nanmax(st["ic_cusum_x"][:E]) > thr["ic_cusum_x"] or np.nanmax(st["sharpe_gap_x"][:E]) > thr["sharpe_gap_x"])
        alarm_all = {k: bool(np.nanmax(st[k][:E]) > thr[k]) for k in ("ic_cusum", "ic_roll252", "sharpe_gap", "hit_rate")}
        retire = alarm_x and sr504x < 0
        resize = (aum_E > tell) or (oc["share_dollars_above_10pct_adv"] > 0.05)
        verdict = "RETIRE" if retire else ("RESIZE" if resize else "HOLD")
        last_month = float(d["net"][E - 21:E].sum() * 100)
        vec_sr = summ["vectorised_net_sharpe_seed3_y01_y12"]
        row = {"scenario": sc, "aum_at_decision_musd": aum_E, "tell_number_musd": tell, "trailing504_net_sharpe": sr504, "trailing504_net_sharpe_ex_delisting": sr504x,
               "haircut_line_0.74": vec_sr * 0.74, "haircut_line_0.42": vec_sr * 0.42, "ex_delisting_ic_z_504d": z_icx, "any_headline_alarm_so_far": any(alarm_all.values()),
               "decomposed_alarm_so_far": alarm_x, "p95_order_pct_adv": oc["p95_order_pct_adv"], "share_dollars_above_10pct_adv": oc["share_dollars_above_10pct_adv"],
               "last_month_net_pct": last_month, "verdict": verdict}
        rows.append(row)
        # forward scoring
        for opt, a in (("hold_at_current_aum", aum_E), ("resize_to_tell_number", tell), ("retire", 0.0)):
            if a > 0:
                net = d["fills"].gross - eng.spread_cost(1.0) - impact_series(eng, a, y_hat, d_hat)
                f = net[E:]
                fwd.append({"scenario": sc, "option": opt, "aum_musd": a, "fwd_net_sharpe": float(f.mean() / f.std(ddof=1) * np.sqrt(PPY)),
                            "fwd_net_pct_per_yr": float(f.mean() * PPY * 100), "fwd_dollar_pnl_musd_per_yr": float(f.mean() * PPY * a)})
            else:
                fwd.append({"scenario": sc, "option": opt, "aum_musd": 0.0, "fwd_net_sharpe": 0.0, "fwd_net_pct_per_yr": 0.0, "fwd_dollar_pnl_musd_per_yr": 0.0})
    tab, fw = pd.DataFrame(rows), pd.DataFrame(fwd)
    save_csv("lab_pack_table", tab)
    save_csv("lab_forward", fw)
    save_json("lab_pack", {"decision_day": E, "aum_at_decision_musd": aum_E, "tell_number_musd": tell, "refit_Y": y_hat, "refit_delta": d_hat, "verdicts": {r["scenario"]: r["verdict"] for r in rows},
                           "label": "SIMULATED EXTENSION (A5.1 decay) + simulated fills (A5.3); one path per scenario; synthetic dollars", "fixed_clock": FIXED_CLOCK()})
    print(tab.round(3).T.to_string()); print(fw.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
