"""E6.5 experiment: parameter sweeps, the trial counter, plateaus versus spikes, and the crash-dodging illusion.

Run (system Python is enough: numpy + pandas only, about 15 seconds):
    python3 course_lab/experiments/e6_sensitivity.py

Ground-Truth Market, seed 3. In-sample = Y01-Y06, out-of-sample = Y07-Y12 (the split used by l1_experiments.py: START + 6 * 252).
Imports gtm read-only; reads ma_timing_grid_table.csv / .json and the parameter_mining heat maps from outputs/L1/ and checks
that it reproduces them. Outputs go to course_lab/outputs/L1/e6/ :

  sensitivity_summary.json            everything below in one place: buy-and-hold lines, best-of-N table, the IS winner and what it did out of sample,
                                      the year-by-year story of the winner, the spike and the plateau pick, the breakout grid as a structural plateau,
                                      and the running count of variants evaluated in Module E6 through lesson E6.5.
  sensitivity_grid_order.csv          the 50 moving-average combos in the order a for-loop visits them: trial number, fast, slow,
                                      in-sample Sharpe, running best so far, out-of-sample Sharpe.
  sensitivity_trial_counter.csv       for N = 1 ... 50 combos tried (random order, 4,000 shuffles, seed 6): expected best in-sample Sharpe, the expected
                                      out-of-sample Sharpe of whichever combo won, and the chance that the winner beats buy-and-hold in-sample.
  sensitivity_ma_is_heatmap.csv       fast x slow grids of in-sample Sharpe, out-of-sample Sharpe and the 3x3 neighbourhood average of the in-sample grid.
  sensitivity_ma_oos_heatmap.csv
  sensitivity_ma_smooth_is_heatmap.csv
  sensitivity_year_excess.csv         for the in-sample winner (fast 40, slow 200): each year's return, the market's, the invested share, and the difference.

The 'market' is the simulator's market factor, long and fully invested (no costs), exactly as in ma_timing_grid.json.
Nothing here is a real-world number.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from e6_common import CRASH_END, CRASH_START, L1, OUT, START, gtm, load_l1, qk, save_csv, save_json, setup

sharpe = qk.sharpe        # the course's one ruler (lesson E2.6): 252-day year, ddof=1

SPLIT = START + 6 * 252
FASTS = [5, 10, 15, 20, 30, 40, 50]
SLOWS = [20, 40, 60, 80, 100, 150, 200, 250]
K_SHUFFLES = 4000


def smooth3(M: pd.DataFrame) -> pd.DataFrame:
    """3x3 neighbourhood average (the cell and its up-to-eight neighbours; edges use the neighbours that exist)."""
    v = M.to_numpy(float)
    pad = np.pad(v, 1, constant_values=np.nan)
    stack = [pad[i:i + v.shape[0], j:j + v.shape[1]] for i in range(3) for j in range(3)]
    with np.errstate(all="ignore"):
        out = np.nanmean(stack, axis=0)
    return pd.DataFrame(np.where(np.isnan(v), np.nan, out), index=M.index, columns=M.columns)


def main():
    g, _ = setup()
    m = g.mkt
    ref = load_l1("ma_timing_grid.json")
    tab = pd.read_csv(os.path.join(L1, "ma_timing_grid_table.csv"))

    # ---------- rebuild the 50 combos and check them against the course file ----------
    px = pd.Series(np.cumprod(1 + m))
    series = {}
    for f in FASTS:
        for s_ in SLOWS:
            if f >= s_:
                continue
            on = (px.rolling(f).mean() > px.rolling(s_).mean()).to_numpy().astype(float)
            series[(f, s_)] = (np.concatenate([[0.0], on[:-1] * m[1:]]), on)      # decided at close t, earns t+1
    assert len(series) == len(tab) == ref["n_combos"] == 50
    for _, row in tab.iterrows():
        x, _on = series[(int(row.fast), int(row.slow))]
        assert round(sharpe(x[START:SPLIT]), 2) == round(row.is_sharpe, 2) and round(sharpe(x[SPLIT:]), 2) == round(row.oos_sharpe, 2)
    bh_is, bh_oos = ref["buy_hold_is_sharpe"], ref["buy_hold_oos_sharpe"]
    IS, OOS = tab.is_sharpe.to_numpy(), tab.oos_sharpe.to_numpy()
    n = len(tab)

    # ---------- the sweep as a for-loop sees it ----------
    best, order_rows = -1e9, []
    for j in range(n):
        best = max(best, IS[j])
        order_rows.append({"trial": j + 1, "fast": int(tab.fast[j]), "slow": int(tab.slow[j]), "is_sharpe": IS[j], "best_so_far": best, "oos_sharpe": OOS[j]})
    order = pd.DataFrame(order_rows)
    save_csv("sensitivity_grid_order", order, index=False)

    # ---------- the trial counter: what trying more does to the winner ----------
    rng = np.random.default_rng(6)
    best_is = np.zeros((K_SHUFFLES, n))
    oos_of_best = np.zeros((K_SHUFFLES, n))
    for k in range(K_SHUFFLES):
        o = rng.permutation(n)
        run_idx = np.maximum.accumulate(np.where(IS[o] == np.maximum.accumulate(IS[o]), np.arange(n), 0))
        best_is[k] = IS[o][run_idx]
        oos_of_best[k] = OOS[o][run_idx]
    counter = pd.DataFrame({"n_tried": np.arange(1, n + 1), "expected_best_in_sample_sharpe": best_is.mean(axis=0),
                            "expected_out_of_sample_sharpe_of_the_winner": oos_of_best.mean(axis=0),
                            "chance_winner_beats_buy_and_hold_in_sample": (best_is > bh_is).mean(axis=0)})
    save_csv("sensitivity_trial_counter", counter, index=False)
    pick = lambda N, col: float(counter.loc[counter.n_tried == N, col].iloc[0])  # noqa: E731

    # ---------- the in-sample winner and what it did next ----------
    iw = int(np.argmax(IS))
    wf, ws = int(tab.fast[iw]), int(tab.slow[iw])
    xw, onw = series[(wf, ws)]
    years = []
    for y in range(1, 13):
        a, b = START + (y - 1) * 252, START + y * 252
        rule, mk_ = float(np.prod(1 + xw[a:b]) - 1), float(np.prod(1 + m[a:b]) - 1)
        years.append({"year": f"Y{y:02d}", "window": "in-sample" if y <= 6 else "out-of-sample", "rule_return_pct": round(100 * rule, 1),
                      "market_return_pct": round(100 * mk_, 1), "invested_share_pct": round(100 * float(onw[a:b].mean()), 0),
                      "rule_minus_market_pct_points": round(100 * (rule - mk_), 1)})
    ydf = pd.DataFrame(years)
    save_csv("sensitivity_year_excess", ydf, index=False)
    ex = xw - m                                                    # daily difference, rule minus market
    is_sum, oos_sum = float(ex[START:SPLIT].sum()), float(ex[SPLIT:].sum())
    crash_sum = float(ex[CRASH_START:CRASH_END].sum())
    y04 = slice(START + 3 * 252, START + 4 * 252)
    y05 = slice(START + 4 * 252, START + 5 * 252)
    y04_sum = float(ex[y04].sum())
    y05_outside_crash = float(ex[y05].sum() - crash_sum)
    two_episodes = y04_sum + crash_sum
    winner = {
        "fast": wf, "slow": ws, "is_sharpe": float(IS[iw]), "oos_sharpe": float(OOS[iw]), "buy_and_hold_is": bh_is, "buy_and_hold_oos": bh_oos,
        "invested_share_during_crash_window_pct": round(100 * float(onw[CRASH_START - 1:CRASH_END - 1].mean()), 0),
        "in_sample_excess_vs_market_arithmetic_pct_points": round(100 * is_sum, 1),
        "of_which_the_45_day_crash_window": round(100 * crash_sum, 1),
        "of_which_year_4_all_of_it": round(100 * y04_sum, 1),
        "year_5_outside_the_crash_window": round(100 * y05_outside_crash, 1),
        "crash_window_plus_year_4_share_of_in_sample_excess_pct": round(100 * two_episodes / is_sum, 0),
        "out_of_sample_excess_vs_market_arithmetic_pct_points": round(100 * oos_sum, 1),
        "market_return_year_4_pct": float(ydf.loc[3, "market_return_pct"]), "rule_return_year_4_pct": float(ydf.loc[3, "rule_return_pct"]),
        "market_return_year_8_pct": float(ydf.loc[7, "market_return_pct"]), "rule_return_year_8_pct": float(ydf.loc[7, "rule_return_pct"]),
        "invested_share_year_4_pct": float(ydf.loc[3, "invested_share_pct"]), "invested_share_year_8_pct": float(ydf.loc[7, "invested_share_pct"]),
        "market_excl_crash_window_is_sharpe": round(sharpe(np.concatenate([m[START:CRASH_START], m[CRASH_END:SPLIT]])), 2),
    }

    # ---------- heat maps, spikes, plateaus ----------
    IS_g = tab.pivot(index="fast", columns="slow", values="is_sharpe").reindex(index=FASTS, columns=SLOWS)
    OOS_g = tab.pivot(index="fast", columns="slow", values="oos_sharpe").reindex(index=FASTS, columns=SLOWS)
    SM_g = smooth3(IS_g)
    save_csv("sensitivity_ma_is_heatmap", IS_g)
    save_csv("sensitivity_ma_oos_heatmap", OOS_g)
    save_csv("sensitivity_ma_smooth_is_heatmap", SM_g)
    rows = []
    for i, f in enumerate(FASTS):
        for j, s_ in enumerate(SLOWS):
            v = IS_g.iat[i, j]
            if np.isnan(v):
                continue
            nb = [IS_g.iat[a, b] for a in range(max(i - 1, 0), min(i + 2, len(FASTS))) for b in range(max(j - 1, 0), min(j + 2, len(SLOWS)))
                  if (a, b) != (i, j) and not np.isnan(IS_g.iat[a, b])]
            rows.append({"fast": f, "slow": s_, "is": float(v), "oos": float(OOS_g.iat[i, j]), "neighbour_mean": float(np.mean(nb)),
                         "neighbour_min": float(np.min(nb)), "neighbour_max": float(np.max(nb)), "n_neighbours": len(nb),
                         "spike_score": float(v - np.mean(nb)), "smooth_3x3": float(SM_g.iat[i, j])})
    cells = pd.DataFrame(rows)
    mx, sp, pl = cells.loc[cells["is"].idxmax()], cells.loc[cells.spike_score.idxmax()], cells.loc[cells.smooth_3x3.idxmax()]
    oos_best = cells.loc[cells.oos.idxmax()]

    def cell(c):
        return {k: (int(c[k]) if k in ("fast", "slow", "n_neighbours") else round(float(c[k]), 2)) for k in
                ("fast", "slow", "is", "oos", "neighbour_mean", "neighbour_min", "neighbour_max", "n_neighbours", "spike_score", "smooth_3x3")}

    # ---------- the breakout grid: a structural plateau ----------
    pm = load_l1("parameter_mining.json")
    bi = pd.read_csv(os.path.join(L1, "parameter_mining_is_heatmap.csv"), index_col=0)
    bo = pd.read_csv(os.path.join(L1, "parameter_mining_oos_heatmap.csv"), index_col=0)
    breakout = {
        "n_combos": pm["grid"]["n_combos"], "rank_corr_in_sample_vs_out_of_sample": pm["rank_corr_is_vs_oos"],
        "best_in_sample": pm["best_in_sample"],
        "in_sample_range": [float(bi.to_numpy().min()), float(bi.to_numpy().max())],
        "out_of_sample_range": [float(bo.to_numpy().min()), float(bo.to_numpy().max())],
        "mean_sharpe_by_holding_days_in_sample": {str(c): round(float(bi[c].mean()), 2) for c in bi.columns},
        "mean_sharpe_by_holding_days_out_of_sample": {str(c): round(float(bo[c].mean()), 2) for c in bo.columns},
        "spread_across_lookbacks_at_hold_20_in_sample": [float(bi["20"].min()), float(bi["20"].max())],
        "cells_at_or_above_buy_and_hold_in_sample": int((bi.to_numpy() >= bh_is).sum()),
        "cells_at_or_above_buy_and_hold_out_of_sample": int((bo.to_numpy() >= bh_oos).sum()),
        "reading": "The surface is smooth and its slope is the cost of trading (more holding days = less turnover = less spread paid). A smooth surface made of one cost curve is stable, not an edge.",
    }

    # ---------- running count of variants evaluated in Module E6 through E6.5 ----------
    def count(name, key_path):
        d = json.load(open(os.path.join(OUT, name)))
        for k in key_path:
            d = d[k]
        return int(d)

    n_trend = count("trend_rule_card.json", ["window_check", "n_variants"])
    n_exits = count("reversion_dip_rule.json", ["part1_rule", "n_exit_variants"])
    n_ladder = count("reversion_dip_rule.json", ["fix_ladder", "n_variants"])
    n_rank = count("ranking_book.json", ["n_variants_tried"])
    tally = {"E6.1_trend_windows": n_trend, "E6.2_dip_exit_rules": n_exits, "E6.2_reversal_fix_ladder": n_ladder, "E6.3_ranking_book": n_rank,
             "E6.4_baselines": 0, "E6.5_moving_average_grid": n, "E6.5_breakout_grid": pm["grid"]["n_combos"]}
    tally_total = sum(tally.values())

    out = {
        "buy_and_hold": {"in_sample_sharpe": bh_is, "out_of_sample_sharpe": bh_oos},
        "grid": {"n_combos": n, "fast": FASTS, "slow": SLOWS, "mean_is_sharpe": round(float(IS.mean()), 2), "mean_oos_sharpe": round(float(OOS.mean()), 2),
                 "share_beating_buy_and_hold_in_sample_pct": ref["share_beating_buy_hold_is_pct"],
                 "share_beating_buy_and_hold_out_of_sample_pct": ref["share_beating_buy_hold_oos_pct"], "rank_corr_in_sample_vs_out_of_sample": ref["rank_corr_is_vs_oos"]},
        "trial_counter": {"shuffles": K_SHUFFLES, "seed": 6,
                          "best_of_1": {"expected_best_is": round(pick(1, "expected_best_in_sample_sharpe"), 2), "chance_beats_buy_hold_is_pct": round(100 * pick(1, "chance_winner_beats_buy_and_hold_in_sample"), 0)},
                          "best_of_5": {"expected_best_is": round(pick(5, "expected_best_in_sample_sharpe"), 2), "chance_beats_buy_hold_is_pct": round(100 * pick(5, "chance_winner_beats_buy_and_hold_in_sample"), 0)},
                          "best_of_10": {"expected_best_is": round(pick(10, "expected_best_in_sample_sharpe"), 2)},
                          "best_of_50": {"expected_best_is": round(pick(50, "expected_best_in_sample_sharpe"), 2), "expected_oos_of_winner": round(pick(50, "expected_out_of_sample_sharpe_of_the_winner"), 2)},
                          "single_try_expected_oos": round(pick(1, "expected_out_of_sample_sharpe_of_the_winner"), 2),
                          "for_loop_order_best_so_far": {str(t): round(float(order.loc[order.trial == t, "best_so_far"].iloc[0]), 2) for t in (1, 10, 20, 30, 43, 50)}},
        "in_sample_winner": winner,
        "yearly": years,
        "spike": cell(sp), "max_cell": cell(mx), "plateau_pick": cell(pl), "out_of_sample_best_cell": cell(oos_best),
        "breakout_grid": breakout,
        "module_trial_tally_through_E6_5": {**tally, "total": tally_total,
                                            "caveat": "Counts what these scripts evaluate. The authors' own exploratory runs are not in it, which is why a real N must come from a log, not from memory."},
    }
    save_json("sensitivity_summary", out)

    print(f"buy-and-hold: IS {bh_is}  OOS {bh_oos}   grid: {n} combos; mean IS {IS.mean():.2f}; share beating B&H IS {ref['share_beating_buy_hold_is_pct']}% / OOS {ref['share_beating_buy_hold_oos_pct']}%")
    print(counter.iloc[[0, 1, 4, 9, 19, 29, 49]].round(3).to_string(index=False))
    print("for-loop order, best so far:", out["trial_counter"]["for_loop_order_best_so_far"])
    print("winner:", winner)
    print(ydf.to_string(index=False))
    print("max cell:", out["max_cell"]); print("spike  :", out["spike"]); print("plateau:", out["plateau_pick"]); print("OOS best:", out["out_of_sample_best_cell"])
    print("breakout grid:", breakout)
    print("module tally:", out["module_trial_tally_through_E6_5"])


if __name__ == "__main__":
    main()
