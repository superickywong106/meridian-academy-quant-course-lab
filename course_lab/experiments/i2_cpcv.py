"""I2.2 combinatorial purged cross-validation: a distribution of backtests instead of one lucky path.

Run (numpy + pandas only, about 1 minute, deterministic):
    python3 course_lab/experiments/i2_cpcv.py
    (set I2_CACHE=/some/file.npz to cache the rebuilt Course 1 return series between runs)

WHAT IS CROSS-VALIDATED. A rule with no fitted parameter has nothing to cross-validate: every CPCV path would be the
same return series cut up and glued back. So we cross-validate the SEARCH PROCEDURE a researcher would really run:
  "of the 28 momentum cells (7 look-backs x 4 skips, Course 1's blind grid), pick the one with the best net Sharpe on
   the TRAINING days, then trade that cell on the TEST days."
Net-of-cost daily returns of all 28 cells come from i2_common.py (asserted to reproduce Course 1's published grid).
Switching cost: the paths glue together the chosen cells' own net returns, so the one-off cost of moving between two
cells' books at a group boundary is NOT paid (E7.5's walk-forward paid it). This flatters every path slightly and equally.

DESIGN (fixed before the first run)
  rows       3,024 trading days Y01-Y12; row t has information window [t, t + 5] (a weekly book: today's weights earn for up to
             5 days), so purge by label end-time and embargo 5 days after each test group
  CPCV       N = 6 groups (2 years each), k = 2 test groups: C(6,2) = 15 splits, 15 x 2 / 6 = 5 paths  [MATH]
  larger     N = 10, k = 3: C(10,3) = 120 splits and 120 x 3 / 10 = 36 paths, so that a 5th percentile means something
  walk-fwd   E7.5's protocol on the same 28 cells: train Y01-Y03, test Y04; grow the window one year at a time to Y12; stitch
  selection  highest net Sharpe over the (purged) training days

Outputs (course_lab/outputs/L2/i2/):
  cpcv_summary.json              headline numbers
  cpcv_path_sharpes.csv          the 5 paths of the N=6, k=2 run: Sharpe over 12 years and over Y04-Y12 (comparable with walk-forward)
  cpcv_paths_36.csv              the 36 path Sharpes of the N=10, k=3 run (for the histogram and the 5th percentile)
  cpcv_splits.csv                the 15 splits: test groups, chosen cell, its training and test Sharpe, rows purged / embargoed
  cpcv_paths_curves.csv          growth of $1 of each path, every 21st trading day (for the fan chart), plus the fixed 120/5 book
  cpcv_combinatorics.csv         splits and paths for several (N, k): the [MATH] table
  cpcv_selection_counts.csv      how often each cell was chosen across the 15 splits and across the 120 splits
"""
from __future__ import annotations

import os
import sys
import time
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import CPCV, sharpe_ratio, train_mask_for_test_groups  # noqa: E402

HOLD, EMBARGO = 5, 5


def best_cell(R: np.ndarray, rows: np.ndarray) -> tuple[int, float]:
    """Index of the column with the highest Sharpe over `rows`, and that Sharpe (annualised)."""
    x = R[rows]
    sr = x.mean(0) / x.std(0, ddof=1) * np.sqrt(252)
    j = int(np.argmax(sr))
    return j, float(sr[j])


def run_cpcv(R: np.ndarray, t0, t1, n_groups: int, k_test: int):
    cv = CPCV(t0, t1, n_groups=n_groups, k_test=k_test, embargo=EMBARGO)
    oos, chosen = [], []
    for s in cv.splits:
        j, sr_tr = best_cell(R, s.train)
        oos.append(R[s.test, j])
        chosen.append((s.split_id, s.test_groups, j, sr_tr, sharpe_ratio(R[s.test, j], 252), len(s.train), s.purged, s.embargoed))
    return cv, cv.assemble(oos), chosen


def main() -> None:
    t_start = time.time()
    g, pit = C.load_gtm()
    grids = C.build_grids(g, pit)
    C.verify_grids(grids)
    mom = grids["momentum"]
    cols = list(mom.columns)
    R = mom.to_numpy()
    n = len(R)
    t0, t1 = np.arange(n), np.arange(n) + HOLD
    fixed = mom["mom120_skip5"].to_numpy()                          # the planted setting, for reference
    print(f"rows {n}; cells {len(cols)}; rebuilt in {time.time() - t_start:.0f}s")

    # ---------------- CPCV N=6, k=2 ----------------
    cv, paths, chosen = run_cpcv(R, t0, t1, 6, 2)
    y04 = 3 * 252                                                   # row where Y04 starts
    ps = pd.DataFrame({"path": np.arange(1, cv.n_paths + 1),
                       "sharpe_y01_y12": [sharpe_ratio(p, 252) for p in paths],
                       "sharpe_y04_y12": [sharpe_ratio(p[y04:], 252) for p in paths]})
    sp = pd.DataFrame(chosen, columns=["split_id", "test_groups", "chosen_idx", "train_sharpe_of_chosen", "test_sharpe_of_chosen", "n_train_rows", "purged", "embargoed"])
    sp["chosen_cell"] = [cols[j] for j in sp.chosen_idx]
    sp["test_groups"] = sp.test_groups.map(lambda t: "+".join(str(g_ + 1) for g_ in t))
    sp = sp.drop(columns="chosen_idx")

    # ---------------- single walk-forward (E7.5 protocol, E10's 28 cells) ----------------
    wf = np.full(n, np.nan)
    wf_rows = []
    for test_year in range(3, 12):                                  # Y04 .. Y12 (0-based years 3..11)
        test = np.arange(test_year * 252, (test_year + 1) * 252)
        keep, _, _ = train_mask_for_test_groups(t0, t1, [test], EMBARGO)
        train = np.flatnonzero(keep & (np.arange(n) < test[0]))
        j, srtr = best_cell(R, train)
        wf[test] = R[test, j]
        wf_rows.append({"test_year": f"Y{test_year + 1:02d}", "chosen_cell": cols[j], "train_sharpe": round(srtr, 2), "test_sharpe": round(sharpe_ratio(R[test, j], 252), 2)})
    wf_sharpe = sharpe_ratio(wf[y04:], 252)

    # ---------------- CPCV N=10, k=3 (36 paths) ----------------
    cv2, paths2, chosen2 = run_cpcv(R, t0, t1, 10, 3)
    s2 = np.array([sharpe_ratio(p, 252) for p in paths2])

    # ---------------- reference points ----------------
    whole = np.array([sharpe_ratio(R[:, j], 252) for j in range(R.shape[1])])
    jb = int(whole.argmax())
    sel6 = pd.Series([cols[c[2]] for c in chosen]).value_counts()
    sel10 = pd.Series([cols[c[2]] for c in chosen2]).value_counts()
    counts = pd.DataFrame({"cell": cols}).assign(chosen_in_15_splits=lambda d: d.cell.map(sel6).fillna(0).astype(int),
                                                 chosen_in_120_splits=lambda d: d.cell.map(sel10).fillna(0).astype(int),
                                                 full_period_net_sharpe=whole.round(2))
    comb_tab = pd.DataFrame([{"n_groups": N, "k_test": k, "splits": comb(N, k), "paths": comb(N - 1, k - 1)} for N, k in
                             ((4, 1), (6, 2), (8, 2), (10, 2), (10, 3), (12, 2), (12, 4))])

    # fan chart series: growth of $1 every 21st day
    idx = np.arange(0, n, 21)
    curves = pd.DataFrame({"trading_day": idx + 1})
    for i, p in enumerate(paths):
        curves[f"path_{i + 1}"] = np.cumprod(1 + p)[idx]
    curves["fixed_120_5"] = np.cumprod(1 + fixed)[idx]

    def q(a, p):
        return float(np.percentile(a, p))

    p6 = ps.sharpe_y01_y12.to_numpy()
    summary = {
        "design": {"rows": n, "label_window_days": HOLD, "embargo_days": EMBARGO, "cells": len(cols), "selection": "best net Sharpe on training days"},
        "cpcv_6_2": {"splits": cv.n_splits, "paths": cv.n_paths, "path_sharpe_y01_y12": [round(float(v), 2) for v in p6],
                     "min": round(float(p6.min()), 2), "median": round(float(np.median(p6)), 2), "max": round(float(p6.max()), 2),
                     "path_sharpe_y04_y12": [round(float(v), 2) for v in ps.sharpe_y04_y12], "median_y04_y12": round(float(ps.sharpe_y04_y12.median()), 2),
                     "range_y04_y12": [round(float(ps.sharpe_y04_y12.min()), 2), round(float(ps.sharpe_y04_y12.max()), 2)],
                     "purged_rows_per_split": [int(v) for v in sp.purged], "embargoed_rows_per_split": [int(v) for v in sp.embargoed],
                     "distinct_cells_chosen_in_15_splits": int(len(sel6)), "most_chosen": [(k, int(v)) for k, v in sel6.head(3).items()]},
        "cpcv_10_3": {"splits": cv2.n_splits, "paths": cv2.n_paths, "median": round(float(np.median(s2)), 2), "p5": round(q(s2, 5), 2), "p95": round(q(s2, 95), 2),
                      "min": round(float(s2.min()), 2), "max": round(float(s2.max()), 2), "share_of_paths_below_0": round(float((s2 < 0).mean()), 3),
                      "share_of_paths_below_market_0_50": round(float((s2 < 0.50).mean()), 3)},
        "walk_forward_single_path": {"protocol": "E7.5: expanding window, train Y01-Y03 then grow, test one year at a time, stitch Y04-Y12",
                                     "stitched_sharpe_y04_y12": round(float(wf_sharpe), 2), "folds": wf_rows,
                                     "distinct_cells_chosen": int(len({r['chosen_cell'] for r in wf_rows})),
                                     "folds_positive": int(sum(r["test_sharpe"] > 0 for r in wf_rows))},
        "reference": {"fixed_120_5_net_sharpe_12y": round(float(sharpe_ratio(fixed, 252)), 2),
                      "best_cell_in_hindsight": {"cell": cols[jb], "net_sharpe_12y": round(float(whole[jb]), 2)},
                      "median_cell_net_sharpe_12y": round(float(np.median(whole)), 2),
                      "market_buy_hold_sharpe_12y": 0.50,
                      "course1_40_universes_same_true_sharpe_0_5": {"realised_min": -0.24, "realised_max": 1.06, "sd": 0.3, "source": "outputs/L1/parallel_universes.json"},
                      "course1_e7_5_stitched_walk_forward_24_variants_y04_y12": 0.41},
        "chosen_cell_train_vs_test_15_splits": {"mean_train_sharpe": round(float(sp.train_sharpe_of_chosen.mean()), 2),
                                                "mean_test_sharpe": round(float(sp.test_sharpe_of_chosen.mean()), 2),
                                                "splits_with_negative_test_sharpe": int((sp.test_sharpe_of_chosen < 0).sum()),
                                                "note": "all paths reuse the SAME 12 years: their spread is selection/path sensitivity, not sampling noise (that is the bootstrap, lesson I2.5)"},
        "compute": {"model_fits_cpcv_6_2": cv.n_splits, "model_fits_walk_forward": 9, "model_fits_cpcv_10_3": cv2.n_splits},
    }
    C.save_csv("cpcv_path_sharpes.csv", ps)
    C.save_csv("cpcv_paths_36.csv", pd.DataFrame({"path": np.arange(1, len(s2) + 1), "sharpe_y01_y12": s2}))
    C.save_csv("cpcv_splits.csv", sp)
    C.save_csv("cpcv_paths_curves.csv", curves)
    C.save_csv("cpcv_combinatorics.csv", comb_tab)
    C.save_csv("cpcv_selection_counts.csv", counts)
    C.save_json("cpcv_summary.json", summary)
    print(ps.round(2).to_string(index=False))
    print(sp.round(2).to_string(index=False))
    print(pd.DataFrame(wf_rows).to_string(index=False))
    print(__import__("json").dumps(summary, indent=1))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
