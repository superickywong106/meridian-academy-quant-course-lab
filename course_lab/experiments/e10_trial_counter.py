"""E10.5 trial counter: how many things did the capstone try, and what does the count do to each headline?

Run (numpy + pandas only, about 1 minute, deterministic):
    python3 course_lab/experiments/e10_trial_counter.py

Reads the Ground-Truth Market (gtm.py, strategies.py) read-only, seed 3, evaluation from index 252 (Y01-Y12).
Writes to course_lab/outputs/L1/e10/ :
  trial_counter.json     headline numbers for lessons E10.1, E10.3 and E10.5 (what each block means is listed below)
  capstone_trials.csv    the capstone's trial registry: ONE ROW PER VARIANT tried (89 rows), failures included
  momentum_blind_grid.csv  net Sharpe of the 28 momentum look-back / skip cells (the search a researcher who did NOT
                           know the planted 120/5 would have had to run)
  breakout_grid_full.csv   net Sharpe of the 60 breakout cells over the full period (parameter_mining.json has only the two halves)

Blocks in trial_counter.json
  reproduction     the breakout grid rebuilt here matches parameter_mining.json (best cell and rank correlation)
  breakout_family  60 settings: where Strategy Zero's own setting (20-day high, hold 10) ranks, how many beat the market
  momentum_search  28 cells: best cell, rank of 120/5, what picking the in-sample winner would have delivered out of sample
  tally            N tried / held / killed under the pre-registered charter (see CHARTER below)
CHARTER (the pass marks behind the registry's status column, written in lesson E10.1). Every threshold is inherited from an
earlier lesson, none was tuned to these results:
  P1  net Sharpe at 1x costs >= 0.50   (beat the cheapest alternative, buy-and-hold: lesson E6.4)
  P2  net Sharpe at 2x costs  > 0      (survive double the cost estimate: lesson E1.4)
  P3  t-stat >= 3.0 on net returns     (the higher bar for a searched-for result: lesson E4.2; t = Sharpe x sqrt(12 years) [MATH])
  promote  P1 and P2 and P3
  hold     P1 passes but P2 or P3 fails  (a research lead, not a product)
  kill     P1 fails
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [LAB]
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e10")
PUB = os.path.join(LAB, "outputs", "L1")
START = 252
SPLIT = START + 6 * 252
PASS_1X, MARKET_SHARPE = 0.50, 0.50
T_HURDLE, YEARS = 3.0, 12
LOOKBACKS = [40, 60, 80, 100, 120, 160, 200]
SKIPS = [0, 5, 10, 21]


def status(s1: float, s2: float) -> str:
    """The E10.1 charter: P1 (beat the market at 1x), P2 (positive at 2x), P3 (t >= 3 on 12 years)."""
    t = s1 * YEARS ** 0.5                                          # [MATH] t ~ Sharpe x sqrt(years)
    if s1 >= PASS_1X and s2 > 0 and t >= T_HURDLE:
        return "promote"
    if s1 >= PASS_1X:
        return "hold"
    return "kill"


def momentum_weights(g: gtm.GTM, pit: np.ndarray, lookback: int, skip: int) -> np.ndarray:
    """Cross-sectional momentum: return from t-(lookback+skip) to t-skip; long top 10%, short bottom 10%; weekly.
    lookback=120, skip=5 is exactly the book in l1_experiments.exp_real_edge()."""
    elig = pit & (g.age >= lookback + skip + 5)
    idx = g.adjusted_index()
    N = idx.shape[1]
    past = np.vstack([np.full((lookback + skip, N), np.nan), idx[: -(lookback + skip)]])
    recent = idx if skip == 0 else np.vstack([np.full((skip, N), np.nan), idx[:-skip]])
    mom = np.where(elig, recent / past - 1, np.nan)
    return S.decile_long_short(mom, elig, 0.1, 5)


def three(g: gtm.GTM, w: np.ndarray) -> dict:
    p1 = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0)
    p2 = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=2.0)
    n = p1["net"]
    return {"net_sharpe_full": gtm.stats(n, start=START)["sharpe"],
            "net_sharpe_IS": gtm.stats(n[START:SPLIT])["sharpe"],
            "net_sharpe_OOS": gtm.stats(n[SPLIT:])["sharpe"],
            "net_sharpe_2x": gtm.stats(p2["net"], start=START)["sharpe"],
            "turnover_x": round(float(p1["turnover"][START:].mean() * 252), 1)}


def rank_corr(a, b) -> float:
    return round(float(pd.Series(a).rank().corr(pd.Series(b).rank())), 2)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    rows: list[dict] = []

    # ---- 1. the breakout family: 12 look-backs x 5 holds = 60 settings (Strategy Zero is lookback 20, hold 10) ----
    Ls, Hs = list(range(10, 121, 10)), [1, 2, 5, 10, 20]
    grid = []
    for L in Ls:
        for H in Hs:
            r = three(g, S.breakout(g, L, H, pit))
            grid.append({"lookback": L, "hold": H, **r})
            rows.append({"family": "breakout", "config": f"high{L}_hold{H}", **r, "is_strategy_zero": (L, H) == (20, 10)})
    gb = pd.DataFrame(grid)
    gb.to_csv(os.path.join(OUT, "breakout_grid_full.csv"), index=False, float_format="%.2f")
    pm = json.load(open(os.path.join(PUB, "parameter_mining.json")))
    best_is = gb.loc[gb.net_sharpe_IS.idxmax()]
    reproduction = {"best_in_sample_cell_matches_parameter_mining_json":
                    (int(best_is.lookback), int(best_is.hold)) == (pm["best_in_sample"]["lookback"], pm["best_in_sample"]["hold"])
                    and float(best_is.net_sharpe_IS) == round(pm["best_in_sample"]["is_sharpe"], 2),
                    "rank_corr_IS_vs_OOS_matches": rank_corr(gb.net_sharpe_IS, gb.net_sharpe_OOS) == pm["rank_corr_is_vs_oos"]}
    assert all(reproduction.values()), reproduction
    sz = gb[(gb.lookback == 20) & (gb.hold == 10)].iloc[0]
    order = gb.net_sharpe_full.rank(ascending=False, method="min")
    sz_rank = int(order[(gb.lookback == 20) & (gb.hold == 10)].iloc[0])
    best_full = gb.loc[gb.net_sharpe_full.idxmax()]
    breakout_family = {
        "n_settings": len(gb),
        "strategy_zero_cell": {"lookback": 20, "hold": 10, "net_sharpe_full": float(sz.net_sharpe_full), "net_sharpe_IS": float(sz.net_sharpe_IS),
                               "net_sharpe_OOS": float(sz.net_sharpe_OOS), "rank_of_60_by_full_period_net_sharpe": sz_rank},
        "best_full_period_cell": {"lookback": int(best_full.lookback), "hold": int(best_full.hold), "net_sharpe_full": float(best_full.net_sharpe_full)},
        "best_in_sample_cell": {"lookback": int(best_is.lookback), "hold": int(best_is.hold), "net_sharpe_IS": float(best_is.net_sharpe_IS),
                                "net_sharpe_OOS": float(best_is.net_sharpe_OOS)},
        "settings_beating_market_sharpe_0_50_full_period": int((gb.net_sharpe_full >= MARKET_SHARPE).sum()),
        "settings_with_positive_net_sharpe_full_period": int((gb.net_sharpe_full > 0).sum()),
        "settings_passing_P1_beat_the_market": int(((gb.net_sharpe_full >= PASS_1X)).sum()),
        "best_net_sharpe_at_2x_costs_of_any_setting": float(gb.net_sharpe_2x.max()),
        "median_net_sharpe_full": round(float(gb.net_sharpe_full.median()), 2),
        "market_sharpe_full_period": MARKET_SHARPE,
    }

    # ---- 2. the momentum search a researcher who did not know the answer would have to run -------------------------
    cells = []
    for L in LOOKBACKS:
        for k in SKIPS:
            r = three(g, momentum_weights(g, pit, L, k))
            cells.append({"lookback": L, "skip": k, **r})
            rows.append({"family": "momentum", "config": f"mom{L}_skip{k}", **r, "is_strategy_zero": False})
    gm = pd.DataFrame(cells)
    gm["t_stat_net"] = (gm.net_sharpe_full * YEARS ** 0.5).round(2)
    gm["status"] = [status(a, b) for a, b in zip(gm.net_sharpe_full, gm.net_sharpe_2x)]
    gm.to_csv(os.path.join(OUT, "momentum_blind_grid.csv"), index=False, float_format="%.2f")
    planted = gm[(gm.lookback == 120) & (gm.skip == 5)].iloc[0]
    assert float(planted.net_sharpe_full) == 0.54 and float(planted.net_sharpe_2x) == -0.23      # = published cost_sensitivity.json
    pbest = gm.loc[gm.net_sharpe_full.idxmax()]
    ibest = gm.loc[gm.net_sharpe_IS.idxmax()]
    rank_planted = int(gm.net_sharpe_full.rank(ascending=False, method="min")[(gm.lookback == 120) & (gm.skip == 5)].iloc[0])
    momentum_search = {
        "n_cells": len(gm), "lookbacks": LOOKBACKS, "skips": SKIPS,
        "planted_cell_120_5": {"net_sharpe_full": float(planted.net_sharpe_full), "net_sharpe_2x": float(planted.net_sharpe_2x),
                               "rank_of_28_by_full_period_net_sharpe": rank_planted},
        "best_full_period_cell": {"lookback": int(pbest.lookback), "skip": int(pbest.skip), "net_sharpe_full": float(pbest.net_sharpe_full),
                                  "net_sharpe_2x": float(pbest.net_sharpe_2x)},
        "best_in_sample_cell": {"lookback": int(ibest.lookback), "skip": int(ibest.skip), "net_sharpe_IS": float(ibest.net_sharpe_IS),
                                "net_sharpe_OOS": float(ibest.net_sharpe_OOS), "net_sharpe_full": float(ibest.net_sharpe_full)},
        "planted_cell_IS_OOS": {"net_sharpe_IS": float(planted.net_sharpe_IS), "net_sharpe_OOS": float(planted.net_sharpe_OOS)},
        "rank_corr_IS_vs_OOS_across_cells": rank_corr(gm.net_sharpe_IS, gm.net_sharpe_OOS),
        "cells_with_net_sharpe_at_least_0_50": int((gm.net_sharpe_full >= PASS_1X).sum()),
        "cells_with_t_stat_at_least_3": int((gm.t_stat_net >= T_HURDLE).sum()),
        "highest_t_stat_of_any_cell": float(gm.t_stat_net.max()),
        "net_sharpe_needed_for_t_3_on_12_years": round(T_HURDLE / YEARS ** 0.5, 2),
        "cells_with_positive_net_sharpe": int((gm.net_sharpe_full > 0).sum()),
        "cells_positive_at_2x_costs": int((gm.net_sharpe_2x > 0).sum()),
        "median_net_sharpe_full": round(float(gm.net_sharpe_full.median()), 2),
        "min_net_sharpe_full": float(gm.net_sharpe_full.min()), "max_net_sharpe_full": float(gm.net_sharpe_full.max()),
        "note": "A real effect is planted at 120/5, so neighbouring cells share it: a plateau, not a spike. The search still has a cost: N=28 goes next to the headline.",
    }

    # ---- 3. the reversal: the other planted effect, one trial -------------------------------------------------------
    px = g.adjusted_index()
    elig_r = pit & (g.age >= 6)
    rev_sig = np.where(elig_r, -(px / np.vstack([np.full((5, px.shape[1]), np.nan), px[:-5]]) - 1), np.nan)
    rr = three(g, S.decile_long_short(rev_sig, elig_r, 0.1, 1))
    rows.append({"family": "reversal", "config": "rev5_daily", **rr, "is_strategy_zero": False})

    # ---- 4. the registry ----------------------------------------------------------------------------------------------
    reg = pd.DataFrame(rows)
    reg["t_stat_net"] = (reg.net_sharpe_full * YEARS ** 0.5).round(2)
    reg["status"] = [status(a, b) for a, b in zip(reg.net_sharpe_full, reg.net_sharpe_2x)]
    reg.insert(0, "trial_id", [f"T{i + 1:03d}" for i in range(len(reg))])
    reg.to_csv(os.path.join(OUT, "capstone_trials.csv"), index=False, float_format="%.2f")
    tally = {"n_tried": len(reg), "by_family": reg.family.value_counts().to_dict(),
             "n_promote": int((reg.status == "promote").sum()), "n_hold": int((reg.status == "hold").sum()),
             "n_kill": int((reg.status == "kill").sum()),
             "hold_trials": reg[reg.status == "hold"].config.tolist(),
             "note": "Statuses apply the E10.1 charter (P1, P2, P3) to every row. 'hold' rows in the momentum family are neighbours on one plateau, not independent edges.",
             "not_counted": "The 50-setting MA-timing grid of lesson E6.5 asks a different question (timing the market) and is not in this registry."}

    out = {"reproduction": reproduction, "breakout_family": breakout_family, "momentum_search": momentum_search,
           "reversal": {"net_sharpe_full": rr["net_sharpe_full"], "net_sharpe_2x": rr["net_sharpe_2x"], "turnover_x": rr["turnover_x"]},
           "tally": tally, "charter": {"P1": "net Sharpe at 1x >= 0.50", "P2": "net Sharpe at 2x > 0", "P3": "t-stat >= 3.0 (net Sharpe >= 0.87 on 12 years)",
                 "promote": "P1 and P2 and P3", "hold": "P1 passes, P2 or P3 fails", "kill": "P1 fails"},
           "seed": 3, "evaluation_years": "Y01-Y12"}
    with open(os.path.join(OUT, "trial_counter.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
