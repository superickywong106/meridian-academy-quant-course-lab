"""E7.2 experiment: opening the hidden cell of the lag table, and one more false edge (the overnight gap).

Run:  python3 course_lab/experiments/e7_false_edges.py        (numpy + pandas only; about 20 seconds)
Writes (all under course_lab/outputs/L1/e7/):
  lag_table_full.json            the full T+0 / T+1 close / T+1 open / T+2 open table for the three course strategies
                                 (rechecked cell by cell against outputs/L1/tplus_table.json) plus derived columns
  same_bar_reversal.json         WHY the reversal's same-bar Sharpe is -53.16: what the signal buys and sells TODAY,
                                 the size of the bug against the real edge, and the sign-flip trap
  same_bar_reversal_curves_monthly.csv   log10 growth of $1: same-bar, sign-flipped same-bar, honest T+1 close
  gap_free_alpha.json            "buy the gap-up, assume the fill at yesterday's close" versus the honest fill at the open

What each number means
  * Strategies are exactly the ones in l1_experiments.py (point-in-time universe, evaluation years Y01-Y12, seed 3):
    Strategy Zero breakout 20/10; momentum 120/5 decile long-short, weekly; 5-day reversal decile long-short, daily.
  * "loading on today" = average over evaluation days of the cross-sectional rank correlation between the decided
    weights w[t] and the SAME day's close-to-close return r[t]. A same-bar backtest multiplies exactly these two.
  * The gap experiment fixes its main threshold (+3% overnight gap) BEFORE looking at results. The 2%, 4% and 5%
    thresholds are reported too, because a reader should see that the shape does not depend on the choice.
Deterministic: no randomness anywhere.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
OUT = LAB / "outputs" / "L1" / "e7"
OUT.mkdir(parents=True, exist_ok=True)
EXECUTIONS = ["same_bar", "t+1_close", "t+1_open", "t+2_open"]


def save_json(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float) + "\n")


def build_books(g):
    """The three course strategies, built exactly as l1_experiments.main() builds them."""
    pit = (g.sid >= 0) & (g.age >= 1)
    idx = g.adjusted_index()
    T, N = idx.shape
    sz = S.breakout(g, 20, 10, pit)
    elig = pit & (g.age >= 130)
    past = np.vstack([np.full((125, N), np.nan), idx[:-125]])
    skip5 = np.vstack([np.full((5, N), np.nan), idx[:-5]])
    mom_sig = np.where(elig, skip5 / past - 1, np.nan)
    mom = S.decile_long_short(mom_sig, elig, 0.1, 5)
    rev_ok = pit & (g.age >= 6)
    rev_sig = np.where(rev_ok, -(idx / skip5 - 1), np.nan)
    rev = S.decile_long_short(rev_sig, rev_ok, 0.1, 1)
    return pit, {"strategy_zero_breakout": sz, "momentum_120_5_longshort": mom, "reversal_5d_longshort": rev}


def loading_on_today(w, g, lag=0):
    """Average cross-sectional RANK correlation between weights decided at close t and the return of day t+lag."""
    T = w.shape[0]
    cs = []
    for t in range(START, T - lag):
        ok = (g.sid[t] >= 0) & (g.age[t] >= 1) & (g.sid[t + lag] == g.sid[t]) & (g.age[t + lag] >= 1) & np.isfinite(g.r[t + lag])
        if ok.sum() < 50 or np.ptp(w[t, ok]) == 0:
            continue
        a = pd.Series(w[t, ok]).rank().to_numpy()
        b = pd.Series(g.r[t + lag, ok]).rank().to_numpy()
        cs.append(np.corrcoef(a, b)[0, 1])
    return round(float(np.mean(cs)), 3), len(cs)


def main():
    g = gtm.generate()
    pit, books = build_books(g)
    T, N = g.r.shape

    # ---- A. the full lag table, checked against the published tplus_table.json -------------------------------------
    published = json.loads((LAB / "outputs" / "L1" / "tplus_table.json").read_text())["rows"]
    table, pnls = {}, {}
    for name, w in books.items():
        table[name] = {}
        for ex in EXECUTIONS:
            p = gtm.pnl_from_weights(g, w, ex)["gross"]
            pnls[(name, ex)] = p
            table[name][ex] = gtm.stats(p, start=START)["sharpe"]
        assert table[name] == published[name], (name, table[name], published[name])
    derived = {}
    for name, row in table.items():
        derived[name] = {
            "timing_bonus_same_bar_minus_t1_close": round(row["same_bar"] - row["t+1_close"], 2),
            "fill_optimism_t1_close_minus_t1_open": round(row["t+1_close"] - row["t+1_open"], 2),
            "fill_optimism_pct_of_t1_close": round(100 * (row["t+1_close"] - row["t+1_open"]) / row["t+1_close"], 1),
            "t2_open_over_t1_open": round(row["t+2_open"] / row["t+1_open"], 2),
            "loading_on_same_day_return": loading_on_today(books[name], g, 0)[0],
            "loading_on_next_day_return": loading_on_today(books[name], g, 1)[0],
        }
    save_json("lag_table_full", {"note": "Gross Sharpe by execution timing, Y01-Y12, point-in-time universe. Matches outputs/L1/tplus_table.json cell by cell.",
                                 "rows": table, "derived": derived})

    # ---- B. anatomy of the -53.16 ---------------------------------------------------------------------------------
    w = np.nan_to_num(books["reversal_5d_longshort"])
    r = np.nan_to_num(g.r)
    same = pnls[("reversal_5d_longshort", "same_bar")][START:]
    t1c = pnls[("reversal_5d_longshort", "t+1_close")][START:]
    long_w, short_w = np.where(w > 0, w, 0.0), np.where(w < 0, w, 0.0)
    n_long, n_short = (long_w > 0).sum(1), (short_w < 0).sum(1)
    avg_long_today = (np.where(long_w > 0, r, 0.0).sum(1) / np.maximum(n_long, 1))[START:]
    avg_short_today = (np.where(short_w < 0, r, 0.0).sum(1) / np.maximum(n_short, 1))[START:]
    flipped = -same
    wealth = lambda x: np.cumsum(np.log10(np.maximum(1 + x, 1e-300)))  # log10 growth of $1 (stays finite when wealth -> 0)
    flipped_stats = gtm.stats(flipped)
    anatomy = {
        "strategy": "5-day reversal, decile long-short (long the 10% worst 5-day performers, short the 10% best), rebalanced daily, gross exposure 2.0",
        "same_bar_sharpe": table["reversal_5d_longshort"]["same_bar"],
        "t1_close_sharpe": table["reversal_5d_longshort"]["t+1_close"],
        "evaluation_days": int(len(same)),
        "days_with_a_loss_same_bar": int((same < 0).sum()),
        "share_of_days_with_a_loss_pct": round(100 * float((same < 0).mean()), 1),
        "same_bar_mean_bps_per_day": round(float(same.mean()) * 1e4, 1),
        "same_bar_sd_bps_per_day": round(float(same.std(ddof=1)) * 1e4, 1),
        "same_bar_mean_over_sd": round(float(same.mean() / same.std(ddof=1)), 2),
        "same_bar_best_day_bps": round(float(same.max()) * 1e4, 1),
        "same_bar_worst_day_bps": round(float(same.min()) * 1e4, 1),
        "same_bar_final_wealth": gtm.stats(same)["final_wealth"],
        "same_bar_log10_final_wealth": round(float(wealth(same)[-1]), 1),
        "honest_t1_close_mean_bps_per_day": round(float(t1c.mean()) * 1e4, 1),
        "bug_to_edge_ratio": round(float(same.mean() / t1c.mean()), 1),
        "avg_return_today_of_stocks_the_signal_buys_bps": round(float(np.nanmean(avg_long_today)) * 1e4, 1),
        "avg_return_today_of_stocks_the_signal_sells_bps": round(float(np.nanmean(avg_short_today)) * 1e4, 1),
        "weights_vs_same_day_return_rank_corr": derived["reversal_5d_longshort"]["loading_on_same_day_return"],
        "weights_vs_next_day_return_rank_corr": derived["reversal_5d_longshort"]["loading_on_next_day_return"],
        "sign_flipped_same_bar_sharpe": flipped_stats["sharpe"],
        "sign_flipped_log10_final_wealth": round(float(wealth(flipped)[-1]), 1),
        "sign_flipped_max_drawdown_pct": flipped_stats["max_dd_pct"],
        "lesson": "A same-bar backtest earns w[t]*r[t]. The 5-day reversal signal contains r[t] with a NEGATIVE sign, so the bug charges the strategy "
                  "for every move it just saw. Flipping the sign 'fixes' it into an equally impossible fortune.",
    }
    save_json("same_bar_reversal", anatomy)
    cur = pd.DataFrame({"log10_wealth_same_bar": wealth(same), "log10_wealth_sign_flipped": wealth(flipped), "log10_wealth_t1_close_honest": wealth(t1c)})
    ends = np.arange(20, len(cur), 21)
    cur = cur.iloc[ends].reset_index(drop=True)
    cur.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(cur))]
    cur.index.name = "month"
    cur.to_csv(OUT / "same_bar_reversal_curves_monthly.csv", float_format="%.4f")

    # ---- C. the overnight gap as "free alpha" -----------------------------------------------------------------------
    ron, rid = np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
    hs = np.nan_to_num(g.half_spread_bps)
    gap = {}
    for thr in [0.02, 0.03, 0.04, 0.05]:
        m = pit & (g.r_on >= thr)
        m[:START] = False
        n = m.sum(1)
        wt = np.divide(m.astype(float), n[:, None], out=np.zeros(m.shape), where=n[:, None] > 0)   # equal weight the day's gappers
        fake = (wt * r).sum(1)[START:]                       # signal uses the OPEN, fill assumed at yesterday's CLOSE: earns the gap
        honest = (wt * rid).sum(1)[START:]                   # fill at the open: earns only open -> close
        cost = (2 * wt * hs).sum(1)[START:] / 1e4            # in at the open, out at the close: 2 units traded per unit of weight
        gap[f"gap_up_{int(thr * 100)}pct"] = {
            "events": int(m.sum()), "avg_names_per_day": round(float(n[START:].mean()), 1),
            "share_of_days_with_no_signal_pct": round(100 * float((n[START:] == 0).mean()), 1),
            "mean_gap_bps_per_name": round(float(ron[m].mean()) * 1e4, 1),
            "mean_open_to_close_bps_per_name": round(float(rid[m].mean()) * 1e4, 1),
            "avg_half_spread_bps": round(float(hs[m].mean()), 1),
            "fake_fill_at_prior_close_sharpe": gtm.stats(fake)["sharpe"],
            "honest_fill_at_open_gross_sharpe": gtm.stats(honest)["sharpe"],
            "honest_fill_at_open_net_sharpe": gtm.stats(honest - cost)["sharpe"],
        }
    save_json("gap_free_alpha", {
        "rule": "Each day buy (equal weight) every stock that gapped UP by at least X% between yesterday's close and today's open; hold to today's close.",
        "main_threshold": "gap_up_3pct (fixed before the run); the other thresholds are shown to prove the shape is not a choice",
        "truth": "The Ground-Truth Market has no gap effect. Whatever the fake backtest earns is the gap itself, paid before you could trade.",
        "results": gap})

    print(json.dumps({"lag_table": table, "derived": derived}, indent=1))
    print(json.dumps(anatomy, indent=1))
    print(json.dumps(gap, indent=1))


if __name__ == "__main__":
    main()
