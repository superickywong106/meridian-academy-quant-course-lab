"""I3.1 experiment: horizons that match holding periods. IC-decay curves, the horizon trap, and the IC-versus-turnover trade-off.

Run (system Python is enough: numpy + pandas only, about 3 minutes):
    python3 course_lab/experiments/i3_horizons.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit through i3_common.py, read-only.
Outputs go to course_lab/outputs/L2/i3/ :

  horizons_ic_by_lag.csv        rank IC between the signal at the close of day t and the return earned on day t+k alone (k = 1..60;
                                k = 1 is the intraday return of t+1, because the T+1 rule gives you the next open), for the course's
                                120/5 momentum, the 5-day reversal and a seeded noise column, plus the planted oracle signals
                                (g.true_mom, -g.true_rev). The curve is the signal's fingerprint. Standard errors are for one lag.
  horizons_ic_by_horizon.csv    rank IC between the signal and the compounded return from the open of t+1 to the close of t+h
                                (h = 1..60): raw, divided by sqrt(h), and against a sector-neutral target. t-statistics are overlap-adjusted
                                (effective sample = dates / h); 'naive_t' ignores the overlap, which is the usual shortcut.
  horizons_rebalance_sweep.csv  decile long-short books at rebalance intervals 1, 2, 3, 5, 10, 21, 42 days: gross and net Sharpe,
                                net at 2x costs, turnover, cost drag, edge versus cost per unit traded, break-even cost multiple.
  horizons_persistence.csv      rank autocorrelation of each score with itself k days later (a signal's persistence sets its turnover).
  horizons.json                 headline numbers for the lesson: half-lives, the horizon trap, the pain-point case, truth alignment
                                (how much of the planted signal each feature carries), the Trial Counter (N = 14 P&L variants).

Nothing here is a real-world number. N for the sweep: 2 signals x 7 intervals = 14 variants; the IC tables are diagnostics, not variants.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from i3_common import (START, cs_rank, day_return, decile_book, edge_bps_per_unit, forward_returns, ic_summary, momentum_signal, rank_ic,
                       reversal_signal, run, save_csv, save_json, sector_demean, setup, true_alpha)

warnings.filterwarnings("ignore")
LAGS = list(range(1, 61))
HORIZONS = [1, 2, 3, 5, 10, 15, 20, 30, 40, 60]
EVERY = [1, 2, 3, 5, 10, 21, 42]
COST_PER_UNIT_BPS = 18.8          # the market's average toll per unit traded (L1 edge_per_trade.json, momentum row)


def mean_rank_corr(A: np.ndarray, B: np.ndarray, start: int = START) -> float:
    """Average over dates of the cross-sectional rank correlation of two scores (truth alignment / persistence)."""
    return float(np.nanmean(rank_ic(A, B)[start:]))


def main():
    g, pit = setup()
    mom, elig = momentum_signal(g, pit)
    rev, _ = reversal_signal(g, pit)
    rev = np.where(elig, rev, np.nan)                      # same universe for every signal: eligible = tradable and age >= 130
    rng = np.random.default_rng(3)
    noise = np.where(elig, rng.standard_normal(g.r.shape), np.nan)
    o_mom = np.where(elig, g.true_mom, np.nan)
    o_rev = np.where(elig, -g.true_rev, np.nan)
    sigs = {"mom": mom, "rev": rev, "noise": noise, "oracle_mom": o_mom, "oracle_rev": o_rev}

    # ---------- 1. IC by lag: the fingerprint ----------
    rows = []
    for k in LAGS:
        R = day_return(g, k)
        row = {"lag_days": k}
        for n, F in sigs.items():
            s = ic_summary(rank_ic(F, R))
            row[f"ic_{n}"], row[f"se_{n}"] = round(s["ic"], 5), round(s["se"], 5)
        rows.append(row)
    by_lag = pd.DataFrame(rows)
    save_csv("horizons_ic_by_lag", by_lag, index=False)
    bins = {"1-3": (1, 3), "4-6": (4, 6), "7-10": (7, 10), "11-20": (11, 20), "21-40": (21, 40), "41-60": (41, 60)}
    binned = {}
    for b, (a, z) in bins.items():
        sub = by_lag[(by_lag.lag_days >= a) & (by_lag.lag_days <= z)]
        binned[b] = {n: round(float(sub[f"ic_{n}"].mean()), 5) for n in sigs}
        binned[b]["se_one_lag"] = round(float(sub["se_mom"].mean()), 5)

    # ---------- 2. IC by cumulative horizon: the trap ----------
    FR = forward_returns(g, HORIZONS)
    rows = []
    for h in HORIZONS:
        R = FR[h]
        Rn = sector_demean(R, g.sector)
        row = {"horizon_days": h}
        for n in ("mom", "rev", "noise"):
            s = ic_summary(rank_ic(sigs[n], R), overlap=h)
            sn = ic_summary(rank_ic(sigs[n], Rn), overlap=h)
            naive = ic_summary(rank_ic(sigs[n], R), overlap=1)
            row.update({f"ic_{n}": round(s["ic"], 5), f"t_{n}": round(s["t"], 2), f"naive_t_{n}": round(naive["t"], 2),
                        f"ic_per_sqrt_h_{n}": round(s["ic"] / np.sqrt(h), 5), f"ic_neutral_target_{n}": round(sn["ic"], 5),
                        f"t_neutral_target_{n}": round(sn["t"], 2)})
        rows.append(row)
    by_h = pd.DataFrame(rows)
    save_csv("horizons_ic_by_horizon", by_h, index=False)

    # ---------- 3. persistence: how much of today's ranking is tomorrow's ----------
    pers_rows = []
    for k in (1, 2, 3, 5, 10, 21, 42, 63):
        row = {"lag_days": k}
        for n in ("mom", "rev"):
            F = sigs[n]
            later = np.vstack([F[k:], np.full((k, F.shape[1]), np.nan)])           # the same slot k days later
            same = np.vstack([g.sid[k:], np.full((k, F.shape[1]), -2)]) == g.sid     # only if it is still the same stock
            row[f"rank_autocorr_{n}"] = round(mean_rank_corr(F, np.where(same, later, np.nan)), 4)
        pers_rows.append(row)
    pers = pd.DataFrame(pers_rows)
    save_csv("horizons_persistence", pers, index=False)

    # ---------- 4. the IC-versus-turnover trade-off: rebalance interval sweep ----------
    sweep, books = [], {}
    for n, F in (("mom", mom), ("rev", rev)):
        for every in EVERY:
            W = decile_book(F, elig, every)
            r = run(g, W)
            r2 = run(g, W, cost_mult=2.0)
            edge = edge_bps_per_unit(r["p"])
            cost_unit = float(r["p"]["cost"][START:].sum() / r["p"]["turnover"][START:].sum() * 1e4)
            sweep.append({"signal": n, "rebalance_every_days": every, "gross_sharpe": r["gross"]["sharpe"], "net_sharpe": r["net"]["sharpe"],
                          "net_sharpe_2x_costs": r2["net"]["sharpe"], "turnover_x_per_year": r["turnover_x"], "cost_drag_pct_per_year": r["cost_drag_pct"],
                          "edge_bps_per_unit_traded": round(edge, 1), "cost_bps_per_unit_traded": round(cost_unit, 1),
                          "break_even_cost_multiple": round(edge / cost_unit, 2)})
            books[(n, every)] = r
    sw = pd.DataFrame(sweep)
    save_csv("horizons_rebalance_sweep", sw, index=False)

    # ---------- 5. headline numbers ----------
    def pick(df, h, col):
        return float(df.loc[df.horizon_days == h, col].iloc[0])

    ic1_rev = float(by_lag.loc[by_lag.lag_days == 1, "ic_rev"].iloc[0])
    half_rev = next(int(k) for k, v in zip(by_lag.lag_days, by_lag.ic_rev) if v <= ic1_rev / 2)       # first lag at or under half the day-1 IC
    truth = {"momentum_feature_vs_oracle": round(mean_rank_corr(mom, o_mom), 3), "reversal_feature_vs_oracle": round(mean_rank_corr(rev, o_rev), 3),
             "noise_vs_oracle_mom": round(mean_rank_corr(noise, o_mom), 3), "noise_vs_oracle_rev": round(mean_rank_corr(noise, o_rev), 3)}
    mom_sw = sw[sw.signal == "mom"].set_index("rebalance_every_days")
    rev_sw = sw[sw.signal == "rev"].set_index("rebalance_every_days")
    head = {
        "setup": {"universe": "pit & age >= 130 (eligible for the 120/5 momentum), delisted names included until their last trade",
                  "label": "return from the OPEN of t+1 (T+1 rule); same stock only; after a delisting the money sits in cash (no dropna)",
                  "eval_dates": int(len(np.isfinite(rank_ic(mom, day_return(g, 1))[START:]))), "n_stocks_per_date_avg": round(float(elig[START:].sum(axis=1).mean()), 0)},
        "ic_by_lag_binned": binned,
        "reversal_ic_half_life_days": half_rev,
        "reversal_ic_lag1_to_lag5": [round(float(by_lag.loc[by_lag.lag_days == k, "ic_rev"].iloc[0]), 5) for k in range(1, 8)],
        "momentum_ic_lag1": round(float(by_lag.loc[by_lag.lag_days == 1, "ic_mom"].iloc[0]), 5),
        "momentum_ic_lag_1_to_60_mean": round(float(by_lag.ic_mom.mean()), 5),
        "horizon_trap": {
            "momentum_ic_h1": pick(by_h, 1, "ic_mom"), "momentum_ic_h20": pick(by_h, 20, "ic_mom"), "momentum_ic_h60": pick(by_h, 60, "ic_mom"),
            "momentum_t_h1": pick(by_h, 1, "t_mom"), "momentum_t_h20": pick(by_h, 20, "t_mom"), "momentum_t_h60": pick(by_h, 60, "t_mom"),
            "momentum_naive_t_h20": pick(by_h, 20, "naive_t_mom"), "momentum_naive_t_h60": pick(by_h, 60, "naive_t_mom"),
            "momentum_ic_per_sqrt_h_h1": pick(by_h, 1, "ic_per_sqrt_h_mom"), "momentum_ic_per_sqrt_h_h20": pick(by_h, 20, "ic_per_sqrt_h_mom"),
            "momentum_ic_per_sqrt_h_h60": pick(by_h, 60, "ic_per_sqrt_h_mom"),
            "reversal_best_horizon_days": int(by_h.loc[by_h.ic_rev.idxmax(), "horizon_days"]), "reversal_ic_at_best": float(by_h.ic_rev.max()),
            "reversal_ic_h20": pick(by_h, 20, "ic_rev"), "noise_ic_h60": pick(by_h, 60, "ic_noise"), "noise_naive_t_h60": pick(by_h, 60, "naive_t_noise"),
            "reversal_t_h1_raw_vs_neutral_target": [pick(by_h, 1, "t_rev"), pick(by_h, 1, "t_neutral_target_rev")],
            "momentum_best_ic_horizon_days": int(by_h.loc[by_h.ic_mom.idxmax(), "horizon_days"]),
        },
        "persistence": {k: {"rank_autocorr_mom": float(v1), "rank_autocorr_rev": float(v2)} for k, v1, v2 in zip(pers.lag_days, pers.rank_autocorr_mom, pers.rank_autocorr_rev)},
        "pain_point_case": {
            "feature": "120/5 momentum", "label_horizon_days": 20, "ic_h20": pick(by_h, 20, "ic_mom"), "naive_t_h20": pick(by_h, 20, "naive_t_mom"),
            "honest_t_h20": pick(by_h, 20, "t_mom"),
            "rebalance_every_2_days": {k: float(mom_sw.loc[2, k]) for k in ("gross_sharpe", "net_sharpe", "net_sharpe_2x_costs", "turnover_x_per_year", "cost_drag_pct_per_year")},
            "rebalance_every_3_days": {k: float(mom_sw.loc[3, k]) for k in ("gross_sharpe", "net_sharpe", "net_sharpe_2x_costs", "turnover_x_per_year", "cost_drag_pct_per_year")},
            "rebalance_every_1_day": {k: float(mom_sw.loc[1, k]) for k in ("gross_sharpe", "net_sharpe", "turnover_x_per_year", "cost_drag_pct_per_year")},
            "rebalance_every_21_days": {k: float(mom_sw.loc[21, k]) for k in ("gross_sharpe", "net_sharpe", "net_sharpe_2x_costs", "turnover_x_per_year", "cost_drag_pct_per_year")},
            "rebalance_every_5_days_course1_book": {k: float(mom_sw.loc[5, k]) for k in ("gross_sharpe", "net_sharpe", "turnover_x_per_year", "cost_drag_pct_per_year")},
        },
        "reversal_cannot_be_rescued": {"best_net_sharpe_over_intervals": float(rev_sw.net_sharpe.max()), "best_gross_sharpe_over_intervals": float(rev_sw.gross_sharpe.max()),
                                       "gross_sharpe_daily": float(rev_sw.loc[1, "gross_sharpe"]), "gross_sharpe_every_5_days": float(rev_sw.loc[5, "gross_sharpe"]),
                                       "gross_sharpe_every_21_days": float(rev_sw.loc[21, "gross_sharpe"])},
        "truth_alignment": truth,
        "trial_counter": {"n_pnl_variants": len(sw), "per_signal": len(EVERY), "note": "2 signals x 7 rebalance intervals; every Sharpe from the sweep carries N=14 (7 within its signal)"},
        "cross_checks": {"course1_momentum_weekly": {"gross": 1.32, "net": 0.54, "turnover_x": 38.7}, "course1_reversal_daily": {"gross": 0.66, "net": -8.37, "turnover_x": 410.8}},
    }
    # the sweep must reproduce the Course 1 books (interval 5 for momentum, interval 1 for reversal on the same eligibility)
    assert (mom_sw.loc[5, "gross_sharpe"], mom_sw.loc[5, "net_sharpe"], mom_sw.loc[5, "turnover_x_per_year"]) == (1.32, 0.54, 38.7)
    save_json("horizons", head)

    print("IC by lag (x1e-3):  lag  mom  rev  noise  oracle_mom  oracle_rev")
    for k in (1, 2, 3, 4, 5, 6, 8, 10, 20, 40, 60):
        r = by_lag[by_lag.lag_days == k].iloc[0]
        print(f"  {k:>3} {r.ic_mom*1e3:6.2f} {r.ic_rev*1e3:6.2f} {r.ic_noise*1e3:6.2f} {r.ic_oracle_mom*1e3:6.2f} {r.ic_oracle_rev*1e3:6.2f}   se_one_lag {r.se_mom*1e3:.2f}")
    print("binned:", binned)
    print("by horizon:\n", by_h[["horizon_days", "ic_mom", "t_mom", "naive_t_mom", "ic_per_sqrt_h_mom", "ic_rev", "t_rev", "ic_noise", "t_noise"]].to_string())
    print("persistence:\n", pers.to_string())
    print("sweep:\n", sw.to_string())
    print("truth alignment:", truth, "| reversal half-life (days):", half_rev)
    print("pain point:", head["pain_point_case"])


if __name__ == "__main__":
    main()
