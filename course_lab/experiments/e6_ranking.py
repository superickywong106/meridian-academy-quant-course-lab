"""E6.3 experiment: rank, do not threshold. Absolute versus relative signals, all ten deciles, what hides inside a "neutral" book,
and the lead-lag information-coefficient profile that catches a mis-aligned factor.

Run (system Python is enough: numpy + pandas only, about 30 seconds):
    python3 course_lab/experiments/e6_ranking.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit read-only.
Outputs go to course_lab/outputs/L1/e6/ :

  ranking_deciles.csv          the ten deciles of the 120/5 momentum signal: annualised average return, its standard error, and the
                               distance from the all-stock average. Reproduces real_edge_momentum.json to the last decimal.
  ranking_book.json            the long-short book (gross 1.32 / net 0.54 reproduced), the absolute version of the same idea, each leg
                               alone, the decile spread split between the long and the short side, sector concentration, rolling beta,
                               crash-window returns, turnover and cost, and the alignment trap (what a mis-aligned factor does to a spread).
  ranking_ic_profile.csv       average cross-sectional rank correlation (IC) between the factor at close t and the close-to-close return on
                               day t+k, k = -3 ... +5, for the proper factor (return from t-125 to t-5) and for a hurried one that forgot the skip.
  ranking_sector_share.csv     share of the long leg by sector on the date with the most concentrated long leg, beside the universe's shares.
  ranking_beta_rolling.csv     rolling 252-day beta of the long-short book to the market, sampled every 21 days.
  ranking_curves_monthly.csv   growth of $1: long-short (net and gross), absolute version (net), market.
  ranking_scatter_daily.csv    3,024 evaluation days: the market's daily return, the absolute version's and the long-short book's (gross), for scatter plots.

Nothing here is a real-world number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e6_common import (CRASH_END, CRASH_START, START, S, alpha_beta, gtm, load_l1, momentum_signal, month_labels, monthly_curves, qk,
                       save_csv, save_json, setup, tear)

BAD_LAG = 125   # the hurried factor: pct_change(125) with no skip, so it contains today's return


def decile_table(g, mom, elig):
    """Identical to exp_real_edge: average return over the 5 days AFTER close t (starting at t+1), sampled weekly, by signal decile."""
    fwd = pd.DataFrame(np.nan_to_num(g.r)).iloc[::-1].rolling(5).sum().iloc[::-1].shift(-1).to_numpy()
    per = [[] for _ in range(10)]
    for t in range(START, len(g.r) - 6, 5):
        ok = elig[t] & np.isfinite(mom[t])
        if ok.sum() < 50:
            continue
        ranks = pd.Series(mom[t, ok]).rank(pct=True).to_numpy()
        d = np.minimum((ranks * 10).astype(int), 9)
        f = fwd[t, ok]
        for k in range(10):
            per[k].append(f[d == k].mean())
    means = [float(np.nanmean(v)) * 100 * 52 for v in per]
    ses = [float(np.nanstd(v, ddof=1) / np.sqrt(len(v))) * 100 * 52 for v in per]
    return means, ses, len(per[0])


def rank_ic(g, factor, k, valid, ret):
    """Mean over days of the cross-sectional rank correlation between factor[t] and ret[t + k] (same stock only)."""
    T = factor.shape[0]
    vals = []
    for t in range(START, T - 6):
        j = t + k
        ok = valid[t] & np.isfinite(factor[t]) & np.isfinite(ret[j]) & (g.sid[j] == g.sid[t])
        if ok.sum() < 50:
            continue
        a = factor[t, ok].argsort().argsort().astype(float)
        b = ret[j, ok].argsort().argsort().astype(float)
        a -= a.mean()
        b -= b.mean()
        vals.append(float(a @ b / np.sqrt((a @ a) * (b @ b))))
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(len(vals)))


def main():
    g, pit = setup()
    m = g.mkt
    mom, elig = momentum_signal(g, pit)
    idx = g.adjusted_index()

    # ---------- the long-short book and the deciles ----------
    w = S.decile_long_short(mom, elig, 0.1, 5)
    p = gtm.pnl_from_weights(g, w, "t+1_open")
    ref = load_l1("real_edge_momentum.json")
    ls_g, ls_n = tear(p["gross"]), tear(p["net"])
    assert ls_g == ref["gross"] and ls_n == ref["net"], (ls_g, ls_n)
    means, ses, n_weeks = decile_table(g, mom, elig)
    assert [round(x, 2) for x in means] == ref["annualized_return_by_decile_pct"], means
    avg = float(np.mean(means))
    dec = pd.DataFrame({"decile": range(1, 11), "annualised_return_pct": np.round(means, 2), "standard_error_pct": np.round(ses, 2),
                        "vs_all_stock_average_pct": np.round(np.array(means) - avg, 2)})
    save_csv("ranking_deciles", dec, index=False)
    spread = means[9] - means[0]
    short_side = avg - means[0]
    long_side = means[9] - avg

    # ---------- absolute versus relative ----------
    w_abs = S.ts_momentum(g, 120, elig)                               # hold every stock that is up over the last 120 days
    pa = gtm.pnl_from_weights(g, w_abs, "t+1_open")
    pl = gtm.pnl_from_weights(g, np.where(w > 0, w, 0.0), "t+1_open")
    ps = gtm.pnl_from_weights(g, np.where(w < 0, w, 0.0), "t+1_open")
    mm = m[START:]

    def block(x):
        t_ = tear(x)
        ab = alpha_beta(x[START:], m[START:])
        return {"sharpe": t_["sharpe"], "cagr_pct": t_["cagr_pct"], "max_dd_pct": t_["max_dd_pct"],
                "corr_with_market": ab["corr_with_market"], "beta": ab["beta"]}

    comparison = {
        "absolute_up_over_120_days_long_only_gross": block(pa["gross"]), "absolute_net": block(pa["net"]),
        "ranking_long_short_gross": block(p["gross"]), "ranking_long_short_net": block(p["net"]),
        "long_leg_only_gross": block(pl["gross"]), "short_leg_only_gross": block(ps["gross"]),
    }

    # ---------- concentration inside a dollar-neutral book ----------
    reb = [t for t in range(START, len(w)) if t % 5 == 0 and np.abs(w[t]).sum() > 0]
    sec = g.sector
    long_share = np.zeros((len(reb), 10))
    net_sec = np.zeros((len(reb), 10))
    uni_share = np.zeros((len(reb), 10))
    n_long, n_short = [], []
    for a, t in enumerate(reb):
        lw, sw = np.where(w[t] > 0, w[t], 0.0), np.where(w[t] < 0, -w[t], 0.0)
        n_long.append(int((w[t] > 0).sum()))
        n_short.append(int((w[t] < 0).sum()))
        for s_ in range(10):
            in_s = sec[t] == s_
            long_share[a, s_] = lw[in_s].sum() / lw.sum()
            net_sec[a, s_] = lw[in_s].sum() - sw[in_s].sum()          # in units of capital (each leg = 100%)
            uni_share[a, s_] = (in_s & elig[t]).sum() / elig[t].sum()
    worst = int(np.argmax(long_share.max(axis=1)))
    eff_n_long = float(np.mean([1.0 / np.sum(np.where(w[t] > 0, w[t], 0.0) ** 2) * 1.0 for t in reb]))
    sector_df = pd.DataFrame({"sector": range(10), "long_leg_share_pct": 100 * long_share[worst], "universe_share_pct": 100 * uni_share[worst]})
    save_csv("ranking_sector_share", sector_df, index=False)
    conc = {
        "names_per_side_avg": [round(float(np.mean(n_long)), 1), round(float(np.mean(n_short)), 1)],
        "gross_exposure": round(float(np.abs(w[START:]).sum(axis=1).mean()), 2),
        "net_dollar_exposure": round(float(w[START:].sum(axis=1).mean()), 3),
        "effective_number_of_long_names": round(eff_n_long, 1),
        "largest_sector_share_of_long_leg_avg_pct": round(100 * float(long_share.max(axis=1).mean()), 1),
        "largest_sector_share_of_long_leg_max_pct": round(100 * float(long_share.max()), 1),
        "largest_universe_sector_share_avg_pct": round(100 * float(uni_share.max(axis=1).mean()), 1),
        "largest_net_sector_bet_avg_pct_of_capital": round(100 * float(np.abs(net_sec).max(axis=1).mean()), 1),
        "largest_net_sector_bet_max_pct_of_capital": round(100 * float(np.abs(net_sec).max()), 1),
        "most_concentrated_date": {"year": f"Y{(reb[worst] - START) // 252 + 1:02d}", "day_of_year": int((reb[worst] - START) % 252 + 1),
                                   "sector_with_most": int(np.argmax(long_share[worst])),
                                   "share_pct": round(100 * float(long_share[worst].max()), 1),
                                   "universe_share_of_that_sector_pct": round(100 * float(uni_share[worst][np.argmax(long_share[worst])]), 1)},
    }

    # ---------- beta that the word "neutral" hides ----------
    xs, ms = pd.Series(p["gross"]), pd.Series(m)
    rb = (xs.rolling(252).cov(ms) / ms.rolling(252).var())
    rb_eval = rb.iloc[START + 251:]
    pts = rb_eval.iloc[::21]
    beta_df = pd.DataFrame({"rolling_252d_beta": pts.to_numpy()}, index=[f"Y{(i * 21 + 251) // 252 + 1:02d}-D{(i * 21 + 251) % 252 + 1:03d}" for i in range(len(pts))])
    beta_df.index.name = "date"
    save_csv("ranking_beta_rolling", beta_df)

    def window(x, a, b):
        return round(100 * float(np.prod(1 + np.asarray(x)[a:b]) - 1), 1)

    hidden = {
        "full_sample_beta_ls_gross": alpha_beta(p["gross"][START:], m[START:])["beta"],
        "full_sample_corr_ls_gross": alpha_beta(p["gross"][START:], m[START:])["corr_with_market"],
        "rolling_252d_beta_min": round(float(rb_eval.min()), 2), "rolling_252d_beta_max": round(float(rb_eval.max()), 2),
        "beta_in_the_252_days_before_the_crash": alpha_beta(p["gross"][CRASH_START - 252:CRASH_START], m[CRASH_START - 252:CRASH_START])["beta"],
        "crash_window_return_pct": {"ranking_long_short_gross": window(p["gross"], CRASH_START, CRASH_END),
                                    "absolute_long_only_gross": window(pa["gross"], CRASH_START, CRASH_END),
                                    "market": window(m, CRASH_START, CRASH_END)},
        "note": "One crash is one observation. Real momentum books are known to suffer in sharp rebounds after crashes (R5 F050, FACT-TBC); this simulator's crash has no rebound.",
    }

    # ---------- alignment: IC profile and the mis-aligned spread ----------
    ret = np.where(np.isfinite(g.r), g.r, np.nan)
    past_bad = np.vstack([np.full((BAD_LAG, idx.shape[1]), np.nan), idx[:-BAD_LAG]])
    hurried = np.where(elig, idx / past_bad - 1, np.nan)                  # includes today's return
    lags = list(range(-3, 6))
    rows = []
    for k in lags:
        a, a_se = rank_ic(g, mom, k, elig, ret)
        b, b_se = rank_ic(g, hurried, k, elig, ret)
        rows.append({"k_days_after_signal": k, "ic_proper_120_5": round(a, 4), "ic_proper_standard_error": round(a_se, 4),
                     "ic_hurried_125_0": round(b, 4), "ic_hurried_standard_error": round(b_se, 4)})
    ic_df = pd.DataFrame(rows)
    save_csv("ranking_ic_profile", ic_df, index=False)

    # weekly decile spread, honest (return AFTER the signal) versus mis-aligned (return ending TODAY), for the hurried factor
    def spread_for(factor, aligned: bool):
        r0 = np.nan_to_num(g.r)
        vals = []
        for t in range(START, len(g.r) - 6, 5):
            ok = elig[t] & np.isfinite(factor[t])
            if ok.sum() < 50:
                continue
            ranks = pd.Series(factor[t, ok]).rank(pct=True).to_numpy()
            d = np.minimum((ranks * 10).astype(int), 9)
            f = r0[t + 1: t + 6, ok].sum(axis=0) if aligned else r0[t - 4: t + 1, ok].sum(axis=0)
            vals.append(f[d == 9].mean() - f[d == 0].mean())
        return float(np.mean(vals)) * 100 * 52

    align = {
        "hurried_factor_spread_honest_pct_per_year": round(spread_for(hurried, True), 1),
        "hurried_factor_spread_misaligned_pct_per_year": round(spread_for(hurried, False), 1),
        "proper_factor_spread_honest_pct_per_year": round(spread_for(mom, True), 1),
        "proper_factor_spread_misaligned_pct_per_year": round(spread_for(mom, False), 1),
        "meaning": "misaligned = the factor at close t is joined to the 5 days ENDING at t instead of the 5 days after t",
    }

    out = {
        "book": {"rule": ref["rule"], "gross": ls_g, "net": ls_n, "annual_turnover_x": ref["annual_turnover_x"],
                 "cost_drag_pct_per_year_1x": load_l1("cost_sensitivity.json")["rows"]["momentum_120_5_weekly"]["1x"]["cost_drag_pct_per_year"]},
        "deciles": {"annualised_return_pct": [round(x, 2) for x in means], "standard_error_pct": [round(x, 2) for x in ses], "n_weeks": n_weeks,
                    "all_stock_average_pct": round(avg, 2), "top_minus_bottom_pct": round(spread, 2),
                    "top_above_average_pct": round(long_side, 2), "bottom_below_average_pct": round(short_side, 2),
                    "share_of_spread_from_short_side_pct": round(100 * short_side / spread, 1),
                    "deciles_2_to_9_range_pct": [round(min(means[1:9]), 2), round(max(means[1:9]), 2)]},
        "absolute_vs_relative": comparison,
        "concentration": conc,
        "hidden_beta": hidden,
        "alignment_trap": align,
        "n_variants_tried": 1,
    }
    save_json("ranking_book", out)
    save_csv("ranking_scatter_daily", pd.DataFrame({"market": m[START:], "absolute_long_only_gross": pa["gross"][START:],
                                                    "ranking_long_short_gross": p["gross"][START:]}).rename_axis("eval_day"))
    save_csv("ranking_curves_monthly", monthly_curves({"long_short_net": p["net"], "long_short_gross": p["gross"], "absolute_net": pa["net"], "market": m}))

    print("deciles (%/yr):", [round(x, 2) for x in means])
    print("standard errors:", [round(x, 2) for x in ses])
    print(f"top-bottom {spread:.2f}; average {avg:.2f}; top above avg {long_side:.2f}; bottom below avg {short_side:.2f} ({100*short_side/spread:.1f}% of spread)")
    for k, v in comparison.items():
        print(f"{k:42s}", v)
    print("concentration:", conc)
    print("hidden beta:", hidden)
    print(ic_df.to_string())
    print("alignment:", align)


if __name__ == "__main__":
    main()
