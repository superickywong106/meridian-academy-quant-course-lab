"""E6.1 experiment: one trend rule, written story-first, tested once, then taken apart.

Run (system Python is enough: numpy + pandas only, about 15 seconds):
    python3 course_lab/experiments/e6_trend.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit read-only.
Outputs go to course_lab/outputs/L1/e6/ :

  trend_rule_card.json          THE headline. The pre-registered rule (N = 1): hold each stock while its price is above its
                                200-day average, 1/N of capital per stock, cash when off, rebalance every 21 trading days,
                                trade the next open, point-in-time universe. Gross and net scores, invested share, turnover,
                                cost drag, lag table, cost table, crash window, the worst market days, the five-window
                                robustness check (50/100/150/200/250, so N = 5 once printed), trade anatomy of the stock-level
                                holding episodes, breadth statistics, the three-costumes correlation recap, the knob arithmetic.
  trend_curves_monthly.csv      growth of $1 at each 21-day month end: trend (net and gross), market, equal weight (always on).
  trend_underwater_monthly.csv  worst drawdown reached inside each 21-day month: trend, market.
  trend_window_check.csv        the five windows side by side.
  trend_trade_hist.csv          histogram of stock-level trade returns (bins of 10 percentage points, last bin = 300% and up).

Conventions: weights are held fixed between rebalance days, so (as in the course's weekly momentum book) no drift-trading cost
is charged between rebalances. Cash earns 0% in the Ground-Truth Market (there is no interest rate in it).
Nothing here is a real-world number.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from e6_common import (CRASH_END, CRASH_START, START, alpha_beta, gtm, hold_between_rebalances, load_l1,
                       monthly_curves, monthly_worst_drawdown, qk, S, save_csv, save_json, setup, tear)

WINDOW = 200        # chosen from the story ("trends last months": a ~10-month average), before looking at any result
EVERY = 21          # rebalance about monthly
WINDOW_CHECK = [50, 100, 150, 200, 250]


def trend_weights(g, window: int = WINDOW, every: int = EVERY):
    """The whole rule. Returns (weights decided at close t, the on/off signal)."""
    pit = (g.sid >= 0) & (g.age >= 1)
    px = pd.DataFrame(g.adjusted_index())                       # total-return index, restarts at 1.0 on each IPO
    above = (px > px.rolling(window).mean()).to_numpy()
    on = above & pit & (g.age >= window)                         # only a stock's OWN history counts
    n = pit.sum(axis=1, keepdims=True)
    target = np.where(on, 1.0 / np.maximum(n, 1), 0.0)           # 1/N per stock; a stock that is off sits in cash
    return hold_between_rebalances(g, target, every=every), on


def stock_trades(g, on: np.ndarray, every: int = EVERY, start: int = START):
    """Stock-level holding episodes of the rule: buy at the open after the first rebalance day on which the stock is 'on',
    sell at the open after the first later rebalance day on which it is 'off' (or at its last trading day if it delists)."""
    T, N = on.shape
    reb = np.arange(0, T, every)
    reb = reb[(reb >= start) & (reb < T - 1)]
    r, r_on, r_id = np.nan_to_num(g.r), np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
    out = []
    for i in range(N):
        j = 0
        while j < len(reb):
            t = reb[j]
            if not on[t, i]:
                j += 1
                continue
            sid = g.sid[t, i]
            k = j
            while k + 1 < len(reb) and on[reb[k + 1], i] and g.sid[reb[k + 1], i] == sid:
                k += 1
            entry = t + 1
            exit_day = reb[k + 1] + 1 if k + 1 < len(reb) else T - 1
            if g.sid[entry, i] == sid and entry <= exit_day:
                ret = 1.0 + r_id[entry, i]                       # bought at the open: only the intraday leg of day `entry`
                for d in range(entry + 1, exit_day + 1):
                    if g.sid[d, i] != sid:                       # delisted: the position ended with the last day's return
                        break
                    ret *= 1.0 + (r[d, i] if d < exit_day else r_on[d, i])   # sold at the open of exit_day: overnight leg only
                out.append((i, entry, ret - 1.0))
            j = k + 1
    return out


def anatomy(returns: np.ndarray) -> dict:
    r = np.asarray(returns)
    wins, losses = r[r > 0], r[r <= 0]
    srt = np.sort(r)
    return {
        "n_trades": int(len(r)),
        "win_rate_pct": round(100 * float((r > 0).mean()), 1),
        "avg_win_pct": round(100 * float(wins.mean()), 1),
        "avg_loss_pct": round(100 * float(losses.mean()), 1),
        "payoff_ratio": round(float(wins.mean() / -losses.mean()), 2),
        "median_trade_pct": round(100 * float(np.median(r)), 1),
        "mean_trade_pct": round(100 * float(r.mean()), 1),
        "skew": round(float(pd.Series(r).skew()), 2),
        "top_10pct_of_trades_share_of_winning_profit_pct": round(100 * float(srt[-int(len(r) * 0.10):].sum() / wins.sum()), 1),
        "worst_trade_pct": round(100 * float(r.min()), 1),
    }


def main():
    g, pit = setup()
    m = g.mkt
    W, on = trend_weights(g)
    p = gtm.pnl_from_weights(g, W, "t+1_open")
    gross, net = tear(p["gross"]), tear(p["net"])
    mk = tear(m)
    n_days = len(m) - START

    # always-on equal weight, same rebalance rhythm: what "no trend filter" looks like in the same harness
    ew_w = hold_between_rebalances(g, S.equal_weight_hold(g, pit), every=EVERY)
    ew = gtm.pnl_from_weights(g, ew_w, "t+1_open")

    invested = float(W[START:].sum(axis=1).mean())
    invested_crash = float(W[CRASH_START:CRASH_END].sum(axis=1).mean())
    turnover = float(p["turnover"][START:].mean() * 252)

    # --- lag and cost tables -------------------------------------------------
    lag = {}
    for ex in ("t+1_close", "t+1_open", "t+2_open"):
        q = gtm.pnl_from_weights(g, W, ex)
        lag[ex] = {"gross_sharpe": tear(q["gross"])["sharpe"], "net_sharpe": tear(q["net"])["sharpe"]}
    costs = {}
    for cm in (0, 1, 2, 3):
        q = gtm.pnl_from_weights(g, W, "t+1_open", cost_mult=cm)
        t_ = tear(q["net"])
        costs[f"{cm}x"] = {"net_sharpe": t_["sharpe"], "cagr_pct": t_["cagr_pct"], "max_dd_pct": t_["max_dd_pct"]}

    # --- the crash and the gap days --------------------------------------------
    def window_ret(x, a, b):
        return round(100 * float(np.prod(1 + np.asarray(x)[a:b]) - 1), 1)

    crash = {
        "window_days": CRASH_END - CRASH_START,
        "trend_gross_return_pct": window_ret(p["gross"], CRASH_START, CRASH_END),
        "market_return_pct": window_ret(m, CRASH_START, CRASH_END),
        "equal_weight_always_on_return_pct": window_ret(ew["gross"], CRASH_START, CRASH_END),
        "trend_invested_share_in_crash_pct": round(100 * invested_crash, 1),
        "trend_invested_share_overall_pct": round(100 * invested, 1),
    }
    order = np.argsort(m[START:])[:5] + START
    worst_days = []
    for d in order:
        yr = (d - START) // 252 + 1
        worst_days.append({
            "day_index": int(d), "year": f"Y{yr:02d}", "day_of_year": int((d - START) % 252 + 1),
            "market_return_pct": round(100 * float(m[d]), 2),
            "trend_return_pct": round(100 * float(p["gross"][d]), 2),
            "trend_book_invested_that_day_pct": round(100 * float(p["exec_w"][d].sum()), 1),
            "inside_crash_window": bool(CRASH_START <= d < CRASH_END),
        })

    wd = int(np.argmin(p["gross"][START:]) + START)
    crash["trend_book_own_worst_day"] = {
        "year": f"Y{(wd - START) // 252 + 1:02d}", "day_of_year": int((wd - START) % 252 + 1),
        "trend_return_pct": round(100 * float(p["gross"][wd]), 2), "market_return_pct": round(100 * float(m[wd]), 2),
        "trend_book_invested_that_day_pct": round(100 * float(p["exec_w"][wd].sum()), 1)}

    # --- five-window robustness check (counts toward N) ---------------------------
    rows = []
    for win in WINDOW_CHECK:
        Ww, _ = trend_weights(g, window=win)
        q = gtm.pnl_from_weights(g, Ww, "t+1_open")
        tg, tn = tear(q["gross"]), tear(q["net"])
        rows.append({"window_days": win, "gross_sharpe": tg["sharpe"], "net_sharpe": tn["sharpe"], "cagr_pct": tn["cagr_pct"],
                     "max_dd_pct": tn["max_dd_pct"], "invested_pct": round(100 * float(Ww[START:].sum(axis=1).mean()), 1),
                     "turnover_x_per_year": round(float(q["turnover"][START:].mean() * 252), 1),
                     "crash_window_return_pct": window_ret(q["gross"], CRASH_START, CRASH_END)})
    win_df = pd.DataFrame(rows).set_index("window_days")
    save_csv("trend_window_check", win_df)

    # --- trade anatomy and breadth ---------------------------------------------
    trades = stock_trades(g, on)
    tr = np.array([x[2] for x in trades])
    an = anatomy(tr)
    stock_years = float(pit[START:].sum() / 252)
    big = int((tr > 0.5).sum())
    bins = np.arange(-1.0, 3.01, 0.10)
    counts, _ = np.histogram(np.clip(tr, -1.0, 3.0 - 1e-9), bins=bins)
    hist = pd.DataFrame({"bin_from_pct": np.round(bins[:-1] * 100).astype(int), "bin_to_pct": np.round(bins[1:] * 100).astype(int),
                         "n_trades": counts})
    save_csv("trend_trade_hist", hist, index=False)
    breadth = {
        "trades_above_plus_50pct": big,
        "stock_years_observed": round(stock_years, 0),
        "big_trades_per_10_stock_years": round(10 * big / stock_years, 2),
        "big_trades_per_year_in_the_500_name_book": round(big / 12, 1),
        "big_trades_per_week_in_the_500_name_book": round(big / 12 / 52, 2),
    }

    # --- the three costumes of one trend bet (recap, reproduced from the course rules) ---
    costumes = {
        "breakout_20_10": gtm.pnl_from_weights(g, S.breakout(g, 20, 10, pit), "t+1_open")["gross"][START:],
        "ma_cross_50_200": gtm.pnl_from_weights(g, S.ma_cross(g, 50, 200, pit), "t+1_open")["gross"][START:],
        "ts_momentum_60": gtm.pnl_from_weights(g, S.ts_momentum(g, 60, pit), "t+1_open")["gross"][START:],
        "market": m[START:],
    }
    cdf = pd.DataFrame(costumes).corr().round(2)
    ref = load_l1("correlation_illusion.json")["raw"]
    for a in ("breakout_20_10", "ma_cross_50_200", "ts_momentum_60", "market"):
        for b in ("breakout_20_10", "ma_cross_50_200", "ts_momentum_60", "market"):
            assert abs(cdf.loc[a, b] - ref[a][b]) < 1e-9, (a, b, cdf.loc[a, b], ref[a][b])
    pair = [float(cdf.loc["breakout_20_10", "ma_cross_50_200"]), float(cdf.loc["breakout_20_10", "ts_momentum_60"]),
            float(cdf.loc["ma_cross_50_200", "ts_momentum_60"])]
    rho = float(np.mean(pair))
    effective_breadth = 3 / (1 + 2 * rho)                         # [MATH] m / (1 + (m - 1) rho): variance algebra, R3 s1.2

    out = {
        "rule_card": {
            "story": "Information spreads slowly and money moves slowly, so some price moves persist for months. A stock that has been going up for months is more likely to be in such a move than one that has been going down.",
            "rule": f"Hold a stock while its price is above its {WINDOW}-day average. 1/N of capital per stock; a stock that is off sits in cash. Rebalance every {EVERY} trading days. Trade at the next open. Point-in-time universe.",
            "knobs": {"window_days": {"value": WINDOW, "range_the_story_allows": [100, 250], "why": "trends worth following last months, not days; 200 is the long-standing convention, chosen before any result was seen"}},
            "how_it_dies": ["chop: sideways markets make it buy and sell the same stock again and again",
                            "gaps: a one-day crash cannot be dodged, the exit comes after the fall",
                            "reversals: after a long fall the rule is late to buy back",
                            "crowding: many people run the same rule"],
            "n_variants_tried_for_the_headline": 1,
        },
        "headline_pre_registered_rule": {"trend_gross": gross, "trend_net": net, "market_buy_and_hold": mk,
                                         "equal_weight_always_on_net": tear(ew["net"]),
                                         "invested_share_pct": round(100 * invested, 1), "turnover_x_per_year": round(turnover, 1),
                                         "cost_drag_pct_per_year": round(float(p["cost"][START:].mean() * 252 * 100), 2),
                                         "alpha_beta_net_vs_market": alpha_beta(p["net"][START:], m[START:]),
                                         "corr_gross_with_market": round(float(np.corrcoef(p["gross"][START:], m[START:])[0, 1]), 3)},
        "lag_sensitivity_sharpe": lag,
        "cost_sensitivity": costs,
        "crash_window": crash,
        "five_worst_market_days": worst_days,
        "window_check": {"n_variants": len(WINDOW_CHECK), "rows": rows,
                         "note": "A robustness check, not a search: the headline window (200) was fixed before this table existed. Printing the table makes N = 5."},
        "trade_anatomy_stock_level": an,
        "breadth": breadth,
        "three_costumes_correlation": {"breakout_20_10_vs_ma_cross_50_200": float(pair[0]), "breakout_20_10_vs_ts_momentum_60": float(pair[1]),
                                       "ma_cross_50_200_vs_ts_momentum_60": float(pair[2]),
                                       "each_vs_market": [float(cdf.loc[k, "market"]) for k in ("breakout_20_10", "ma_cross_50_200", "ts_momentum_60")],
                                       "average_pairwise_corr": round(rho, 3), "effective_breadth_of_three_rules": round(effective_breadth, 2),
                                       "formula": "[MATH] effective breadth = m / (1 + (m - 1) * rho), m = 3 (R3 section 1.2)"},
        "knob_arithmetic": {"knobs": 7, "values_each": 10, "variants": 10 ** 7,
                            "formula": "[MATH] 10^7 = 10,000,000 settings for a 7-knob 'adaptive trend' rule with 10 values per knob",
                            "knobs_listed": ["fast window", "slow window", "volatility filter", "regime filter", "stop-loss", "take-profit", "position cap"]},
    }
    save_json("trend_rule_card", out)

    curves = monthly_curves({"trend_net": p["net"], "trend_gross": p["gross"], "market": m, "equal_weight_net": ew["net"]})
    save_csv("trend_curves_monthly", curves)
    save_csv("trend_underwater_monthly", monthly_worst_drawdown({"trend_net": p["net"], "market": m}))

    # --- the printed output a student sees --------------------------------------
    print(f"RULE  hold a stock while price > {WINDOW}-day average; 1/N per stock; rebalance every {EVERY} days; trade next open")
    print(f"N = 1 (the headline window was fixed in advance)   evaluation days: {n_days}")
    print(f"gross  Sharpe {gross['sharpe']:>5}  CAGR {gross['cagr_pct']:>5}%  max DD {gross['max_dd_pct']:>6}%")
    print(f"net    Sharpe {net['sharpe']:>5}  CAGR {net['cagr_pct']:>5}%  max DD {net['max_dd_pct']:>6}%  longest underwater {net['longest_underwater_days']} days")
    print(f"market Sharpe {mk['sharpe']:>5}  CAGR {mk['cagr_pct']:>5}%  max DD {mk['max_dd_pct']:>6}%  longest underwater {mk['longest_underwater_days']} days")
    print(f"invested {100*invested:.1f}% of the time on average, {100*invested_crash:.1f}% inside the crash; turnover {turnover:.1f}x/yr")
    print("lag (gross Sharpe)  " + "  ".join(f"{k}: {v['gross_sharpe']}" for k, v in lag.items()))
    print("cost (net Sharpe)   " + "  ".join(f"{k}: {v['net_sharpe']}" for k, v in costs.items()))
    print(f"crash window ({crash['window_days']} days): trend {crash['trend_gross_return_pct']}%  market {crash['market_return_pct']}%  equal weight {crash['equal_weight_always_on_return_pct']}%")
    print("worst market days:", [(d['year'], d['market_return_pct'], d['trend_return_pct']) for d in worst_days[:2]])
    print(win_df.to_string())
    print("trade anatomy:", an)
    print("breadth:", breadth)
    print(f"three costumes: corr {pair} each vs market {out['three_costumes_correlation']['each_vs_market']}  effective breadth {effective_breadth:.2f}")


if __name__ == "__main__":
    main()
