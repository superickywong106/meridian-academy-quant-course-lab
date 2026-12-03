"""E6.2 experiment: buying dips. Same entries, three exit rules; then the professional (planted) 5-day reversal and what its toll does.

Run (system Python is enough: numpy + pandas only, about 40 seconds):
    python3 course_lab/experiments/e6_reversion.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit read-only.
Outputs go to course_lab/outputs/L1/e6/ :

  reversion_dip_rule.json         PART 1, the retail rule. Entry: a stock whose 5-day return is at least 2 standard deviations below
                                  normal (z <= -2, with its own trailing 60-day volatility), bought at the next open, one position per
                                  stock, 0.5% of capital per position, total exposure capped at 100%.
                                  Exits (the only thing that changes): A fixed 5-day hold; B take profit at +2%, no stop, time stop at 20 days;
                                  C take profit +2%, stop -5%, time stop 20 days.
                                  Per exit: win rate, average win and loss, expectancy per trade (with its standard error) against the
                                  round-trip toll, the left tail, how long winners and losers stay in the book, delisting share;
                                  and the book: exposure on average and inside the crash, share of open positions under water,
                                  Sharpe, turnover. N = 3 exit variants here.
  reversion_trade_hist.csv        histogram of trade returns for exits A and B (2-percentage-point bins).
  reversion_exposure_monthly.csv  exit B: intended exposure and share of open positions under water, per 21-day month, beside the
                                  market's worst drawdown in that month.
  reversion_fix_ladder.json/.csv  PART 2, the professional rule: the planted 5-day reversal as a daily-rebalanced long-short decile book
                                  (the book of lessons E1.4 and E3.6) and nine-plus-one attempts to make it pay: rebalance every {1, 5, 21}
                                  days x universe {all names, 100 largest, 50 largest} plus a no-trade band. N = 10 variants.

The same-bar value of the reversal (the cell lesson E1.2 withheld, opened in E7.2) is NOT computed or written here.
Costs: half-spread by market cap (gtm.pnl_from_weights, 1x). Nothing here is a real-world number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from e6_common import (CRASH_END, CRASH_START, START, S, gtm, load_l1, monthly_worst_drawdown, qk, reversal_signal, save_csv,
                       save_json, setup, tear)

Z_THRESHOLD = 2.0
SIZE = 0.005
CAP = 1.0
TAKE_PROFIT = 0.02
STOP = 0.05
TIME_STOP = 20
FIXED_HOLD = 5
EXITS = {"A_fixed_5_days": dict(kind="fixed"),
         "B_take_profit_2pct_no_stop": dict(kind="tp"),
         "C_take_profit_2pct_stop_5pct": dict(kind="tp", stop=STOP)}


def dip_signal(g, pit):
    """z = the 5-day return measured in units of the stock's own 5-day volatility (trailing 60 days, ends at t)."""
    px = pd.DataFrame(g.adjusted_index())
    r5 = (px / px.shift(5) - 1).to_numpy()
    sig5 = (pd.DataFrame(np.nan_to_num(g.r)).rolling(60).std() * np.sqrt(5)).to_numpy()
    z = r5 / sig5
    valid = pit & (g.age >= 65)                                   # 65 days of the stock's own history
    return z, valid


def simulate(g, z, valid, kind: str, stop: float | None = None):
    T, N = z.shape
    r, r_on, r_id = np.nan_to_num(g.r), np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
    sig = valid & (z <= -Z_THRESHOLD)
    sig[:START] = False
    ts, is_ = np.nonzero(sig[: T - TIME_STOP - 3])
    W = np.zeros((T, N))
    open_n = np.zeros(T)
    under_n = np.zeros(T)
    busy = np.full(N, -1)
    trades = []
    for t, i in zip(ts, is_):
        s = g.sid[t, i]
        if g.sid[t + 1, i] != s or t <= busy[i]:
            continue
        cum = 1.0 + r_id[t + 1, i]                                 # bought at the open of t+1
        d = t + 1
        reason = "time"
        marks = [cum]
        while True:
            if kind == "fixed":
                done = (d - t) >= FIXED_HOLD
            else:
                hit_tp = cum - 1.0 >= TAKE_PROFIT
                hit_stop = stop is not None and cum - 1.0 <= -stop
                done = hit_tp or hit_stop or (d - t) >= TIME_STOP
                reason = "take_profit" if hit_tp else ("stop" if hit_stop else "time")
            if done:
                if d + 1 < T and g.sid[d + 1, i] == s:
                    cum *= 1.0 + r_on[d + 1, i]                    # sold at the next open: overnight leg only
                break
            if d + 1 >= T or g.sid[d + 1, i] != s:
                reason = "delisted"
                break
            d += 1
            cum *= 1.0 + r[d, i]
            marks.append(cum)
        W[t:d, i] += SIZE                                          # decided at close t..d-1 -> held from open t+1 to open d+1
        busy[i] = d
        for k, mk in enumerate(marks):                             # marks[k] is the mark at the close of day t+1+k
            open_n[t + 1 + k] += 1
            under_n[t + 1 + k] += mk < 1.0
        trades.append((t, i, d, cum - 1.0, reason))
    return trades, W, open_n, under_n


def trade_stats(g, trades):
    tr = np.array([x[3] for x in trades])
    dur = np.array([x[2] - x[0] for x in trades])
    reasons = np.array([x[4] for x in trades])
    toll = float(np.mean([2 * g.half_spread_bps[x[0] + 1, x[1]] for x in trades]))     # buy at the ask, sell at the bid: two half-spreads
    exp_bps = float(tr.mean() * 1e4)
    se_bps = float(tr.std(ddof=1) / np.sqrt(len(tr)) * 1e4)
    return {
        "n_trades": int(len(tr)),
        "win_rate_pct": round(100 * float((tr > 0).mean()), 1),
        "avg_win_pct": round(100 * float(tr[tr > 0].mean()), 2),
        "avg_loss_pct": round(100 * float(tr[tr <= 0].mean()), 2),
        "payoff_ratio": round(float(tr[tr > 0].mean() / -tr[tr <= 0].mean()), 2),
        "expectancy_bps_per_trade": round(exp_bps, 1),
        "expectancy_standard_error_bps": round(se_bps, 1),
        "round_trip_toll_bps": round(toll, 1),
        "expectancy_after_toll_bps": round(exp_bps - toll, 1),
        "worst_1pct_of_trades_pct": round(100 * float(np.percentile(tr, 1)), 1),
        "worst_trade_pct": round(100 * float(tr.min()), 1),
        "skew": round(float(pd.Series(tr).skew()), 2),
        "avg_days_held_winners": round(float(dur[tr > 0].mean()), 1),
        "avg_days_held_losers": round(float(dur[tr <= 0].mean()), 1),
        "share_ended_by_delisting_pct": round(100 * float((reasons == "delisted").mean()), 2),
        "share_ended_by_take_profit_pct": round(100 * float((reasons == "take_profit").mean()), 1),
        "share_ended_by_time_stop_pct": round(100 * float((reasons == "time").mean()), 1),
        "share_ended_by_stop_pct": round(100 * float((reasons == "stop").mean()), 1),
    }, tr


def book_stats(g, W):
    expo = W.sum(axis=1)
    scale = np.where(expo > CAP, CAP / np.maximum(expo, 1e-12), 1.0)
    p = gtm.pnl_from_weights(g, W * scale[:, None], "t+1_open")
    tg, tn = tear(p["gross"]), tear(p["net"])
    return {
        "intended_exposure_avg_pct": round(100 * float(expo[START:].mean()), 1),
        "intended_exposure_in_crash_window_pct": round(100 * float(expo[CRASH_START:CRASH_END].mean()), 1),
        "crash_vs_average_exposure_ratio": round(float(expo[CRASH_START:CRASH_END].mean() / expo[START:].mean()), 2),
        "intended_exposure_peak_pct": round(100 * float(expo.max()), 1),
        "days_capped_at_100pct": int((expo[START:] > CAP).sum()),
        "gross_sharpe": tg["sharpe"], "net_sharpe": tn["sharpe"], "net_cagr_pct": tn["cagr_pct"], "net_max_dd_pct": tn["max_dd_pct"],
        "turnover_x_per_year": round(float(p["turnover"][START:].mean() * 252), 1),
        "cost_drag_pct_per_year": round(float(p["cost"][START:].mean() * 252 * 100), 2),
        "crash_window_return_pct": round(100 * float(np.prod(1 + p["gross"][CRASH_START:CRASH_END]) - 1), 1),
    }, expo


# ---------------------------------------------------------------------------
# PART 2: the planted reversal, long-short deciles, and the attempts to make it pay
# ---------------------------------------------------------------------------
def top_n_by_cap(g, uni, n):
    cap = pd.DataFrame(np.where(uni, g.cap_bn, np.nan))
    rank = cap.rank(axis=1, ascending=False, method="first")
    return (rank <= n).to_numpy() & uni


def band_book(sig, uni, enter=0.10, leave=0.30, gross=2.0):
    """Long-short with hysteresis: enter the top/bottom `enter` fraction by signal, stay until the rank leaves the `leave` fraction."""
    T, N = sig.shape
    w = np.zeros((T, N))
    longs, shorts = np.zeros(N, bool), np.zeros(N, bool)
    for t in range(T):
        ok = uni[t] & np.isfinite(sig[t])
        if ok.sum() < 20:
            longs[:], shorts[:] = False, False
        else:
            rk = pd.Series(np.where(ok, sig[t], np.nan)).rank(pct=True).to_numpy()
            longs = (longs & ok & (rk >= 1 - leave)) | (ok & (rk >= 1 - enter))
            shorts = (shorts & ok & (rk <= leave)) | (ok & (rk <= enter))
        if longs.sum() and shorts.sum():
            w[t, longs] = (gross / 2) / longs.sum()
            w[t, shorts] = -(gross / 2) / shorts.sum()
    return w


def main():
    g, pit = setup()
    z, valid = dip_signal(g, pit)
    mk_dd = monthly_worst_drawdown({"market": g.mkt})

    # ------------------------- PART 1 -------------------------
    results, hist_cols, B_extra = {}, {}, None
    bins = np.arange(-0.50, 0.3001, 0.02)
    hist = pd.DataFrame({"bin_from_pct": np.round(bins[:-1] * 100, 0).astype(int), "bin_to_pct": np.round(bins[1:] * 100, 0).astype(int)})
    for name, kw in EXITS.items():
        trades, W, open_n, under_n = simulate(g, z, valid, **kw)
        ts_, tr = trade_stats(g, trades)
        bk, expo = book_stats(g, W)
        under_share = np.divide(under_n, open_n, out=np.full_like(under_n, np.nan), where=open_n > 0)
        ts_["share_of_open_positions_under_water_avg_pct"] = round(100 * float(np.nanmean(under_share[START:])), 1)
        ts_["share_of_open_positions_under_water_in_crash_pct"] = round(100 * float(np.nanmean(under_share[CRASH_START:CRASH_END])), 1)
        results[name] = {"trades": ts_, "book": bk}
        if name.startswith(("A", "B")):
            counts, _ = np.histogram(np.clip(tr, -0.50, 0.30 - 1e-9), bins=bins)
            hist[name.split("_")[0] + "_" + ("fixed_5_days" if name.startswith("A") else "take_profit_no_stop")] = counts
        if name.startswith("B"):
            n_m = (len(expo) - START) // 21
            e = expo[START: START + n_m * 21].reshape(n_m, 21).mean(axis=1)
            us = np.array([np.nanmean(under_share[START + k * 21: START + (k + 1) * 21]) for k in range(n_m)])
            B_extra = pd.DataFrame({"intended_exposure_pct": 100 * e, "open_positions_under_water_pct": 100 * us,
                                    "market_worst_drawdown_in_month_pct": 100 * mk_dd["market"].to_numpy()[:n_m]})
            B_extra.index = mk_dd.index[:n_m]
            B_extra.index.name = "month"

    save_csv("reversion_trade_hist", hist, index=False)
    save_csv("reversion_exposure_monthly", B_extra)

    A, B, C = (results[k]["trades"] for k in EXITS)
    comparison = {
        "same_entries": A["n_trades"] == B["n_trades"] == C["n_trades"],
        "win_rate_pct": [A["win_rate_pct"], B["win_rate_pct"], C["win_rate_pct"]],
        "expectancy_bps": [A["expectancy_bps_per_trade"], B["expectancy_bps_per_trade"], C["expectancy_bps_per_trade"]],
        "standard_error_bps": [A["expectancy_standard_error_bps"], B["expectancy_standard_error_bps"], C["expectancy_standard_error_bps"]],
        "worst_1pct_pct": [A["worst_1pct_of_trades_pct"], B["worst_1pct_of_trades_pct"], C["worst_1pct_of_trades_pct"]],
        "note": "Exit rules change the win rate and the tail; the expectancy per trade moves by less than about one standard error.",
    }

    # ------------------------- PART 2 -------------------------
    sig, uni = reversal_signal(g, pit)
    ladder = []

    def run(label, w, every, universe, n_extra=None):
        p = gtm.pnl_from_weights(g, w, "t+1_open")
        tg, tn = tear(p["gross"]), tear(p["net"])
        gross_ann = float(p["gross"][START:].mean() * 252)
        cost_ann = float(p["cost"][START:].mean() * 252)
        ladder.append({"variant": label, "rebalance_every_days": every, "universe": universe,
                       "turnover_x_per_year": round(float(p["turnover"][START:].mean() * 252), 1),
                       "toll_pct_per_year": round(100 * cost_ann, 2), "gross_return_pct_per_year": round(100 * gross_ann, 2),
                       "break_even_cost_multiple": round(gross_ann / cost_ann, 2) if cost_ann > 0 else None,
                       "gross_sharpe": tg["sharpe"], "net_sharpe": tn["sharpe"], "net_cagr_pct": tn["cagr_pct"]})
        return p

    universes = {"all names": uni, "100 largest": top_n_by_cap(g, uni, 100) & uni, "50 largest": top_n_by_cap(g, uni, 50) & uni}
    for every in (1, 5, 21):
        for uname, um in universes.items():
            run(f"every {every}d, {uname}", S.decile_long_short(sig, um, 0.1, every), every, uname)
    run("band 10% in / 30% out, all names, daily", band_book(sig, uni, 0.10, 0.30), 1, "all names (band)")
    lad = pd.DataFrame(ladder)
    save_csv("reversion_fix_ladder", lad, index=False)

    cs = load_l1("cost_sensitivity.json")["rows"]["reversal_5d_daily"]
    ept = load_l1("edge_per_trade.json")["rows"]["reversal_5d_daily"]
    tp = load_l1("tplus_table.json")["rows"]["reversal_5d_longshort"]
    daily_all = lad[(lad.rebalance_every_days == 1) & (lad.universe == "all names")].iloc[0]
    # the first rung must be the book of lessons E1.4 / E3.6, to the last decimal
    assert (daily_all.gross_sharpe, daily_all.net_sharpe) == (cs["0x"]["sharpe"], cs["1x"]["sharpe"]) == (0.66, -8.37)
    assert daily_all.turnover_x_per_year == cs["annual_turnover_x"] == ept["annual_turnover_x"]
    planted = {
        "book": "5-day reversal, long the 10% biggest losers, short the 10% biggest winners, rebalanced daily, trade next open",
        "gross_sharpe": cs["0x"]["sharpe"], "net_sharpe_1x": cs["1x"]["sharpe"], "net_sharpe_2x": cs["2x"]["sharpe"],
        "net_cagr_pct_1x": cs["1x"]["cagr_pct"], "turnover_x_per_year": cs["annual_turnover_x"],
        "edge_bps_per_unit_traded": ept["gross_edge_bps_per_unit_traded"], "cost_bps_per_unit_traded": ept["cost_bps_per_unit_traded"],
        "break_even_cost_multiple": ept["break_even_cost_multiple"],
        "lag_gross_sharpe_honest_fills": {k: tp[k] for k in ("t+1_close", "t+1_open", "t+2_open")},
    }
    out = {
        "part1_rule": {
            "story": "A stock that falls much further than its own noise often bounces, because someone was forced to sell. A buyer is paid for taking the other side.",
            "entry": f"5-day return at least {Z_THRESHOLD:g} standard deviations below normal (own trailing 60-day vol); buy the next open; one position per stock",
            "size": f"{SIZE * 100:g}% of capital per position, exposure capped at {CAP * 100:g}%",
            "exits": {"A": f"hold {FIXED_HOLD} days", "B": f"sell at +{TAKE_PROFIT * 100:g}% (next open); no stop; sell after {TIME_STOP} days if neither",
                      "C": f"as B, plus a stop at -{STOP * 100:g}%"},
            "n_exit_variants": len(EXITS),
        },
        "exits": results,
        "comparison": comparison,
        "part2_planted_reversal": planted,
        "fix_ladder": {"n_variants": len(lad), "rows": ladder,
                       "n_positive_net_sharpe": int((lad.net_sharpe > 0).sum()),
                       "positive_rungs": lad[lad.net_sharpe > 0].variant.tolist(),
                       "verdict": "One rung of ten is positive after costs: a book of 5 names per side whose neighbouring rungs are all negative. "
                                  "Twelve years of that has a Sharpe standard error near 0.3 (1/sqrt(12) = 0.29), so it is a one-standard-error result, "
                                  "the best of N = 10, not an edge. The daily book of the 411x turnover, all names, loses 8.4 Sharpe points."},
    }
    save_json("reversion_dip_rule", out)

    # ------------------------- printed output -------------------------
    print(f"Part 1  entries: z <= -{Z_THRESHOLD:g}; {A['n_trades']} trades per exit rule; size {SIZE*100:g}%; cap {CAP*100:g}%")
    cols = ["win_rate_pct", "avg_win_pct", "avg_loss_pct", "expectancy_bps_per_trade", "expectancy_standard_error_bps", "round_trip_toll_bps",
            "worst_1pct_of_trades_pct", "avg_days_held_winners", "avg_days_held_losers", "share_of_open_positions_under_water_in_crash_pct"]
    print(pd.DataFrame({k: {c: v["trades"][c] for c in cols} for k, v in results.items()}).to_string())
    bcols = ["intended_exposure_avg_pct", "intended_exposure_in_crash_window_pct", "crash_vs_average_exposure_ratio", "gross_sharpe", "net_sharpe", "net_max_dd_pct", "turnover_x_per_year"]
    print(pd.DataFrame({k: {c: v["book"][c] for c in bcols} for k, v in results.items()}).to_string())
    print("Part 2  planted reversal:", planted)
    print(lad.to_string())
    print("positive rungs:", out["fix_ladder"]["positive_rungs"], "of N =", len(lad))


if __name__ == "__main__":
    main()
