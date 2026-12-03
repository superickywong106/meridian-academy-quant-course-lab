"""Level 1 (Foundations) experiments on the Ground-Truth Market.

Run:  python3 l1_experiments.py        -> writes outputs/L1/*.json, *.csv and outputs/L1/INDEX.md
Every [SIM] number in the Level 1 scripts comes from these files.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "L1")
START = 252  # year 1 is warm-up for look-backs; all stats cover the remaining 12 years
INDEX: list[str] = []


def save_json(name: str, obj) -> None:
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=True, float_format="%.4f")


def monthly_curves(g: gtm.GTM, series: dict[str, np.ndarray]) -> pd.DataFrame:
    """Daily returns -> wealth at the end of each 21-trading-day 'month' (12 per 252-day year).

    Labels are evaluation years: Y01-M01 is the first month after the one-year warm-up (Y00)."""
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v)[START:]) for k, v in series.items()})
    ends = np.arange(20, len(df), 21)
    df = df.iloc[ends].reset_index(drop=True)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    return df


def _year_end_wealth_and_rets(csv_name: str, col: str) -> tuple[list[str], list[float], list[float], list[tuple[str, float]]]:
    """Year-end wealth (2 d.p.), YoY % (1 d.p.), and losing years from a monthly curve CSV. Start wealth = 1.0."""
    df = pd.read_csv(os.path.join(OUT, f"{csv_name}.csv"))
    df["year"] = df["month"].str.slice(0, 3)
    ends = df.groupby("year", sort=True).tail(1).set_index("year")[col]
    years = [f"Y{i:02d}" for i in range(1, 13)]
    wealth = [round(float(ends[y]), 2) for y in years]
    rets: list[float] = []
    losers: list[tuple[str, float]] = []
    prev = 1.0
    for y, w in zip(years, [float(ends[y]) for y in years]):
        r = round((w / prev - 1) * 100, 1)
        rets.append(r)
        if w < prev:
            losers.append((y, r))
        prev = w
    return years, wealth, rets, losers


def append_script_catalog() -> None:
    """List E1.1–E1.4 [SIM] figures that live in JSON/CSV but used to be missing from INDEX.md."""
    with open(os.path.join(OUT, "strategy_zero.json")) as f:
        sz = json.load(f)
    with open(os.path.join(OUT, "lookahead_anatomy.json")) as f:
        la = json.load(f)
    with open(os.path.join(OUT, "cost_sensitivity.json")) as f:
        cs = json.load(f)
    a = sz["stages"]["A_as_built_by_AI"]
    b = sz["stages"]["B_fix_lookahead_T+1"]
    mkt = sz["stages"]["baseline_market_buy_hold"]
    fw = la["final_wealth_by_timing"]
    dd = la["max_dd_pct_by_timing"]
    es = la["event_study"]["mean_return_bps_by_day_after_signal"]
    rev = cs["rows"]["reversal_5d_daily"]
    years, w_a, r_a, lose_a = _year_end_wealth_and_rets("strategy_zero_curves_monthly", "A_as_built")
    _, w_b, r_b, lose_b = _year_end_wealth_and_rets("strategy_zero_curves_monthly", "B_T+1")
    _, w_m, r_m, lose_m = _year_end_wealth_and_rets("strategy_zero_curves_monthly", "market")
    yoy = ", ".join(f"{x}/{y}" for x, y in zip(r_a, r_m))
    wealth_rows = ", ".join(f"{y} {wa:.2f}/{wb:.2f}/{wm:.2f}" for y, wa, wb, wm in zip(years, w_a, w_b, w_m))
    def _lose(pairs: list[tuple[str, float]]) -> str:
        if not pairs:
            return "0/12"
        detail = ", ".join(f"{y} {r}%" for y, r in pairs)
        return f"{len(pairs)}/12 ({detail})"
    days = ", ".join(str(es[f"day_{k}"]) for k in range(2, 11))
    INDEX.append("")
    INDEX.append("## Script-cited figures (E1.1–E1.4)")
    INDEX.append("")
    INDEX.append(
        "These numbers already live in the JSON/CSV files above. They are listed here so `INDEX.md` remains the [SIM] catalog "
        "for the finished scripts. Year-end wealth and calendar-year returns are year-end-to-year-end from the monthly curve "
        "CSVs, starting wealth = 1.0 at the start of Y01. Rounded the same way the scripts show them."
    )
    INDEX.append("")
    INDEX.append(
        f"- **strategy_zero vols & wealth** — as-built vol {a['vol_pct']}%, market vol {mkt['vol_pct']}%; "
        f"as-built maxDD {a['max_dd_pct']}%, T+1 open maxDD {dd['t+1_open']}%, T+1 close maxDD {dd['t+1_close']}% "
        f"(`lookahead_anatomy.json`); market maxDD {mkt['max_dd_pct']}%. Final wealth of $1: as-built ${a['final_wealth']} "
        f"(~$221), T+1 close ${fw['t+1_close']} (~$2.87), T+1 open ${fw['t+1_open']} (~$3.00), market ${mkt['final_wealth']} (~$2.37)."
    )
    INDEX.append(
        f"- **calendar_year_returns %** (as-built / market, Y01–Y12) — {yoy}. "
        f"As-built losing years: {_lose(lose_a)} (the \"twelve winning years\" exception in E1.1). "
        f"Market losing years: {_lose(lose_m)}."
    )
    INDEX.append(
        f"- **calendar_year_end_wealth** (as-built / T+1 open / market) — {wealth_rows}. "
        f"T+1 losing years: {_lose(lose_b)}."
    )
    INDEX.append(
        f"- **lookahead event_study days +2…+10** (bps) — {days} "
        f"(day 0 = {es['day_0']}, day +1 = {es['day_1']}, "
        f"avg stock-day {la['event_study']['mean_daily_return_bps_all_stock_days']}; "
        f"{la['event_study']['n_breakout_events']:,} events)."
    )
    INDEX.append(
        f"- **reversal_5d_daily CAGRs** (`cost_sensitivity.json`) — 0× (gross) +{rev['0x']['cagr_pct']}%/yr, "
        f"Sharpe {rev['0x']['sharpe']}; 1× (net) {rev['1x']['cagr_pct']}%/yr, Sharpe {rev['1x']['sharpe']}, "
        f"cost drag {rev['1x']['cost_drag_pct_per_year']}%/yr."
    )


def month_end_mask(g: gtm.GTM) -> np.ndarray:
    d = pd.Series(g.dates)
    return (d.dt.month != d.shift(-1).dt.month).to_numpy()


def periodic_weights(g: gtm.GTM, target: np.ndarray, rebalance: np.ndarray) -> np.ndarray:
    """Hold `target` from each rebalance day until the next; names that delist drop to cash."""
    T, N = target.shape
    w = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        if rebalance[t]:
            cur = target[t].copy()
        else:
            cur = np.where(g.sid[t] == g.sid[t - 1], cur, 0.0) if t else cur
        w[t] = cur
    return w


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---------------------------------------------------------------------------
def exp_strategy_zero(g, pit, surv):
    w_surv = S.breakout(g, 20, 10, surv)
    w_pit = S.breakout(g, 20, 10, pit)
    A = gtm.pnl_from_weights(g, w_surv, "same_bar")
    B = gtm.pnl_from_weights(g, w_surv, "t+1_open")
    C = gtm.pnl_from_weights(g, w_pit, "t+1_open")
    ew = gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")
    stages = {
        "A_as_built_by_AI": gtm.stats(A["gross"], start=START),
        "B_fix_lookahead_T+1": gtm.stats(B["gross"], start=START),
        "C_fix_survivorship_PIT": gtm.stats(C["gross"], start=START),
        "D_add_costs": gtm.stats(C["net"], start=START),
        "baseline_market_buy_hold": gtm.stats(g.mkt, start=START),
        "baseline_equal_weight_PIT_net": gtm.stats(ew["net"], start=START),
    }
    turnover = float(C["turnover"][START:].mean())
    cost_drag = float(C["cost"][START:].mean() * 252 * 100)
    out = {
        "rules": "Buy any stock closing at a new 20-day high; hold 10 trading days; equal weight; long-only; cash otherwise.",
        "stages": stages,
        "avg_daily_turnover": round(turnover, 3),
        "annual_turnover_x": round(turnover * 252, 1),
        "annual_cost_drag_pct": round(cost_drag, 2),
        "lie_ledger_sharpe": [
            ["As built by AI (same-bar fill, survivors only, no costs)", stages["A_as_built_by_AI"]["sharpe"]],
            ["Lie #1 removed: trade at next open (T+1)", stages["B_fix_lookahead_T+1"]["sharpe"]],
            ["Lie #2 removed: include delisted stocks (point-in-time universe)", stages["C_fix_survivorship_PIT"]["sharpe"]],
            ["Lie #3 removed: pay spreads (half-spread cost model)", stages["D_add_costs"]["sharpe"]],
        ],
    }
    save_json("strategy_zero", out)
    curves = monthly_curves(g, {"A_as_built": A["gross"], "B_T+1": B["gross"], "C_PIT": C["gross"],
                                "D_net_costs": C["net"], "market": g.mkt})
    save_csv("strategy_zero_curves_monthly", curves)
    s = stages
    INDEX.append(
        f"- **strategy_zero** — Sharpe {s['A_as_built_by_AI']['sharpe']} (CAGR {s['A_as_built_by_AI']['cagr_pct']}%, maxDD {s['A_as_built_by_AI']['max_dd_pct']}%, "
        f"$1→${s['A_as_built_by_AI']['final_wealth']}) → T+1 {s['B_fix_lookahead_T+1']['sharpe']} → PIT {s['C_fix_survivorship_PIT']['sharpe']} → net {s['D_add_costs']['sharpe']} "
        f"(CAGR {s['D_add_costs']['cagr_pct']}%, maxDD {s['D_add_costs']['max_dd_pct']}%). Market {s['baseline_market_buy_hold']['sharpe']} "
        f"(CAGR {s['baseline_market_buy_hold']['cagr_pct']}%). Turnover {out['annual_turnover_x']}×/yr, cost drag {out['annual_cost_drag_pct']}%/yr."
    )
    return C


def exp_lookahead_anatomy(g, surv):
    """E1.2: Strategy Zero exactly as built (survivor universe) under each execution timing,
    plus an event study showing *where* the same-bar profit comes from."""
    w = S.breakout(g, 20, 10, surv)
    timing = {}
    curves = {}
    for ex in ["same_bar", "t+1_close", "t+1_open", "t+2_open"]:
        p = gtm.pnl_from_weights(g, w, ex)["gross"]
        timing[ex] = gtm.stats(p, start=START)
        curves[ex] = p
    # event study: new 20-day-high events in the survivor universe
    px = g.adjusted_index()
    prior_max = pd.DataFrame(px).shift(1).rolling(20, min_periods=20).max().to_numpy()
    brk = surv & (g.age >= 21) & (g.sid >= 0) & (px >= prior_max)
    brk[:START] = False
    r = g.r
    T = r.shape[0]
    by_day = {}
    for k in range(0, 11):
        vals = []
        tt, ii = np.nonzero(brk[: T - k])
        same = g.sid[tt + k, ii] == g.sid[tt, ii]
        v = r[tt + k, ii][same]
        by_day[f"day_{k}"] = round(float(np.nanmean(v)) * 1e4, 1)
    all_days = r[START:][surv[START:] & (g.sid[START:] >= 0)]
    out = {
        "universe": "survivors only (as built by the AI); gross, no costs",
        "sharpe_by_timing": {k: v["sharpe"] for k, v in timing.items()},
        "cagr_pct_by_timing": {k: v["cagr_pct"] for k, v in timing.items()},
        "final_wealth_by_timing": {k: v["final_wealth"] for k, v in timing.items()},
        "max_dd_pct_by_timing": {k: v["max_dd_pct"] for k, v in timing.items()},
        "event_study": {
            "n_breakout_events": int(brk.sum()),
            "mean_return_bps_by_day_after_signal": by_day,
            "mean_daily_return_bps_all_stock_days": round(float(np.nanmean(all_days)) * 1e4, 1),
            "note": "day_0 = the day whose close CREATED the signal. A same-bar backtest is paid day_0.",
        },
    }
    save_json("lookahead_anatomy", out)
    save_csv("lookahead_curves_monthly", monthly_curves(g, curves))
    s = out["sharpe_by_timing"]
    es = out["event_study"]["mean_return_bps_by_day_after_signal"]
    INDEX.append(f"- **lookahead_anatomy** — Strategy Zero (survivors, gross) Sharpe same-bar {s['same_bar']} / T+1 close {s['t+1_close']} / "
                 f"T+1 open {s['t+1_open']} / T+2 open {s['t+2_open']}; breakout-day return {es['day_0']} bps vs day+1 {es['day_1']} bps "
                 f"(avg stock-day {out['event_study']['mean_daily_return_bps_all_stock_days']} bps; {out['event_study']['n_breakout_events']} events).")


def exp_tplus(g, pit, mom_w, rev_w):
    w_sz = S.breakout(g, 20, 10, pit)
    rows = {}
    for name, w in [("strategy_zero_breakout", w_sz), ("momentum_120_5_longshort", mom_w), ("reversal_5d_longshort", rev_w)]:
        rows[name] = {ex: gtm.stats(gtm.pnl_from_weights(g, w, ex)["gross"], start=START)["sharpe"]
                      for ex in ["same_bar", "t+1_close", "t+1_open", "t+2_open"]}
    save_json("tplus_table", {"note": "Gross Sharpe by execution timing. same_bar = the bug.", "rows": rows})
    INDEX.append("- **tplus_table** (gross Sharpe: same-bar / T+1 close / T+1 open / T+2 open): "
                 + "; ".join(f"{k}: {v['same_bar']} / {v['t+1_close']} / {v['t+1_open']} / {v['t+2_open']}" for k, v in rows.items()))


def exp_survivorship(g, pit, surv):
    ew_p = gtm.pnl_from_weights(g, S.equal_weight_hold(g, pit), "t+1_open")
    ew_s = gtm.pnl_from_weights(g, S.equal_weight_hold(g, surv), "t+1_open")
    ev = g.events
    n_total = int(ev[ev.event == "ipo"].stock_id.nunique())
    n_distress = int((ev.event == "delist_distress").sum())
    n_takeover = int((ev.event == "delist_takeover").sum())
    n_survivors = int((g.sid[-1] >= 0).sum())
    sp, ss = gtm.stats(ew_p["net"], start=START), gtm.stats(ew_s["net"], start=START)
    out = {
        "stocks_ever_listed": n_total, "survivors_on_last_day": n_survivors,
        "delisted_distress": n_distress, "delisted_takeover": n_takeover,
        "share_of_all_stocks_missing_from_survivor_list_pct": round(100 * (n_total - n_survivors) / n_total, 1),
        "distress_delisting_return_pct": g.cfg.distress_return * 100, "takeover_premium_pct": g.cfg.ma_premium * 100,
        "equal_weight_point_in_time": sp, "equal_weight_survivors_only": ss,
        "cagr_inflation_pct_per_year": round(ss["cagr_pct"] - sp["cagr_pct"], 1),
    }
    save_json("survivorship", out)
    save_csv("survivorship_curves_monthly", monthly_curves(g, {"point_in_time": ew_p["net"], "survivors_only": ew_s["net"]}))
    INDEX.append(f"- **survivorship** — {n_total} stocks ever listed, {n_survivors} on last day ({out['share_of_all_stocks_missing_from_survivor_list_pct']}% missing from a survivor list; "
                 f"{n_distress} distress, {n_takeover} takeovers). EW CAGR PIT {sp['cagr_pct']}% vs survivors {ss['cagr_pct']}% → +{out['cagr_inflation_pct_per_year']}%/yr fake; "
                 f"Sharpe {sp['sharpe']} vs {ss['sharpe']}; maxDD {sp['max_dd_pct']}% vs {ss['max_dd_pct']}%.")


def exp_adjusted_price(g, pit):
    bac = g.back_adjusted_close()
    me = month_end_mask(g)
    threshold = 15.0
    asof_sel = pit & (g.close < threshold)
    vend_sel = pit & (bac < threshold)
    w_asof = periodic_weights(g, S._equal_weight(asof_sel), me)
    w_vend = periodic_weights(g, S._equal_weight(vend_sel), me)
    pa = gtm.pnl_from_weights(g, w_asof, "t+1_open")
    pv = gtm.pnl_from_weights(g, w_vend, "t+1_open")
    sa, sv = gtm.stats(pa["net"], start=START), gtm.stats(pv["net"], start=START)
    # how many selected stocks later split?
    split_ids = set(g.events[g.events.event == "split_2for1"].stock_id.tolist())
    sel_ids_v = set(np.unique(g.sid[vend_sel]).tolist())
    sel_ids_a = set(np.unique(g.sid[asof_sel]).tolist())
    out = {
        "rule": f"Each month-end, equal-weight every stock priced under ${threshold:.0f}; hold one month.",
        "using_prices_as_they_were": sa, "using_vendor_split_adjusted_prices": sv,
        "share_of_picks_that_later_split_vendor_pct": round(100 * len(sel_ids_v & split_ids) / max(len(sel_ids_v), 1), 1),
        "share_of_picks_that_later_split_asof_pct": round(100 * len(sel_ids_a & split_ids) / max(len(sel_ids_a), 1), 1),
        "total_splits": int(len(g.events[g.events.event == "split_2for1"])),
    }
    save_json("adjusted_price_trap", out)
    INDEX.append(f"- **adjusted_price_trap** — 'buy stocks < $15' monthly: as-of prices CAGR {sa['cagr_pct']}% Sharpe {sa['sharpe']} vs vendor-adjusted CAGR {sv['cagr_pct']}% Sharpe {sv['sharpe']}; "
                 f"{out['share_of_picks_that_later_split_vendor_pct']}% of vendor-adjusted picks later split (vs {out['share_of_picks_that_later_split_asof_pct']}% as-of).")


def exp_random(g, pit):
    rng = np.random.default_rng(11)
    T = len(g.mkt)
    window = slice(T - 5 * 252, T)
    m = g.mkt[window]
    sharpes = []
    for _ in range(1000):
        # random long/short regimes with ~20-day persistence: zero skill by construction
        flips = rng.random(len(m)) < 1 / 20
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        x = side[:-1] * m[1:]
        sharpes.append(x.mean() / x.std() * math.sqrt(252))
    sh = np.sort(np.array(sharpes))
    # random 20-stock portfolios (monkeys) on the PIT universe, monthly rebalanced, 12 years
    me = month_end_mask(g)
    monkey_cagr = []
    for k in range(200):
        r2 = np.random.default_rng(1000 + k)
        tgt = np.zeros_like(g.r)
        for t in np.where(me)[0]:
            ok = np.where(pit[t])[0]
            pick = r2.choice(ok, size=min(20, len(ok)), replace=False)
            tgt[t, pick] = 1 / 20
        w = periodic_weights(g, tgt, me)
        monkey_cagr.append(gtm.stats(gtm.pnl_from_weights(g, w, "t+1_open")["net"], start=START)["cagr_pct"])
    mc = np.array(monkey_cagr)
    out = {
        "coin_flip_timing_5y": {"n": 1000, "true_skill": 0, "best_sharpe": round(float(sh[-1]), 2),
                                "top_1pct_sharpe": round(float(np.percentile(sh, 99)), 2),
                                "count_sharpe_above_1": int((sh > 1).sum()), "count_sharpe_above_0_5": int((sh > 0.5).sum()),
                                "median_sharpe": round(float(np.median(sh)), 2),
                                "histogram": np.histogram(sh, bins=np.arange(-2.0, 2.01, 0.25))[0].tolist(),
                                "histogram_bins": np.arange(-2.0, 2.01, 0.25).round(2).tolist()},
        "monkey_portfolios_12y": {"n": 200, "best_cagr_pct": round(float(mc.max()), 1), "worst_cagr_pct": round(float(mc.min()), 1),
                                   "median_cagr_pct": round(float(np.median(mc)), 1)},
    }
    save_json("random_strategies", out)
    INDEX.append(f"- **random_strategies** — 1,000 zero-skill coin-flip timing strategies (5y): best Sharpe {out['coin_flip_timing_5y']['best_sharpe']}, "
                 f"{out['coin_flip_timing_5y']['count_sharpe_above_1']} above 1.0, {out['coin_flip_timing_5y']['count_sharpe_above_0_5']} above 0.5. "
                 f"200 random 20-stock monkeys (12y): CAGR best {out['monkey_portfolios_12y']['best_cagr_pct']}% / median {out['monkey_portfolios_12y']['median_cagr_pct']}% / worst {out['monkey_portfolios_12y']['worst_cagr_pct']}%.")


def exp_parallel_universes(n: int = 40):
    rows = []
    for s in range(1, n + 1):
        gg = gtm.generate(gtm.GTMConfig(seed=s))
        rows.append(gtm.stats(gg.mkt, start=START)["sharpe"])
    a = np.array(rows)
    out = {"n_universes": n, "same_true_market": True, "realized_sharpe_mean": round(float(a.mean()), 2),
           "realized_sharpe_sd": round(float(a.std()), 2), "min": round(float(a.min()), 2), "max": round(float(a.max()), 2),
           "count_below_0_2": int((a < 0.2).sum()), "count_above_0_8": int((a > 0.8).sum()), "values": a.round(2).tolist(),
           "canonical_seed": 3, "note": "Canonical course market = seed whose realized Sharpe equals the 40-seed mean."}
    save_json("parallel_universes", out)
    INDEX.append(f"- **parallel_universes** — same true market, 40 seeds × 12y: realized Sharpe mean {out['realized_sharpe_mean']} sd {out['realized_sharpe_sd']}, "
                 f"range {out['min']} to {out['max']}; {out['count_below_0_2']} universes below 0.2, {out['count_above_0_8']} above 0.8.")


def exp_parameter_mining(g, pit):
    Ls = list(range(10, 121, 10))
    Hs = [1, 2, 5, 10, 20]
    split = START + 6 * 252
    is_tab = pd.DataFrame(index=Ls, columns=Hs, dtype=float)
    oos_tab = pd.DataFrame(index=Ls, columns=Hs, dtype=float)
    for L in Ls:
        for H in Hs:
            p = gtm.pnl_from_weights(g, S.breakout(g, L, H, pit), "t+1_open")["net"]
            is_tab.loc[L, H] = gtm.stats(p[START:split])["sharpe"]
            oos_tab.loc[L, H] = gtm.stats(p[split:])["sharpe"]
    is_tab.index.name = "lookback_L"
    oos_tab.index.name = "lookback_L"
    best = is_tab.stack().idxmax()
    flat_is = is_tab.to_numpy().ravel()
    flat_oos = oos_tab.to_numpy().ravel()
    rank_corr = pd.Series(flat_is).rank().corr(pd.Series(flat_oos).rank())
    out = {"grid": {"lookback": Ls, "hold": Hs, "n_combos": len(Ls) * len(Hs)},
           "in_sample_years": "Y01–Y06", "out_of_sample_years": "Y07–Y12",
           "best_in_sample": {"lookback": int(best[0]), "hold": int(best[1]), "is_sharpe": float(is_tab.loc[best]),
                              "oos_sharpe": float(oos_tab.loc[best])},
           "median_is_sharpe": float(np.median(flat_is)), "median_oos_sharpe": float(np.median(flat_oos)),
           "rank_corr_is_vs_oos": round(float(rank_corr), 2),
           "share_of_combos_positive_is_pct": round(100 * float((flat_is > 0).mean()), 1),
           "share_of_combos_positive_oos_pct": round(100 * float((flat_oos > 0).mean()), 1)}
    save_json("parameter_mining", out)
    save_csv("parameter_mining_is_heatmap", is_tab)
    save_csv("parameter_mining_oos_heatmap", oos_tab)
    b = out["best_in_sample"]
    INDEX.append(f"- **parameter_mining** — 60 breakout combos (net, T+1, PIT): best in-sample L={b['lookback']} H={b['hold']} Sharpe {b['is_sharpe']} → out-of-sample {b['oos_sharpe']}; "
                 f"rank corr IS vs OOS {out['rank_corr_is_vs_oos']}; median IS {round(out['median_is_sharpe'], 2)} / OOS {round(out['median_oos_sharpe'], 2)}.")


def exp_ma_timing_grid(g):
    """Noise-driven parameter search: long/flat market timing with moving-average crossovers.
    In-sample (Y01-Y06) contains the synthetic crash (Y05); out-of-sample (Y07-Y12) does not."""
    px = pd.Series(np.cumprod(1 + g.mkt))
    fasts = [5, 10, 15, 20, 30, 40, 50]
    slows = [20, 40, 60, 80, 100, 150, 200, 250]
    split = START + 6 * 252
    rows = []
    for f in fasts:
        for s_ in slows:
            if f >= s_:
                continue
            on = (px.rolling(f).mean() > px.rolling(s_).mean()).to_numpy().astype(float)
            x = np.concatenate([[0.0], on[:-1] * g.mkt[1:]])  # decided at close t, earns t+1
            rows.append({"fast": f, "slow": s_, "is_sharpe": gtm.stats(x[START:split])["sharpe"],
                         "oos_sharpe": gtm.stats(x[split:])["sharpe"], "time_invested_pct": round(100 * float(on[START:].mean()), 1)})
    df = pd.DataFrame(rows)
    best = df.loc[df.is_sharpe.idxmax()]
    bh_is, bh_oos = gtm.stats(g.mkt[START:split])["sharpe"], gtm.stats(g.mkt[split:])["sharpe"]
    rc = float(df.is_sharpe.rank().corr(df.oos_sharpe.rank()))
    out = {"n_combos": int(len(df)), "best_in_sample": {k: (float(v) if k.endswith("sharpe") or k.endswith("pct") else int(v)) for k, v in best.items()},
           "buy_hold_is_sharpe": bh_is, "buy_hold_oos_sharpe": bh_oos, "rank_corr_is_vs_oos": round(rc, 2),
           "share_beating_buy_hold_is_pct": round(100 * float((df.is_sharpe > bh_is).mean()), 1),
           "share_beating_buy_hold_oos_pct": round(100 * float((df.oos_sharpe > bh_oos).mean()), 1),
           "story": "The in-sample window contains one crash; the 'best' parameters are the ones that happened to dodge it."}
    save_json("ma_timing_grid", out)
    save_csv("ma_timing_grid_table", df.set_index(["fast", "slow"]))
    b = out["best_in_sample"]
    INDEX.append(f"- **ma_timing_grid** — {out['n_combos']} MA-crossover timing combos on the market: best IS fast={b['fast']} slow={b['slow']} Sharpe {b['is_sharpe']} → OOS {b['oos_sharpe']} "
                 f"(buy&hold IS {bh_is} / OOS {bh_oos}); {out['share_beating_buy_hold_is_pct']}% beat buy&hold IS vs {out['share_beating_buy_hold_oos_pct']}% OOS; rank corr {out['rank_corr_is_vs_oos']}.")


def exp_costs(g, pit, mom_w, rev_w):
    rows = {}
    for name, w in [("strategy_zero_breakout", S.breakout(g, 20, 10, pit)), ("momentum_120_5_weekly", mom_w), ("reversal_5d_daily", rev_w)]:
        rr = {}
        for cm in [0, 1, 2, 3]:
            p = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=cm)
            st = gtm.stats(p["net"], start=START)
            rr[f"{cm}x"] = {"sharpe": st["sharpe"], "cagr_pct": st["cagr_pct"],
                            "cost_drag_pct_per_year": round(float(p["cost"][START:].mean() * 252 * 100), 2)}
        rr["annual_turnover_x"] = round(float(p["turnover"][START:].mean() * 252), 1)
        rows[name] = rr
    save_json("cost_sensitivity", {"cost_model": "per-stock half-spread (bps) from market-cap bucket; 1x = model, 2x/3x = stress", "rows": rows})
    INDEX.append("- **cost_sensitivity** (Sharpe at 0×/1×/2×/3× costs; turnover ×/yr): " + "; ".join(
        f"{k}: {v['0x']['sharpe']}/{v['1x']['sharpe']}/{v['2x']['sharpe']}/{v['3x']['sharpe']} (turnover {v['annual_turnover_x']}×, 1× drag {v['1x']['cost_drag_pct_per_year']}%/yr)"
        for k, v in rows.items()))


def exp_edge_per_trade(g, pit, mom_w, rev_w):
    """E1.4: edge per unit traded vs cost per unit traded, and the break-even cost multiple.
    All in arithmetic annual terms: net mean = gross mean - cost_mult * cost mean, so the
    break-even multiple (net mean = 0, hence net Sharpe = 0) is gross_mean / cost_mean."""
    rows = {}
    for name, w in [("strategy_zero_breakout", S.breakout(g, 20, 10, pit)), ("momentum_120_5_weekly", mom_w), ("reversal_5d_daily", rev_w)]:
        p = gtm.pnl_from_weights(g, w, "t+1_open")
        gross_ann = float(p["gross"][START:].mean() * 252)
        cost_ann = float(p["cost"][START:].mean() * 252)
        turn = float(p["turnover"][START:].mean() * 252)
        rows[name] = {
            "gross_mean_return_pct_per_year": round(100 * gross_ann, 2),
            "cost_pct_per_year_at_1x": round(100 * cost_ann, 2),
            "annual_turnover_x": round(turn, 1),
            "gross_edge_bps_per_unit_traded": round(1e4 * gross_ann / turn, 1),
            "cost_bps_per_unit_traded": round(1e4 * cost_ann / turn, 1),
            "break_even_cost_multiple": round(gross_ann / cost_ann, 2),
        }
    save_json("edge_per_trade", {"note": "unit traded = 100% of capital bought or sold; t+1_open; point-in-time universe", "rows": rows})
    INDEX.append("- **edge_per_trade** (gross edge vs cost, bps per unit traded; break-even cost multiple): " + "; ".join(
        f"{k}: {v['gross_edge_bps_per_unit_traded']} vs {v['cost_bps_per_unit_traded']} bps, break-even {v['break_even_cost_multiple']}×"
        for k, v in rows.items()))


def exp_sharpe_math():
    srs = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    p_loss = {str(s): round(100 * norm_cdf(-s), 1) for s in srs}
    years_t2 = {str(s): round((2 / s) ** 2, 1) for s in srs}
    rng = np.random.default_rng(5)
    mc = {}
    for s in [0.5, 1.0, 2.0]:
        vol = 0.15
        mu = s * vol / 252
        sd = vol / math.sqrt(252)
        dds, uw, any20 = [], [], 0
        for _ in range(2000):
            x = mu + sd * rng.standard_normal(2520)
            w = np.cumprod(1 + x)
            dd = w / np.maximum.accumulate(w) - 1
            dds.append(dd.min())
            under = dd < 0
            longest = cur = 0
            for u in under:
                cur = cur + 1 if u else 0
                longest = max(longest, cur)
            uw.append(longest)
            any20 += dd.min() < -0.20
        mc[str(s)] = {"median_max_dd_pct": round(100 * float(np.median(dds)), 1),
                      "p90_worst_max_dd_pct": round(100 * float(np.percentile(dds, 10)), 1),
                      "median_longest_underwater_days": int(np.median(uw)),
                      "prob_at_least_one_20pct_drawdown_pct": round(100 * any20 / 2000, 1)}
    out = {"prob_losing_year_pct_by_sharpe": p_loss, "years_of_data_for_t_stat_2": years_t2,
           "monte_carlo_10y_vol15": mc, "assumptions": "normal returns, 15% vol, 10 years daily, 2,000 paths each"}
    save_json("sharpe_math", out)
    INDEX.append(f"- **sharpe_math** — P(losing year): SR0.5 {p_loss['0.5']}%, SR1 {p_loss['1.0']}%, SR2 {p_loss['2.0']}%. Years for t=2: SR0.5 {years_t2['0.5']}, SR1 {years_t2['1.0']}, SR2 {years_t2['2.0']}. "
                 f"10y MC (vol 15%): median maxDD SR0.5 {mc['0.5']['median_max_dd_pct']}%, SR1 {mc['1.0']['median_max_dd_pct']}%, SR2 {mc['2.0']['median_max_dd_pct']}%; "
                 f"P(≥20% DD) SR1 {mc['1.0']['prob_at_least_one_20pct_drawdown_pct']}%; median longest underwater SR1 {mc['1.0']['median_longest_underwater_days']} days.")


def exp_sizing(g, mom_net):
    # (a) vol targeting on the market and on the momentum book
    res = {}
    for name, x in [("market_long_only", g.mkt), ("momentum_longshort_net", mom_net)]:
        rv = pd.Series(x).rolling(60).std().shift(1).to_numpy() * math.sqrt(252)
        target = 0.10
        with np.errstate(divide="ignore", invalid="ignore"):
            lev = np.clip(np.nan_to_num(target / rv, nan=0.0, posinf=0.0), 0, 3.0)
        y = lev * x
        a, b = gtm.stats(x, start=START), gtm.stats(y, start=START)
        roll_a = pd.Series(x[START:]).rolling(60).std().dropna() * math.sqrt(252) * 100
        roll_b = pd.Series(y[START:]).rolling(60).std().dropna() * math.sqrt(252) * 100
        res[name] = {"raw": a, "vol_targeted_10pct": b,
                     "rolling_vol_range_raw_pct": [round(float(roll_a.min()), 1), round(float(roll_a.max()), 1)],
                     "rolling_vol_range_targeted_pct": [round(float(roll_b.min()), 1), round(float(roll_b.max()), 1)]}
    # (b) Kelly: analytic growth and Monte Carlo with fat tails
    sr, vol = 0.6, 0.10
    mu = sr * vol
    f_star = mu / vol**2
    growth = {f"{m}x_kelly": round(100 * (m * f_star * mu - (m * f_star) ** 2 * vol**2 / 2), 2) for m in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]}
    rng = np.random.default_rng(9)
    mc = {}
    for m in [0.5, 1.0, 2.0]:
        lev = m * f_star
        cagr, ddp = [], 0
        for _ in range(1000):
            x = mu / 252 + vol / math.sqrt(252) * rng.standard_t(4, 2520) / math.sqrt(2)
            w = np.cumprod(np.maximum(1 + lev * x, 0.0))
            if w[-1] <= 0:
                cagr.append(-100.0)
                ddp += 1
                continue
            cagr.append(100 * (w[-1] ** (1 / 10) - 1))
            ddp += (w / np.maximum.accumulate(w) - 1).min() < -0.5
        mc[f"{m}x_kelly"] = {"leverage": round(lev, 1), "median_cagr_pct": round(float(np.median(cagr)), 1),
                             "prob_drawdown_over_50pct": round(100 * ddp / 1000, 1)}
    out = {"vol_targeting": res,
           "kelly": {"assumed_sharpe": sr, "assumed_vol_pct": vol * 100, "full_kelly_leverage": round(f_star, 1),
                     "analytic_growth_pct_per_year": growth, "monte_carlo_10y_fat_tails": mc,
                     "lesson": "Full Kelly on a backtested Sharpe implies absurd leverage; at 2x Kelly expected growth is zero."},
           "carver_crash_cap_example": "If a 23% one-day crash must not cost more than half the account: max leverage = 0.5/0.23 ≈ 2.17x (Carver, cited in addenda)."}
    save_json("sizing", out)
    mk, mo = res["market_long_only"], res["momentum_longshort_net"]
    INDEX.append(f"- **sizing** — vol-targeting market: Sharpe {mk['raw']['sharpe']}→{mk['vol_targeted_10pct']['sharpe']}, maxDD {mk['raw']['max_dd_pct']}%→{mk['vol_targeted_10pct']['max_dd_pct']}%, "
                 f"rolling vol range {mk['rolling_vol_range_raw_pct']}→{mk['rolling_vol_range_targeted_pct']}; momentum Sharpe {mo['raw']['sharpe']}→{mo['vol_targeted_10pct']['sharpe']}. "
                 f"Kelly (SR0.6, vol10%): full-Kelly leverage {out['kelly']['full_kelly_leverage']}×; growth %/yr {growth}; MC P(DD>50%): "
                 + ", ".join(f"{k} {v['prob_drawdown_over_50pct']}%" for k, v in mc.items()) + ".")


def exp_correlation(g, pit):
    strats = {
        "breakout_20_10": S.breakout(g, 20, 10, pit),
        "ma_cross_50_200": S.ma_cross(g, 50, 200, pit),
        "ts_momentum_60": S.ts_momentum(g, 60, pit),
    }
    rets = {k: gtm.pnl_from_weights(g, w, "t+1_open")["gross"][START:] for k, w in strats.items()}
    rets["market"] = g.mkt[START:]
    df = pd.DataFrame(rets)
    corr = df.corr().round(2)
    m = df["market"].to_numpy()
    resid = {}
    for k in strats:
        y = df[k].to_numpy()
        beta = np.cov(y, m)[0, 1] / m.var()
        resid[k] = y - beta * m
    rcorr = pd.DataFrame(resid).corr().round(2)
    save_csv("correlation_raw", corr)
    save_csv("correlation_after_removing_market", rcorr)
    save_json("correlation_illusion", {"raw": corr.to_dict(), "after_removing_market_beta": rcorr.to_dict()})
    INDEX.append(f"- **correlation_illusion** — raw corr breakout/MA {corr.loc['breakout_20_10', 'ma_cross_50_200']}, breakout/TSmom {corr.loc['breakout_20_10', 'ts_momentum_60']}, "
                 f"each vs market {corr.loc['breakout_20_10', 'market']}/{corr.loc['ma_cross_50_200', 'market']}/{corr.loc['ts_momentum_60', 'market']}; "
                 f"after removing market: {rcorr.loc['breakout_20_10', 'ma_cross_50_200']}/{rcorr.loc['breakout_20_10', 'ts_momentum_60']}.")


def exp_var(g):
    x = g.mkt[START:]
    sd = x.std()
    var99 = -2.326 * sd + x.mean()
    breaches = int((x < var99).sum())
    expected = round(0.01 * len(x), 1)
    worst = float(x.min())
    out = {"days": len(x), "normal_var99_pct": round(100 * var99, 2), "breaches": breaches, "expected_breaches": expected,
           "empirical_q01_pct": round(100 * float(np.quantile(x, 0.01)), 2), "worst_day_pct": round(100 * worst, 2),
           "worst_day_in_sigmas": round(worst / sd, 1), "days_beyond_4_sigma": int((x < -4 * sd).sum()),
           "normal_expected_days_beyond_4_sigma": round(len(x) * norm_cdf(-4), 3)}
    save_json("var_tails", out)
    INDEX.append(f"- **var_tails** — market daily: normal 99% VaR {out['normal_var99_pct']}%, breaches {breaches} vs {expected} expected; worst day {out['worst_day_pct']}% "
                 f"({out['worst_day_in_sigmas']}σ); days beyond 4σ: {out['days_beyond_4_sigma']} (normal expects {out['normal_expected_days_beyond_4_sigma']}).")


def exp_ml_shuffle(g):
    m = pd.Series(g.mkt)
    feat = pd.DataFrame({"vol20": m.rolling(20).std(), "mom60": m.rolling(60).sum(), "ret5": m.rolling(5).sum()})
    label = m[::-1].rolling(20).sum()[::-1].shift(-1)  # sum of returns t+1..t+20 (overlapping labels)
    d = pd.concat([feat, label.rename("y")], axis=1).dropna()
    X = d[["vol20", "mom60", "ret5"]].to_numpy()
    y = d["y"].to_numpy()
    n = len(y)

    def knn_pred(Xtr, ytr, Xte, k=10):
        mu, sd = Xtr.mean(0), Xtr.std(0)
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        preds = np.empty(len(B))
        for i in range(0, len(B), 256):
            dist = ((B[i:i + 256, None, :] - A[None, :, :]) ** 2).sum(-1)
            nn = np.argpartition(dist, k, axis=1)[:, :k]
            preds[i:i + 256] = ytr[nn].mean(1)
        return preds

    rng = np.random.default_rng(3)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    oof = np.empty(n)
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        oof[f] = knn_pred(X[tr], y[tr], X[f])
    shuffled_corr = float(np.corrcoef(oof, y)[0, 1])
    cut = int(n * 0.6)
    pred_t = knn_pred(X[:cut], y[:cut], X[cut:])
    chrono_corr = float(np.corrcoef(pred_t, y[cut:])[0, 1])
    # trading the shuffled-CV predictions vs the honest ones (sign of prediction, non-overlapping 20d blocks)
    out = {"data": "synthetic market index, zero true predictability of 20-day returns from these features",
           "model": "k-nearest-neighbours (k=10) on vol20, mom60, ret5; label = next 20-day return (overlapping)",
           "shuffled_5fold_corr": round(shuffled_corr, 3), "chronological_holdout_corr": round(chrono_corr, 3),
           "shuffled_r2_pct": round(100 * (1 - ((oof - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 1),
           "chronological_r2_pct": round(100 * (1 - ((pred_t - y[cut:]) ** 2).sum() / ((y[cut:] - y[cut:].mean()) ** 2).sum()), 1)}
    save_json("ml_shuffle_leak", out)
    INDEX.append(f"- **ml_shuffle_leak** — zero-predictability market, kNN: shuffled 5-fold corr {out['shuffled_5fold_corr']} (R² {out['shuffled_r2_pct']}%) vs chronological {out['chronological_holdout_corr']} (R² {out['chronological_r2_pct']}%).")


def exp_llm_lookahead(g, pit):
    """Stylized: a 'pretrained model' whose scores secretly encode next-day returns for dates
    inside its training data, and nothing after its training cutoff."""
    rng = np.random.default_rng(21)
    T, N = g.r.shape
    cutoff = START + 8 * 252
    nxt = np.vstack([np.nan_to_num(g.r[1:]), np.zeros((1, N))])
    z = np.zeros_like(nxt)
    for t in range(T):
        ok = pit[t]
        if ok.sum() > 10:
            v = nxt[t, ok]
            z[t, ok] = (v - v.mean()) / (v.std() + 1e-12)
    rho = 0.006
    score = rng.standard_normal((T, N))
    score[:cutoff] += rho * z[:cutoff] / math.sqrt(1 - rho**2)
    score = np.where(pit, score, np.nan)
    w = S.decile_long_short(score, pit, 0.1, 1)
    p = gtm.pnl_from_weights(g, w, "t+1_close")["gross"]
    pre, post = gtm.stats(p[START:cutoff]), gtm.stats(p[cutoff:])
    out = {"setup": "Score = noise + (memorized) next-day return before the model's training cutoff; pure noise after.",
           "memorization_strength_rho": rho, "cutoff": "start of Y09 (evaluation years)",
           "before_cutoff": pre, "after_cutoff": post,
           "anchor_literature": "Look-ahead bias in pretrained language models (see research/quant/R2 for citations)"}
    save_json("llm_lookahead_sim", out)
    save_csv("llm_lookahead_curve_monthly", monthly_curves(g, {"llm_signal_longshort": p}))
    INDEX.append(f"- **llm_lookahead_sim** — stylized memorizing model: Sharpe before training cutoff {pre['sharpe']} (CAGR {pre['cagr_pct']}%), after cutoff {post['sharpe']} (CAGR {post['cagr_pct']}%).")


def exp_real_edge(g, pit):
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    mom = np.where(elig, skip / past - 1, np.nan)
    w = S.decile_long_short(mom, elig, 0.1, 5)
    p = gtm.pnl_from_weights(g, w, "t+1_open")
    # decile spread: average next-5-day return (starting t+1) by signal decile, sampled weekly
    fwd = pd.DataFrame(np.nan_to_num(g.r)).iloc[::-1].rolling(5).sum().iloc[::-1].shift(-1).to_numpy()
    dec_ret = [[] for _ in range(10)]
    for t in range(START, len(g.r) - 6, 5):
        ok = elig[t] & np.isfinite(mom[t])
        if ok.sum() < 50:
            continue
        ranks = pd.Series(mom[t, ok]).rank(pct=True).to_numpy()
        d = np.minimum((ranks * 10).astype(int), 9)
        f = fwd[t, ok]
        for k in range(10):
            dec_ret[k].append(f[d == k].mean())
    deciles = [round(float(np.nanmean(v)) * 100 * 52, 2) for v in dec_ret]  # annualized % from weekly
    out = {"rule": "Rank stocks on return from t-125 to t-5; long top 10%, short bottom 10%; rebalance weekly; trade next open.",
           "gross": gtm.stats(p["gross"], start=START), "net": gtm.stats(p["net"], start=START),
           "annual_turnover_x": round(float(p["turnover"][START:].mean() * 252), 1),
           "annualized_return_by_decile_pct": deciles,
           "truth": "Planted: k_mom slow momentum (real) and k_rev 5-day reversal (real but uneconomic). Nothing else."}
    save_json("real_edge_momentum", out)
    save_csv("real_edge_curves_monthly", monthly_curves(g, {"gross": p["gross"], "net": p["net"]}))
    INDEX.append(f"- **real_edge_momentum** — 120/5 momentum L/S weekly: gross Sharpe {out['gross']['sharpe']} (CAGR {out['gross']['cagr_pct']}%), net {out['net']['sharpe']} "
                 f"(CAGR {out['net']['cagr_pct']}%, maxDD {out['net']['max_dd_pct']}%), turnover {out['annual_turnover_x']}×/yr; decile returns %/yr {deciles}.")
    return w, p


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    surv = g.survivors_mask() & (g.age >= 1)
    save_json("market_config", gtm.config_dict(g.cfg))
    exp_strategy_zero(g, pit, surv)
    exp_lookahead_anatomy(g, surv)
    exp_survivorship(g, pit, surv)
    mom_w, mom_p = exp_real_edge(g, pit)
    elig = pit & (g.age >= 130)
    rev_sig = np.where(pit & (g.age >= 6), -(g.adjusted_index() / np.vstack([np.full((5, g.r.shape[1]), np.nan), g.adjusted_index()[:-5]]) - 1), np.nan)
    rev_w = S.decile_long_short(rev_sig, pit & (g.age >= 6), 0.1, 1)
    exp_tplus(g, pit, mom_w, rev_w)
    exp_costs(g, pit, mom_w, rev_w)
    exp_edge_per_trade(g, pit, mom_w, rev_w)
    exp_adjusted_price(g, pit)
    exp_random(g, pit)
    exp_parameter_mining(g, pit)
    exp_ma_timing_grid(g)
    exp_sharpe_math()
    exp_sizing(g, mom_p["net"])
    exp_correlation(g, pit)
    exp_var(g)
    exp_ml_shuffle(g)
    exp_llm_lookahead(g, pit)
    exp_parallel_universes()
    append_script_catalog()
    with open(os.path.join(OUT, "INDEX.md"), "w") as f:
        f.write("# Level 1 simulation outputs — key numbers\n\n")
        f.write("Ground-Truth Market, canonical seed 3, 13 synthetic years of 252 trading days: Y00 is warm-up for look-backs; all stats and charts cover evaluation years Y01–Y12 (3,024 trading days). The synthetic crash sits in Y05. "
                "Every figure below is reproducible with `python3 course_lab/l1_experiments.py`.\n\n")
        f.write("\n".join(INDEX) + "\n")
    print("\n".join(INDEX))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
