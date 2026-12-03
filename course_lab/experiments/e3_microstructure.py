"""Module E3 (Market Microstructure) experiments on the Ground-Truth Market.

Run (system Python is enough: numpy + pandas only; about 40 seconds):
    python3 course_lab/experiments/e3_microstructure.py

Imports gtm.py and strategies.py READ-ONLY (seed 3, evaluation years Y01-Y12 = days 252..3275, as in l1_experiments.py).
Writes JSON (headline numbers) and CSV (chart series) to course_lab/outputs/L1/e3/. Everything is deterministic.
Every number is in SIMULATED US$ and basis points. Nothing here is real market data.

What each output means
  spread_by_cap_bucket.json/.csv     E3.2  the lab's half-spread cost model, bucketed by market cap (point-in-time universe).
                                           half_spread_bps = clip(2 + 20 / sqrt(cap_bn), 1.5, 60)  [gtm.py: a STYLISED formula, not data]
  adv_distribution.json              E3.4  quantiles of average daily dollar volume (adv_musd = 0.4% of market cap, per gtm.py) and of
                                           stock daily volatility; the sqrt-law cost of one order at the median stock [MATH overlay].
  aum_adv_screen.csv                 E3.4  first-pass capacity screen: for AUM x number of names, the share of stock-days where the
                                           equal-weight position is <= 10% / <= 1% of ADV, and the median days to build at 10% participation.
  adv_screen_leak.json/.csv          E3.4  "top-100 most liquid" universe built two ways: lifetime-average ADV (uses the future) vs trailing
                                           60-day ADV ending at t. Gross, long-only, equal weight, T+1 open. Repeated on 8 market seeds.
                                           Plus a truncation test on the screen itself (does cutting the future change today's picks?).
  overnight_intraday.json            E3.5  variance and size of overnight vs intraday returns; equal-weight market split; phantom overnight
                                           gaps manufactured by raw (unadjusted) prices across splits.
  t1_close_vs_open.json              E3.5  gross Sharpe at T+1 close vs T+1 open for the three books, re-derived and checked against
                                           tplus_table.json and lookahead_anatomy.json; net Sharpe added.
  rebalance_frequency_momentum.json/.csv  E3.6  the planted momentum signal rebalanced every 1..63 days: turnover, cost drag, Sharpe at 0x/1x/2x/3x.
  cost_table_check.json              E3.6  the 0x/1x/2x/3x table for the three books, recomputed here and checked against cost_sensitivity.json.
  strategy_zero_turnover_split.json  E3.6  Strategy Zero's turnover split into entries, exits and re-slicing of the equal-weight pie.
  hk_toll_overlay.json               E3.6  WHAT-IF overlay: the same trades with Hong Kong per-side stamp duty, exchange fee, levies and settlement
                                           fee added on top of the lab's spread model (rates from research/quant/R6 section 1.6). Broker commission excluded.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = LAB / "outputs" / "L1" / "e3"
PUBLISHED = LAB / "outputs" / "L1"
START = 252
TRADING_DAYS = 252


def save_json(name: str, obj) -> None:
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> None:
    df.to_csv(OUT / f"{name}.csv", index=index, float_format="%.4f")


def load_published(name: str) -> dict:
    return json.loads((PUBLISHED / f"{name}.json").read_text())


# ---------------------------------------------------------------------------
# The three books used in E1.4 / E3.6 (same construction as l1_experiments.main())
# ---------------------------------------------------------------------------
def build_books(g: gtm.GTM, pit: np.ndarray) -> dict:
    N = g.r.shape[1]
    idx = g.adjusted_index()
    elig = pit & (g.age >= 130)
    past = np.vstack([np.full((125, N), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, N), np.nan), idx[:-5]])
    mom_signal = np.where(elig, skip / past - 1, np.nan)
    rev_ok = pit & (g.age >= 6)
    rev_signal = np.where(rev_ok, -(idx / np.vstack([np.full((5, N), np.nan), idx[:-5]]) - 1), np.nan)
    return {
        "strategy_zero_breakout": S.breakout(g, 20, 10, pit),
        "momentum_120_5_weekly": S.decile_long_short(mom_signal, elig, 0.1, 5),
        "reversal_5d_daily": S.decile_long_short(rev_signal, rev_ok, 0.1, 1),
        "_mom_signal": mom_signal, "_mom_elig": elig,
    }


def sharpe_net(g, w, cost_mult=1.0, commission_bps=0.0, execution="t+1_open"):
    p = gtm.pnl_from_weights(g, w, execution, cost_mult=cost_mult, commission_bps=commission_bps)
    return gtm.stats(p["net"], start=START), p


# ---------------------------------------------------------------------------
# E3.2  half-spread cost model by market-cap bucket
# ---------------------------------------------------------------------------
def exp_spread_buckets(g, pit):
    m = pit.copy(); m[:START] = False
    cap, hs, adv = g.cap_bn[m], g.half_spread_bps[m], g.adv_musd[m]
    edges = [0, 0.5, 1, 2, 5, 10, np.inf]
    labels = ["< $0.5bn", "$0.5-1bn", "$1-2bn", "$2-5bn", "$5-10bn", "> $10bn"]
    df = pd.DataFrame({"bucket": pd.cut(cap, edges, labels=labels), "cap": cap, "hs": hs, "adv": adv})
    grp = df.groupby("bucket", observed=True)
    tab = pd.DataFrame({
        "share_of_stock_days_pct": 100 * grp.size() / len(df),
        "median_cap_bn": grp["cap"].median(),
        "median_half_spread_bps": grp["hs"].median(),
        "median_round_trip_bps": 2 * grp["hs"].median(),
        "median_adv_musd": grp["adv"].median(),
    }).round(2).reset_index()
    save_csv("spread_by_cap_bucket", tab)
    out = {
        "formula": "half_spread_bps = clip(2 + 20 / sqrt(cap_bn), 1.5, 60)  (stylised lab model in gtm.py, not measured data)",
        "universe": "point-in-time universe, Y01-Y12, simulated US$",
        "n_stock_days": int(len(df)),
        "mean_half_spread_bps_all_stock_days": round(float(np.mean(hs)), 1),
        "median_half_spread_bps_all_stock_days": round(float(np.median(hs)), 1),
        "share_of_stock_days_at_60bps_cap_pct": round(100 * float((hs >= 60).mean()), 2),
        "round_trip_is_two_half_spreads": True,
        "buckets": tab.to_dict(orient="records"),
    }
    # Large-cap-only filter on the momentum book: cheaper toll, but breadth (and edge) shrink
    books = build_books(g, pit)
    elig, mom = books["_mom_elig"], books["_mom_signal"]
    filt = {}
    for label, uni in [("all names", elig), ("cap >= $2bn at t", elig & (g.cap_bn >= 2.0))]:
        w = S.decile_long_short(mom, uni, 0.1, 5)
        gross = gtm.stats(gtm.pnl_from_weights(g, w, "t+1_open")["gross"], start=START)["sharpe"]
        net_stats, p = sharpe_net(g, w)
        turn = float(p["turnover"][START:].mean() * TRADING_DAYS)
        cost_bps = float(1e4 * p["cost"][START:].mean() * TRADING_DAYS / turn)
        filt[label] = {"gross_sharpe": gross, "net_sharpe_1x": net_stats["sharpe"], "turnover_x": round(turn, 1),
                       "cost_bps_per_unit_traded": round(cost_bps, 1)}
    out["momentum_weekly_large_cap_filter"] = filt
    save_json("spread_by_cap_bucket", out)
    return out


# ---------------------------------------------------------------------------
# E3.4  ADV distribution, AUM/ADV screen, and the full-sample-ADV leak
# ---------------------------------------------------------------------------
def exp_adv_distribution(g, pit):
    m = pit.copy(); m[:START] = False
    adv = g.adv_musd[m]
    qs = [1, 5, 25, 50, 75, 95, 99]
    adv_q = {f"p{q}": round(float(np.percentile(adv, q)), 2) for q in qs}
    # daily volatility per stock (std of close-to-close return over its point-in-time life in the evaluation window)
    r = np.where(m, g.r, np.nan)
    sd = pd.DataFrame({"sid": g.sid[m], "r": r[m]}).groupby("sid")["r"].std()
    med_vol = float(sd.median())
    out = {
        "units": "simulated US$ millions per day; adv_musd = 0.4% of market cap in gtm.py (a lab simplification)",
        "adv_musd_quantiles": adv_q,
        "adv_p99_over_p1": round(adv_q["p99"] / adv_q["p1"]),
        "median_stock_daily_vol_pct": round(100 * med_vol, 2),
        "sqrt_law_overlay": {
            "formula": "impact_bps = Y * daily_vol * sqrt(order / ADV) * 1e4   (square-root law, E1.4; Y of order one)",
            "inputs": {"adv_musd": adv_q["p50"], "daily_vol_pct": round(100 * med_vol, 2), "Y": [0.5, 1.0]},
            "orders": [],
        },
    }
    for label, order_musd in [("Alex: $50k over 20 names = $2,500", 0.0025), ("Morgan: $3bn over 100 names = $30m", 30.0)]:
        frac = order_musd / adv_q["p50"]
        row = {"who": label, "order_musd": order_musd, "order_pct_of_adv": round(100 * frac, 3)}
        for Y in (0.5, 1.0):
            row[f"impact_bps_Y{Y}"] = round(Y * med_vol * math.sqrt(frac) * 1e4, 1)
        row["inside_validated_window_0.1pct_to_10pct_of_adv"] = bool(0.001 <= frac <= 0.10)
        out["sqrt_law_overlay"]["orders"].append(row)
    save_json("adv_distribution", out)

    rows = []
    for aum, name in [(50e3, "$50k"), (5e6, "$5m"), (100e6, "$100m"), (1e9, "$1bn"), (3e9, "$3bn")]:
        for n in (20, 100):
            pos = aum / n / 1e6
            part = pos / adv
            rows.append({"aum": name, "names": n, "position_musd": round(pos, 4),
                         "pct_stock_days_position_le_10pct_adv": round(100 * float((part <= 0.10).mean()), 1),
                         "pct_stock_days_position_le_1pct_adv": round(100 * float((part <= 0.01).mean()), 1),
                         "median_days_to_build_at_10pct_participation": round(float(np.median(part / 0.10)), 2)})
    save_csv("aum_adv_screen", pd.DataFrame(rows))
    return out, rows


def _topk_weights(score: np.ndarray, k: int, universe: np.ndarray) -> np.ndarray:
    T, N = score.shape
    sc = np.where(universe, score, -np.inf)
    ok = np.isfinite(sc).sum(axis=1) >= k
    part = np.argpartition(-sc, k, axis=1)[:, :k]
    w = np.zeros((T, N))
    w[np.arange(T)[:, None], part] = 1.0 / k
    w[~ok] = 0.0
    return w


def _lifetime_adv(g, pit, upto: int | None = None) -> np.ndarray:
    """Mean ADV of each stock over its listed life, using days 0..upto (upto=None: the WHOLE sample = uses the future)."""
    T = g.r.shape[0] if upto is None else upto + 1
    adv = np.where(pit[:T], g.adv_musd[:T], np.nan)
    df = pd.DataFrame({"sid": g.sid[:T].ravel(), "adv": adv.ravel()}).dropna()
    life = df.groupby("sid")["adv"].mean()
    out = np.full(g.r.shape, np.nan)
    sub = pit[:T]
    out[:T][sub] = life.reindex(g.sid[:T][sub]).to_numpy()
    return out


def _screen_weights(g, pit, mode: str, k: int = 100, upto: int | None = None) -> np.ndarray:
    uni = pit & (g.age >= 61)
    if mode == "lifetime":
        score = _lifetime_adv(g, pit, upto)
    else:  # trailing 60-day mean ADV, window ENDS at t (uses only data up to t)
        score = pd.DataFrame(np.where(pit, g.adv_musd, np.nan)).rolling(60, min_periods=60).mean().to_numpy()
    w = _topk_weights(score, k, uni)
    if upto is not None:
        w = w[: upto + 1]
    return w


def exp_adv_screen_leak(g, pit):
    seeds = [3, 1, 2, 4, 5, 6, 7, 8]
    rows = []
    for seed in seeds:
        gs = g if seed == 3 else gtm.generate(dataclasses.replace(gtm.GTMConfig(), seed=seed))
        pits = (gs.sid >= 0) & (gs.age >= 1)
        res = {"seed": seed}
        for mode in ("lifetime", "trailing"):
            w = _screen_weights(gs, pits, mode)
            st = gtm.stats(gtm.pnl_from_weights(gs, w, "t+1_open")["gross"], start=START)
            res[f"{mode}_sharpe"], res[f"{mode}_cagr_pct"] = st["sharpe"], st["cagr_pct"]
        res["sharpe_gap"] = round(res["lifetime_sharpe"] - res["trailing_sharpe"], 2)
        res["cagr_gap_pct"] = round(res["lifetime_cagr_pct"] - res["trailing_cagr_pct"], 1)
        rows.append(res)
    df = pd.DataFrame(rows)
    save_csv("adv_screen_leak", df)
    # truncation test (E1.2 desk trick) applied to the screen itself, seed 3
    t_cut = 1000
    tests = {}
    for mode in ("lifetime", "trailing"):
        full = _screen_weights(g, pit, mode)
        cut = _screen_weights(g, pit, mode, upto=t_cut)
        picked_full, picked_cut = full[t_cut] > 0, cut[t_cut] > 0
        tests[mode] = {"names_picked_at_cut_day": int(picked_cut.sum()),
                       "names_that_differ": int((picked_full != picked_cut).sum()) // 2 if picked_full.sum() == picked_cut.sum() else int((picked_full != picked_cut).sum()),
                       "identical": bool(np.array_equal(picked_full, picked_cut))}
    out = {
        "rule": "equal-weight the 100 stocks with the highest ADV; long-only; point-in-time universe; gross; T+1 open (the lab's engine)",
        "lifetime": "score = each stock's mean ADV over its WHOLE listed life (includes the future)",
        "trailing": "score = mean ADV over the 60 trading days ending at t",
        "seed3": rows[0],
        "n_universes": len(rows),
        "universes_where_lifetime_beats_trailing": int((df["sharpe_gap"] > 0).sum()),
        "sharpe_gap_range": [float(df["sharpe_gap"].min()), float(df["sharpe_gap"].max())],
        "cagr_gap_range_pct": [float(df["cagr_gap_pct"].min()), float(df["cagr_gap_pct"].max())],
        "truncation_test": {"cut_day_index": t_cut, **tests},
        "per_seed": rows,
    }
    save_json("adv_screen_leak", out)
    return out


# ---------------------------------------------------------------------------
# E3.5  overnight vs intraday
# ---------------------------------------------------------------------------
def exp_overnight_intraday(g, pit, books):
    m = pit.copy(); m[:START] = False
    ron, rid = g.r_on[m], g.r_id[m]
    ew = S.equal_weight_hold(g, pit)
    ew_on = (np.nan_to_num(g.r_on) * ew)[START:].sum(axis=1)
    ew_id = (np.nan_to_num(g.r_id) * ew)[START:].sum(axis=1)
    # phantom overnight gaps built from RAW prices across splits
    close = g.close
    implied_open = close / (1 + np.nan_to_num(g.r_id, nan=0.0))
    naive_on = implied_open[1:] / close[:-1] - 1
    valid = (g.sid[1:] == g.sid[:-1]) & (g.age[1:] >= 2) & np.isfinite(g.r_on[1:])
    valid[: START - 1] = False
    naive_bad = int(((naive_on < -0.40) & valid).sum())
    true_bad = int((g.r_on[START:][m[START:]] < -0.40).sum())
    n_splits = int((g.events[g.events.event == "split_2for1"].day >= START).sum())
    comp_err = float(np.nanmax(np.abs((1 + g.r_on[START:]) * (1 + g.r_id[START:]) - 1 - g.r[START:])))
    out = {
        "note": "In the lab the overnight share of variance and of drift is a DIAL (overnight_share = 0.4 in gtm.py), not a discovery.",
        "stock_level": {
            "overnight_share_of_variance_pct": round(100 * float(np.var(ron) / (np.var(ron) + np.var(rid))), 1),
            "mean_abs_overnight_return_bps": round(float(np.mean(np.abs(ron))) * 1e4),
            "mean_abs_intraday_return_bps": round(float(np.mean(np.abs(rid))) * 1e4),
            "n_stock_days": int(m.sum()),
        },
        "equal_weight_market_mean_bps_per_day": {"overnight": round(float(ew_on.mean() * 1e4), 2), "intraday": round(float(ew_id.mean() * 1e4), 2)},
        "compounding_identity_max_error": comp_err,
        "phantom_gaps": {"rule": "raw-price overnight return below -40% (implied open = close / (1 + r_id))",
                         "from_raw_unadjusted_prices": naive_bad, "from_lab_r_on": true_bad, "splits_in_window": n_splits},
    }
    save_json("overnight_intraday", out)
    return out


def exp_t1_close_vs_open(g, pit, books):
    surv = g.survivors_mask() & (g.age >= 1)
    tp = load_published("tplus_table")["rows"]
    la = load_published("lookahead_anatomy")["sharpe_by_timing"]
    names = {"strategy_zero_breakout": "strategy_zero_breakout", "momentum_120_5_weekly": "momentum_120_5_longshort",
             "reversal_5d_daily": "reversal_5d_longshort"}
    rows = {}
    for name, tname in names.items():
        w = books[name]
        row = {}
        for ex in ("t+1_close", "t+1_open"):
            p = gtm.pnl_from_weights(g, w, ex)
            row[f"gross_{ex}"] = gtm.stats(p["gross"], start=START)["sharpe"]
            row[f"net_{ex}"] = gtm.stats(p["net"], start=START)["sharpe"]
        assert row["gross_t+1_close"] == tp[tname]["t+1_close"] and row["gross_t+1_open"] == tp[tname]["t+1_open"], name
        row["gross_edge_lost_by_trading_at_open_pct"] = round(100 * (1 - row["gross_t+1_open"] / row["gross_t+1_close"]), 1)
        rows[name] = row
    w_surv = S.breakout(g, 20, 10, surv)
    sz_surv = {ex: gtm.stats(gtm.pnl_from_weights(g, w_surv, ex)["gross"], start=START)["sharpe"] for ex in ("t+1_close", "t+1_open")}
    assert sz_surv["t+1_close"] == la["t+1_close"] and sz_surv["t+1_open"] == la["t+1_open"]
    out = {"note": "full point-in-time universe unless stated; gross = before costs; net = lab half-spread model at 1x",
           "books": rows,
           "strategy_zero_survivor_universe_as_in_E1.2_gross": {"t+1_close": sz_surv["t+1_close"], "t+1_open": sz_surv["t+1_open"]}}
    save_json("t1_close_vs_open", out)
    return out


# ---------------------------------------------------------------------------
# E3.6  cost table, rebalance-frequency sweep, turnover split, HK what-if overlay
# ---------------------------------------------------------------------------
def exp_cost_table_check(g, pit, books):
    pub = load_published("cost_sensitivity")["rows"]
    rows = {}
    for name in ("strategy_zero_breakout", "momentum_120_5_weekly", "reversal_5d_daily"):
        r = {}
        for cm in (0, 1, 2, 3):
            st, p = sharpe_net(g, books[name], cost_mult=cm)
            r[f"{cm}x"] = {"sharpe": st["sharpe"], "cagr_pct": st["cagr_pct"],
                           "cost_drag_pct_per_year": round(float(p["cost"][START:].mean() * TRADING_DAYS * 100), 2)}
        r["annual_turnover_x"] = round(float(p["turnover"][START:].mean() * TRADING_DAYS), 1)
        assert r == pub[name], f"{name} does not reproduce cost_sensitivity.json"
        rows[name] = r
    ep = load_published("edge_per_trade")["rows"]
    cost_to_gross = {k: round(v["cost_pct_per_year_at_1x"] / v["gross_mean_return_pct_per_year"], 2) for k, v in ep.items()}
    out = {"reproduces_cost_sensitivity_json": True,
           "universe_note": "Strategy Zero row: full universe incl. delisted stocks (see E5.2)",
           "rows": rows, "cost_to_gross_return_ratio_at_1x": cost_to_gross,
           "cost_to_gross_source": "edge_per_trade.json: cost_pct_per_year_at_1x / gross_mean_return_pct_per_year"}
    save_json("cost_table_check", out)
    return out


def exp_rebalance_frequency(g, pit, books):
    elig, mom = books["_mom_elig"], books["_mom_signal"]
    rows = []
    for k in (1, 5, 10, 21, 42, 63):
        w = S.decile_long_short(mom, elig, 0.1, k)
        row = {"rebalance_every_days": k}
        for cm in (0, 1, 2, 3):
            st, p = sharpe_net(g, w, cost_mult=cm)
            row[f"net_sharpe_{cm}x"] = st["sharpe"]
        p1 = gtm.pnl_from_weights(g, w, "t+1_open")
        row["gross_sharpe"] = gtm.stats(p1["gross"], start=START)["sharpe"]
        turn = float(p1["turnover"][START:].mean() * TRADING_DAYS)
        gross_ann = float(p1["gross"][START:].mean() * TRADING_DAYS * 100)
        cost_ann = float(p1["cost"][START:].mean() * TRADING_DAYS * 100)
        row.update({"turnover_x": round(turn, 1), "gross_return_pct_per_year": round(gross_ann, 2),
                    "cost_drag_pct_per_year_1x": round(cost_ann, 2), "cost_to_gross_ratio": round(cost_ann / gross_ann, 2),
                    "break_even_cost_multiple": round(gross_ann / cost_ann, 2)})
        rows.append(row)
    df = pd.DataFrame(rows)
    save_csv("rebalance_frequency_momentum", df)
    best = max(rows, key=lambda r: r["net_sharpe_1x"])
    out = {"signal": "planted slow momentum: long top decile / short bottom decile on return from t-125 to t-5; T+1 open; PIT universe",
           "tries": len(rows),
           "sharpe_standard_error_approx_12y": round(1 / math.sqrt(12), 2),
           "best_net_sharpe_1x_row": best,
           "rows": rows,
           "caveat": "6 rebalance frequencies were tried on one 12-year path: differences of a few tenths of Sharpe are inside one standard error. "
                     "The lab charges the half-spread on every change in target weights; it does not charge impact, drift or taxes."}
    save_json("rebalance_frequency_momentum", out)
    return out


def exp_strategy_zero_turnover_split(g, pit, books):
    w = books["strategy_zero_breakout"]
    p = gtm.pnl_from_weights(g, w, "t+1_open")
    ex = p["exec_w"]
    prev = np.vstack([np.zeros((1, ex.shape[1])), ex[:-1]])
    d = np.abs(ex - prev)
    hs = np.nan_to_num(g.half_spread_bps)
    parts = {"entries": (prev == 0) & (ex > 0), "exits": (prev > 0) & (ex == 0), "re_slicing": (prev > 0) & (ex > 0)}
    out = {"note": "engine accounting: traded = |new weight - previous weight|; Strategy Zero row: full universe incl. delisted stocks (see E5.2)"}
    total_turn = float(d[START:].sum(axis=1).mean() * TRADING_DAYS)
    total_cost = float(((d * hs).sum(axis=1) / 1e4)[START:].mean() * TRADING_DAYS * 100)
    out["total_turnover_x"] = round(total_turn, 1)
    out["total_cost_drag_pct"] = round(total_cost, 2)
    for k, mask in parts.items():
        turn = float((d * mask)[START:].sum(axis=1).mean() * TRADING_DAYS)
        cost = float((((d * mask) * hs).sum(axis=1) / 1e4)[START:].mean() * TRADING_DAYS * 100)
        out[k] = {"turnover_x": round(turn, 1), "share_of_turnover_pct": round(100 * turn / total_turn, 1),
                  "cost_drag_pct": round(cost, 2)}
    n_active = (ex > 0).sum(axis=1)[START:]
    out["names_held_per_day"] = {"mean": round(float(n_active.mean()), 1), "min": int(n_active.min()), "max": int(n_active.max())}
    save_json("strategy_zero_turnover_split", out)
    return out


def exp_hk_overlay(g, pit, books):
    # R6 section 1.6 [V], per side, as a share of consideration (bps = % x 100)
    levies = {"stamp_duty_0.1pct": 10.0, "hkex_trading_fee_0.00565pct": 0.565, "sfc_levy_0.0027pct": 0.27,
              "afrc_levy_0.00015pct": 0.015, "ccass_settlement_fee_0.0042pct": 0.42}
    per_side = round(sum(levies.values()), 3)
    mom = books["momentum_120_5_weekly"]
    elig, sig = books["_mom_elig"], books["_mom_signal"]
    variants = {"strategy_zero_breakout": books["strategy_zero_breakout"], "momentum_weekly": mom,
                "momentum_every_21_days": S.decile_long_short(sig, elig, 0.1, 21), "reversal_5d_daily": books["reversal_5d_daily"]}
    rows = {}
    for name, w in variants.items():
        base, p = sharpe_net(g, w)
        hk, ph = sharpe_net(g, w, commission_bps=per_side)
        turn = float(p["turnover"][START:].mean() * TRADING_DAYS)
        rows[name] = {"turnover_x": round(turn, 1), "lab_spread_drag_pct": round(float(p["cost"][START:].mean() * TRADING_DAYS * 100), 2),
                      "extra_hk_levies_drag_pct": round(float((ph["cost"] - p["cost"])[START:].mean() * TRADING_DAYS * 100), 2),
                      "net_sharpe_lab_spreads_only": base["sharpe"], "net_sharpe_with_hk_levies": hk["sharpe"],
                      "net_cagr_pct_lab_spreads_only": base["cagr_pct"], "net_cagr_pct_with_hk_levies": hk["cagr_pct"]}
    out = {"WHAT_IF": "same simulated trades, plus Hong Kong per-side levies on every unit traded. The lab's spreads are NOT Hong Kong spreads; broker commission is excluded.",
           "levies_bps_per_side": levies, "total_bps_per_side": per_side,
           "source": "research/quant/R6_market_structure_venues.md section 1.6 (tagged [V])",
           "etf_note": "R6 1.6: listed ETFs are exempt from Hong Kong stamp duty (waiver since 13 Feb 2015); this overlay applies to ordinary stocks.",
           "rows": rows}
    save_json("hk_toll_overlay", out)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    books = build_books(g, pit)
    print(f"market generated in {time.time() - t0:.1f}s")

    sp = exp_spread_buckets(g, pit)
    print("\nE3.2 spread by cap bucket (point-in-time, Y01-Y12):")
    print(pd.DataFrame(sp["buckets"]).to_string(index=False))
    print(f"  mean half-spread over all stock-days {sp['mean_half_spread_bps_all_stock_days']} bps, median {sp['median_half_spread_bps_all_stock_days']} bps")
    print("  momentum weekly, all names vs cap>=$2bn:", sp["momentum_weekly_large_cap_filter"])

    adv, rows = exp_adv_distribution(g, pit)
    print("\nE3.4 ADV ($m) quantiles:", adv["adv_musd_quantiles"], "p99/p1 =", adv["adv_p99_over_p1"], "median stock daily vol %:", adv["median_stock_daily_vol_pct"])
    print("  sqrt-law overlay:", json.dumps(adv["sqrt_law_overlay"]["orders"]))
    print(pd.DataFrame(rows).to_string(index=False))

    leak = exp_adv_screen_leak(g, pit)
    print("\nE3.4 full-sample (lifetime) ADV screen vs trailing-60d screen, gross:")
    print(pd.DataFrame(leak["per_seed"]).to_string(index=False))
    print("  truncation test:", leak["truncation_test"])

    ov = exp_overnight_intraday(g, pit, books)
    print("\nE3.5 overnight vs intraday:", json.dumps(ov, indent=1))
    t1 = exp_t1_close_vs_open(g, pit, books)
    print("\nE3.5 T+1 close vs open:", json.dumps(t1, indent=1))

    ct = exp_cost_table_check(g, pit, books)
    print("\nE3.6 cost table reproduces cost_sensitivity.json:", ct["reproduces_cost_sensitivity_json"], ct["cost_to_gross_return_ratio_at_1x"])
    rf = exp_rebalance_frequency(g, pit, books)
    print("\nE3.6 momentum rebalance-frequency sweep:")
    print(pd.DataFrame(rf["rows"]).to_string(index=False))
    sz = exp_strategy_zero_turnover_split(g, pit, books)
    print("\nE3.6 Strategy Zero turnover split:", json.dumps(sz, indent=1))
    hk = exp_hk_overlay(g, pit, books)
    print("\nE3.6 HK what-if overlay:", json.dumps(hk, indent=1))
    print(f"\ndone in {time.time() - t0:.1f}s; outputs in {OUT}")


if __name__ == "__main__":
    main()
