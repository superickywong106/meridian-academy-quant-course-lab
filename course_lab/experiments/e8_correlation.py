"""E8.2 experiment: how many independent bets are in "three strategies"?

Run (numpy + pandas only, about 10 s):
    python3 course_lab/experiments/e8_correlation.py

Reads gtm / strategies / toolkit.quantkit read-only. Seed 3, evaluation from index 252 (Y01-Y12, 3,024 days).
Writes to course_lab/outputs/L1/e8/ :
  correlation_pca.json          reproduces the 0.98-0.99 / 0.97 / 0.69-0.80 numbers of outputs/L1/correlation_illusion.json
                                (the script asserts they match), then adds: principal-component shares, effective number of
                                bets, the diversification arithmetic, wealth-LEVEL vs RETURN correlation, the 45-day crash
                                window, and how far a rolling 252-day correlation wanders
  rolling_correlation_monthly.csv   rolling 252-day correlation, sampled every 21 days, for three pairs
  trend_three_curves_monthly.csv    growth of $1 (gross) of the three trend-style strategies and the market, month ends

Same basis as correlation_illusion.json: daily GROSS returns, trade at the next open (T+1), point-in-time universe.
  breakout_20_10    buy a new 20-day high, hold 10 days (Strategy Zero's rule)
  ma_cross_50_200   long the stocks whose 50-day average is above their 200-day average
  ts_momentum_60    long the stocks that rose over the last 60 days
  momentum_book     the 120/5 long-short momentum book (gross, same basis), added to show what a real diversifier looks like
  market            the market factor return

Definitions:
  Correlation after removing the market: regress each strategy on the market, keep the residual, correlate the residuals
      (identical to l1_experiments.exp_correlation).
  Effective number of bets (participation ratio of the correlation matrix): N_eff = n^2 / sum(lambda_i^2), where lambda_i
      are the eigenvalues of the n x n correlation matrix. n identical streams give 1; n uncorrelated streams give n.
  Pair-wise form (equal volatility, average pairwise correlation rho): N_eff = n / (1 + (n - 1) * rho)   [MATH]
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [LAB, os.path.join(LAB, "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e8")
START = 252
TREND3 = ["breakout_20_10", "ma_cross_50_200", "ts_momentum_60"]


def n_eff(corr: np.ndarray) -> float:
    lam = np.linalg.eigvalsh(corr)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def pca(corr: np.ndarray) -> dict:
    lam = np.sort(np.linalg.eigvalsh(corr))[::-1]
    return {"eigenvalue_share_pct": [round(float(x), 1) for x in lam / lam.sum() * 100], "effective_bets": round(n_eff(corr), 2)}


def remove_market(df: pd.DataFrame, cols) -> pd.DataFrame:
    m = df["market"].to_numpy()
    out = {}
    for k in cols:
        y = df[k].to_numpy()
        beta = np.cov(y, m)[0, 1] / m.var()
        out[k] = y - beta * m
    return pd.DataFrame(out, index=df.index)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    elig = pit & (g.age >= 130)
    strats = {"breakout_20_10": S.breakout(g, 20, 10, pit), "ma_cross_50_200": S.ma_cross(g, 50, 200, pit),
              "ts_momentum_60": S.ts_momentum(g, 60, pit)}
    pnls = {k: gtm.pnl_from_weights(g, w, "t+1_open") for k, w in strats.items()}
    rets = {k: p["gross"] for k, p in pnls.items()}
    nets = {k: p["net"] for k, p in pnls.items()}
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    w_mom = S.decile_long_short(np.where(elig, skip / past - 1, np.nan), elig, 0.1, 5)
    rets["momentum_book"] = gtm.pnl_from_weights(g, w_mom, "t+1_open")["gross"]
    rets["market"] = g.mkt
    df = pd.DataFrame(rets).iloc[START:].reset_index(drop=True)

    # ---- 1. reproduce correlation_illusion.json (the script fails loudly if it ever drifts) ----
    ref = json.load(open(os.path.join(LAB, "outputs", "L1", "correlation_illusion.json")))
    raw = df[TREND3 + ["market"]].corr().round(2)
    resid_df = remove_market(df, TREND3)
    resid = resid_df.corr().round(2)
    for a in TREND3 + ["market"]:
        for b in TREND3 + ["market"]:
            assert abs(raw.loc[a, b] - ref["raw"][a][b]) < 1e-9, ("raw", a, b)
    for a in TREND3:
        for b in TREND3:
            assert abs(resid.loc[a, b] - ref["after_removing_market_beta"][a][b]) < 1e-9, ("resid", a, b)

    # ---- 2. principal components and effective bets ----
    c3 = df[TREND3].corr().to_numpy()
    c3r = resid_df.corr().to_numpy()
    c4 = df[TREND3 + ["momentum_book"]].corr().to_numpy()
    pairs3 = [c3[0, 1], c3[0, 2], c3[1, 2]]
    rho_bar = float(np.mean(pairs3))
    pairs3r = [c3r[0, 1], c3r[0, 2], c3r[1, 2]]
    # ---- 3. diversification arithmetic ----
    X = df[TREND3]
    avg_vol = float(X.std().mean() * math.sqrt(252))
    ew_vol = float(X.mean(axis=1).std() * math.sqrt(252))
    # ---- 4. levels vs returns ----
    cols5 = TREND3 + ["momentum_book", "market"]
    wealth = (1 + df[cols5]).cumprod()
    lvl, ret = wealth.corr().round(2), df[cols5].corr().round(2)
    # ---- 5. crash window ----
    crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year) - START
    cw = df.iloc[crash0:crash0 + g.cfg.crash_days]
    crash_corr = cw[cols5].corr().round(2)
    # ---- 6. rolling correlation ----
    roll = pd.DataFrame({
        "breakout_vs_ma_cross": df["breakout_20_10"].rolling(252).corr(df["ma_cross_50_200"]),
        "momentum_book_vs_market": df["momentum_book"].rolling(252).corr(df["market"]),
        "ma_cross_vs_market": df["ma_cross_50_200"].rolling(252).corr(df["market"]),
    }).dropna()
    monthly = roll.iloc[::21].copy()
    monthly.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(monthly))]
    monthly.index.name = "month_after_first_252_days"
    monthly.to_csv(os.path.join(OUT, "rolling_correlation_monthly.csv"), float_format="%.4f")
    curves = (1 + df[TREND3 + ["market"]]).cumprod().iloc[np.arange(20, len(df), 21)].reset_index(drop=True)
    curves.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(curves))]
    curves.index.name = "month"
    curves.to_csv(os.path.join(OUT, "trend_three_curves_monthly.csv"), float_format="%.4f")

    out = {
        "basis": "daily GROSS returns, T+1 open, point-in-time universe, Y01-Y12 (3,024 days); momentum_book is the 120/5 long-short book (gross)",
        "reproduces_correlation_illusion_json": True,
        "raw_correlation": json.loads(raw.to_json()),
        "correlation_after_removing_market": json.loads(resid.to_json()),
        "net_tear_sheets_1x_costs": {k: qk.tear_sheet(nets[k], start=START) | {"annual_turnover_x": round(float(pnls[k]["turnover"][START:].mean() * 252), 1)} for k in TREND3},
        "gross_tear_sheets": {k: qk.tear_sheet(df[k].to_numpy()) for k in TREND3 + ["momentum_book", "market"]},
        "betas_to_market": {k: round(float(np.cov(df[k], df["market"])[0, 1] / df["market"].var()), 2) for k in TREND3},
        "pairwise_raw_min_max": [round(float(min(pairs3)), 2), round(float(max(pairs3)), 2)],
        "pairwise_after_removing_market_min_max": [round(float(min(pairs3r)), 2), round(float(max(pairs3r)), 2)],
        "pca_three_trend_raw": pca(c3),
        "pca_three_trend_after_removing_market": pca(c3r),
        "pca_three_trend_plus_momentum_book": pca(c4),
        "momentum_book_correlation_with": {k: round(float(df["momentum_book"].corr(df[k])), 2) for k in TREND3 + ["market"]},
        "formula_effective_bets_from_average_correlation": {"n": 3, "rho_bar": round(rho_bar, 3),
                                                           "n_eff": round(3 / (1 + 2 * rho_bar), 2)},
        "diversification": {"average_single_strategy_vol_pct": round(avg_vol * 100, 2), "equal_weight_book_vol_pct": round(ew_vol * 100, 2),
                            "vol_reduction_pct": round((1 - ew_vol / avg_vol) * 100, 2),
                            "formula_vol_factor": round(math.sqrt((1 + 2 * rho_bar) / 3), 4),
                            "if_uncorrelated_vol_factor": round(1 / math.sqrt(3), 4)},
        "levels_vs_returns": {"corr_of_wealth_levels": json.loads(lvl.to_json()), "corr_of_daily_returns": json.loads(ret.to_json())},
        "crash_window_45_days": {"corr": json.loads(crash_corr.to_json()),
                                 "note": "only 45 observations: noisy; a single synthetic crash"},
        "rolling_252d_correlation_range": {c: [round(float(roll[c].min()), 2), round(float(roll[c].max()), 2)] for c in roll.columns},
    }
    with open(os.path.join(OUT, "correlation_pca.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)

    print("raw\n", raw.to_string(), "\nafter removing market\n", resid.to_string())
    print("pairwise raw", out["pairwise_raw_min_max"], "after removing market", out["pairwise_after_removing_market_min_max"])
    for k in ("pca_three_trend_raw", "pca_three_trend_after_removing_market", "pca_three_trend_plus_momentum_book"):
        print(k, out[k])
    print("momentum_book correlation with", out["momentum_book_correlation_with"])
    print("formula N_eff", out["formula_effective_bets_from_average_correlation"], "diversification", out["diversification"])
    print("levels\n", lvl.to_string(), "\nreturns\n", ret.to_string())
    print("crash window corr\n", crash_corr.to_string())
    print("rolling 252d range", out["rolling_252d_correlation_range"])
    print("betas", out["betas_to_market"])
    print("net (1x costs):", {k: (v["sharpe"], v["annual_turnover_x"]) for k, v in out["net_tear_sheets_1x_costs"].items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
