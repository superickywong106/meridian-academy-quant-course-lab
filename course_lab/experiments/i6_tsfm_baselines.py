"""I6.5: time-series foundation models for returns. No model is downloaded or run here (the network is blocked, and the point is the benchmark).
This file builds the BASELINES a zero-shot forecaster has to beat, and the CEILING nothing can beat, on the Ground-Truth Market.

Run (numpy + pandas only; about 40 seconds, deterministic):
    python3 course_lab/experiments/i6_tsfm_baselines.py

The target is tomorrow's close-to-close return. Everything a forecaster may use is the series' OWN past (that is what "zero-shot, univariate" means).
  zero           forecast 0
  hist_mean      the expanding mean of the stock's own returns up to today
  last_value     today's return
  ar1            a pooled AR(1): forecast = phi x today's return, phi re-estimated every day on all (stock, day) pairs whose outcome is already known
  rev5           forecast = c x (sum of the last 5 returns), c estimated the same way (a hand-built baseline that knows the SHAPE of the planted reversal)
  mom125         forecast = c x (sum of returns from t-125 to t-5), c estimated the same way (the shape of the planted momentum)
  oracle         the planted signals themselves, scaled by trailing volatility: the ceiling. g.true_mom and g.true_rev exist only in the simulator.
Metrics
  R2 vs zero       1 - SSE(model) / SSE(zero). Positive = beats "tomorrow = 0".
  R2 vs hist mean  1 - SSE(model) / SSE(hist_mean). Positive = beats the historical mean (the usual Campbell-Thompson benchmark).
  net Sharpe       the forecast ranked across stocks each day; long the top decile, short the bottom decile (daily rebalance), T+1 open, 1x costs. "zero" never trades.
                   net_sharpe_weekly is the same ranking rebalanced every 5 days.
Pooled over all stock-days from Y01 on (rows 252 to T-2), stocks with at least 255 days of history, delisting-jump days (|return| > 25%) excluded from the
scoring (they are not forecastable and dominate every sum of squares; the count is reported). Also reported: the same table for the market factor alone.

OUTPUTS (course_lab/outputs/L2/i6/)
  tsfm_baselines.csv       the stock panel: R2 vs zero, R2 vs hist mean (with the by-year spread), gross and net Sharpe, turnover
  tsfm_market.csv          the market factor: the same R2 columns for zero / hist_mean / last_value / ar1
  tsfm_by_year.csv         R2 vs zero by calendar year for each model (how noisy is R2 itself?)
  tsfm_summary.json        the headline numbers, sample sizes and the oracle ceiling
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i6_common as C  # noqa: E402

warnings.filterwarnings("ignore")
MIN_AGE = 255
JUMP = 0.25


def rolling_sum(x: np.ndarray, d: int) -> np.ndarray:
    c = np.cumsum(x, axis=0)
    out = c.copy()
    out[d:] = c[d:] - c[:-d]
    return out


def delay(x: np.ndarray, d: int) -> np.ndarray:
    out = np.zeros_like(x)
    out[d:] = x[:-d]
    return out


def expanding_coef(x: np.ndarray, y_next: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """phi_t = sum_{s<t} sum_i x[s,i] y[s+1,i] / sum_{s<t} sum_i x[s,i]^2, using only pairs whose outcome is already known at t. Returns a (T,) vector."""
    num = np.where(valid, x * y_next, 0.0).sum(1)
    den = np.where(valid, x * x, 0.0).sum(1)
    cn, cd = np.cumsum(num), np.cumsum(den)
    phi = np.zeros(len(num))
    phi[1:] = cn[:-1] / np.maximum(cd[:-1], 1e-18)
    return phi


def main():
    t0 = time.time()
    C.ensure_out()
    g, pit = C.setup()
    T, N = g.r.shape
    r = np.nan_to_num(g.r)
    y = np.zeros((T, N))
    y[:-1] = r[1:]                                           # tomorrow's return
    alive_next = np.zeros((T, N), dtype=bool)
    alive_next[:-1] = pit[1:] & (g.sid[1:] == g.sid[:-1])
    jump = np.abs(y) > JUMP
    elig = pit & (g.age >= MIN_AGE) & alive_next
    score_mask = elig & ~jump
    rows = np.arange(C.START, T - 1)
    row_mask = np.zeros(T, dtype=bool)
    row_mask[rows] = True
    S = score_mask & row_mask[:, None]

    # ---------- forecasts ----------
    cnt = np.cumsum(np.where(pit, 1, 0), axis=0)
    # own-history expanding mean within the current spell: use age to reset (age counts days since IPO)
    cs = np.cumsum(r, axis=0)
    base = pd.DataFrame(np.where(g.age == 0, cs, np.nan)).ffill().to_numpy()
    spell_sum = cs - base
    hist_mean = spell_sum / np.maximum(g.age, 1)
    last_value = r.copy()
    x5 = rolling_sum(r, 5)
    x_mom = delay(rolling_sum(r, 120), 5)
    # coefficients (point-in-time) from pairs with a known outcome and a clean target
    pair_ok = elig & ~jump
    phi_ar = expanding_coef(r, y, pair_ok)
    c_rev = expanding_coef(x5, y, pair_ok)
    c_mom = expanding_coef(x_mom, y, pair_ok)
    vol = np.sqrt(np.maximum(rolling_sum(r * r, 120) / 120, 1e-12))
    oracle = vol * (C.gtm.GTMConfig.k_mom * g.true_mom - C.gtm.GTMConfig.k_rev * g.true_rev)
    forecasts = {"zero": np.zeros((T, N)), "hist_mean": hist_mean, "last_value": last_value, "ar1": phi_ar[:, None] * r,
                 "rev5": c_rev[:, None] * x5, "mom125": c_mom[:, None] * x_mom, "oracle": oracle}

    # ---------- R2, pooled and by year ----------
    yy = y[S]
    sse0 = float((yy ** 2).sum())
    sse_hm = float(((yy - hist_mean[S]) ** 2).sum())
    n_obs = int(S.sum())
    dropped_jumps = int((elig & jump & row_mask[:, None]).sum())
    year_of_row = (np.arange(T) - C.START) // 252
    results, by_year = [], {}
    for name, F in forecasts.items():
        sse = float(((yy - F[S]) ** 2).sum())
        ys = []
        for yr in range(12):
            m = S & (year_of_row == yr)[:, None]
            s0 = float((y[m] ** 2).sum())
            ys.append(1 - float(((y[m] - F[m]) ** 2).sum()) / s0)
        by_year[name] = ys
        results.append({"model": name, "r2_vs_zero_pct": 100 * (1 - sse / sse0), "r2_vs_hist_mean_pct": 100 * (1 - sse / sse_hm),
                        "r2_vs_zero_by_year_min_pct": 100 * min(ys), "r2_vs_zero_by_year_max_pct": 100 * max(ys), "r2_vs_zero_by_year_sd_pct": 100 * float(np.std(ys, ddof=1))})
    # ---------- the costed strategy test ----------
    for res in results:
        name = res["model"]
        if name == "zero":
            res.update({"gross_sharpe": 0.0, "net_sharpe": 0.0, "turnover_x_per_year": 0.0, "net_sharpe_weekly": 0.0})
            continue
        F = np.where(elig, forecasts[name], np.nan)
        w = C.S.decile_long_short(F, elig, 0.1, 1)
        p = C.gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0)
        res.update({"gross_sharpe": C.sharpe(p["gross"], C.START), "net_sharpe": C.sharpe(p["net"], C.START), "turnover_x_per_year": float(p["turnover"][C.START:].mean() * 252)})
        ww = C.S.decile_long_short(F, elig, 0.1, 5)                       # the same ranking, rebalanced weekly
        res["net_sharpe_weekly"] = C.sharpe(C.gtm.pnl_from_weights(g, ww, "t+1_open", cost_mult=1.0)["net"], C.START)
    tab = pd.DataFrame(results).round(4)
    C.save_csv("tsfm_baselines.csv", tab, float_format="%.5f")
    C.save_csv("tsfm_by_year.csv", pd.DataFrame({"year": [f"Y{i + 1:02d}" for i in range(12)], **{k: [round(100 * v, 5) for v in vs] for k, vs in by_year.items()}}), float_format="%.5f")

    # ---------- the market factor alone ----------
    m = g.mkt
    ym = m[1:]
    xm = m[:-1]
    t_idx = np.arange(C.START, T - 1)                       # forecast made at close t for day t+1
    hm = np.cumsum(m) / np.arange(1, T + 1)
    num = np.cumsum(xm * ym)
    den = np.cumsum(xm * xm)
    phi_m = np.zeros(T - 1)
    phi_m[1:] = num[:-1] / den[:-1]
    fm = {"zero": np.zeros(T - 1), "hist_mean": hm[:-1], "last_value": xm, "ar1": phi_m * xm}
    yv = ym[t_idx]
    mrows = []
    for name, f in fm.items():
        fv = f[t_idx]
        sse = float(((yv - fv) ** 2).sum())
        mrows.append({"model": name, "r2_vs_zero_pct": 100 * (1 - sse / float((yv ** 2).sum())), "r2_vs_hist_mean_pct": 100 * (1 - sse / float(((yv - fm["hist_mean"][t_idx]) ** 2).sum())),
                      "n_days": int(len(yv))})
    mtab = pd.DataFrame(mrows).round(4)
    C.save_csv("tsfm_market.csv", mtab, float_format="%.5f")

    # ---------- how big is 'big'? ----------
    sd_y = float(yy.std())
    ceiling = float(tab.loc[tab.model == "oracle", "r2_vs_zero_pct"].iloc[0])
    out = {"setup": {"label": "baselines on the Ground-Truth Market; NO foundation model is run", "n_stock_days_scored": n_obs, "delisting_jump_days_excluded": dropped_jumps,
                     "rows_from": C.START, "min_age_days": MIN_AGE, "target": "next-day close-to-close return", "stocks_ever_in_panel": int(N), "years": 12},
           "stocks": tab.to_dict(orient="records"), "market": mtab.to_dict(orient="records"),
           "ceiling": {"oracle_r2_vs_zero_pct": ceiling, "sd_of_daily_return_pct": round(100 * sd_y, 2),
                       "reading": "even a forecaster that knows both planted effects explains this share of the variance of tomorrow's return; an R2 far above it is not credible on this market",
                       "r2_of_1_pct_is_x_times_the_ceiling": round(1.0 / ceiling, 0) if ceiling > 0 else None},
           "unit_note": "R2 values are in PERCENT"}
    C.save_json("tsfm_summary.json", out)
    print(f"done in {time.time() - t0:.0f}s")
    pd.set_option("display.width", 250)
    print(tab.to_string()); print(mtab.to_string()); print(out["ceiling"], n_obs, dropped_jumps)


if __name__ == "__main__":
    main()
