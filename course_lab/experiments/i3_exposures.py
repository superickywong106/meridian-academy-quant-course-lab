"""I3.5 experiment: risk-model-lite. Exposures you must not ignore, HAC standard errors, cross-sectional vs time-series z, predicted vs realised risk.

Run (Python 3.12 with statsmodels; about 20 seconds):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with statsmodels \
        python course_lab/experiments/i3_exposures.py

Ground-Truth Market, seed 3, evaluation from index 252. Imports gtm / strategies / quantkit through i3_common.py, read-only. Outputs: course_lab/outputs/L2/i3/ :

  exposure_sheet.csv        holdings-based exposures of four books, averaged over the weekly rebalances: net dollar exposure, beta (sum of weight x trailing
                            126-day beta), largest net sector bet (% of capital), and size / volatility / momentum / reversal exposure (sum of weight x
                            cross-sectional z-score, per unit of capital in each leg). Books: B1 long-only top-decile momentum ('the winner'), B2 naive
                            long-short momentum, B3 sector-neutral long-short momentum (group rank), B4 the time-series-z 'directional' book.
  exposure_regression.csv   the returns-based view: daily gross returns regressed on the market, nine sector excess returns and a size factor, with
                            Newey-West (HAC, 5 lags) standard errors next to the ordinary ones: alpha, its t-stat both ways, beta, R-squared, and the
                            largest sector loading.
  exposure_risk_ratio.csv   predicted versus realised risk for B3 every 21 days: a one-factor-plus-sectors model fitted on the trailing 126 days predicts
                            the book's volatility, the next 63 days realise it. Ratio = realised / predicted.
  exposure.json             headline numbers, the pain-point case, the Trial Counter (N).

Factors are built from the simulator itself and point-in-time: market = g.mkt; sector excess = equal-weight sector return minus the equal-weight all-stock
return (nine sectors, the tenth dropped to avoid exact collinearity); size = equal-weight bottom-third cap minus top-third cap, cap known at the previous close.
Nothing here is a real-world number. The ratio in exposure_risk_ratio.csv is a toy: Qian & Hua's published figure comes from 60 real strategies.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from i3_common import (START, cs_z, decile_book, lag, momentum_signal, rebalance_rows, reversal_signal, run, save_csv, save_json, sector_net, setup,
                       tear, within_sector_rank)

warnings.filterwarnings("ignore")
EVERY = 5
N_BOOKS = 0


def trailing_beta(g, window: int = 126) -> np.ndarray:
    """Per-stock beta to the market from the trailing window ending at t (point-in-time)."""
    R = pd.DataFrame(g.r)
    m = pd.Series(g.mkt)
    beta = R.rolling(window, min_periods=100).cov(m) / m.rolling(window, min_periods=100).var().to_numpy()[:, None]
    return beta.to_numpy()


def factor_returns(g, elig):
    r = np.nan_to_num(g.r)
    ok = elig & np.isfinite(g.r)
    ew = np.where(ok, r, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    secs = {}
    for s in range(9):
        m = ok & (g.sector == s)
        secs[f"sector_{s}"] = np.where(m, r, 0.0).sum(1) / np.maximum(m.sum(1), 1) - ew
    cap_prev = lag(g.cap_bn, 1)
    lo = np.nanpercentile(np.where(ok, cap_prev, np.nan), 33.3, axis=1)[:, None]
    hi = np.nanpercentile(np.where(ok, cap_prev, np.nan), 66.7, axis=1)[:, None]
    small, big = ok & (cap_prev <= lo), ok & (cap_prev >= hi)
    smb = np.where(small, r, 0.0).sum(1) / np.maximum(small.sum(1), 1) - np.where(big, r, 0.0).sum(1) / np.maximum(big.sum(1), 1)
    F = pd.DataFrame({"market": g.mkt, **secs, "size_smb": smb})
    return F


def exposure_row(name, W, g, z, beta, rows):
    sec_net = sector_net(W, g.sector, rows)
    net = np.array([W[t].sum() for t in rows])
    bet = np.array([np.nansum(W[t] * np.nan_to_num(beta[t])) for t in rows])
    out = {"book": name, "net_dollar_exposure_pct": round(100 * float(net.mean()), 1),
           "net_dollar_exposure_min_pct": round(100 * float(net.min()), 1), "net_dollar_exposure_max_pct": round(100 * float(net.max()), 1),
           "beta_min": round(float(bet.min()), 2), "beta_max": round(float(bet.max()), 2),
           "gross_exposure": round(float(np.mean([np.abs(W[t]).sum() for t in rows])), 2),
           "beta": round(float(np.mean([np.nansum(W[t] * np.nan_to_num(beta[t])) for t in rows])), 3),
           "largest_net_sector_bet_pct": round(100 * float(np.abs(sec_net).max(axis=1).mean()), 1)}
    for k, Z in z.items():
        out[f"exposure_{k}"] = round(float(np.mean([np.nansum(W[t] * np.nan_to_num(Z[t])) for t in rows])), 3)
    return out


def regress(name, ret, F):
    X = sm.add_constant(F.iloc[START:].to_numpy())
    y = np.asarray(ret)[START:]
    ols = sm.OLS(y, X).fit()
    hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    cols = ["const"] + list(F.columns)
    sec_idx = [i for i, c in enumerate(cols) if c.startswith("sector_")]
    big = max(sec_idx, key=lambda i: abs(hac.params[i]))
    m1 = sm.OLS(y, sm.add_constant(F.iloc[START:][["market"]].to_numpy())).fit()
    return {"book": name, "alpha_pct_per_year": round(float(hac.params[0] * 252 * 100), 2), "alpha_t_ols": round(float(ols.tvalues[0]), 2),
            "alpha_t_hac": round(float(hac.tvalues[0]), 2), "beta_market": round(float(hac.params[1]), 3), "beta_t_hac": round(float(hac.tvalues[1]), 1),
            "r2_market_only": round(float(m1.rsquared), 3), "r2_full": round(float(ols.rsquared), 3),
            "largest_sector_loading": cols[big], "largest_sector_loading_value": round(float(hac.params[big]), 3), "largest_sector_t_hac": round(float(hac.tvalues[big]), 1),
            "size_loading": round(float(hac.params[cols.index("size_smb")]), 3), "size_t_hac": round(float(hac.tvalues[cols.index("size_smb")]), 1)}


def ts_direction_book(g, elig, score):
    """Time-series z: each stock against ITS OWN history (expanding), long if above, short if below. Equal weight, gross 1."""
    from i3_pit_scaling import Seg, ts_z
    seg = Seg(g)
    z = ts_z(g, seg, score, "expanding")
    W = np.zeros(z.shape)
    last = np.zeros(z.shape[1])
    for t in range(len(z)):
        if t % EVERY == 0:
            m = elig[t] & np.isfinite(z[t])
            n = m.sum()
            last = np.where(m, np.sign(z[t]), 0.0) / max(n, 1)
        else:
            last = np.where(elig[t], last, 0.0)
        W[t] = last
    return W


def main():
    global N_BOOKS
    g, pit = setup()
    mom, elig = momentum_signal(g, pit)
    sec = g.sector
    W_ls = decile_book(mom, elig, EVERY)
    W_long = np.where(W_ls > 0, W_ls, 0.0)                                  # the long leg alone: sums to 1.0, long-only 'winner'
    W_neu = decile_book(within_sector_rank(mom, sec, elig), elig, EVERY)
    W_ts = ts_direction_book(g, elig, mom)
    books = {"B1 long-only top decile (the 'winner')": W_long, "B2 naive long-short momentum": W_ls, "B3 sector-neutral long-short (group rank)": W_neu,
             "B4 time-series-z direction book": W_ts}
    N_BOOKS = len(books)

    beta = trailing_beta(g)
    rev, _ = reversal_signal(g, pit)
    vol60 = pd.DataFrame(g.r).rolling(60).std().to_numpy()
    z = {"size": cs_z(np.where(elig, np.log(g.cap_bn), np.nan), elig), "volatility": cs_z(np.where(elig, vol60, np.nan), elig),
         "momentum": cs_z(mom, elig), "reversal": cs_z(np.where(elig, rev, np.nan), elig)}
    F = factor_returns(g, elig)
    mt = tear(g.mkt)
    market = {"sharpe": mt["sharpe"], "cagr_pct": mt["cagr_pct"]}

    sheet, reg, perf = [], [], []
    for name, W in books.items():
        rows = rebalance_rows(W, EVERY)
        rows = [t for t in rows if t >= START]
        sheet.append(exposure_row(name, W, g, z, beta, rows))
        r = run(g, W)
        reg.append(regress(name, r["p"]["gross"], F))
        perf.append({"book": name, "gross_sharpe": r["gross"]["sharpe"], "gross_cagr_pct": r["gross"]["cagr_pct"], "net_sharpe": r["net"]["sharpe"],
                     "market_sharpe": market["sharpe"], "market_cagr_pct": market["cagr_pct"]})
    sheet_df, reg_df, perf_df = pd.DataFrame(sheet), pd.DataFrame(reg), pd.DataFrame(perf)
    save_csv("exposure_sheet", sheet_df, index=False)
    save_csv("exposure_regression", reg_df.merge(perf_df, on="book"), index=False)

    # ---------- predicted vs realised risk for B3 (every 21 days) ----------
    r3 = run(g, W_neu)["p"]["gross"]
    R = np.nan_to_num(g.r)
    ok_all = np.isfinite(g.r)
    Fm = F.to_numpy()
    rows_ratio = []
    for t in range(START + 126, len(R) - 64, 21):
        lo = t - 125
        Y = R[lo:t + 1]                                                     # 126 x N
        X = np.column_stack([np.ones(126), Fm[lo:t + 1]])
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]                         # (1+F) x N
        resid = Y - X @ coef
        spec = resid.var(axis=0, ddof=X.shape[1])
        B = coef[1:].T                                                      # N x F
        w = W_neu[t]
        if np.abs(w).sum() == 0:
            continue
        exp = B.T @ w                                                       # factor exposures of the book
        cov_f = np.cov(Fm[lo:t + 1], rowvar=False)
        var_pred = exp @ cov_f @ exp + (w ** 2 * spec).sum()
        pred = float(np.sqrt(var_pred) * np.sqrt(252))
        real = float(r3[t + 1:t + 64].std(ddof=1) * np.sqrt(252))
        rows_ratio.append({"day": t, "year_label": f"Y{(t - START) // 252 + 1:02d}", "predicted_vol_pct": round(100 * pred, 2), "realised_vol_pct_next_63d": round(100 * real, 2),
                           "ratio_realised_over_predicted": round(real / pred, 3)})
    ratio_df = pd.DataFrame(rows_ratio)
    save_csv("exposure_risk_ratio", ratio_df, index=False)

    # ---------- the pain-point case and the CS vs TS comparison ----------
    b1, b2, b4 = reg_df.set_index("book").loc[list(books)[0]], reg_df.set_index("book").loc[list(books)[1]], reg_df.set_index("book").loc[list(books)[3]]
    head = {
        "factors": list(F.columns), "hac_lags": 5,
        "exposure_sheet": sheet_df.to_dict("records"), "regressions": reg_df.to_dict("records"), "performance": perf_df.to_dict("records"),
        "pain_point_case": {"book": list(books)[0], "gross_sharpe": perf[0]["gross_sharpe"], "market_sharpe": market["sharpe"], "gross_cagr_pct": perf[0]["gross_cagr_pct"],
                            "market_cagr_pct": market["cagr_pct"], "alpha_pct_per_year_vs_factors": float(b1.alpha_pct_per_year), "alpha_t_ols": float(b1.alpha_t_ols),
                            "alpha_t_hac": float(b1.alpha_t_hac), "beta": float(b1.beta_market), "r2_market_only": float(b1.r2_market_only), "r2_full": float(b1.r2_full)},
        "risk_ratio": {"n_dates": int(len(ratio_df)), "mean": round(float(ratio_df.ratio_realised_over_predicted.mean()), 3), "median": round(float(ratio_df.ratio_realised_over_predicted.median()), 3),
                       "p05": round(float(ratio_df.ratio_realised_over_predicted.quantile(0.05)), 3), "p95": round(float(ratio_df.ratio_realised_over_predicted.quantile(0.95)), 3),
                       "share_above_1": round(float((ratio_df.ratio_realised_over_predicted > 1).mean()), 3),
                       "mean_predicted_vol_pct": round(float(ratio_df.predicted_vol_pct.mean()), 2), "mean_realised_vol_pct": round(float(ratio_df.realised_vol_pct_next_63d.mean()), 2)},
        "trial_counter": {"n_books": N_BOOKS, "note": "four books, one regression each; a diagnostic, no winner picked"},
    }
    save_json("exposure", head)
    pd.set_option("display.width", 250)
    print(sheet_df.to_string())
    print(reg_df.to_string())
    print(perf_df.to_string())
    print(head["risk_ratio"])
    print(ratio_df.head())


if __name__ == "__main__":
    main()
