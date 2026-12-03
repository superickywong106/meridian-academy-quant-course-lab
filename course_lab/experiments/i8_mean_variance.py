"""I8.1 experiment: mean-variance, and why the naive optimiser fails live.

Run (numpy + pandas + scipy + scikit-learn; about 60 seconds, deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn \
        python course_lab/experiments/i8_mean_variance.py

Four parts. The first two are SIMULATED ASSETS (not the Ground-Truth Market): small worlds where the TRUE mean and covariance are known, so the gap between
what an optimiser reports and what it delivers can be measured exactly. The research file R3 section 6.4 has a derived version of both tables; this is our own
implementation, own seed, own numbers. Part C runs the same experiment on the course's own market, where nothing is planted between sectors.

  A  The promise. N = 30 independent assets, every one with TRUE annual Sharpe 0.3 (mean 6%, volatility 20%), so equal weight is the best possible portfolio by
     construction. Estimate the mean and covariance from T monthly observations (T = 60 and 120), 2,000 trials, and hold the mean-variance weights
     w ~ inverse(S) @ mu. Report what the optimiser says (in-sample Sharpe), what the weights truly deliver (true Sharpe), and what equal weight delivers.
     Rows: raw means; means shrunk half way and all the way to the cross-sectional average; half-shrunk means with a Ledoit-Wolf covariance.
  B  The covariance alone. One-factor world (betas 0.6-1.4, market volatility 16%, specific volatility 10-25%). Minimum-variance weights from the estimated
     covariance versus from the true covariance: realised-over-predicted volatility, the volatility penalty against the true minimum, leverage and the largest short.
     N = 30 and N = 100, T = 60 to 500 observations (N = 100 with T = 60 is not computable: fewer observations than assets).
  C  The Ground-Truth Market. Ten sector baskets (equal weight, point-in-time), nothing planted between sectors. Each month (every 21 days) re-estimate on the
     trailing 252 days and hold the weights, trading at the next open (the T+1 rule, overnight and intraday returns kept apart), charging the basket's own average
     half-spread on every weight traded. EVERY method is scaled to a 10% PREDICTED annual volatility (its own estimated covariance), so exposures are leverage
     and the realised volatility shows how much risk the method did not see. Methods: 1/N; raw mean-variance (shorts allowed, net 100%); the same with means shrunk 50% and 100%; Ledoit-Wolf covariance
     with means shrunk 50%; long-only maximum Sharpe.
  D  The one-shot fit an AI assistant writes: fit on all twelve years and score on the same twelve years, versus fit on Y01-Y06 and score on Y07-Y12.

Outputs (course_lab/outputs/L2/i8/)
  mv_toy.csv                     Part A: reported, delivered and equal-weight Sharpe, weight structure, per (T, recipe)
  mv_toy_weights_one_trial.csv   Part A: the 30 weights of the raw optimiser in trial 0 (T = 60), beside equal weight
  mv_cov_error.csv               Part B: realised / predicted volatility and leverage per (N, T)
  mv_cov_weights_one_trial.csv   Part B: 30 minimum-variance weights, estimated versus true, N = 30, T = 60, trial 0
  mv_sector_walkforward.csv      Part C: one row per method: reported, delivered gross and net Sharpe, turnover, leverage, largest long / short
  mv_sector_weights_month.csv    Part C: the raw optimiser's weights in three months (one calm month, one in the Y05 crash, the last month) beside 1/N
  mv_sector_curves_monthly.csv   Part C: growth of $1 by method at each month end (net)
  mv_oneshot.json                Part D: the in-sample and out-of-sample Sharpe of the one-shot fit
  trials_i8_1.jsonl              the recipes tried in this lesson, fixed-clock registry (Part C and D)
Simulated data. Nothing here is a real-world number.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i8_common as C  # noqa: E402
from i8_common import START  # noqa: E402

import gtm  # noqa: E402

SEED_A, SEED_B = 8101, 8102
N_SECT, WINDOW, REBAL = 10, 252, 21
TARGET_VOL = 0.10


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def part_a(N=30, trials=2000, sr=0.3, vol=0.20):
    rng = np.random.default_rng(SEED_A)
    mu_true = np.full(N, sr * vol)
    Sigma = np.eye(N) * vol ** 2
    ew = np.ones(N) / N
    ew_true = (ew @ mu_true) / np.sqrt(ew @ Sigma @ ew)
    recipes = [("raw means", 0.0, False), ("means shrunk 50%", 0.5, False), ("means shrunk 100%", 1.0, False), ("means shrunk 50% + Ledoit-Wolf covariance", 0.5, True)]
    rows, first = [], None
    for T in (60, 120):
        acc = {r[0]: {"rep": [], "true": [], "maxlong": [], "maxshort": [], "gross": []} for r in recipes}
        for k in range(trials):
            X = mu_true / 12 + vol / np.sqrt(12) * rng.standard_normal((T, N))
            mu_hat = X.mean(0) * 12
            S = np.cov(X, rowvar=False) * 12
            S_lw = C.cov_lw(X) * 12
            for name, shr, lw in recipes:
                cov = S_lw if lw else S
                mu_s = (1 - shr) * mu_hat + shr * mu_hat.mean()
                w = np.linalg.solve(cov, mu_s)
                rep = (w @ mu_hat) / np.sqrt(w @ S @ w)                            # what the optimiser reports: in-sample, under its own estimates
                true = (w @ mu_true) / np.sqrt(w @ Sigma @ w)                      # what the weights truly deliver
                a = acc[name]
                if np.isfinite(true):
                    pass
                wn = w / w.sum() if abs(w.sum()) > 1e-12 else w                    # the same weights scaled to net 100%
                a["rep"].append(rep)
                a["true"].append(true)
                a["maxlong"].append(wn.max())
                a["maxshort"].append(wn.min())
                a["gross"].append(np.abs(wn).sum())
                if T == 60 and k == 0 and name == "raw means":
                    first = pd.DataFrame({"asset": np.arange(1, N + 1), "optimiser_weight": wn, "equal_weight": ew})
        for name, shr, lw in recipes:
            a = acc[name]
            rows.append({"T_months": T, "recipe": name, "reported_sharpe": np.mean(a["rep"]), "delivered_sharpe": np.mean(a["true"]), "equal_weight_sharpe": ew_true,
                         "share_of_trials_beating_equal_weight_pct": 100 * float(np.mean(np.array(a["true"]) > ew_true)), "largest_long_pct": 100 * np.mean(a["maxlong"]),
                         "largest_short_pct": 100 * np.mean(a["maxshort"]), "gross_exposure_x": np.mean(a["gross"])})
    return pd.DataFrame(rows), first


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def part_b():
    rng = np.random.default_rng(SEED_B)
    rows, first = [], None
    for N, trials in ((30, 400), (100, 200)):
        beta = rng.uniform(0.6, 1.4, N)
        spec = rng.uniform(0.10, 0.25, N)
        Sigma = np.outer(beta, beta) * 0.16 ** 2 + np.diag(spec ** 2)
        L = np.linalg.cholesky(Sigma)
        ones = np.ones(N)
        wt = np.linalg.solve(Sigma, ones)
        wt /= wt.sum()
        vol_true_min = float(np.sqrt(wt @ Sigma @ wt))
        for T in (60, 120, 250, 500):
            ratios, pen, gross, short, werr = [], [], [], [], []
            for k in range(trials):
                if T <= N:
                    X = (L @ rng.standard_normal((N, T))).T
                    ratios.append(np.nan)
                    continue
                X = (L @ rng.standard_normal((N, T))).T
                S = np.cov(X, rowvar=False)
                w = np.linalg.solve(S, ones)
                w /= w.sum()
                pred, real = np.sqrt(w @ S @ w), np.sqrt(w @ Sigma @ w)
                ratios.append(real / pred)
                pen.append(real / vol_true_min)
                gross.append(np.abs(w).sum())
                short.append(w.min())
                werr.append(np.abs(w - wt).sum())
                if N == 30 and T == 60 and k == 0:
                    first = pd.DataFrame({"asset": np.arange(1, N + 1), "true_covariance_weight": wt, "estimated_covariance_weight": w})
            ok = T > N
            rows.append({"N_assets": N, "T_obs": T, "N_over_T": N / T, "realised_over_predicted_vol": float(np.nanmean(ratios)) if ok else np.nan,
                         "vol_penalty_vs_true_minimum": float(np.mean(pen)) if ok else np.nan, "gross_exposure_x_estimated": float(np.mean(gross)) if ok else np.nan,
                         "gross_exposure_x_true": float(np.abs(wt).sum()), "largest_short_pct_estimated": 100 * float(np.mean(short)) if ok else np.nan,
                         "largest_short_pct_true": 100 * float(wt.min()), "weight_error_sum_abs": float(np.mean(werr)) if ok else np.nan})
    return pd.DataFrame(rows), first


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------
def sector_baskets(g):
    """Equal-weight point-in-time sector baskets: overnight and intraday returns, and each basket's average half-spread (bps)."""
    pit = (g.sid >= 0) & (g.age >= 1)
    on, idr, hs = np.zeros((g.r.shape[0], N_SECT)), np.zeros((g.r.shape[0], N_SECT)), np.zeros((g.r.shape[0], N_SECT))
    for s in range(N_SECT):
        m = pit & (g.sector == s)
        n = np.maximum(m.sum(axis=1), 1)
        on[:, s] = np.where(m, np.nan_to_num(g.r_on), 0.0).sum(axis=1) / n
        idr[:, s] = np.where(m, np.nan_to_num(g.r_id), 0.0).sum(axis=1) / n
        hs[:, s] = np.where(m, np.nan_to_num(g.half_spread_bps), 0.0).sum(axis=1) / n
    return on, idr, hs


def run_weights(Won, Wid, W, hs):
    """T+1 open accounting for basket weights decided at the close: W[t] is the target decided at close t; it trades at the open of t+1."""
    T = W.shape[0]
    ex = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])                       # book after the open trade of day t
    prev = np.vstack([np.zeros((1, W.shape[1])), ex[:-1]])                    # book held overnight into day t
    gross = (prev * Won).sum(axis=1) + (ex * Wid).sum(axis=1)
    cost = (np.abs(ex - prev) * hs).sum(axis=1) / 1e4
    return gross, gross - cost, np.abs(ex - prev).sum(axis=1)


def part_c(reg):
    g = gtm.generate()
    on, idr, hs = sector_baskets(g)
    close = (1 + on) * (1 + idr) - 1
    T = close.shape[0]
    methods = {"1/N": None, "raw mean-variance": 0.0, "means shrunk 50%": 0.5, "means shrunk 100% (minimum variance)": 1.0, "Ledoit-Wolf + means shrunk 50%": "lw50", "long-only maximum Sharpe": "lo"}
    W = {m: np.zeros((T, N_SECT)) for m in methods}
    rep = {m: [] for m in methods}
    reb_days = list(range(START - 1, T, REBAL))
    cur = {m: np.zeros(N_SECT) for m in methods}
    for t in reb_days:
        R = close[t - WINDOW + 1:t + 1]
        mu, S = R.mean(0), np.cov(R, rowvar=False)
        for m, spec in methods.items():
            if spec is None:
                w = np.ones(N_SECT) / N_SECT
            elif spec == "lw50":
                w = C.w_mv(mu, C.cov_lw(R), 0.5)
            elif spec == "lo":
                w = C.w_maxsharpe_longonly(mu * 252, S * 252)
            else:
                w = C.w_mv(mu, S, spec)
            rep[m].append(float((w @ mu) / np.sqrt(w @ S @ w) * np.sqrt(252)))        # what the method reports: Sharpe under its own estimates
            cur[m] = w * (TARGET_VOL / (np.sqrt(w @ S @ w) * np.sqrt(252)))             # every method runs at the same PREDICTED volatility
        for m in methods:
            W[m][t:t + REBAL] = cur[m]
    rows, curves, series = [], {}, {}
    for m in methods:
        gross, net, traded = run_weights(on, idr, W[m], hs)
        series[m] = net[START:]
        gr, ne = gross[START:], net[START:]
        wm = W[m][START - 1:T - 1:REBAL]
        wn = np.array([w for w in wm if np.abs(w).sum() > 0])
        rows.append({"method": m, "reported_in_sample_sharpe": float(np.mean(rep[m])), "delivered_gross_sharpe": C.sharpe(gr), "delivered_net_sharpe": C.sharpe(ne),
                     "turnover_x_per_year": float(traded[START:].mean() * 252), "avg_gross_exposure_x": float(np.abs(wn).sum(axis=1).mean()),
                     "largest_long_pct_avg": 100 * float(wn.max(axis=1).mean()), "largest_short_pct_avg": 100 * float(wn.min(axis=1).mean()),
                     "largest_single_weight_pct_ever": 100 * float(np.abs(wn).max()), "max_dd_pct": C.tear(ne)["max_dd_pct"], "vol_pct": C.tear(ne)["vol_pct"]})
        curves[m] = ne
        C.log_trial(reg, "I8.1", f"sector_baskets__{m}", C.sharpe(ne), tape="GTM seed 3, ten sector baskets", window=WINDOW, rebalance_days=REBAL)
    res = pd.DataFrame(rows)
    # three months of raw optimiser weights beside 1/N
    pick = {"a calm month (Y03)": START - 1 + 21 * 24, "the Y05 crash month": START - 1 + 21 * 50, "the last month": reb_days[-1]}
    wm_rows = []
    for label, t in pick.items():
        t = min(reb_days, key=lambda d: abs(d - t))
        for s in range(N_SECT):
            wm_rows.append({"month": label, "rebalance_day": t, "sector": s + 1, "raw_optimiser_weight": W["raw mean-variance"][t, s], "equal_weight": 0.1})
    sector_beta = [float(np.cov(close[START:, s], g.mkt[START:])[0, 1] / g.mkt[START:].var()) for s in range(N_SECT)]
    return res, pd.DataFrame(wm_rows), C.monthly_growth(curves), series, sector_beta, close


# ---------------------------------------------------------------------------
# Part D
# ---------------------------------------------------------------------------
def part_d(close, reg):
    X = close[START:]
    mu, S = X.mean(0), np.cov(X, rowvar=False)
    w = C.w_mv(mu, S, 0.0)
    ins = float((w @ mu) / np.sqrt(w @ S @ w) * np.sqrt(252))
    w = w * (TARGET_VOL / (np.sqrt(w @ S @ w) * np.sqrt(252)))                 # scaled to 10% predicted volatility
    realised_ins = C.sharpe(X @ w)
    half = len(X) // 2
    mu1, S1 = X[:half].mean(0), np.cov(X[:half], rowvar=False)
    w1 = C.w_mv(mu1, S1, 0.0)
    w1 = w1 * (TARGET_VOL / (np.sqrt(w1 @ S1 @ w1) * np.sqrt(252)))
    in1 = C.sharpe(X[:half] @ w1)
    out2 = C.sharpe(X[half:] @ w1)
    ew = np.ones(N_SECT) / N_SECT
    out = {"one_shot_full_sample": {"reported_in_sample_sharpe": ins, "weights_gross_exposure_x": float(np.abs(w).sum()), "largest_long_pct": 100 * float(w.max()),
                                     "largest_short_pct": 100 * float(w.min()), "sharpe_of_those_weights_on_the_same_12_years": realised_ins, "equal_weight_sharpe_same_12_years": C.sharpe(X @ ew)},
           "fit_first_6_years_score_last_6": {"in_sample_sharpe_y01_y06": in1, "out_of_sample_sharpe_y07_y12": out2, "equal_weight_y07_y12": C.sharpe(X[half:] @ ew),
                                              "gross_exposure_x": float(np.abs(w1).sum())},
           "note": "close-to-close basket returns, no costs: this is the quick script an assistant writes, not the T+1 walk-forward of Part C"}
    C.log_trial(reg, "I8.1", "one_shot_full_sample_mv", realised_ins, tape="GTM seed 3, ten sector baskets", scored_on_fit_data=True)
    C.log_trial(reg, "I8.1", "fit_y01_y06_score_y07_y12_mv", out2, tape="GTM seed 3, ten sector baskets", scored_on_fit_data=False)
    return out


def main():
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_1")
    a, first_a = part_a()
    C.save_csv("mv_toy", a, float_format="%.4f")
    C.save_csv("mv_toy_weights_one_trial", first_a, float_format="%.5f")
    b, first_b = part_b()
    C.save_csv("mv_cov_error", b, float_format="%.4f")
    C.save_csv("mv_cov_weights_one_trial", first_b, float_format="%.5f")
    c, wmonths, curves, series, sector_beta, close = part_c(reg)
    C.save_csv("mv_sector_walkforward", c, float_format="%.4f")
    C.save_csv("mv_sector_weights_month", wmonths, float_format="%.5f")
    C.save_csv("mv_sector_curves_monthly", curves, index=True, float_format="%.4f")
    d = part_d(close, reg)
    C.save_json("mv_oneshot", d)
    ok, msg = reg.verify()
    assert ok, msg
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("A\n", a.round(2).to_string(index=False))
    print("B\n", b.round(2).to_string(index=False))
    print("C\n", c.round(2).to_string(index=False))
    print("sector betas to the market (daily):", np.round(sector_beta, 2), "range", round(max(sector_beta) - min(sector_beta), 3))
    print("D", {k: ({kk: round(vv, 2) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in d.items()})
    print("registry:", msg, reg.anchor())


if __name__ == "__main__":
    main()
