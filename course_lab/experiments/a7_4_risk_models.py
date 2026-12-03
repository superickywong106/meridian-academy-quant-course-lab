"""A7.4 Risk models and factor-neutral books that still blow up: predicted vs realised risk, optimiser error, and a no-news crowd shock.

Run (about 1 minute, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_4_risk_models.py

NO VENDOR MODEL IS REPRODUCED HERE. Barra and Axioma methodology is UNVERIFIED in R3 (6.2, 6.3): everything below is a minimal factor model of our own
(market + own-sector loadings, trailing 252 days, specific variance on the diagonal), which shows the CONCEPT: exposures plus specific risk.

Part A  [R3 6.4 A, reproduced with our own code and seeds] minimum-variance weights built on a sample covariance matrix: realised vol / predicted vol, true
        world = one-factor (betas U(0.6, 1.4), market vol 16%, specific vol U(10%, 25%)). N in {30, 100}, T in {60, 120, 250, 500}; 400 / 200 trials.
Part B  [R3 6.4 B, reproduced] mean-variance with noisy means: 30 independent assets with true Sharpe 0.3 each; estimated from T monthly observations,
        mean shrinkage 0 / 0.5 / 1.0; reported (in-sample) Sharpe vs the TRUE Sharpe of what the optimiser holds vs equal weight. 2,000 trials.
Part C  the risk log on the Ground-Truth Market: every 21 days, predicted daily vol of two books from the minimal factor model vs the vol realised over the
        next 21 days, plus a bias statistic (std of pnl / predicted vol over the trailing 12 months). Books: the live candidate (desk BufferedDecile 21 / buffer
        1.0, close-to-close, held weights) and the same book made SECTOR-NEUTRAL (net weight in every sector set to zero) and re-scaled to gross 2.0.
Part D  the no-news crowd shock (SIMULATED EXTENSION, ILLUSTRATIVE): other funds hold the same names and sell. Displacement against every held name =
        Y x sigma_i x sqrt(q), q = the crowd's selling as a fraction of ADV (the square-root law of A7.2; Y = 0.5). Loss = sum |w_i| x displacement_i.
        Compared with the factor model's predicted 1-day vol and 99% 1-day VaR (2.33 x vol) for the sector-neutral book: the factors are all neutral, the loss is not.

Outputs (course_lab/outputs/L3/a7/): rm_minvar.csv rm_meanvar.csv rm_risk_log.csv rm_risk_summary.csv rm_crowd_shock.csv rm_summary.json
Dollars are SYNTHETIC. Simulated data. Not investment advice.
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403
import gtm  # noqa: E402
from i7_common import momentum_scores, setup, trailing_vol  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402
from a5_common import _Ctx  # noqa: E402

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------------ Part A / B
def true_world(rng, n):
    beta = rng.uniform(0.6, 1.4, n)
    spec = rng.uniform(0.10, 0.25, n)
    mkt = 0.16
    return np.outer(beta, beta) * mkt**2 + np.diag(spec**2)


def minvar_w(S):
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def part_a():
    rng = np.random.default_rng(1020)
    rows = []
    for n, ts, trials in ((30, (60, 120, 250, 500), 400), (100, (120, 250, 500), 200)):
        C = true_world(rng, n)
        L = np.linalg.cholesky(C)
        for T in ts:
            ratios = []
            for _ in range(trials):
                x = (rng.standard_normal((T, n)) @ L.T) / np.sqrt(252)
                S = np.cov(x.T) * 252
                w = minvar_w(S)
                ratios.append(np.sqrt(w @ C @ w) / np.sqrt(w @ S @ w))
            rows.append({"assets": n, "observations": T, "n_over_t": n / T, "realised_over_predicted_vol": float(np.mean(ratios))})
        # note: N=100, T=60 is not computable (singular); not run
    return pd.DataFrame(rows)


def part_b():
    rng = np.random.default_rng(1021)
    n, vol, sh = 30, 0.20, 0.3
    mu_true = np.full(n, sh * vol)
    Sig = np.eye(n) * vol**2
    rows = []
    eq_true = float(np.sqrt(n) * sh)
    for T in (60, 120):
        for shrink in (0.0, 0.5, 1.0):
            rep, tru = [], []
            for _ in range(2000):
                x = rng.multivariate_normal(mu_true / 12, Sig / 12, size=T)
                mu_hat = x.mean(axis=0) * 12
                S_hat = np.cov(x.T) * 12
                mu_s = (1 - shrink) * mu_hat + shrink * mu_hat.mean()
                w = np.linalg.solve(S_hat, mu_s)
                if abs(w.sum()) < 1e-12:
                    w = np.ones(n)
                w = w / np.abs(w).sum() if shrink == 1.0 else w
                rep_sh = (w @ mu_hat) / np.sqrt(w @ S_hat @ w)
                tru_sh = (w @ mu_true) / np.sqrt(w @ Sig @ w)
                rep.append(rep_sh)
                tru.append(tru_sh)
            rows.append({"months": T, "mean_shrinkage": shrink, "reported_sharpe": float(np.mean(rep)), "true_sharpe_of_holdings": float(np.mean(tru)),
                         "equal_weight_true_sharpe": eq_true})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ Part C
def factor_model(r, sec, alive_cols, t, win=252):
    """Minimal model at close t: market + own-sector loading, trailing win days. Returns (beta, gamma, spec_var, F, ok) per slot."""
    X = r[t - win + 1:t + 1]                                        # win x N, NaN where not trading
    N = r.shape[1]
    valid = np.isfinite(X)
    Xz = np.where(valid, X, 0.0)
    m = Xz.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    s = np.zeros((win, 10))
    for k in range(10):
        sk = (sec[t] == k) & alive_cols
        # sector mean of the slots currently in sector k (uses window returns of those slots)
        cols = np.where(sk)[0]
        if len(cols):
            s[:, k] = np.nanmean(np.where(valid[:, cols], X[:, cols], np.nan), axis=1) - m
    s = np.nan_to_num(s)
    F = np.cov(np.column_stack([m, s]).T)                           # 11 x 11
    Fm = np.column_stack([m, s])
    beta, gamma, d = np.ones(N), np.ones(N), np.full(N, np.nan)
    for i in np.where(alive_cols)[0]:
        v = valid[:, i]
        if v.sum() < 120:
            continue
        k = sec[t, i]
        A = np.column_stack([Fm[v, 0], Fm[v, 1 + k]])
        y = X[v, i]
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(v.sum()), A]), y, rcond=None)
        res = y - np.column_stack([np.ones(v.sum()), A]) @ coef
        beta[i], gamma[i], d[i] = coef[1], coef[2], res.var(ddof=3)
    med = np.nanmedian(d[alive_cols]) if np.isfinite(d[alive_cols]).any() else 4e-4
    d = np.where(np.isfinite(d), d, med)
    return beta, gamma, d, F


def predicted_var(w, beta, gamma, d, F, sec_t):
    x = np.zeros(11)
    x[0] = (w * beta).sum()
    for k in range(10):
        x[1 + k] = (w[sec_t == k] * gamma[sec_t == k]).sum()
    return float(x @ F @ x + (w**2 * d).sum()), x


def sector_neutral(w, sec_t, ok_t):
    out = w.copy()
    for k in range(10):
        idx = np.where((sec_t == k) & (np.abs(w) > 1e-12) & ok_t)[0]
        if len(idx):
            out[idx] = w[idx] - w[idx].mean()
    gs = np.abs(out).sum()
    return out * (2.0 / gs) if gs > 0 else out


def main():
    out = {"fixed_clock": FIXED_CLOCK(), "seed": 3}
    pa = part_a()
    pb = part_b()
    save_csv("rm_minvar", pa)
    save_csv("rm_meanvar", pb)

    g, panel = setup()
    T, N = g.r.shape
    pit = panel.pit
    scores = momentum_scores(panel)
    W = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(pit), scores)
    r = g.r
    r0 = np.nan_to_num(r)
    nxt = np.vstack([r0[1:], np.zeros((1, N))])
    sig = trailing_vol(g)
    log, crowd = [], []
    pn_live, pn_neu = np.zeros(T), np.zeros(T)
    for t in range(START, T - 22, 21):
        alive = pit[t]
        w_live = np.where(alive, W[t], 0.0)
        w_neu = sector_neutral(w_live, g.sector[t], alive)
        beta, gamma, d, F = factor_model(r, g.sector, alive, t)
        for label, w in (("live candidate", w_live), ("sector-neutral", w_neu)):
            pv, x = predicted_var(w, beta, gamma, d, F, g.sector[t])
            p = (w[None, :] * nxt[t:t + 21]).sum(axis=1)               # next 21 daily pnl with constant weights (close-to-close)
            p = p[:21]
            # note: nxt[t] is the return of day t+1
            log.append({"t": t, "year": t // 252, "book": label, "pred_daily_vol": np.sqrt(pv), "realised_daily_vol": float(p.std(ddof=1)),
                        "ratio": float(p.std(ddof=1) / np.sqrt(pv)), "pnl_21d": float(p.sum()), "z_21d": float(p.sum() / (np.sqrt(pv) * np.sqrt(21))),
                        "market_exposure": x[0], "max_abs_sector_exposure": float(np.abs(x[1:]).max()),
                        "specific_share_of_var": float((w**2 * d).sum() / pv)})
        # Part D crowd shock on the sector-neutral book
        pv, _ = predicted_var(w_neu, beta, gamma, d, F, g.sector[t])
        for q in (0.05, 0.10, 0.20, 0.40):
            disp = 0.5 * sig[t] * np.sqrt(q)
            loss = float((np.abs(w_neu) * disp).sum())
            crowd.append({"t": t, "q_crowd_pct_adv": q * 100, "loss": loss, "pred_daily_vol": np.sqrt(pv), "loss_over_pred_vol": loss / np.sqrt(pv),
                          "loss_over_var99": loss / (2.33 * np.sqrt(pv))})
    lg = pd.DataFrame(log)
    save_csv("rm_risk_log", lg)
    rows = []
    for b, grp in lg.groupby("book"):
        # bias statistic over trailing 12 monthly z-scores of 21d pnl
        z = grp["z_21d"].to_numpy()
        bias12 = [z[i - 12:i].std(ddof=1) for i in range(12, len(z) + 1)]
        rows.append({"book": b, "months": len(grp), "ratio_mean": float(grp.ratio.mean()), "ratio_median": float(grp.ratio.median()), "ratio_min": float(grp.ratio.min()),
                     "ratio_max": float(grp.ratio.max()), "share_months_ratio_gt_1_25": float((grp.ratio > 1.25).mean()),
                     "bias_stat_mean": float(np.mean(bias12)), "bias_stat_max": float(np.max(bias12)), "pred_daily_vol_mean": float(grp.pred_daily_vol.mean()),
                     "annualised_pred_vol_pct": float(grp.pred_daily_vol.mean() * np.sqrt(252) * 100),
                     "annualised_realised_vol_pct": float(grp.realised_daily_vol.mean() * np.sqrt(252) * 100),
                     "market_exposure_abs_mean": float(grp.market_exposure.abs().mean()), "max_sector_exposure_mean": float(grp.max_abs_sector_exposure.mean()),
                     "specific_share_of_var": float(grp.specific_share_of_var.mean()), "worst_z_21d": float(grp.z_21d.min())})
    rs = pd.DataFrame(rows)
    save_csv("rm_risk_summary", rs)
    cs = pd.DataFrame(crowd).groupby("q_crowd_pct_adv").mean(numeric_only=True).reset_index().drop(columns="t")
    save_csv("rm_crowd_shock", cs)
    out.update({"minvar": pa.to_dict("records"), "meanvar": pb.to_dict("records"), "risk_summary": rs.to_dict("records"), "crowd": cs.to_dict("records")})
    save_json("rm_summary", out)
    pd.set_option("display.width", 220)
    print(pa.round(3).to_string())
    print(pb.round(3).to_string())
    print(rs.round(3).T.to_string())
    print(cs.round(4).to_string())


if __name__ == "__main__":
    main()
