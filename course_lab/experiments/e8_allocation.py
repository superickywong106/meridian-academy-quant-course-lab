"""E8.5 / E8.6 experiment: a three-sleeve mini book on the Ground-Truth Market.

Run (numpy + pandas only, about 15 s):
    python3 course_lab/experiments/e8_allocation.py

Reads gtm / strategies / toolkit.quantkit read-only. Seed 3, evaluation from index 252 (Y01-Y12, 3,024 days).
Writes to course_lab/outputs/L1/e8/ :
  allocation_summary.json     headline numbers for E8.5: weights, risk shares, tear sheets, vol-matched
                              comparison, crash window, 2x-cost stress, paired-bootstrap noise on the Sharpe gap,
                              rebalance-policy sensitivity
  allocation_curves_monthly.csv   growth of $1 at the end of each 21-day month: 3 sleeves + 4 allocation schemes
  allocation_weights_monthly.csv  sleeve weights of each scheme at each month end (drifted weights)
  risk_shares.csv             share of the realised variance contributed by each sleeve, per scheme
  book_tear_sheet.json        the E8.6 lab output: one honest tear sheet for the risk-parity book
  risk_log.csv                predicted vs realised book volatility, one row per quarter (the start of the A7.4 log)
  book_daily_returns.csv      every day of the market (Y00 warm-up + Y01-Y12): the three sleeves (net and gross), the risk-parity
                              weights used each day, and the book's net and gross return. The E8.6 lab starts from this file.

THE BOOK (three sleeves, all net of the GTM's half-spread costs at 1x, trade at the next open, point-in-time universe):
  momentum  the 120/5 momentum long-short book from E6/E7 (decile long-short, weekly rebalance; gross 100% long / 100% short)
  trend     the 50/200 moving-average-cross sleeve (long-only, equal weight the stocks above their 200-day average).
            Chosen BEFORE looking at the allocation results: it is the slow trend rule in the E8.2 correlation set, and the
            other two trend-style rules (breakout 20/10, 60-day time-series momentum) already die after costs
            (net Sharpe 0.01 and -0.02), so they are not in the book.
  market    the market factor return g.mkt with zero cost (an index-fund proxy; real funds charge a small fee)
Reversal (killed in E7.3: net Sharpe -8.37 at 1x costs) and Strategy Zero (net Sharpe 0.01) are NOT in the book.

ALLOCATION SCHEMES (weights always sum to 100%: no leverage; all re-estimated every 21 days, applied from the NEXT day):
  equal_capital   1/3 each
  inverse_vol     weight proportional to 1 / trailing volatility (ignores correlation)
  risk_parity     equal risk contribution (ERC): every sleeve contributes the same share of book variance (uses correlation)
  risk_budget_by_bet   EXTENSION: risk budget 50% momentum / 25% trend / 25% market, because trend and market are ONE bet
                       (correlation 0.97, E8.2): the same ERC solver with unequal budgets
  max_sharpe_trailing  EXTENSION, the "optimiser" an AI assistant writes: every rebalance, pick the long-only weights (5% grid) with the
                       highest Sharpe on the trailing window. Included to show what it does out of sample.
  Trailing window: up to 252 days of each sleeve's own live history (>= 40 live days, else equal weights).
  Between rebalances the weights drift with the sleeves' returns (no daily rebalancing). No cost is charged for
  rebalancing BETWEEN sleeves (each sleeve's own trading costs are already inside its net return).

VOL-MATCHED comparison: each scheme's return stream is run through the E8.1 dial (target 10% annual vol, trailing 60-day
std lagged one day, leverage capped at 3x) so schemes can be compared at similar volatility.

CAPACITY: the GTM charges half-spread only (no market impact). We report the sleeve AUM at which 1 trade in 20 would be
more than 10% of that stock's average daily dollar volume, the top of the window where the square-root law has evidence
(research/quant/R3 section 2.1). It is a caveat, not an impact model.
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
WINDOW, REBAL, MIN_OBS = 252, 21, 40
SLEEVES = ["momentum", "trend", "market"]
SCHEMES = ["equal_capital", "inverse_vol", "risk_parity", "risk_budget_by_bet", "max_sharpe_trailing"]
GRID = np.array([(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)])   # long-only weights in 5% steps
BOOT_SEED, BOOT_DRAWS, BLOCK = 8, 2000, 21


def save_json(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name, df):
    df.to_csv(os.path.join(OUT, name), index=True, float_format="%.4f")


# ---------------------------------------------------------------------------------------------
# 1. The three sleeves
# ---------------------------------------------------------------------------------------------
def build_sleeves(g):
    pit = (g.sid >= 0) & (g.age >= 1)
    elig = pit & (g.age >= 130)
    idx = g.adjusted_index()
    past = np.vstack([np.full((125, idx.shape[1]), np.nan), idx[:-125]])
    skip = np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]])
    mom_signal = np.where(elig, skip / past - 1, np.nan)                     # return from t-125 to t-5
    w_mom = S.decile_long_short(mom_signal, elig, 0.1, 5)
    w_trend = S.ma_cross(g, 50, 200, pit)
    out = {}
    for cm in (1, 2):
        out[cm] = {"momentum": gtm.pnl_from_weights(g, w_mom, "t+1_open", cost_mult=cm),
                   "trend": gtm.pnl_from_weights(g, w_trend, "t+1_open", cost_mult=cm)}
    return out


def sleeve_frames(g, pnl):
    """Net and gross daily returns per sleeve, NaN before a sleeve is live (it has no positions yet)."""
    net = pd.DataFrame({"momentum": pnl["momentum"]["net"], "trend": pnl["trend"]["net"], "market": g.mkt})
    gross = pd.DataFrame({"momentum": pnl["momentum"]["gross"], "trend": pnl["trend"]["gross"], "market": g.mkt})
    live = pd.DataFrame({"momentum": np.abs(pnl["momentum"]["exec_w"]).sum(axis=1) > 0,
                         "trend": np.abs(pnl["trend"]["exec_w"]).sum(axis=1) > 0, "market": True})
    return net.where(live), gross.where(live), live


# ---------------------------------------------------------------------------------------------
# 2. Weights: the three recipes (and the risk-budget solver)
# ---------------------------------------------------------------------------------------------
def risk_budget_weights(cov: np.ndarray, budget: np.ndarray, iters: int = 1000) -> np.ndarray:
    """Weights whose risk contributions are proportional to `budget` (equal budget = risk parity / ERC).

    Minimises 0.5 w'Cw - sum(b_i ln w_i) by cyclical coordinate descent; the optimum has w_i (Cw)_i = b_i, i.e. every
    sleeve contributes the share b_i of the book's variance. Returns weights normalised to sum to 1."""
    n = cov.shape[0]
    w = np.ones(n) / n
    for _ in range(iters):
        w_old = w.copy()
        for i in range(n):
            b = cov[i] @ w - cov[i, i] * w[i]                            # covariance of sleeve i with all the others
            w[i] = (-b + math.sqrt(b * b + 4.0 * cov[i, i] * budget[i])) / (2.0 * cov[i, i])
        if np.abs(w - w_old).max() < 1e-13:
            break
    return w / w.sum()


def target_weights(scheme: str, hist: np.ndarray) -> np.ndarray:
    """hist = trailing sleeve returns up to YESTERDAY (rows = days, cols = sleeves, NaN = not live yet)."""
    n = hist.shape[1]
    equal = np.full(n, 1.0 / n)
    if scheme == "equal_capital" or (~np.isnan(hist)).sum(axis=0).min() < MIN_OBS:
        return equal
    H = pd.DataFrame(hist)
    if scheme == "inverse_vol":
        inv = 1.0 / H.std().to_numpy()
        return inv / inv.sum()
    cov = H.cov().to_numpy()
    if scheme == "risk_parity":
        return risk_budget_weights(cov, np.ones(n) / n)
    if scheme == "risk_budget_by_bet":
        return risk_budget_weights(cov, np.array([0.5, 0.25, 0.25]))
    if scheme == "max_sharpe_trailing":
        mu = H.mean().to_numpy()
        vol = np.sqrt(np.einsum("ij,jk,ik->i", GRID, cov, GRID))
        sharpe = np.where(vol > 0, GRID @ mu / np.maximum(vol, 1e-12), -np.inf)
        return GRID[int(np.argmax(sharpe))]
    raise ValueError(scheme)


def run_scheme(X: np.ndarray, scheme: str, rebal: int | None = REBAL):
    """Daily book returns, the weights actually used each day, and the weight traded at each rebalance
    (sum of |new target - drifted weight|; drift between rebalances is not a trade). X = sleeve returns (NaN = not live)."""
    T, n = X.shape
    cur = np.full(n, 1.0 / n)
    ret, wts, traded = np.zeros(T), np.zeros((T, n)), np.zeros(T)
    for t in range(T):
        if rebal is not None and t > 0 and t % rebal == 0:
            new = target_weights(scheme, X[max(0, t - WINDOW):t])         # information up to t-1 only
            traded[t] = np.abs(new - cur).sum()
            cur = new
        wts[t] = cur
        r = np.nan_to_num(X[t])
        ret[t] = float(cur @ r)
        cur = cur * (1.0 + r)                                             # weights drift between rebalances
        cur = cur / cur.sum()
    return ret, wts, traded


def vol_match(x: np.ndarray, target=0.10, window=60, cap=3.0) -> np.ndarray:
    """The E8.1 dial: leverage = target / trailing vol (lagged one day), capped."""
    rv = pd.Series(x).rolling(window).std().shift(1).to_numpy() * math.sqrt(252)
    with np.errstate(divide="ignore", invalid="ignore"):
        lev = np.clip(np.nan_to_num(target / rv, nan=0.0, posinf=0.0), 0.0, cap)
    return lev * x


def realised_risk_shares(ret: np.ndarray, wts: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Exact additive split of the realised book variance: share_i = cov(w_i r_i, r_book) / var(r_book)."""
    contrib = wts[START:] * np.nan_to_num(X[START:])
    book = contrib.sum(axis=1)
    return np.array([np.cov(contrib[:, i], book)[0, 1] for i in range(contrib.shape[1])]) / book.var(ddof=1)


def paired_block_bootstrap_sharpe_gap(a: np.ndarray, b: np.ndarray, rng) -> dict:
    """Difference in Sharpe (a - b) when both are resampled with the SAME 21-day blocks."""
    n = len(a)
    nb = n // BLOCK
    starts = rng.integers(0, n - BLOCK, (BOOT_DRAWS, nb))
    ix = (starts[:, :, None] + np.arange(BLOCK)).reshape(BOOT_DRAWS, nb * BLOCK)
    A, B = a[ix], b[ix]
    sa = A.mean(axis=1) / A.std(axis=1, ddof=1)
    sb = B.mean(axis=1) / B.std(axis=1, ddof=1)
    gap = (sa - sb) * math.sqrt(252)
    return {"median": round(float(np.median(gap)), 2), "p05": round(float(np.percentile(gap, 5)), 2),
            "p95": round(float(np.percentile(gap, 95)), 2), "share_positive_pct": round(float((gap > 0).mean() * 100), 1)}


# ---------------------------------------------------------------------------------------------
# 3. Capacity caveat and monthly curves
# ---------------------------------------------------------------------------------------------
def capacity(exec_w: np.ndarray, adv_musd: np.ndarray, max_participation=0.10, pct=95) -> dict:
    dw = np.abs(np.diff(exec_w, axis=0, prepend=0.0))
    adv = np.asarray(adv_musd, dtype=float)
    m = (dw > 1e-9) & np.isfinite(adv) & (adv > 0)
    q = dw[m] / adv[m]                                                    # trade as a fraction of ADV, per $1m of sleeve AUM
    return {"median_trade_pct_of_adv_per_1m_aum": round(float(np.median(q) * 100), 4),
            "aum_musd_where_1_in_20_trades_exceeds_10pct_of_adv": round(float(max_participation / np.percentile(q, pct)), 1),
            "aum_musd_where_median_trade_is_1pct_of_adv": round(float(0.01 / np.median(q)), 1),
            "n_trades_measured": int(m.sum())}


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Growth of $1 at the end of each 21-day 'month' of the evaluation window (same labels as l1_experiments)."""
    w = (1 + df.iloc[START:]).cumprod().reset_index(drop=True)
    w = w.iloc[np.arange(20, len(w), 21)].reset_index(drop=True)
    w.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(w))]
    w.index.name = "month"
    return w


def main():
    os.makedirs(OUT, exist_ok=True)
    g = gtm.generate()
    pnl = build_sleeves(g)
    net1, gross1, live = sleeve_frames(g, pnl[1])
    net2, _, _ = sleeve_frames(g, pnl[2])
    X1, X2 = net1.to_numpy(), net2.to_numpy()
    first_live = {c: int(np.argmax(live[c].to_numpy())) for c in SLEEVES}

    # ---- sleeve table -------------------------------------------------------------------------
    sleeves = {}
    for s in SLEEVES:
        net = net1[s].fillna(0.0).to_numpy()
        gross = gross1[s].fillna(0.0).to_numpy()
        row = {"net": qk.tear_sheet(net, start=START), "gross_sharpe": qk.tear_sheet(gross, start=START)["sharpe"],
               "net_sharpe_at_2x_costs": qk.tear_sheet(net2[s].fillna(0.0).to_numpy(), start=START)["sharpe"]}
        if s != "market":
            p = pnl[1][s]
            row["annual_turnover_x"] = round(float(p["turnover"][START:].mean() * 252), 1)
            row["cost_drag_pct_per_year"] = round(float(p["cost"][START:].mean() * 252 * 100), 2)
            row["gross_mean_return_pct_per_year"] = round(float(p["gross"][START:].mean() * 252 * 100), 2)
            row["costs_as_share_of_gross_pct"] = round(100 * row["cost_drag_pct_per_year"] / row["gross_mean_return_pct_per_year"], 1)
        sleeves[s] = row
    ev = pd.DataFrame({s: net1[s].fillna(0.0) for s in SLEEVES}).iloc[START:]
    corr_raw = ev.corr().round(2)
    resid = {}
    m = ev["market"].to_numpy()
    for s in ("momentum", "trend"):
        y = ev[s].to_numpy()
        beta = np.cov(y, m)[0, 1] / m.var(ddof=1)
        resid[s] = y - beta * m
    corr_resid = pd.DataFrame(resid).corr().round(2)
    save_csv("sleeve_correlation_raw.csv", corr_raw)

    # ---- allocation schemes ---------------------------------------------------------------------
    crash0 = int(g.cfg.crash_start_year * g.cfg.days_per_year)
    crash = slice(crash0, crash0 + g.cfg.crash_days)
    schemes, curves, wts_m, shares_rows = {}, {}, {}, {}
    rets = {}
    mom_ceiling = capacity(pnl[1]["momentum"]["exec_w"], g.adv_musd)["aum_musd_where_1_in_20_trades_exceeds_10pct_of_adv"]
    for sc in SCHEMES:
        ret, wts, traded = run_scheme(X1, sc)
        ret2, _, _ = run_scheme(X2, sc)
        rets[sc] = ret
        ts = qk.tear_sheet(ret, start=START)
        shares = realised_risk_shares(ret, wts, X1)
        vm = vol_match(ret)
        w_eval = wts[START:]
        schemes[sc] = {
            "tear_sheet": ts,
            "avg_weights_pct": {s: round(float(w_eval[:, i].mean() * 100), 1) for i, s in enumerate(SLEEVES)},
            "min_max_weight_pct": {s: [round(float(w_eval[:, i].min() * 100), 1), round(float(w_eval[:, i].max() * 100), 1)] for i, s in enumerate(SLEEVES)},
            "realised_risk_share_pct": {s: round(float(shares[i] * 100), 1) for i, s in enumerate(SLEEVES)},
            "share_of_risk_in_the_equity_beta_bet_pct": round(float((shares[1] + shares[2]) * 100), 1),
            "vol_matched_10pct": qk.tear_sheet(vm, start=START),
            "net_sharpe_at_2x_sleeve_costs": qk.tear_sheet(ret2, start=START)["sharpe"],
            "crash_window_return_pct": round(float((np.prod(1 + ret[crash]) - 1) * 100), 1),
            "book_aum_ceiling_musd": round(float(mom_ceiling / w_eval[:, 0].mean()), 1),
            "worst_day_pct": round(float(ret[START:].min() * 100), 2),
            "rebalance_weight_traded_per_year_x": round(float(traded[START:].sum() / (len(w_eval) / 252)), 2),
        }
        shares_rows[sc] = {s: round(float(shares[i] * 100), 1) for i, s in enumerate(SLEEVES)}
        curves[sc] = ret
        wts_m[sc] = pd.DataFrame(wts, columns=[f"{sc}_{s}" for s in SLEEVES])
    for s in SLEEVES:
        curves[s] = net1[s].fillna(0.0).to_numpy()
    sleeve_crash = {s: round(float((np.prod(1 + net1[s].fillna(0.0).to_numpy()[crash]) - 1) * 100), 1) for s in SLEEVES}

    save_csv("allocation_curves_monthly.csv", monthly(pd.DataFrame({k: curves[k] for k in SLEEVES + SCHEMES})))
    wdf = pd.concat([wts_m[sc] for sc in SCHEMES], axis=1).iloc[START:].reset_index(drop=True)
    wdf = wdf.iloc[np.arange(20, len(wdf), 21)].reset_index(drop=True)
    wdf.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(wdf))]
    wdf.index.name = "month"
    save_csv("allocation_weights_monthly.csv", wdf * 100)
    save_csv("risk_shares.csv", pd.DataFrame(shares_rows).T)

    # ---- noise: is the Sharpe gap real? ---------------------------------------------------------
    rng = np.random.default_rng(BOOT_SEED)
    base = rets["equal_capital"][START:]
    gaps = {f"{sc}_minus_equal_capital": paired_block_bootstrap_sharpe_gap(rets[sc][START:], base, rng)
            for sc in ("inverse_vol", "risk_parity", "risk_budget_by_bet", "max_sharpe_trailing")}

    # ---- rebalance-policy sensitivity (risk parity) --------------------------------------------
    policy = {}
    for label, rb in [("monthly_21d", 21), ("quarterly_63d", 63), ("yearly_252d", 252), ("never_start_equal", None)]:
        ret, wts, traded = run_scheme(X1, "risk_parity", rebal=rb)
        ts = qk.tear_sheet(ret, start=START)
        rs = realised_risk_shares(ret, wts, X1)
        policy[label] = {"sharpe": ts["sharpe"], "vol_pct": ts["vol_pct"], "max_dd_pct": ts["max_dd_pct"],
                         "momentum_risk_share_pct": round(float(rs[0] * 100), 1),
                         "rebalance_weight_traded_per_year_x": round(float(traded[START:].sum() / (3024 / 252)), 2)}

    # ---- the one-shot optimiser: best weights on the WHOLE sample, then judged on the same sample (what a careless prompt does) ----
    ev_net = np.nan_to_num(X1[START:])
    mu_f, cov_f = ev_net.mean(axis=0), np.cov(ev_net.T)
    vol_g = np.sqrt(np.einsum("ij,jk,ik->i", GRID, cov_f, GRID))
    k_best = int(np.argmax(GRID @ mu_f / np.maximum(vol_g, 1e-12)))
    ins_ret = ev_net @ GRID[k_best]
    in_sample_opt = {"weights_pct": {s_: round(float(GRID[k_best][i] * 100), 1) for i, s_ in enumerate(SLEEVES)},
                     "tear_sheet_daily_rebalanced": qk.tear_sheet(ins_ret),
                     "note": "constant weights chosen with hindsight on the same 3,024 days they are scored on"}

    # ---- the E8.6 book: risk parity ------------------------------------------------------------
    ret, wts, _ = run_scheme(X1, "risk_parity")
    w_eval = wts[START:]
    gross_book = (w_eval * np.nan_to_num(gross1.to_numpy()[START:])).sum(axis=1)
    net_book = ret[START:]
    daily = pd.DataFrame({"momentum_net": X1[:, 0], "trend_net": X1[:, 1], "market": X1[:, 2],
                          "momentum_gross": gross1["momentum"].to_numpy(), "trend_gross": gross1["trend"].to_numpy(),
                          "w_momentum": wts[:, 0], "w_trend": wts[:, 1], "w_market": wts[:, 2],
                          "book_net": ret, "book_gross": (wts * np.nan_to_num(gross1.to_numpy())).sum(axis=1)})
    daily.index.name = "day"
    daily.to_csv(os.path.join(OUT, "book_daily_returns.csv"), float_format="%.8f")
    cost_drag = float((gross_book - net_book).mean() * 252 * 100)
    gross_mean = float(gross_book.mean() * 252 * 100)

    # predicted vs realised book volatility: weights and covariance at each rebalance, realised over the next 63 days
    log_rows = []
    for t in range(START, len(ret) - 63, 63):
        hist = X1[max(0, t - WINDOW):t]
        cov = pd.DataFrame(hist).cov().to_numpy()
        w = wts[t]
        pred = math.sqrt(float(w @ cov @ w) * 252)
        real = float(np.std(ret[t:t + 63], ddof=1) * math.sqrt(252))
        log_rows.append({"quarter": f"Y{((t - START) // 252) + 1:02d}-Q{(((t - START) % 252) // 63) + 1}",
                         "predicted_vol_pct": round(pred * 100, 2), "realised_vol_pct": round(real * 100, 2),
                         "ratio_realised_over_predicted": round(real / pred, 2)})
    log = pd.DataFrame(log_rows).set_index("quarter")
    save_csv("risk_log.csv", log)
    ratios = log["ratio_realised_over_predicted"]

    cap = {"momentum_sleeve": capacity(pnl[1]["momentum"]["exec_w"], g.adv_musd),
           "trend_sleeve": capacity(pnl[1]["trend"]["exec_w"], g.adv_musd),
           "market_sleeve": "not modelled: the market factor is an index proxy, not a basket of the simulated stocks"}
    avg_w = {s: schemes["risk_parity"]["avg_weights_pct"][s] for s in SLEEVES}
    cap["book_note"] = ("the momentum sleeve is the capacity-limited one; at the risk-parity weights it carries "
                        f"{avg_w['momentum']}% of book capital, so the book-level ceiling is the sleeve ceiling divided by that share")
    book_ceiling = cap["momentum_sleeve"]["aum_musd_where_1_in_20_trades_exceeds_10pct_of_adv"] / (avg_w["momentum"] / 100)

    book = {
        "spec": {"frequency": "daily", "annualisation": 252, "std": "ddof=1", "compounding": "compounded wealth",
                 "drawdown_peak": "includes the starting $1", "risk_free": 0.0, "window": "Y01-Y12, 3,024 days (Y00 is warm-up)",
                 "toolkit": "course_lab/toolkit/quantkit.py"},
        "book": "risk parity (equal risk contribution) of momentum, trend, market; 252-day trailing window, monthly rebalance, no leverage",
        "headline_net": schemes["risk_parity"]["tear_sheet"],
        "sleeves_net": {s: sleeves[s]["net"] for s in SLEEVES},
        "avg_weights_pct": avg_w,
        "realised_risk_share_pct": schemes["risk_parity"]["realised_risk_share_pct"],
        "correlation_raw": json.loads(corr_raw.to_json()),
        "correlation_after_removing_market": json.loads(corr_resid.to_json()),
        "costs": {"book_gross_mean_return_pct_per_year": round(gross_mean, 2), "book_cost_drag_pct_per_year": round(cost_drag, 2),
                  "costs_as_share_of_gross_pct": round(100 * cost_drag / gross_mean, 1),
                  "book_gross_sharpe": qk.tear_sheet(gross_book)["sharpe"], "book_net_sharpe_at_2x_sleeve_costs": schemes["risk_parity"]["net_sharpe_at_2x_sleeve_costs"],
                  "cost_model": "half-spread only (GTM); NO market impact, NO financing, NO fees"},
        "capacity": cap,
        "book_aum_ceiling_musd_1_in_20_trades_over_10pct_adv": round(float(book_ceiling), 1),
        "crash_window": {"definition": f"the 45 days from index {crash0} (Y05)", "sleeves_return_pct": sleeve_crash,
                         "book_return_pct": schemes["risk_parity"]["crash_window_return_pct"]},
        "risk_log_summary": {"quarters": int(len(log)), "mean_ratio_realised_over_predicted": round(float(ratios.mean()), 2),
                             "median_ratio": round(float(ratios.median()), 2), "min_ratio": round(float(ratios.min()), 2),
                             "max_ratio": round(float(ratios.max()), 2),
                             "quarters_realised_above_predicted": int((ratios > 1).sum())},
        "first_live_day_index": first_live,
    }
    save_json("book_tear_sheet.json", book)

    # ---- one JSON for the E8.5 charts ------------------------------------------------------------
    summary = {"sleeves": sleeves, "correlation_raw": json.loads(corr_raw.to_json()),
               "correlation_after_removing_market": json.loads(corr_resid.to_json()),
               "schemes": schemes, "sleeve_crash_window_return_pct": sleeve_crash,
               "paired_block_bootstrap_sharpe_gap": gaps, "one_shot_max_sharpe_in_sample": in_sample_opt, "rebalance_policy_sensitivity_risk_parity": policy,
               "settings": {"window_days": WINDOW, "rebalance_days": REBAL, "min_live_days": MIN_OBS, "bootstrap_draws": BOOT_DRAWS,
                            "bootstrap_block_days": BLOCK, "bootstrap_seed": BOOT_SEED},
               "first_live_day_index": first_live}
    save_json("allocation_summary.json", summary)

    # ---- print everything the scripts quote -----------------------------------------------------
    print("SLEEVES (net, Y01-Y12)")
    for s in SLEEVES:
        r = sleeves[s]
        print(f"  {s:<9} net {r['net']}  gross Sharpe {r['gross_sharpe']}  2x-cost Sharpe {r['net_sharpe_at_2x_costs']}"
              + (f"  turnover {r['annual_turnover_x']}x  cost drag {r['cost_drag_pct_per_year']}%/yr  costs/gross {r['costs_as_share_of_gross_pct']}%" if s != "market" else ""))
    print("CORRELATION raw\n", corr_raw.to_string(), "\nafter removing market (momentum, trend)\n", corr_resid.to_string())
    print("SCHEMES")
    for sc in SCHEMES:
        r = schemes[sc]
        print(f"  {sc:<20} {r['tear_sheet']}")
        print(f"      avg weights {r['avg_weights_pct']}  risk shares {r['realised_risk_share_pct']}  equity-beta bet {r['share_of_risk_in_the_equity_beta_bet_pct']}%")
        print(f"      book AUM ceiling ${r['book_aum_ceiling_musd']}m")
        print(f"      vol-matched {r['vol_matched_10pct']}  2x-cost Sharpe {r['net_sharpe_at_2x_sleeve_costs']}  crash window {r['crash_window_return_pct']}%  worst day {r['worst_day_pct']}%  rebalance weight traded {r['rebalance_weight_traded_per_year_x']}x/yr")
    print("sleeve crash window returns %", sleeve_crash)
    print("PAIRED BOOTSTRAP Sharpe gaps", json.dumps(gaps))
    print("ONE-SHOT max-Sharpe (hindsight)", in_sample_opt)
    print("REBALANCE POLICY (risk parity)", json.dumps(policy))
    print("BOOK costs", book["costs"])
    print("CAPACITY", json.dumps(cap, indent=1), "book ceiling $m", book["book_aum_ceiling_musd_1_in_20_trades_over_10pct_adv"])
    print("RISK LOG summary", book["risk_log_summary"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
