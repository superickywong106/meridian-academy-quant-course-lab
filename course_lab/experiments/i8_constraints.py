"""I8.3 experiment: constraints that matter. Six desk limits in cvxpy, the price of each one (shadow price and leave-one-out), and the ones that never bind.

Run (needs cvxpy; about 4 minutes, deterministic; run i8_streams.py first is NOT needed):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn --with cvxpy \
        python course_lab/experiments/i8_constraints.py

The problem (weekly, every 5 days, Ground-Truth Market seed 3, Y01-Y12; weights decided at the close trade at the next open; GTM half-spread costs at 1x and 2x):
    maximise    alpha' w                          alpha_i = 0.002 * sigma_i * z_i  (ASSUMED effect size: the planted momentum strength, per unit of score)
    subject to  || sigma o w ||_2 <= 10% / sqrt(252)   the risk budget (a diagonal risk model: each stock's own trailing volatility, no correlations)
                || w ||_1            <= 2.0       gross
                | sum(w) |           <= 2%        net
                | beta' w |          <= 0.05      market beta (trailing 126-day beta, lagged one day)
                | sector sums |      <= 3%        net per sector (ten of them)
                | w_i |              <= 1.5%       name cap
                || w - w_prev ||_1   <= 0.4       turnover per weekly rebalance
z is the cross-sectional z-score (clipped at +-3) of the factory's Momentum(120, 5) feature: the bake-off winner's own score, NOT neutralised (lesson I3.4 used a
neutral score, where the sector constraint was free; this score carries real sector and market bets, so the limits have something to do). The limits were fixed
BEFORE the run. The risk model is deliberately crude: it does not know that stocks move together, so the net, beta and sector limits stand in for the factor risk
it lacks. One DPP-compliant problem is built once (parameters for alpha, sigma, caps, sectors, beta, previous weights); a limit is 'switched off' by setting its
bound far away, so a switched-off limit has a dual value of exactly zero. Solver CLARABEL named explicitly; every solve's status is read.

Runs (each is one constraint set, 620 weekly solves): ALL OFF (only the risk budget and 'trade only what is tradable'); ALL ON; and ALL ON MINUS ONE limit, six times.

Outputs (course_lab/outputs/L2/i8/)
  con_summary.csv        one row per run: gross and net Sharpe, net at 2x costs, turnover, average gross, volatility, expected alpha the optimiser saw, alpha kept versus ALL OFF,
                         transfer coefficient (risk-adjusted correlation of weights with alpha), solves and failures
  con_leave_one_out.csv  the price of each limit: net Sharpe and expected alpha with it removed minus with it on; how often it binds; its average dual; the sum of single prices vs the total
  con_shadow_snapshot.csv  the dual values of ALL ON on two rebalance days (a calm day in Y03 and the first day of the Y05 crash), in annual basis points of expected return per
                         1% of capital (or 0.01 of beta) of relaxation
  con_binding_by_day.csv   for ALL ON, every rebalance day: which limits bind, the number of names at the cap, the dual of each limit (chart of the Y05 crash)
  con_curves_monthly.csv   growth of $1 (net) for ALL OFF and ALL ON
  trials_i8_3.jsonl      the eight constraint sets, fixed-clock registry
ALPHA SCALE IS AN ASSUMPTION; the realised Sharpe comes from the market, the 'expected alpha' column is what the optimiser believed. Nothing here is a real-world number.
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i8_common as C  # noqa: E402
from i8_common import START  # noqa: E402
from evalkit import stationary_bootstrap_indices  # noqa: E402

import gtm  # noqa: E402
from factory import FactoryConfig, panel_from_gtm  # noqa: E402
from factory.parts import Momentum  # noqa: E402
from i7_common import trailing_vol  # noqa: E402

warnings.filterwarnings("ignore")
EVERY = 5
FIRST = START - 60
K_ALPHA = 0.002
VOL_TARGET = 0.10
LIMITS = {"gross": 2.0, "net": 0.02, "beta": 0.05, "sector": 0.03, "name": 0.015, "turnover": 0.4}
OFF = {"gross": 50.0, "net": 50.0, "beta": 50.0, "sector": 50.0, "name": 1.0, "turnover": 50.0}     # far enough away never to bind, near enough to keep the solver well scaled
NAMES = ["gross", "net", "beta", "sector", "name", "turnover"]
SOLVER = cp.CLARABEL


def trailing_beta(g, window=126):
    R = pd.DataFrame(g.r)
    m = pd.Series(g.mkt)
    b = R.rolling(window, min_periods=100).cov(m) / m.rolling(window, min_periods=100).var().to_numpy()[:, None]
    return b.shift(1).to_numpy()                        # known at the previous close


class Layer:
    """The one cvxpy problem. Parameters change every rebalance; the structure never does (DPP), so it compiles once."""

    def __init__(self, n, n_sec=10):
        self.w = cp.Variable(n)
        self.alpha, self.sig, self.beta, self.wprev = (cp.Parameter(n) for _ in range(4))
        self.ub = cp.Parameter(n, nonneg=True)
        self.S = cp.Parameter((n_sec, n))
        self.p = {k: cp.Parameter(nonneg=True) for k in ("vol", "gross", "net", "beta", "sector", "turnover")}
        w = self.w
        self.cons = {
            "vol": [cp.norm(cp.multiply(self.sig, w), 2) <= self.p["vol"]],
            "gross": [cp.norm1(w) <= self.p["gross"]],
            "net": [cp.sum(w) <= self.p["net"], -cp.sum(w) <= self.p["net"]],
            "beta": [self.beta @ w <= self.p["beta"], -(self.beta @ w) <= self.p["beta"]],
            "sector": [self.S @ w <= self.p["sector"], -(self.S @ w) <= self.p["sector"]],
            "name": [w <= self.ub, -w <= self.ub],
            "turnover": [cp.norm1(w - self.wprev) <= self.p["turnover"]],
        }
        flat = [c for v in self.cons.values() for c in v]
        self.prob = cp.Problem(cp.Maximize(self.alpha @ w), flat)

    def solve(self, alpha, sig, beta, S, elig, wprev, lim):
        self.alpha.value, self.sig.value, self.beta.value, self.S.value, self.wprev.value = alpha, sig, beta, S, wprev
        self.p["vol"].value = VOL_TARGET / np.sqrt(252)
        for k in NAMES:
            if k != "name":
                self.p[k].value = lim[k]
        self.ub.value = np.where(elig, lim["name"], 0.0)
        try:
            self.prob.solve(solver=SOLVER)
            ok = self.prob.status in ("optimal", "optimal_inaccurate") and self.w.value is not None
        except cp.error.SolverError:
            ok = False
        return ok

    def duals(self, m):
        """Dual values (shadow prices) of the last solve: the extra daily expected return one more unit of each bound would buy. Two-sided limits add both sides (one is zero)."""
        def tot(cs, mask=None):
            return float(sum((np.abs(np.asarray(c.dual_value)) if mask is None else np.abs(np.asarray(c.dual_value))[mask]).sum() for c in cs if c.dual_value is not None))
        d = {k: tot(v) for k, v in self.cons.items() if k != "name"}
        d["name"] = tot(self.cons["name"], m)
        d["sector_max"] = float(max((np.abs(np.asarray(c.dual_value)).max() for c in self.cons["sector"] if c.dual_value is not None), default=0.0))
        hit = np.zeros(len(m), dtype=bool)
        for c in self.cons["name"]:
            if c.dual_value is not None:
                hit |= np.asarray(c.dual_value) > 1e-9
        d["name_binding"] = int((hit & m).sum())
        return d


def run_set(layer, g, panel, z, elig, sig, beta, sectors, lim, label, snap_days=(), keep_duals=False):
    T, N = z.shape
    W, last, fails, solves = np.zeros((T, N)), np.zeros(N), 0, 0
    exp_alpha, tcs, rows, snaps = [], [], [], {}
    for t in range(T):
        if t % EVERY != 0 or t < FIRST:
            last = np.where(elig[t], last, 0.0) if t else last
            W[t] = last
            continue
        m = elig[t] & np.isfinite(z[t]) & np.isfinite(beta[t])
        if m.sum() < 50:
            W[t] = last = np.zeros(N)
            continue
        zt = np.where(m, np.clip(z[t], -3, 3), 0.0)
        sg = np.where(m, sig[t], 0.02)
        a = K_ALPHA * sg * zt
        bt = np.where(m, beta[t], 1.0)
        Sx = np.zeros((10, N))
        for s in range(10):
            Sx[s] = ((sectors[t] == s) & m).astype(float)
        wp = np.where(elig[t], last, 0.0)
        solves += 1
        if layer.solve(a, sg, bt, Sx, m, wp, lim):
            w = layer.w.value.copy()
            w[~m] = 0.0
            last = w
            if t >= START:
                exp_alpha.append(float(a @ w))
                x, y = sg * w, np.where(m, a / np.maximum(sg, 1e-9), 0.0)
                if x[m].std() > 0:
                    tcs.append(float(np.corrcoef(x[m], y[m])[0, 1]))
            if keep_duals:
                d = layer.duals(m)
                d.update({"day": t, "gross_exposure": float(np.abs(w).sum()), "net_exposure": float(w.sum()), "beta_exposure": float(bt @ w),
                          "largest_sector_net": float(np.abs(Sx @ w).max()), "names_at_cap": int((np.abs(w) >= lim["name"] - 1e-7).sum()),
                          "turnover_used": float(np.abs(w - wp).sum()), "vol_used": float(np.linalg.norm(sg * w) / (VOL_TARGET / np.sqrt(252)))})
                rows.append(d)
                if t in snap_days:
                    snaps[t] = d
        else:
            fails += 1
            last = wp
        W[t] = last
    return W, dict(fails=fails, solves=solves, exp_alpha=exp_alpha, tc=float(np.mean(tcs)) if tcs else float("nan")), rows, snaps


def main():
    t0 = time.time()
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_3")
    g = gtm.generate()
    panel = panel_from_gtm(g)
    score = Momentum(120, 5).compute(panel)
    elig = panel.pit & np.isfinite(score)
    with np.errstate(all="ignore"):
        mu_t, sd_t = np.nanmean(score, axis=1, keepdims=True), np.nanstd(score, axis=1, keepdims=True)
    z = (score - mu_t) / np.where(sd_t > 0, sd_t, np.nan)
    sig = trailing_vol(g)
    beta = trailing_beta(g)
    layer = Layer(g.r.shape[1])
    sets = {"ALL OFF": OFF, "ALL ON": LIMITS}
    for k in NAMES:
        sets[f"ALL ON minus {k}"] = {**LIMITS, k: OFF[k]}
    snap_days = (755, 1335)
    out, books, snaps_all = [], {}, {}
    for label, lim in sets.items():
        W, info, rows, snaps = run_set(layer, g, panel, z, elig, sig, beta, g.sector, lim, label, snap_days if label == "ALL ON" else (), keep_duals=(label == "ALL ON"))
        r1, r2 = gtm.pnl_from_weights(g, W, "t+1_open", 1.0), gtm.pnl_from_weights(g, W, "t+1_open", 2.0)
        net1, net2 = r1["net"][START:], r2["net"][START:]
        books[label] = net1
        t = C.tear(net1)
        out.append({"run": label, "gross_sharpe": C.sharpe(r1["gross"][START:]), "net_sharpe": C.sharpe(net1), "net_sharpe_2x": C.sharpe(net2), "turnover_x_per_year": float(r1["turnover"][START:].mean() * 252),
                    "avg_gross_exposure": float(np.abs(W[START:]).sum(axis=1).mean()), "vol_pct": t["vol_pct"], "max_dd_pct": t["max_dd_pct"], "expected_alpha_pct_per_year": 100 * 252 * float(np.mean(info["exp_alpha"])),
                    "tc": info["tc"], "solves": info["solves"], "failed_solves": info["fails"], "cagr_pct": t["cagr_pct"]})
        C.log_trial(reg, "I8.3", f"momentum_120_5_cvxpy__{label.replace(' ', '_')}", C.sharpe(net1), tape="GTM seed 3", limits=lim)
        if label == "ALL ON":
            binding = pd.DataFrame(rows)
            snaps_all = snaps
        print(f"{label:24s} net {C.sharpe(net1):6.2f} 2x {C.sharpe(net2):6.2f} fails {info['fails']} / {info['solves']}  {time.time() - t0:.0f}s", flush=True)
    summ = pd.DataFrame(out)
    base_alpha = float(summ.loc[summ.run == "ALL OFF", "expected_alpha_pct_per_year"].iloc[0])
    summ["alpha_kept_vs_all_off"] = summ["expected_alpha_pct_per_year"] / base_alpha
    C.save_csv("con_summary", summ, float_format="%.4f")

    # leave-one-out prices. 'Binding' is read from the primal solution (is the limit used up, to solver tolerance?), not from the tiny dual values an interior-point solver leaves on slack limits
    def binds(df):
        return {"gross": df.gross_exposure >= LIMITS["gross"] - 1e-4, "net": df.net_exposure.abs() >= LIMITS["net"] - 1e-5, "beta": df.beta_exposure.abs() >= LIMITS["beta"] - 1e-5,
                "sector": df.largest_sector_net >= LIMITS["sector"] - 1e-5, "name": df.names_at_cap > 0, "turnover": df.turnover_used >= LIMITS["turnover"] - 1e-4, "vol": df.vol_used >= 1 - 1e-4}
    bnd = binds(binding)
    allon = summ[summ.run == "ALL ON"].iloc[0]
    idx = stationary_bootstrap_indices(len(books["ALL ON"]), 14, 2000, seed=20261026)
    loo = []
    for k in NAMES:
        r = summ[summ.run == f"ALL ON minus {k}"].iloc[0]
        a, b = books[f"ALL ON minus {k}"], books["ALL ON"]
        gap = np.array([a[i].mean() / a[i].std(ddof=1) * np.sqrt(252) - b[i].mean() / b[i].std(ddof=1) * np.sqrt(252) for i in idx])
        loo.append({"limit": k, "bound": LIMITS[k], "share_of_solves_binding_pct": 100 * float(bnd[k].mean()), "avg_dual_when_on": float(binding[k].mean()),
                    "net_sharpe_without_it": r.net_sharpe, "net_sharpe_with_all": allon.net_sharpe, "net_sharpe_gain_from_removing": r.net_sharpe - allon.net_sharpe,
                    "gain_p05": float(np.percentile(gap, 5)), "gain_p95": float(np.percentile(gap, 95)),
                    "gross_sharpe_without_it": r.gross_sharpe, "gross_sharpe_with_all": allon.gross_sharpe,
                    "expected_alpha_without_it_pct": r.expected_alpha_pct_per_year, "expected_alpha_with_all_pct": allon.expected_alpha_pct_per_year,
                    "alpha_price_pct_per_year": r.expected_alpha_pct_per_year - allon.expected_alpha_pct_per_year,
                    "turnover_without_it": r.turnover_x_per_year, "turnover_with_all": allon.turnover_x_per_year, "failed_solves_without_it": int(r.failed_solves)})
    loo = pd.DataFrame(loo)
    C.save_csv("con_leave_one_out", loo, float_format="%.6g")
    single = float(loo.alpha_price_pct_per_year.sum())
    total = float(base_alpha - allon.expected_alpha_pct_per_year)
    # shadow-price snapshots: annual bps of expected return per 1% of capital relaxed (vol: per 1 point of annual volatility)
    unit = {"vol": 0.01 / np.sqrt(252), "gross": 0.01, "net": 0.01, "beta": 0.01, "sector": 0.01, "name": 0.01, "turnover": 0.01}
    srows = []
    for day, d in snaps_all.items():
        for k in ["vol"] + NAMES:
            if k == "name":
                dual_sum = d["name"]
                srows.append({"day": day, "limit": k, "bound": LIMITS[k], "names_binding": d["name_binding"], "dual_sum": dual_sum, "annual_bps_per_unit": dual_sum * unit[k] * 252 * 1e4 / max(d["name_binding"], 1)})
            elif k == "sector":
                srows.append({"day": day, "limit": k, "bound": LIMITS[k], "names_binding": 0, "dual_sum": d["sector_max"], "annual_bps_per_unit": d["sector_max"] * unit[k] * 252 * 1e4})
            else:
                srows.append({"day": day, "limit": k, "bound": VOL_TARGET if k == "vol" else LIMITS[k], "names_binding": 0, "dual_sum": d[k], "annual_bps_per_unit": d[k] * unit[k] * 252 * 1e4})
    C.save_csv("con_shadow_snapshot", pd.DataFrame(srows), float_format="%.5g")
    C.save_csv("con_binding_by_day", binding, float_format="%.6g")
    C.save_csv("con_curves_monthly", C.monthly_growth({"ALL OFF": books["ALL OFF"], "ALL ON": books["ALL ON"]}), index=True, float_format="%.4f")
    ok, msg = reg.verify()
    assert ok, msg
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print(summ.round(3).to_string(index=False))
    print(loo.round(3).to_string(index=False))
    print(pd.DataFrame(srows).round(4).to_string(index=False))
    ci = (binding.day >= 1335) & (binding.day < 1380)
    ce = (binding.day >= START) & ~ci
    shr = {k: (round(100 * float(v[ci].mean())), round(100 * float(v[ce].mean()))) for k, v in bnd.items()}
    print("share of solves where the limit is used up: (crash window, everything else):", shr)
    print("sum of single prices", round(single, 3), "vs total alpha lost to ALL ON", round(total, 3), "| mean vol used crash/else", round(float(binding.vol_used[ci].mean()), 3), round(float(binding.vol_used[ce].mean()), 3),
          "| gross exposure mean crash/else", round(float(binding.gross_exposure[ci].mean()), 3), round(float(binding.gross_exposure[ce].mean()), 3))
    C.save_json("con_summary_extra", {"binding_share_crash_vs_rest_pct": shr, "sum_of_single_alpha_prices_pct": single, "total_alpha_lost_all_on_vs_all_off_pct": total,
                                       "alpha_scale_assumption": K_ALPHA, "limits": LIMITS, "vol_target": VOL_TARGET, "failed_solves_total": int(summ.failed_solves.sum()),
                                       "solves_per_run": int(summ.solves.iloc[0])})
    print("registry:", msg, reg.anchor(), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
