"""I8.6 lab: construct a book from the bake-off winners. Sizing honestly, one tape, six limits, a capacity band, effective bets and the first rows of a risk log.

Run (needs cvxpy; about 6 minutes, deterministic; run i8_streams.py first, and every earlier i8_*.py if you want the N ledger to cover all lessons):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn --with cvxpy \
        python course_lab/experiments/i8_book.py

THE WINNERS. Under policy-v1 nothing was promoted. Two books were HELD: event drift (net 1.53, SIMULATED extension) and momentum 120/5 (net 0.54). The other five were killed and get zero.
A book of two HOLDs is a PAPER book: this lab sizes it as if it ran, and the verdict stays HOLD until each sleeve earns a promotion on its own evidence.

STEP 1 SIZING (streams, risk shares). Momentum's 0.54 is thin and 64.2% of its gross profit comes from 151 delisting days (lesson I4.1): with the delisting return set to 0% its net
  Sharpe is -0.23; across ten fresh markets (seeds 201-210) its median is 0.13 (the policy's own ten, seeds 101-110, give 0.40). Event drift runs on a world whose premium WE assumed:
  with the premium halved its net Sharpe is 0.42. So the sizing is chosen against four worlds, not one:
      W0 as simulated | W1 momentum without its delisting windfall | W2 event premium halved | W3 both
  Rule, fixed before the run: put a share x of the book's VARIANCE in momentum (the rest in event drift) and pick the x on a 5% grid that MINIMISES THE MAXIMUM REGRET, where regret in a
  world = (best Sharpe any x achieves in that world) - (Sharpe at this x). Compared with: equal capital, equal risk (x = 50%), and Sharpe-proportional risk at the headline numbers.
STEP 2 ONE TAPE. The bake-off ran the sleeves in different worlds. A book needs one tape: here the Ground-Truth Market PLUS the I4.5 event extension, in which momentum scores a net Sharpe of
  0.41 (not 0.54: the extension adds jumps to the returns its signal reads). Sleeve weights come from the factory (momentum_120_5 and the I4.5 event book).
STEP 3 THE BOOK. target_t = k_m * momentum_weights_t + k_e * event_weights_t, where the scale factors turn the risk shares into a 6% book volatility (stand-alone sleeve volatilities on
  this tape; a static design-time convenience, flagged). Then the same six limits as lesson I8.3 are applied by cvxpy as a PROJECTION: the closest book (least squares) that respects
  gross <= 2.0, |net| <= 2%, |beta| <= 0.05, |sector net| <= 3%, |name| <= 1.5%, and a turnover cap per day of twice the naive combination's average daily turnover. Solver CLARABEL, status read.
STEP 4 THE REPORT. Net Sharpe, 2x costs, drawdown, turnover; which limits bind; capacity by the I7.6 method (the smaller of three break points); effective bets; the policy-v1 lines that can be
  recomputed for a book (net Sharpe, bootstrap interval, 2x costs, t-statistic, DSR at the N ledger); a predicted-versus-realised risk log (first rows).

Outputs (course_lab/outputs/L2/i8/)
  book_worlds.csv         Sharpe of the two-sleeve mix in each world at each momentum risk share, and the regret of each share
  book_sizing.json        the chosen share, the alternatives, the stripped-delisting and fresh-market evidence, the scale factors, risk shares and effective bets
  book_breaches.csv       the six limits against each winner ALONE (unit scale, as the bake-off ran it) and against the naive sum: share of days each limit is broken
  book_summary.json       the book's tear sheet (naive, projected, projected at 2x costs), binding shares, TC proxy, capacity, policy lines, N ledger, risk-log summary
  book_curves_monthly.csv growth of $1: the projected book, the naive sum, each sleeve (scaled), the market
  book_risk_log.csv       one row per quarter: predicted volatility (diagonal model, from the weights held), history-based prediction, realised volatility, ratios, flag
  book_capacity.csv       the three capacities under the four scenarios of lesson I7.6
  trials_i8_6.jsonl       every book variant tried in this lab, fixed-clock registry
Simulated data. Nothing here is a real-world number.
"""
from __future__ import annotations

import json
import math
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

import gtm  # noqa: E402
import i4_events as EV  # noqa: E402
import i4_momentum as MOM  # noqa: E402
from evalkit import deflated_sharpe_report, sharpe_ci  # noqa: E402
from factory import Context, FactoryConfig, FeatureCache, GTMExecution, TrialRegistry, evaluate, momentum_120_5, panel_from_gtm  # noqa: E402
from factory.data import GTMData  # noqa: E402
from i7_capacity_report import capacity_set  # noqa: E402
from i7_common import trailing_vol  # noqa: E402
from i8_constraints import LIMITS, trailing_beta  # noqa: E402

warnings.filterwarnings("ignore")
BOOK_VOL = 0.06
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


# ---------------------------------------------------------------------------
# step 1: sizing against four worlds
# ---------------------------------------------------------------------------
def mix(m, e, x):
    """Two uncorrelated streams combined so that momentum carries a share x of the variance. Returns the daily series of the unit-risk mix."""
    sm, se = m.std(ddof=1), e.std(ddof=1)
    return math.sqrt(x) * m / sm + math.sqrt(1 - x) * e / se


def sizing(S, g, cfg, panel):
    p = dict(EV.PARAMS, jump=EV.PARAMS["jump"] / 2, drift=EV.PARAMS["drift"] / 2)
    g_h, ev_h = EV.build_world(g, p=p)
    ts_h = evaluate(EV.event_strategy(ev_h, g.r.shape, "timestamp", EV.HOLD_HONEST, world="half_premium"), cfg, data=panel_from_gtm(g_h), cache=FeatureCache())
    ev_half = ts_h.net_returns
    worlds = {"W0 as simulated": (S.momentum.to_numpy(), S.event_drift.to_numpy()), "W1 momentum without its delisting windfall": (S.momentum_delist0.to_numpy(), S.event_drift.to_numpy()),
              "W2 event premium halved": (S.momentum.to_numpy(), ev_half), "W3 both haircuts": (S.momentum_delist0.to_numpy(), ev_half)}
    tab = pd.DataFrame({k: [C.sharpe(mix(m, e, x)) for x in GRID] for k, (m, e) in worlds.items()}, index=GRID)
    regret = tab.max(axis=0) - tab
    rows = tab.copy()
    rows.columns = [f"sharpe__{c}" for c in rows.columns]
    for c in regret.columns:
        rows[f"regret__{c}"] = regret[c]
    rows["max_regret"] = regret.max(axis=1)
    rows.index.name = "momentum_variance_share"
    xs = float(GRID[int(np.argmin(rows["max_regret"].to_numpy()))])
    info = {"world_sharpes": {k: {"momentum": C.sharpe(m), "event": C.sharpe(e), "correlation": float(np.corrcoef(m, e)[0, 1])} for k, (m, e) in worlds.items()}, "event_half_premium_net_sharpe_2x": ts_h.cost_net_sharpe["2x"]}
    return rows, xs, info, worlds


# ---------------------------------------------------------------------------
# step 3: the projection layer (cvxpy, DPP)
# ---------------------------------------------------------------------------
class Projection:
    def __init__(self, n, n_sec=10):
        self.w = cp.Variable(n)
        self.tgt, self.beta, self.wprev = (cp.Parameter(n) for _ in range(3))
        self.ub, self.c = cp.Parameter(n, nonneg=True), cp.Parameter(n, nonneg=True)
        self.S = cp.Parameter((n_sec, n))
        self.p = {k: cp.Parameter(nonneg=True) for k in ("gross", "net", "beta", "sector", "turnover")}
        w = self.w
        self.cons = {"gross": [cp.norm1(w) <= self.p["gross"]], "net": [cp.sum(w) <= self.p["net"], -cp.sum(w) <= self.p["net"]],
                     "beta": [self.beta @ w <= self.p["beta"], -(self.beta @ w) <= self.p["beta"]], "sector": [self.S @ w <= self.p["sector"], -(self.S @ w) <= self.p["sector"]],
                     "name": [w <= self.ub, -w <= self.ub], "turnover": [cp.norm1(w - self.wprev) <= self.p["turnover"]]}
        # least squares to the target, plus (optionally) an L1 price on every trade: a no-trade zone around what is held (lesson I7.5). With c = 0 it is the plain projection.
        self.prob = cp.Problem(cp.Minimize(cp.sum_squares(100.0 * (w - self.tgt)) + cp.norm1(cp.multiply(self.c, w - self.wprev))), [c for v in self.cons.values() for c in v])

    def solve(self, tgt, beta, S, elig, wprev, lim, cvec):
        self.tgt.value, self.beta.value, self.S.value, self.wprev.value, self.c.value = tgt, beta, S, wprev, cvec
        for k in ("gross", "net", "beta", "sector", "turnover"):
            self.p[k].value = lim[k]
        self.ub.value = np.where(elig, lim["name"], 0.0)
        try:
            self.prob.solve(solver=cp.CLARABEL)
            return self.prob.status in ("optimal", "optimal_inaccurate") and self.w.value is not None
        except cp.error.SolverError:
            return False


def project_book(g, panel, target, lim, no_trade=0.0):
    """no_trade = half-width of the no-trade zone for a median-cost name, as a share of capital (0.001 = 0.1%). The L1 price per name is 2e4 x no_trade x (its half-spread / the average
    half-spread): the quadratic term has curvature 2e4, so a name is left alone while |held - target| < no_trade (lesson I7.5's c / a rule)."""
    T, N = target.shape
    beta = trailing_beta(g)
    elig = panel.pit
    layer = Projection(N)
    hs = np.nan_to_num(g.half_spread_bps, nan=0.0)
    hs_mean = float(hs[panel.pit].mean())
    W, last, fails, solves = np.zeros((T, N)), np.zeros(N), 0, 0
    rows = []
    first = START - 60
    prev_tg = np.zeros(N)
    for t in range(T):
        if t < first:
            continue
        m = elig[t] & np.isfinite(beta[t])
        wp = np.where(elig[t], last, 0.0)
        if not m.any():
            W[t] = last = wp
            continue
        tg = np.where(m, target[t], 0.0)
        Sx = np.zeros((10, N))
        for s in range(10):
            Sx[s] = ((g.sector[t] == s) & m).astype(float)
        solves += 1
        bt = np.where(m, beta[t], 1.0)
        cvec = 2e4 * no_trade * hs[t] / hs_mean
        ntn = float(np.abs(tg - prev_tg).sum())
        prev_tg = tg
        if layer.solve(tg, bt, Sx, m, wp, lim, cvec):
            w = layer.w.value.copy()
            w[~m] = 0.0
            last = w
            if t >= START:
                rows.append({"day": t, "gross": float(np.abs(w).sum()), "net": float(w.sum()), "beta": float(bt @ w), "sector": float(np.abs(Sx @ w).max()), "names_at_cap": int((np.abs(w) >= lim["name"] - 1e-7).sum()),
                             "turnover": float(np.abs(w - wp).sum()), "naive_gross": float(np.abs(tg).sum()), "naive_net": float(tg.sum()), "naive_beta": float(bt @ tg), "naive_sector": float(np.abs(Sx @ tg).max()),
                             "naive_names_over_cap": int((np.abs(tg) > lim["name"] + 1e-9).sum()), "naive_turnover": ntn,
                             "gap_l1": float(np.abs(w - tg).sum())})
        else:
            fails += 1
            last = wp
        W[t] = last
    return W, pd.DataFrame(rows), fails, solves


def main():
    t0 = time.time()
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_6")
    S = C.streams()
    cfg = FactoryConfig(cost_mult=1.0)
    panel0 = GTMData().load(cfg)
    g0 = panel0.g

    # ---- step 1
    rows, x_star, sinfo, worlds = sizing(S, g0, cfg, panel0)
    C.save_csv("book_worlds", rows, index=True, float_format="%.4f")
    SR = {"momentum_headline": C.sharpe(S.momentum), "event_headline": C.sharpe(S.event_drift)}
    x_headline = SR["momentum_headline"] ** 2 / (SR["momentum_headline"] ** 2 + SR["event_headline"] ** 2)       # Sharpe-proportional volatility weights = Sharpe-squared variance shares
    alts = {"equal risk (x = 50%)": 0.5, "Sharpe-proportional at the headline numbers": float(GRID[np.argmin(np.abs(GRID - x_headline))]), "minimum-regret (chosen)": x_star, "event drift only (x = 0)": 0.0}
    alt_rows = []
    for name, x in alts.items():
        alt_rows.append({"policy": name, "momentum_variance_share_pct": 100 * x, **{f"sharpe__{k}": C.sharpe(mix(m, e, x)) for k, (m, e) in worlds.items()},
                         "max_regret": float(rows.loc[x, "max_regret"])})
        C.log_trial(reg, "I8.6", f"sleeve_mix__{name}", C.sharpe(mix(*worlds["W0 as simulated"], x)), tape="GTM seed 3, sleeves in their own worlds", momentum_variance_share=x)
    alt = pd.DataFrame(alt_rows)
    C.save_csv("book_policies", alt, float_format="%.4f")

    # ---- step 2: one tape
    g_ev, events = EV.build_world(g0)
    pw = panel_from_gtm(g_ev)
    ctx = Context(pw, cfg, cfg.rng())
    cache = FeatureCache()
    mom_st, evt_st = momentum_120_5(), EV.event_strategy(events, g0.r.shape, "timestamp", EV.HOLD_HONEST)
    ts_m, ts_e = evaluate(mom_st, cfg, data=pw, cache=cache), evaluate(evt_st, cfg, data=pw, cache=cache)
    Wm, We = MOM.strategy_weights(mom_st, pw, cfg), MOM.strategy_weights(evt_st, pw, cfg)
    sig_m, sig_e = float(ts_m.net_returns.std(ddof=1)), float(ts_e.net_returns.std(ddof=1))
    corr_tape = float(np.corrcoef(ts_m.net_returns, ts_e.net_returns)[0, 1])
    # scale factors: book volatility 6%, momentum carries x of the variance (uncorrelated sleeves)
    v_m, v_e = BOOK_VOL / math.sqrt(252) * math.sqrt(x_star), BOOK_VOL / math.sqrt(252) * math.sqrt(1 - x_star)
    k_m, k_e = v_m / sig_m, v_e / sig_e
    target = k_m * Wm + k_e * We
    naive = gtm.pnl_from_weights(g_ev, target, "t+1_open", 1.0)
    naive2 = gtm.pnl_from_weights(g_ev, target, "t+1_open", 2.0)
    avg_daily_turn = float(naive["turnover"][START:].mean())
    lim = {**LIMITS, "turnover": round(2 * avg_daily_turn, 2)}
    print(f"x*={x_star}  k_m={k_m:.3f} k_e={k_e:.3f}  naive net {C.sharpe(naive['net'][START:]):.2f}  turnover cap/day {lim['turnover']}  {time.time() - t0:.0f}s", flush=True)

    # ---- step 3: project. Variant 1: plain least squares. Variant 2: the same with a no-trade zone (chosen AFTER seeing variant 1's cost drag, so both are counted in N)
    W1, bind1, fails1, solves1 = project_book(g_ev, pw, target, lim, no_trade=0.0)
    f1 = gtm.pnl_from_weights(g_ev, W1, "t+1_open", 1.0)
    print(f"plain projection net {C.sharpe(f1['net'][START:]):.2f} gross {C.sharpe(f1['gross'][START:]):.2f} turnover {f1['turnover'][START:].mean() * 252:.1f}x  {time.time() - t0:.0f}s", flush=True)
    NO_TRADE = 0.001
    W, bind, fails, solves = project_book(g_ev, pw, target, lim, no_trade=NO_TRADE)
    fin = gtm.pnl_from_weights(g_ev, W, "t+1_open", 1.0)
    fin2 = gtm.pnl_from_weights(g_ev, W, "t+1_open", 2.0)
    net, net2, gross = fin["net"][START:], fin2["net"][START:], fin["gross"][START:]
    print(f"projected with no-trade zone net {C.sharpe(net):.2f}  2x {C.sharpe(net2):.2f}  fails {fails}/{solves}  {time.time() - t0:.0f}s", flush=True)
    C.log_trial(reg, "I8.6", "book__naive_sum_of_sleeves", C.sharpe(naive["net"][START:]), tape="GTM + I4.5 events", limits="none")
    C.log_trial(reg, "I8.6", "book__projected_six_limits_least_squares", C.sharpe(f1["net"][START:]), tape="GTM + I4.5 events", limits=lim, no_trade_zone=0.0)
    C.log_trial(reg, "I8.6", "book__projected_six_limits_no_trade_zone", C.sharpe(net), tape="GTM + I4.5 events", limits=lim, no_trade_zone=NO_TRADE)
    t1 = C.tear(f1["net"][START:])
    plain = {"net_sharpe": C.sharpe(f1["net"][START:]), "gross_sharpe": C.sharpe(f1["gross"][START:]), "net_sharpe_2x": C.sharpe(gtm.pnl_from_weights(g_ev, W1, "t+1_open", 2.0)["net"][START:]), "turnover_x": float(f1["turnover"][START:].mean() * 252),
             "cost_drag_pct": float(f1["cost"][START:].mean() * 252 * 100), "tear": t1, "failed_solves": fails1, "solves": solves1}

    # sleeve nets on the tape, scaled
    m_net, e_net = k_m * ts_m.net_returns, k_e * ts_e.net_returns
    mk = g_ev.mkt[START:]
    C.save_csv("book_curves_monthly", C.monthly_growth({"book (six limits, no-trade zone)": net, "plain projection": f1["net"][START:], "naive sum of sleeves": naive["net"][START:], "momentum sleeve (scaled)": m_net, "event sleeve (scaled)": e_net, "market": mk}), index=True, float_format="%.4f")

    # breaches: each winner ALONE (as the bake-off ran it, unit scale), and the two together
    beta_all = trailing_beta(g_ev)

    def breach_stats(Wm_):
        Wm_ = np.nan_to_num(Wm_)
        live = (np.abs(Wm_).sum(axis=1) > 0) & (np.arange(len(Wm_)) >= START)
        bt = np.where(np.isfinite(beta_all), beta_all, 1.0)
        sec = np.stack([((g_ev.sector == s) * Wm_).sum(axis=1) for s in range(10)], axis=1)
        tur = np.concatenate([[0.0], np.abs(np.diff(Wm_, axis=0)).sum(axis=1)])
        st = {"gross": np.abs(Wm_).sum(axis=1) > lim["gross"] + 1e-9, "net": np.abs(Wm_.sum(axis=1)) > lim["net"] + 1e-9, "beta": np.abs((Wm_ * bt).sum(axis=1)) > lim["beta"] + 1e-9,
              "sector": np.abs(sec).max(axis=1) > lim["sector"] + 1e-9, "name": (np.abs(Wm_) > lim["name"] + 1e-9).sum(axis=1) > 0, "turnover": tur > lim["turnover"] + 1e-9}
        return {k: 100 * float(v[live].mean()) for k, v in st.items()}
    bm, be, bc = breach_stats(Wm), breach_stats(We), breach_stats(target)
    breaches = pd.DataFrame([{"limit": k + (" (per day)" if k == "turnover" else ""), "bound": lim[k], "momentum_alone_days_broken_pct": bm[k], "event_alone_days_broken_pct": be[k], "combined_naive_days_broken_pct": bc[k]} for k in ("gross", "net", "beta", "sector", "name", "turnover")])
    C.save_csv("book_breaches", breaches, float_format="%.3f")
    used = {"gross": float((bind.gross >= lim["gross"] - 1e-4).mean()), "net": float((bind.net.abs() >= lim["net"] - 1e-5).mean()), "beta": float((bind.beta.abs() >= lim["beta"] - 1e-5).mean()),
            "sector": float((bind.sector >= lim["sector"] - 1e-5).mean()), "name": float((bind.names_at_cap > 0).mean()), "turnover": float((bind.turnover >= lim["turnover"] - 1e-4).mean())}
    naive_extra = {"names_over_cap_avg_per_day": float(bind.naive_names_over_cap.mean()), "names_over_cap_max": int(bind.naive_names_over_cap.max()), "net_abs_avg": float(bind.naive_net.abs().mean()), "net_abs_max": float(bind.naive_net.abs().max()),
                   "beta_abs_avg": float(bind.naive_beta.abs().mean()), "beta_abs_max": float(bind.naive_beta.abs().max()), "sector_max_avg": float(bind.naive_sector.mean()), "sector_max_max": float(bind.naive_sector.max()),
                   "gross_max": float(bind.naive_gross.max())}

    # ---- capacity by the I7.6 method, on the projected book's executed weights
    fills = GTMExecution().run(pw, W, FactoryConfig(cost_mult=1.0))
    cap = capacity_set(g_ev, fills, "winners_book")
    C.save_csv("book_capacity", cap["caps"], float_format="%.5g")

    # ---- effective bets (sleeve level) and risk shares
    cov2 = np.cov(np.vstack([m_net, e_net]))
    w2 = np.array([1.0, 1.0])
    rs = C.risk_shares(w2, cov2)
    enb2 = C.enb_weighted(w2, cov2)

    # ---- policy lines that can be recomputed for a book
    ci = sharpe_ci(net, n_boot=5000, seed=20261026)
    n_ledger = {"strategy_level_bake_off": 236}
    total = 236
    for lesson in ("i8_1", "i8_2", "i8_3", "i8_4", "i8_5"):
        pth = os.path.join(C.OUT, f"trials_{lesson}.jsonl")
        if os.path.exists(pth):
            rg = TrialRegistry(pth)
            ok, msg = rg.verify()
            assert ok, msg
            n_ledger[f"I8.{lesson[-1]} portfolio-construction variants"] = rg.n
            total += rg.n
    n_ledger["I8.6 this lab (rows so far)"] = reg.n + 0
    ok, msg = reg.verify()
    n_book = total + reg.n
    ev_fam = pd.read_csv(os.path.join(C.I4, "fam_events.csv")).filter(regex="^event_timestamp")
    mo_fam = pd.read_csv(os.path.join(C.I4, "fam_momentum.csv"))
    sh = lambda df: df.apply(lambda c: c.mean() / c.std(ddof=1) * np.sqrt(252)).to_numpy()   # noqa: E731
    d_ev = deflated_sharpe_report(net, sh(ev_fam), n_trials=n_book)
    d_mo = deflated_sharpe_report(net, sh(mo_fam), n_trials=n_book)
    t = C.tear(net)
    tn = C.tear(naive["net"][START:])
    # ---- risk log (R3 6-A): diagonal-model prediction from the weights held, a history-based prediction, and the realised value over the next 63 days
    sig = trailing_vol(g_ev)
    qrows = []
    bk = fin["net"]
    for q0 in range(START + 126, len(bk) - 63, 63):
        w = W[q0 - 1]                                              # the book held at the start of the quarter (decided the close before)
        pred_diag = float(np.sqrt(((w * sig[q0 - 1]) ** 2).sum()) * np.sqrt(252))
        pred_hist = float(bk[q0 - 126:q0].std(ddof=1) * np.sqrt(252))
        real = float(bk[q0:q0 + 63].std(ddof=1) * np.sqrt(252))
        qrows.append({"quarter_start_day": q0, "year": f"Y{(q0 - START) // 252 + 1:02d}", "predicted_vol_diagonal_pct": 100 * pred_diag, "predicted_vol_history_pct": 100 * pred_hist, "realised_vol_pct": 100 * real,
                      "ratio_realised_over_diagonal": real / pred_diag if pred_diag > 0 else float("nan"), "ratio_realised_over_history": real / pred_hist if pred_hist > 0 else float("nan")})
    rl = pd.DataFrame(qrows)
    rl["flag"] = np.where((rl.ratio_realised_over_diagonal > 1.25) | (rl.ratio_realised_over_diagonal < 0.8), "OUTSIDE 0.8-1.25", "ok")
    C.save_csv("book_risk_log", rl, float_format="%.4f")

    summary = {
        "x_star_momentum_variance_share": x_star, "scale_factors": {"momentum": k_m, "event": k_e}, "book_vol_target_pct": 100 * BOOK_VOL,
        "tape": {"momentum_net_sharpe_on_tape": ts_m.net["sharpe"], "event_net_sharpe_on_tape": ts_e.net["sharpe"], "momentum_vol_pct": ts_m.net["vol_pct"], "event_vol_pct": ts_e.net["vol_pct"],
                 "correlation_of_sleeves": corr_tape, "momentum_gross_exposure_x": float(np.abs(Wm[START:]).sum(axis=1).mean()), "event_gross_exposure_x": float(np.abs(We[START:]).sum(axis=1).mean())},
        "limits": lim, "no_trade_zone": NO_TRADE, "plain_projection": plain, "breaches_pct_days": {"momentum_alone": bm, "event_alone": be, "combined_naive": bc}, "naive_breach_sizes": naive_extra, "naive": {"net_sharpe": C.sharpe(naive["net"][START:]), "net_sharpe_2x": C.sharpe(naive2["net"][START:]), "tear": tn, "turnover_x": float(naive["turnover"][START:].mean() * 252),
                                  "avg_gross": float(np.abs(target[START:]).sum(axis=1).mean()), "avg_daily_turnover": avg_daily_turn},
        "book": {"gross_sharpe": C.sharpe(gross), "net_sharpe": C.sharpe(net), "net_sharpe_2x": C.sharpe(net2), "tear": t, "turnover_x": float(fin["turnover"][START:].mean() * 252),
                 "cost_drag_pct": float(fin["cost"][START:].mean() * 252 * 100), "avg_gross": float(np.abs(W[START:]).sum(axis=1).mean()), "failed_solves": fails, "solves": solves,
                 "avg_l1_gap_to_naive": float(bind.gap_l1.mean()), "share_of_naive_gross_kept": float(bind.gross.mean() / bind.naive_gross.mean()),
                 "naive_cost_drag_pct": float(naive["cost"][START:].mean() * 252 * 100)},
        "share_of_days_limit_used_up": used, "market_sharpe_same_days": C.sharpe(mk),
        "sleeve_risk_shares_pct": {"momentum": 100 * float(rs[0]), "event": 100 * float(rs[1])}, "effective_bets": enb2,
        "capacity": {"binding": cap["binding"], "parts_musd": cap["parts"], "tell_the_allocator_musd": cap["tell"], "band_musd": [cap["tell"] / 2, cap["tell"]], "window_edge_musd": cap["window_edge"],
                     "break_even_base_y05_musd": float(cap["caps"][(cap["caps"].y == 0.5) & (cap["caps"].scenario == "base")].break_even_aum_musd.iloc[0]),
                     "dollar_max_base_y05_musd": float(cap["caps"][(cap["caps"].y == 0.5) & (cap["caps"].scenario == "base")].dollar_max_aum_musd.iloc[0]), "gross_mean_pct": cap["gross_mean"], "spread_drag_pct": cap["spread"]},
        "policy_lines": {"net_sharpe": C.sharpe(net), "baseline": 0.5, "ci_95": [ci["lo"], ci["hi"]], "net_sharpe_2x": C.sharpe(net2), "t_stat": d_ev["t_stat"], "n_ledger": n_ledger, "n_book": n_book,
                         "dsr_event_family_dispersion": d_ev["dsr"], "dsr_momentum_family_dispersion": d_mo["dsr"], "sr0_event_family": d_ev["sr0_annual"], "sr0_momentum_family": d_mo["sr0_annual"], "registry_verify_i8_6": msg},
        "risk_log": {"quarters": len(rl), "mean_ratio_diagonal": float(rl.ratio_realised_over_diagonal.mean()), "median_ratio_diagonal": float(rl.ratio_realised_over_diagonal.median()),
                     "mean_ratio_history": float(rl.ratio_realised_over_history.mean()), "share_outside_band_pct": 100 * float((rl.flag != "ok").mean()), "worst_ratio": float(rl.ratio_realised_over_diagonal.max())},
        "sizing_alternatives": alt.to_dict("records"), "sizing_extra": sinfo,
    }
    C.save_json("book_summary", summary)
    # sizing evidence file (the numbers quoted in the lesson)
    mom_ev = json.load(open(os.path.join(C.I4, "mom_delist_attribution.json")))
    fresh = pd.read_csv(os.path.join(C.I4, "mom_seeds.csv")).net_sharpe.to_numpy()
    conf = pd.read_csv(os.path.join(C.I4, "bakeoff_confirmation.csv"))["momentum 120/5"].to_numpy()
    C.save_json("book_sizing", {"chosen_momentum_variance_share": x_star, "policies": alt.to_dict("records"), "momentum_evidence": {
        "share_of_gross_pnl_from_151_delisting_days_pct": mom_ev["share_of_gross_pnl_from_delisting_days_pct"], "net_sharpe_delisting_0pct": mom_ev["scenario_delisting_return_0pct"]["net_sharpe"],
        "net_sharpe_delisting_minus30pct": mom_ev["scenario_delisting_return_minus30pct"]["net_sharpe"], "fresh_median_seeds_201_210": float(np.median(fresh)), "fresh_median_seeds_101_110_policy": float(np.median(conf)),
        "fresh_median_pooled_20": float(np.median(np.concatenate([fresh, conf]))), "fresh_positive_201_210": int((fresh > 0).sum()), "fresh_positive_101_110": int((conf > 0).sum())},
        "event_evidence": sinfo, "tape": summary["tape"], "scale_factors": summary["scale_factors"], "sleeve_risk_shares_pct": summary["sleeve_risk_shares_pct"], "effective_bets_sleeve_level": enb2})
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(rows.round(2).to_string())
    print(alt.round(2).to_string(index=False))
    print(breaches.round(1).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sizing_alternatives", "sizing_extra")}, indent=1, default=float)[:6500])
    print(rl.head(6).round(2).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
