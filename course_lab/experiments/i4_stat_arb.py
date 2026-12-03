"""I4.3 experiment: statistical arbitrage. Residual reversal, half-life, and pairs (with the multiple-testing bill).

Run (numpy + pandas only; about 3 minutes, deterministic; every run goes through course_lab/factory with a fixed-clock registry):
    python3 course_lab/experiments/i4_stat_arb.py

Ground-Truth Market, seed 3, evaluation from index 252. The planted truth: ONE mean-reversion effect, in the 5-day IDIOSYNCRATIC return
(k_rev = 0.010 sigma-units per day times the cross-sectional z-score of the stock's last-5-day idiosyncratic return). No pair of stocks is
cointegrated: every stock's idiosyncratic return is an independent random walk plus that weak reversal. So every 'cointegrated pair' found
below is a false positive by construction, and we can count them.

  A  residual reversal   minus the last-5-day return, with the market (rolling 126-day beta) and the sector mean taken out. Rebalanced every
                         1-5 days, all stocks or the large-cap half. Edge per unit traded against cost per unit traded; break-even cost multiple.
  B  half-life           (i) how fast the signal's rank IC decays by lag, raw vs residual; (ii) the textbook Ornstein-Uhlenbeck half-life of
                         a cumulative residual estimated on 60-day windows, on the real residuals and on shuffled ones (a null)
  C  pairs               formation: 252 days, every sector pair, Engle-Granger t-statistic with a Monte Carlo critical value (about 70,000 pairs of independent
                         random walks). How many pairs pass? How many of those pass again in the next 252 days? Then trade the 20 best pairs for 126 days
                         (entry |z| = 2, exit 0.5, stop 4, time stop) through the factory, at 1x and 2x costs. One BUG CONTROL: the same book with the pairs
                         picked on a window that includes the days they are then traded (hindsight).
Outputs (course_lab/outputs/L2/i4/): statarb_ladder.csv statarb_ic_by_lag.csv statarb_halflife.json statarb_pairs_formation.csv   statarb_summary.json fam_statarb.csv trials_i4_3.jsonl
Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT, lag  # noqa: E402
from factory import FactoryConfig, FeatureCache, Strategy, evaluate  # noqa: E402
from factory.contracts import Context, Panel  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.parts import DecileLongShort, PassThrough  # noqa: E402
from factory.testing import perturbation_gap, truncate_panel  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# residual reversal
# ---------------------------------------------------------------------------
def sector_demean(a: np.ndarray, sector: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    ok = valid & np.isfinite(a)
    for s in range(int(sector.max()) + 1):
        m = (sector == s) & ok
        cnt = m.sum(axis=1, keepdims=True)
        mean = np.where(cnt > 0, np.where(m, a, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
        out = np.where(m, a - mean, out)
    return out


def rolling_beta(g, days: int = 126) -> np.ndarray:
    R, m = pd.DataFrame(g.r), pd.Series(g.mkt)
    return (R.rolling(days, min_periods=100).cov(m) / m.rolling(days, min_periods=100).var().to_numpy()[:, None]).to_numpy()


@dataclass(frozen=True)
class ResidualReversal:
    """Feature: minus the `window`-day return after taking out beta * the market's `window`-day return (rolling 126-day beta, known at t)
    and/or the sector mean. kind in {'raw', 'sector', 'beta_sector'}. Row t uses data up to the close of t."""
    window: int = 5
    kind: str = "beta_sector"
    version: str = "1"

    @property
    def name(self) -> str:
        return f"revres_{self.kind}_{self.window}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window, "kind": self.kind}

    @property
    def lookback(self) -> int:
        return 126 + self.window

    def compute(self, panel: Panel) -> np.ndarray:
        g = panel.g
        idx = panel.adj_index
        ret = idx / lag(idx, self.window) - 1
        uni = panel.pit & (g.age >= (130 if self.kind == "beta_sector" else self.window + 1))
        if self.kind == "raw":
            return np.where(uni, -ret, np.nan)
        if self.kind == "beta_sector":
            mk = pd.Series(np.cumprod(1 + g.mkt))
            mk_k = (mk / mk.shift(self.window) - 1).to_numpy()[:, None]
            ret = ret - np.nan_to_num(rolling_beta(g), nan=1.0) * mk_k
        res = sector_demean(ret, g.sector, uni)
        return -res


@dataclass(frozen=True)
class LargeCapHalf:
    """Signal: pass the score for stocks at or above the date's median market cap (decision-date cap), NaN elsewhere."""
    feature_name: str

    def score(self, ctx: Context, features):
        x = features[self.feature_name]
        cap = np.where(ctx.universe & np.isfinite(x), ctx.panel.g.cap_bn, np.nan)
        return np.where(cap >= np.nanmedian(cap, axis=1, keepdims=True), x, np.nan)


def reversal_strategy(kind: str, every: int, large: bool = False, window: int = 5) -> Strategy:
    f = ResidualReversal(window, kind)
    sig = LargeCapHalf(f.name) if large else PassThrough(f.name)
    return Strategy(name=f"rev_{kind}_{window}d_every{every}{'_largecap' if large else ''}", features=(f,), signal=sig,
                    portfolio=DecileLongShort(0.1, every), family="statarb")


FINALIST = lambda: reversal_strategy("beta_sector", 2, True)       # PRE-REGISTERED by the half-life budget rule (rebalance lag <= half-life / 2), not by results


# ---------------------------------------------------------------------------
# pairs
# ---------------------------------------------------------------------------
def eg_stats(L: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Engle-Granger on all pairs of the columns of L (W x m log prices): regress y_i on x_j with a constant, then the Dickey-Fuller t-statistic
    (no augmentation lags) of the residual. Returns (i, j, hedge ratio b, t-stat) for all i < j."""
    W, m = L.shape
    I, J, B, T_ = [], [], [], []
    Ld = L - L.mean(axis=0)
    for i in range(m - 1):
        y = Ld[:, i][:, None]
        X = Ld[:, i + 1:]
        b = (y * X).sum(axis=0) / (X * X).sum(axis=0)
        u = y - b * X                                    # residual (columns demeaned already)
        u1, du = u[:-1], u[1:] - u[:-1]
        u1d = u1 - u1.mean(axis=0)
        rho = (u1d * du).sum(axis=0) / (u1d * u1d).sum(axis=0)
        res = du - du.mean(axis=0) - rho * u1d
        se = np.sqrt((res * res).sum(axis=0) / (W - 3) / (u1d * u1d).sum(axis=0))
        I.append(np.full(X.shape[1], i))
        J.append(np.arange(i + 1, m))
        B.append(b)
        T_.append(rho / se)
    return np.concatenate(I), np.concatenate(J), np.concatenate(B), np.concatenate(T_)


def mc_critical_values(n_days: int = 252, n_pairs: int = 5000, seed: int = 4) -> dict:
    """Engle-Granger t-statistics for pairs of INDEPENDENT random walks: the null distribution, simulated."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_pairs // 50):
        L = np.cumsum(rng.standard_normal((n_days, 100)), axis=0)
        out.append(eg_stats(L[:, :2 * 50])[3][::7])
    t = np.concatenate(out)
    return {"n_sim_pairs": int(len(t)), "crit_1pct": float(np.quantile(t, 0.01)), "crit_5pct": float(np.quantile(t, 0.05)), "crit_10pct": float(np.quantile(t, 0.10))}


@dataclass
class PairPlan:
    """Pairs chosen at the close of formation day `d` (252 days of history). Frozen hedge ratio, intercept, mean and sd of the spread."""
    d: int
    i: np.ndarray
    j: np.ndarray
    b: np.ndarray
    a: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    tstat: np.ndarray
    half_life: np.ndarray


def plan_pairs(panel: Panel, d: int, crit: float, k: int = 20, form_len: int = 252, hold_len: int = 126) -> tuple[PairPlan | None, dict]:
    g = panel.g
    lw = np.log(panel.adj_index)
    lo, hi = d - form_len + 1, d + hold_len
    if hi >= g.sid.shape[0]:
        hi = g.sid.shape[0] - 1
    same = (g.sid[lo:hi + 1] == g.sid[d]).all(axis=0) & (g.sid[d] >= 0) & (g.age[d] >= form_len)
    cand, tested, passing = [], 0, 0
    for s in range(int(g.sector.max()) + 1):
        cols = np.flatnonzero(same & (g.sector[d] == s))
        if len(cols) < 5:
            continue
        L = lw[lo:d + 1][:, cols]
        i, j, b, t = eg_stats(L)
        tested += len(t)
        ok = (b > 0.2) & (b < 5.0)
        passing += int(((t < crit) & ok).sum())
        for q in np.flatnonzero(ok & (t < crit)):
            cand.append((t[q], cols[i[q]], cols[j[q]], b[q]))
    stats = {"d": d, "pairs_tested": tested, "pairs_passing_5pct": passing, "expected_by_chance_5pct": round(0.05 * tested, 0)}
    if not cand:
        return None, stats
    cand.sort()
    used, chosen = set(), []
    for t, ci, cj, b in cand:                                   # best t-stat first; each stock used once
        if ci in used or cj in used:
            continue
        used.update((ci, cj))
        chosen.append((t, ci, cj, b))
        if len(chosen) == k:
            break
    ii = np.array([c[1] for c in chosen])
    jj = np.array([c[2] for c in chosen])
    bb = np.array([c[3] for c in chosen])
    tt = np.array([c[0] for c in chosen])
    seg = lw[lo:d + 1]
    a = np.array([(seg[:, y] - b * seg[:, x]).mean() for y, x, b in zip(ii, jj, bb)])
    spread = np.stack([seg[:, y] - b * seg[:, x] - a_ for y, x, b, a_ in zip(ii, jj, bb, a)], axis=1)
    mu, sd = spread.mean(axis=0), spread.std(axis=0, ddof=1)
    hl = np.array([ou_half_life(spread[:, q]) for q in range(spread.shape[1])])
    # out-of-sample check of the SAME pairs in the next 252 days (where available)
    if d + 252 < g.sid.shape[0]:
        seg2 = lw[d + 1:d + 253]
        okc = same[ii] & same[jj] & (g.sid[d + 252][ii] == g.sid[d][ii]) & (g.sid[d + 252][jj] == g.sid[d][jj])
        L2 = np.stack([seg2[:, y] for y in ii] + [seg2[:, x] for x in jj], axis=1)
        pas = 0
        n_ok = 0
        for q in range(len(ii)):
            if not okc[q]:
                continue
            _, _, _, t2 = eg_stats(np.stack([seg2[:, ii[q]], seg2[:, jj[q]]], axis=1))
            n_ok += 1
            pas += int(t2[0] < crit)
        stats["chosen_pairs_retested_next_252d"] = n_ok
        stats["chosen_pairs_passing_again"] = pas
    stats["chosen"] = len(chosen)
    return PairPlan(d, ii, jj, bb, a, mu, sd, tt, hl), stats


def ou_half_life(x: np.ndarray) -> float:
    """AR(1) on a level series: x_t = c + phi x_{t-1} + e. Half-life = -ln 2 / ln phi; inf if phi >= 1 or phi <= 0."""
    x1, x2 = x[:-1], x[1:]
    x1d = x1 - x1.mean()
    phi = float((x1d * (x2 - x2.mean())).sum() / (x1d * x1d).sum())
    return float(-math.log(2) / math.log(phi)) if 0 < phi < 1 else float("inf")


@dataclass(frozen=True)
class PairsBook:
    """Portfolio: trade the planned pairs. z = (spread - mu) / sd with mu, sd frozen at formation; enter at |z| > entry, exit at |z| < exit,
    stop at |z| > stop (out until the window ends), time stop = 3 x formation half-life (5 to 40 days). Gross exposure 1.0 split over the open pairs' legs
    (the hedge ratio sets the legs). Formation every `hold_len` days from day `first_d`. Decisions at the close of t, filled at the next open."""
    entry: float = 2.0
    exit: float = 0.5
    stop: float = 4.0
    k: int = 20
    first_d: int = 504
    hold_len: int = 126
    crit: float = -3.34
    gross: float = 1.0
    hindsight: bool = False             # BUG CONTROL: pick the pairs on a window that INCLUDES the days they will be traded (an in-sample selection)

    @property
    def gross_cap(self) -> float:
        return 2.0

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        panel = ctx.panel
        g = panel.g
        T, N = g.sid.shape
        lw = np.log(panel.adj_index)
        W = np.zeros((T, N))
        d = self.first_d
        while d + 1 < T:
            d_plan = d + (self.hold_len if self.hindsight else 0)
            if d_plan >= T:
                break
            plan, _ = plan_pairs(panel, d_plan, self.crit, self.k, 252, self.hold_len)
            if plan is not None:
                end = min(d + self.hold_len, T - 1)
                n = len(plan.i)
                pos = np.zeros(n)
                age_in = np.zeros(n)
                dead = np.zeros(n, bool)
                tstop = np.clip(3 * np.where(np.isfinite(plan.half_life), plan.half_life, 40.0), 5, 40)
                for t in range(d + 1, end + 1):
                    z = (lw[t, plan.i] - plan.b * lw[t, plan.j] - plan.a - plan.mu) / plan.sd
                    alive = (g.sid[t, plan.i] == g.sid[d, plan.i]) & (g.sid[t, plan.j] == g.sid[d, plan.j]) & panel.pit[t, plan.i] & panel.pit[t, plan.j]
                    for q in range(n):
                        if dead[q] or not alive[q]:
                            pos[q] = 0.0
                            continue
                        if pos[q] == 0.0:
                            if z[q] > self.entry and z[q] < self.stop:
                                pos[q], age_in[q] = -1.0, 0
                            elif z[q] < -self.entry and z[q] > -self.stop:
                                pos[q], age_in[q] = 1.0, 0
                        else:
                            age_in[q] += 1
                            if abs(z[q]) < self.exit or age_in[q] > tstop[q]:
                                pos[q] = 0.0
                            elif abs(z[q]) > self.stop:
                                pos[q], dead[q] = 0.0, True
                    for q in range(n):
                        if pos[q] != 0.0:
                            share = self.gross / n / (1.0 + plan.b[q])
                            W[t, plan.i[q]] += pos[q] * share
                            W[t, plan.j[q]] -= pos[q] * plan.b[q] * share
            d += self.hold_len
        W = np.where(panel.pit, W, 0.0)
        return W


def pairs_strategy(entry: float = 2.0, crit: float = -3.34, hindsight: bool = False) -> Strategy:
    from factory.parts import NoSignal
    name = f"bug_pairs_hindsight_z{entry:g}" if hindsight else f"pairs_z{entry:g}"
    return Strategy(name=name, features=(), signal=NoSignal(), portfolio=PairsBook(entry=entry, crit=crit, hindsight=hindsight), family="statarb")


# ---------------------------------------------------------------------------
def rank_ic_by_lag(signal: np.ndarray, g, lags=range(1, 11)) -> list:
    valid = np.isfinite(signal)
    out = []
    for L in lags:
        y = np.where(lag(g.sid.astype(float), 0) == np.vstack([g.sid[L:], np.full((L, g.sid.shape[1]), -2)]), np.vstack([np.nan_to_num(g.r)[L:], np.zeros((L, g.r.shape[1]))]), np.nan)
        ok = valid & np.isfinite(y)
        a = pd.DataFrame(np.where(ok, signal, np.nan)).rank(axis=1).to_numpy()
        b = pd.DataFrame(np.where(ok, y, np.nan)).rank(axis=1).to_numpy()
        a, b = a - np.nanmean(a, axis=1, keepdims=True), b - np.nanmean(b, axis=1, keepdims=True)
        den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        ic = np.nansum(a * b, axis=1) / np.where(den > 0, den, np.nan)
        v = ic[START:][np.isfinite(ic[START:])]
        out.append((L, float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))))
    return out


def ic_half_life(ics: list) -> float:
    base = np.mean([x[1] for x in ics[:2]])
    for L, ic, _ in ics:
        if ic < 0.5 * base:
            return float(L)
    return float("inf")


def main() -> None:
    import json
    import time
    t0 = time.time()
    reg = C.fresh_registry("i4_3")
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    out: dict = {}

    # ---------- A. residual reversal ladder -------------------------------------------------------------------------------------
    rows, fam = [], {}
    variants = [("raw", 1, False), ("sector", 1, False), ("beta_sector", 1, False), ("raw", 3, False), ("beta_sector", 3, False),
                ("beta_sector", 1, True), ("beta_sector", 2, True), ("beta_sector", 3, True), ("beta_sector", 5, True)]
    for kind, every, large in variants:
        st = reversal_strategy(kind, every, large)
        ts = evaluate(st, cfg, data=panel, registry=reg, cache=cache)
        edge = ts.gross["cagr_pct"]                                                   # placeholder, replaced below by the mean-return edge
        ann_gross = float(ts.gross_returns.mean() * 252)
        ann_cost = ts.cost_drag_pct / 100
        turn = ts.turnover_x
        rows.append({"strategy": ts.strategy, "kind": kind, "rebalance_every": every, "large_cap_half": large, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"],
                     "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": turn, "cost_drag_pct": ts.cost_drag_pct,
                     "edge_bps_per_unit": round(ann_gross / turn * 1e4, 1), "cost_bps_per_unit": round(ann_cost / turn * 1e4, 1),
                     "break_even_cost_multiple": round(ann_gross / ann_cost, 2) if ann_cost > 0 else float("nan"), "max_dd_pct": ts.net["max_dd_pct"]})
        fam[ts.strategy] = ts.net_returns
        print(ts.headline(), rows[-1]["edge_bps_per_unit"], rows[-1]["cost_bps_per_unit"], rows[-1]["break_even_cost_multiple"], flush=True)
    ladder = pd.DataFrame(rows)
    C.save_csv("statarb_ladder", ladder)
    out["feature_perturbation_gap"] = {k: perturbation_gap(ResidualReversal(5, k), panel) for k in ("raw", "sector", "beta_sector")}

    # ---------- B. half-life -----------------------------------------------------------------------------------------------------
    ic_rows = []
    for kind in ("raw", "beta_sector"):
        sig = ResidualReversal(5, kind).compute(panel)
        ics = rank_ic_by_lag(sig, g)
        out[f"ic_half_life_days_{kind}"] = ic_half_life(ics)
        for L, ic, se in ics:
            ic_rows.append({"signal": kind, "lag_days": L, "rank_ic": round(ic, 5), "se": round(se, 5)})
    C.save_csv("statarb_ic_by_lag", pd.DataFrame(ic_rows), float_format="%.5f")
    # OU half-life of cumulative residuals in 60-day windows, real vs shuffled
    beta = np.nan_to_num(rolling_beta(g), nan=1.0)
    daily_res = np.nan_to_num(g.r) - beta * g.mkt[:, None]
    uni = panel.pit & (g.age >= 130)
    dm = sector_demean(np.where(uni, daily_res, np.nan), g.sector, uni)
    rng = np.random.default_rng(11)
    hl_real, hl_shuf = [], []
    for start in rng.integers(300, g.r.shape[0] - 70, size=60):
        seg = dm[start:start + 60]
        ok = np.isfinite(seg).all(axis=0) & (g.sid[start:start + 60] == g.sid[start]).all(axis=0)
        for c in np.flatnonzero(ok)[:60]:
            e = seg[:, c]
            hl_real.append(ou_half_life(np.cumsum(e)))
            hl_shuf.append(ou_half_life(np.cumsum(rng.permutation(e))))
    hl_real, hl_shuf = np.array(hl_real), np.array(hl_shuf)
    q = lambda a: [round(float(np.quantile(a[np.isfinite(a)], p)), 1) for p in (0.25, 0.5, 0.75)]
    out["ou_half_life"] = {"window_days": 60, "n_series": int(len(hl_real)), "real_residuals_q25_q50_q75": q(hl_real), "shuffled_residuals_q25_q50_q75": q(hl_shuf),
                           "share_with_finite_half_life_real_pct": round(100 * float(np.isfinite(hl_real).mean()), 1), "share_with_finite_half_life_shuffled_pct": round(100 * float(np.isfinite(hl_shuf).mean()), 1),
                           "share_under_10_days_real_pct": round(100 * float((hl_real < 10).mean()), 1), "share_under_10_days_shuffled_pct": round(100 * float((hl_shuf < 10).mean()), 1)}
    with open(os.path.join(OUT, "statarb_halflife.json"), "w") as f:
        json.dump({"ic_half_life": {k: v for k, v in out.items() if k.startswith("ic_half_life")}, "ou": out["ou_half_life"]}, f, indent=2)
    print("half-lives:", {k: v for k, v in out.items() if k.startswith("ic_half")}, out["ou_half_life"], flush=True)

    # ---------- C. pairs -----------------------------------------------------------------------------------------------------------
    crit = mc_critical_values()
    out["mc_critical_values"] = crit
    c5 = crit["crit_5pct"]
    forms = []
    d = 504
    while d + 127 < g.sid.shape[0]:
        plan, stats = plan_pairs(panel, d, c5)
        forms.append(stats)
        d += 126
    pf = pd.DataFrame(forms)
    C.save_csv("statarb_pairs_formation", pf)
    tot_tested = int(pf.pairs_tested.sum())
    tot_pass = int(pf.pairs_passing_5pct.sum())
    retested = int(pf.chosen_pairs_retested_next_252d.fillna(0).sum())
    again = int(pf.chosen_pairs_passing_again.fillna(0).sum())
    out["pairs_formation"] = {"formation_dates": len(forms), "pairs_tested_total": tot_tested, "passing_5pct_total": tot_pass, "share_passing_pct": round(100 * tot_pass / tot_tested, 2),
                              "expected_by_chance": round(0.05 * tot_tested), "true_cointegrated_pairs_planted": 0,
                              "chosen_pairs_retested_next_252d": retested, "chosen_pairs_passing_again": again, "share_passing_again_pct": round(100 * again / max(retested, 1), 1),
                              "first_formation": forms[0]}
    print("pairs formation:", out["pairs_formation"], flush=True)
    # one example pair: the best formation t-statistic at the first formation date, its spread (frozen hedge ratio, mean and sd) before and after formation
    plan0, _ = plan_pairs(panel, 504, c5)
    lw_ = np.log(panel.adj_index)
    q0 = 0
    zser = (lw_[:, plan0.i[q0]] - plan0.b[q0] * lw_[:, plan0.j[q0]] - plan0.a[q0] - plan0.mu[q0]) / plan0.sd[q0]
    rng_days = np.arange(504 - 251, 504 + 253)
    phase = np.where(rng_days <= 504, "formation (252 days)", "after formation")
    pd.DataFrame({"day": rng_days, "z": zser[rng_days], "phase": phase}).to_csv(os.path.join(OUT, "statarb_pair_example.csv"), index=False, float_format="%.3f")
    after = zser[505:757]
    out["pair_example"] = {"formation_day": 504, "formation_t_stat": round(float(plan0.tstat[q0]), 2), "critical_5pct": round(c5, 2), "hedge_ratio": round(float(plan0.b[q0]), 2),
                           "formation_half_life_days": round(float(plan0.half_life[q0]), 1), "z_sd_in_formation": 1.0, "z_sd_after": round(float(after.std()), 2),
                           "z_abs_max_after": round(float(np.abs(after).max()), 2), "days_abs_z_over_2_after": int((np.abs(after) > 2).sum()), "z_at_day_756": round(float(zser[756]), 2)}
    prow = []
    for entry in (2.0, 1.5, 2.5):
        ts = evaluate(pairs_strategy(entry, c5), cfg, data=panel, registry=reg, cache=cache)
        prow.append({"strategy": ts.strategy, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"],
                     "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct, "max_dd_pct": ts.net["max_dd_pct"], "market_sharpe": ts.market["sharpe"]})
        fam[ts.strategy] = ts.net_returns
        print(ts.headline(), flush=True)
    ts = evaluate(pairs_strategy(2.0, c5, hindsight=True), cfg, data=panel, registry=reg, cache=cache)
    prow.append({"strategy": ts.strategy, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"],
                 "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct, "max_dd_pct": ts.net["max_dd_pct"], "market_sharpe": ts.market["sharpe"]})
    fam[ts.strategy] = ts.net_returns
    print(ts.headline(), flush=True)
    out["pairs_trading"] = prow
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "statarb_pairs_trading.csv"), index=False, float_format="%.4f")
    pd.DataFrame(fam).to_csv(os.path.join(OUT, "fam_statarb.csv"), index=False, float_format="%.6f")

    # ---------- audits and registry ------------------------------------------------------------------------------------------------
    fin = FINALIST()
    full = fin.portfolio.weights(Context(panel, cfg, cfg.rng()), fin.signal.score(Context(panel, cfg, cfg.rng()), {f.name: f.compute(panel) for f in fin.features}))
    gaps = []
    for t in (300, 1500, 2800):
        pt = truncate_panel(panel, t)
        c2 = Context(pt, cfg, cfg.rng())
        wt = fin.portfolio.weights(c2, fin.signal.score(c2, {f.name: f.compute(pt) for f in fin.features}))
        gaps.append(float(np.abs(wt[t] - full[t]).max()))
    out["finalist_truncation_gap"] = max(gaps)
    out["finalist"] = FINALIST().name
    ok, msg = reg.verify()
    out["trial_counter"] = {"registry_rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}
    C.save_json("statarb_summary", out)
    pd.set_option("display.width", 250)
    print(ladder.to_string(index=False))
    print(pd.DataFrame(ic_rows).pivot(index="lag_days", columns="signal", values="rank_ic").to_string())
    print(pf.to_string(index=False))
    print(pd.DataFrame(prow).to_string(index=False))
    print(crit, out["trial_counter"], f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
