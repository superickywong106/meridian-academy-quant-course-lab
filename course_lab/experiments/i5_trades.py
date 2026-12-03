"""I5.5 experiment: from probabilities to trades. Calibration, thresholds, hysteresis, sizing, a turnover budget, and a Hong Kong stamp-duty what-if.

Run (Python 3.12; about 6 minutes):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy python course_lab/experiments/i5_trades.py            [add --distribution-only to print the probability quantiles and stop]
Writes to course_lab/outputs/L2/i5/ :
  trades_trials.jsonl       registry: one row per variant and cost assumption (fixed clock)
  trades_reliability.csv    ten equal bins of predicted probability: raw LightGBM vs calibrated (isotonic and sigmoid), mean predicted, realised frequency, rows, standard error
  trades_variants.csv       per variant: names held, hit rate of the positions, turnover, net Sharpe at 1x, 2x and with a 10 bp-per-unit-traded stamp duty, ranks
  trades_summary.json       probability quantiles, shares above 0.50 / 0.52 / 0.55, Brier scores, the Kelly arithmetic, the stamp what-if, N

THE MODEL (a keen analyst's, fixed before any run): LightGBM classifier, 15 leaves, 150 trees, learning_rate 0.05, min_child_samples 1000, subsample 0.7, colsample 0.8
  (deliberately more flexible than the I5.3 house default, so that its probabilities are over-confident and calibration has something to fix).
  Features mom, rev, vol, size, noise1, noise2 (z-scored by date); label up20 = 1 if the 20-day return beats that date's median; annual refit from day 756; rows must have
  a finished label. Calibration: the last 252 days of each training window are held out of the fit and used for sklearn CalibratedClassifierCV(FrozenEstimator(model)) twice,
  method='isotonic' and method='sigmoid' (Platt). The books use the SIGMOID version: the distribution check (--distribution-only, no Sharpe involved) showed that isotonic
  outputs steps and puts exact 0 and 1 in the tails on a block this size. Everything is out of sample from day 756.
THE VARIANTS (pre-registered): every one is traded from the same calibrated probabilities, weekly decisions, next open, half-spread costs.
  decile weekly | decile monthly | band 10%/25% weekly | hysteresis on probability: enter at p >= p_in, leave when p < p_out, for a grid of (p_in, p_out), shorts mirrored at 1 - p |
  size proportional to (2p - 1) / volatility | band + a hard turnover budget of 10x a year | decile + the same budget.
  Grid scale for the hysteresis pairs: set from the quantiles of the calibrated probabilities (printed by --distribution-only), not from any Sharpe.
STAMP DUTY WHAT-IF: the Ground-Truth Market is not Hong Kong. To ask what a per-side duty does to the RANKING of our variants, every variant is re-run with
  commission_bps = 10 per unit traded (the duty on every bought and every sold note, 0.1%): the market's whole cost per unit goes from about 19 bp to about 29 bp.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from i5_common import (BandBook, MLSpec, N_JOBS, OOS0, SEED, cfg_for, decision_days, fresh_registry, load_world, paired_ci, run, save_csv, save_json, world_for)
from factory.contracts import Context

FEATS = ("mom", "rev", "vol", "size", "noise1", "noise2")
H = 20
LGB_PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=1000, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                  deterministic=True, force_row_wise=True, n_jobs=N_JOBS, verbose=-1)
GRID_IN, GRID_OUT = (0.505, 0.510, 0.515), (0.500, 0.495)                  # p90 of the calibrated probabilities is 0.5065, p99 is 0.5171 (--distribution-only)
BUDGET_X = 10.0
STAMP_BPS = 10.0


# ------------------------------------------------------------------ portfolios that read probabilities
@dataclass(frozen=True)
class HystBook:
    """Hysteresis on probabilities: go long when p >= p_in and stay long until p < p_out; go short when p <= 1 - p_in until p > 1 - p_out.
    Each side gets gross/2, split equally; if either side is empty the book is flat that day (we do not leave the market-neutral frame)."""
    p_in: float
    p_out: float
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        T, N = scores.shape
        uni, dec = ctx.universe, decision_days(scores)
        w = np.zeros((T, N))
        cur, hl, hs = np.zeros(N), np.zeros(N, bool), np.zeros(N, bool)
        for t in range(T):
            if dec[t]:
                p = scores[t]
                ok = uni[t] & np.isfinite(p)
                hl &= ok
                hs &= ok
                L = (ok & (p >= self.p_in)) | (hl & (p >= self.p_out))
                S = (ok & (p <= 1 - self.p_in)) | (hs & (p <= 1 - self.p_out))
                S &= ~L
                cur = np.zeros(N)
                if L.any() and S.any():
                    cur[L] = (self.gross / 2) / L.sum()
                    cur[S] = -(self.gross / 2) / S.sum()
                    hl, hs = L, S
                else:
                    hl, hs = np.zeros(N, bool), np.zeros(N, bool)
            else:
                cur = np.where(uni[t], cur, 0.0)
            w[t] = cur
        return w


@dataclass(frozen=True)
class EdgeVolBook:
    """Size proportional to the calibrated edge over volatility: w_i ~ (2 p_i - 1) / vol_i, dollar-neutral, gross 2, no name above `cap` of capital."""
    gross: float = 2.0
    cap: float = 0.02

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        W = world_for(ctx.panel)
        T, N = scores.shape
        uni, dec = ctx.universe, decision_days(scores)
        w = np.zeros((T, N))
        cur = np.zeros(N)
        for t in range(T):
            if dec[t]:
                p = scores[t]
                vol = W.raw["vol"][t]
                ok = uni[t] & np.isfinite(p) & np.isfinite(vol) & (vol > 0)
                cur = np.zeros(N)
                if ok.sum() >= 20:
                    raw = np.where(ok, (2 * p - 1) / np.where(ok, vol, 1.0), 0.0)
                    raw = np.where(ok, raw - raw[ok].mean(), 0.0)                      # dollar-neutral, and zero on names that are not trading
                    cur = raw / np.abs(raw).sum() * self.gross
                    for _ in range(5):                                                  # clip, then rescale to the gross target
                        cur = np.clip(cur, -self.cap, self.cap)
                        s = np.abs(cur).sum()
                        cur = cur / s * self.gross if s > 0 else cur
                    cur = np.clip(cur, -self.cap, self.cap)
            else:
                cur = np.where(uni[t], cur, 0.0)
            w[t] = cur
        return w


@dataclass(frozen=True)
class BudgetBook:
    """A hard turnover budget around any portfolio: each day the book may trade at most the budget banked so far (budget_x / 252 per day, carry-over up to
    `carry_days` days); when the inner portfolio asks for more, every trade is scaled down pro rata. Forced exits (a name stops trading) are free."""
    inner: object
    budget_x: float = BUDGET_X
    carry_days: int = 20

    @property
    def gross_cap(self) -> float:
        return getattr(self.inner, "gross_cap", 2.0)

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        target = self.inner.weights(ctx, scores)
        T, N = target.shape
        uni = ctx.universe
        cur, bank, accrual = np.zeros(N), 0.0, self.budget_x / 252
        out = np.zeros((T, N))
        for t in range(T):
            bank = min(bank + accrual, accrual * self.carry_days)
            cur = np.where(uni[t], cur, 0.0)
            d = target[t] - cur
            need = float(np.abs(d).sum())
            if need > 1e-12:
                lam = min(1.0, bank / need)
                cur = cur + lam * d
                bank -= lam * need
            out[t] = cur
        return out


# ------------------------------------------------------------------ the probabilities
def probabilities(W):
    """Walk-forward raw, isotonic-calibrated and sigmoid-calibrated probabilities for every decision row from day OOS0. Returns three row vectors."""
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    X, y, rt = W.X(FEATS), W.label(f"up{H}"), W.rt
    raw, iso_p, cal = np.full(W.n_rows, np.nan), np.full(W.n_rows, np.nan), np.full(W.n_rows, np.nan)
    refits = list(range(OOS0, W.T, 252))
    for j, r in enumerate(refits):
        nxt = refits[j + 1] if j + 1 < len(refits) else W.T
        tr = (rt + H + 5 <= r) & np.isfinite(y)
        last = rt[tr].max()
        cb = tr & (rt > last - 252)
        fit = tr & (rt <= last - 252 - (H + 5))
        te = (rt >= r) & (rt < nxt)
        clf = lgb.LGBMClassifier(**LGB_PARAMS).fit(X[fit], y[fit])
        iso = CalibratedClassifierCV(FrozenEstimator(clf), method="isotonic").fit(X[cb], y[cb])
        sig = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(X[cb], y[cb])
        raw[te] = clf.predict_proba(X[te])[:, 1]
        iso_p[te] = iso.predict_proba(X[te])[:, 1]
        cal[te] = sig.predict_proba(X[te])[:, 1]
    return raw, iso_p, cal


def reliability(p, y, rows, label) -> pd.DataFrame:
    d = pd.DataFrame({"p": p[rows], "y": y[rows]})
    d["bin"] = pd.qcut(d.p, 10, labels=False, duplicates="drop") + 1
    g = d.groupby("bin").agg(mean_predicted=("p", "mean"), realised_frequency=("y", "mean"), rows=("p", "size")).reset_index()
    g["se"] = np.sqrt(g.realised_frequency * (1 - g.realised_frequency) / g.rows)
    g.insert(0, "probabilities", label)
    return g


def main():
    only_dist = "--distribution-only" in sys.argv
    W, panel = load_world()
    y = W.label(f"up{H}")
    raw, iso_p, cal = probabilities(W)
    oos = np.isfinite(raw) & np.isfinite(y)
    q = lambda v: {f"p{int(k * 100):02d}": round(float(np.quantile(v[oos], k)), 4) for k in (0.01, 0.10, 0.50, 0.90, 0.99)}          # noqa: E731
    dist = {"raw": q(raw) | {"min": round(float(raw[oos].min()), 4), "max": round(float(raw[oos].max()), 4)},
            "isotonic": q(iso_p) | {"min": round(float(iso_p[oos].min()), 4), "max": round(float(iso_p[oos].max()), 4), "rows_exactly_0_or_1": int(((iso_p[oos] == 0) | (iso_p[oos] == 1)).sum()),
                                    "distinct_values": int(len(np.unique(iso_p[oos])))},
            "calibrated": q(cal) | {"min": round(float(cal[oos].min()), 4), "max": round(float(cal[oos].max()), 4)},
            "share_rows_p_at_least_0.52_pct": {"raw": round(100 * float((raw[oos] >= 0.52).mean()), 3), "calibrated": round(100 * float((cal[oos] >= 0.52).mean()), 3)},
            "share_rows_p_at_least_0.55_pct": {"raw": round(100 * float((raw[oos] >= 0.55).mean()), 3), "calibrated": round(100 * float((cal[oos] >= 0.55).mean()), 3)},
            "share_rows_p_above_0.50_pct": {"raw": round(100 * float((raw[oos] > 0.5).mean()), 1), "calibrated": round(100 * float((cal[oos] > 0.5).mean()), 1)}}
    print(dist)
    if only_dist:
        return
    rel = pd.concat([reliability(raw, y, oos, "raw LightGBM"), reliability(iso_p, y, oos, "calibrated (isotonic)"), reliability(cal, y, oos, "calibrated (sigmoid)")])
    save_csv("trades_reliability", rel, fmt="%.5f")
    brier = lambda p: float(np.mean((p[oos] - y[oos]) ** 2))                                                          # noqa: E731
    slope = lambda p: float(np.polyfit(p[oos], y[oos], 1)[0])                                                        # noqa: E731
    base = float(np.mean((0.5 - y[oos]) ** 2))
    cal_stats = {"brier_raw": round(brier(raw), 5), "brier_isotonic": round(brier(iso_p), 5), "brier_calibrated": round(brier(cal), 5), "brier_always_half": round(base, 5),
                 "reliability_slope_raw": round(slope(raw), 3), "reliability_slope_isotonic": round(slope(iso_p), 3), "reliability_slope_calibrated": round(slope(cal), 3), "rows": int(oos.sum())}
    print(cal_stats)

    P = W.to_scores(cal, np.isfinite(cal))
    reg = fresh_registry("trades_trials")
    cfg1, cfgs = cfg_for(), cfg_for(commission_bps=STAMP_BPS)
    up = W.to_dense(y)                                                                      # D x N, 1 = beat the median
    rowof = {int(d): j for j, d in enumerate(W.dec)}

    def hit_and_names(Wm):
        dec_rows = np.array([t for t in W.dec if t >= OOS0 and t + H + 1 <= W.T - 1])
        Wd = Wm[dec_rows]
        Ud = up[[rowof[int(t)] for t in dec_rows]]
        held = (Wd != 0) & np.isfinite(Ud)
        win = ((Wd > 0) & (Ud == 1)) | ((Wd < 0) & (Ud == 0))
        return round(100 * float(win[held].mean()), 2) if held.any() else float("nan"), round(float((Wd != 0).sum(1).mean()), 1)

    variants = {"decile_weekly": BandBook(0.10, 0.10, 1), "decile_monthly": BandBook(0.10, 0.10, 4), "band_10_25_weekly": BandBook(0.10, 0.25, 1),
                "edge_over_vol_weekly": EdgeVolBook(), "band_10_25_budget_10x": BudgetBook(BandBook(0.10, 0.25, 1)), "decile_weekly_budget_10x": BudgetBook(BandBook(0.10, 0.10, 1))}
    for pin in GRID_IN:
        for pout in GRID_OUT:
            variants[f"hysteresis_in_{pin:.3f}_out_{pout:.3f}"] = HystBook(pin, pout)
    rows, rets = [], {}
    for nm, book in variants.items():
        Wm = book.weights(Context(panel, cfg1, cfg1.rng()), P)
        hit, names = hit_and_names(Wm)
        t1 = run(f"i55_{nm}", "ml_trades", P, book, panel, reg, cfg1)
        ts = run(f"i55_{nm}_stamp", "ml_trades_stamp", P, book, panel, reg, cfgs)
        rets[nm] = t1.net_returns
        rows.append({"variant": nm, "names_held": names, "hit_rate_pct": hit, "turnover_x": t1.turnover_x, "gross_sharpe": t1.gross["sharpe"], "net_sharpe": t1.net["sharpe"],
                     "net_sharpe_2x": t1.cost_net_sharpe["2x"], "net_sharpe_stamp": ts.net["sharpe"], "turnover_x_stamp": ts.turnover_x,
                     "edge_bps_per_unit": round(float(np.mean(t1.gross_returns) * 252) / t1.turnover_x * 1e4, 1) if t1.turnover_x else None,
                     "cost_bps_per_unit": round(t1.cost_drag_pct / 100 / t1.turnover_x * 1e4, 1) if t1.turnover_x else None,
                     "cost_bps_per_unit_stamp": round(ts.cost_drag_pct / 100 / ts.turnover_x * 1e4, 1) if ts.turnover_x else None, "trial": t1.n_trials})
        print(rows[-1], flush=True)
    V = pd.DataFrame(rows)
    V["rank_1x"] = V.net_sharpe.rank(ascending=False, method="min").astype(int)
    V["rank_stamp"] = V.net_sharpe_stamp.rank(ascending=False, method="min").astype(int)
    save_csv("trades_variants", V)

    # Kelly arithmetic on the calibrated top decile (out of sample)
    top = oos & (cal >= np.quantile(cal[oos], 0.9))
    pbar, hit, n = float(cal[top].mean()), float(y[top].mean()), int(top.sum())
    se = float(np.sqrt(hit * (1 - hit) / n))
    ok, msg = reg.verify(expected_n=reg.n)
    assert ok, msg
    save_json("trades_summary", {
        "probabilities": dist, "calibration": cal_stats,
        "kelly_math": {"top_decile_mean_calibrated_p": round(pbar, 4), "top_decile_realised_frequency": round(hit, 4), "rows": n, "se_of_frequency": round(se, 4),
                       "edge_in_se_units": round((hit - 0.5) / se, 2), "full_kelly_even_odds_2p_minus_1_pct": round(100 * (2 * hit - 1), 2),
                       "one_se_band_on_full_kelly_pct": [round(100 * (2 * (hit - se) - 1), 2), round(100 * (2 * (hit + se) - 1), 2)],
                       "quarter_kelly_pct": round(100 * 0.25 * (2 * hit - 1), 2), "note": "[MATH] f* = 2p - 1 for an even-odds bet; weekly-decile stock-weeks are not independent bets"},
        "stamp_what_if": {"commission_bps_per_unit_traded": STAMP_BPS, "market_cost_bps_per_unit_1x": round(float(V.cost_bps_per_unit.median()), 1),
                          "with_stamp_bps_per_unit": round(float(V.cost_bps_per_unit_stamp.median()), 1), "variants_positive_1x": int((V.net_sharpe > 0).sum()),
                          "variants_positive_with_stamp": int((V.net_sharpe_stamp > 0).sum()), "n_variants": len(V),
                          "rank_correlation_1x_vs_stamp": round(float(V.net_sharpe.corr(V.net_sharpe_stamp, method="spearman")), 3)},
        "grid": {"p_in": list(GRID_IN), "p_out": list(GRID_OUT), "budget_x": BUDGET_X},
        "paired": {"band_budget_vs_band": paired_ci(rets["band_10_25_budget_10x"], rets["band_10_25_weekly"]),
                   "decile_budget_vs_decile": paired_ci(rets["decile_weekly_budget_10x"], rets["decile_weekly"])},
        "n_trials": reg.n, "registry_verify": msg, "anchor": list(reg.anchor()), "data_version": panel.version})
    print(V[["variant", "names_held", "hit_rate_pct", "turnover_x", "net_sharpe", "net_sharpe_2x", "net_sharpe_stamp", "rank_1x", "rank_stamp"]].to_string(index=False))
    print("N =", reg.n, "|", msg)


if __name__ == "__main__":
    main()
