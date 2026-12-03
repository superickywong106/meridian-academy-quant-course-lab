"""A3.6 lab - Ensemble book v1 with allocation telemetry, run through the desk simulator (course_lab/desk, Module A1, read-only).

Run (numpy + pandas; several minutes, deterministic):
    python3 course_lab/experiments/a3_6_ensemble_book.py
Set A3_6_LAST_DAY=<absolute day> for a short smoke run (outputs are then NOT written).

Book v1 (rules written BEFORE the run, from lessons A3.1-A3.5):
  sleeves      mom (Course 2 momentum 120/5 decile long-short, every 21 days, buffer 1.0), trend (200-day time-series momentum, long-only) and mkt (equal-weight hold).
               trend and mkt are re-set to their target weights every 21 days and held as SHARE COUNTS in between (live: no daily rebalancing)
  budgets      volatility budgets mom 6% / trend 3% / mkt 3% (variance shares 50 / 12.5 / 12.5; the beta pair is one bet); multiplier = budget / trailing 60-day vol of the sleeve's
               unit book, capped at 3x, set on rebalance days (every 21), applied from the next open (T+1)
  allocation   STATIC. The adaptive rule and its guards (A3.4) run as a SHADOW: their shares are logged, never traded. The market-vol dial (A3.5) also runs as a shadow.
  limits       concentration check: no sleeve family above 60% of the risk (alpha family should sit at 50% +/- 10 points); counted in the telemetry
Execution: desk.DeskRunner on desk.SimMarket, simulated broker, US$5m paper account (a pilot-sized sleeve; A1.3), 3 child orders per parent over the session, ordinary latency,
partial fills, the daily job late on 30% of days (ILLUSTRATIVE; same assumptions as a1_common.py), whole shares, 10%-of-volume cap per slice. Start flat on day 189; statistics from day 252.
Telemetry (one row per day, emitted by the book at each close): sleeve multipliers, sleeve gross exposure, risk contributions from the trailing 60-day covariance with the multipliers
HELD, the alpha-family risk share and its drift from 50%, turnover, shadow adaptive shares, shadow dial state and the shadow overlay-on NAV.
Outputs (course_lab/outputs/L3/a3/)
  book_telemetry_daily.csv   the daily telemetry (from day 252)
  book_curves_monthly.csv    month-end growth of $1: desk NAV, vectorised twin, overlay-on shadow, sleeves
  book_summary.json          headline numbers: desk vs vectorised, process metrics, concentration checks, sleeve contributions, effective bets
  book_sleeves.csv           sleeve table: budget, average multiplier, average gross, average risk share, stand-alone net Sharpe
  trials_a3_6.jsonl          registry (fixed clock)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402
import a3_3_budgets as B  # noqa: E402
import a3_4_guards as G4  # noqa: E402
import a3_5_overlays as O5  # noqa: E402

import gtm  # noqa: E402
from desk import DayMap, DeskRunner, RunConfig, SimConfig  # noqa: E402

FIRST = 189                # 9 x 21: the first rebalance day
EQUITY = 5_000_000.0
EVERY = 21
NAMES = list(B.BUDGET)


def hold_every(W, every, uni):
    """Sample W at t % every == 0 and hold the share-count weights in between (dropping names that left the universe)."""
    out = np.zeros_like(W)
    cur = np.zeros(W.shape[1])
    for t in range(W.shape[0]):
        cur = np.where(uni[t], cur, 0.0)
        if t % every == 0:
            cur = np.nan_to_num(W[t]).copy()
        out[t] = cur
    return out


class EnsembleBook:
    """Duck-typed desk book: decide(t, nav) -> target shares by symbol, .targets, and a telemetry row per close."""

    def __init__(self, market, W21: dict, R, m, cov_cache, shadow):
        self.market, self.g = market, market.g
        self.W21, self.R, self.m, self.cov, self.shadow = W21, R, m, cov_cache, shadow
        self.targets: dict = {}
        self.telemetry: list = []
        self._prev_notional: dict = {}
        self.last_rebalance = None

    def decide(self, t: int, nav: float) -> dict:
        rebalance = t % EVERY == 0
        dead = self.market.delisted(t)
        mt = self.m[t]
        if rebalance:
            wt = sum(mt[j] * self.W21[k][t] for j, k in enumerate(NAMES))
            tg = {}
            for slot in np.flatnonzero(wt):
                sym = self.market.sym(self.g.sid[t, slot])
                px = self.market.close[t, slot]
                if sym not in dead and np.isfinite(px) and px > 0:
                    q = int(np.rint(wt[slot] * nav / px))
                    if q:
                        tg[sym] = q
            self.targets = tg
            self.last_rebalance = t
        else:
            self.targets = {s: q for s, q in self.targets.items() if s not in dead}
        # ---- telemetry (computed from what the book holds, at the close of t)
        held = self.m[self.last_rebalance] if self.last_rebalance is not None else np.zeros(3)
        cov = self.cov[t]
        if cov is not None and held @ cov @ held > 0:
            rs = held * (cov @ held) / (held @ cov @ held)
            vol = float(np.sqrt(held @ cov @ held) * np.sqrt(252))
        else:
            rs, vol = np.full(3, np.nan), np.nan
        gross_s = []
        for j, k in enumerate(NAMES):
            gross_s.append(float(np.abs(held[j] * np.nan_to_num(self.W21[k][t])).sum()))
        notional = {s: q * self.market.last_price(s, t) for s, q in self.targets.items()}
        syms = set(notional) | set(self._prev_notional)
        turn = sum(abs(notional.get(s, 0.0) - self._prev_notional.get(s, 0.0)) for s in syms if np.isfinite(notional.get(s, 0.0)) and np.isfinite(self._prev_notional.get(s, 0.0))) / nav if nav > 0 else np.nan
        self._prev_notional = {s: v for s, v in notional.items() if np.isfinite(v)}
        sh = self.shadow
        self.telemetry.append({"day": t, "nav": nav, "mult_mom": held[0], "mult_trend": held[1], "mult_mkt": held[2], "gross_mom": gross_s[0], "gross_trend": gross_s[1], "gross_mkt": gross_s[2],
                               "risk_share_mom": rs[0], "risk_share_trend": rs[1], "risk_share_mkt": rs[2], "alpha_family_share": rs[0], "beta_family_share": rs[1] + rs[2],
                               "alpha_share_drift_pts": (rs[0] - 0.5) * 100, "book_vol_pct": vol * 100 if np.isfinite(vol) else np.nan, "turnover_nav": turn, "rebalance_day": int(rebalance),
                               "shadow_adaptive_share_mom": sh["raw"][t, 0], "shadow_guarded_share_mom": sh["guarded"][t, 0], "shadow_dial_on": int(sh["dial"][t])})
        return dict(self.targets)


def main() -> None:
    t_start = time.time()
    w = C.world()
    g = w.g
    T = g.r.shape[0]
    last_day = int(os.environ.get("A3_6_LAST_DAY", T - 1))
    smoke = last_day != T - 1
    reg = C.fresh_registry("a3_6") if not smoke else None
    uni = w.lb.uni
    sw = w.sleeve_weights()
    W21 = {k: hold_every(v, EVERY, uni | (g.age >= 1)) for k, v in sw.items()}
    W21["mom"] = sw["mom"]                                            # the live book's own rule already holds between rebalances
    Ru = np.column_stack([w.net(sw[k], full=True) for k in NAMES])   # vectorised unit-sleeve net returns, full length (daily-rebalanced beta sleeves)
    Ru21 = np.column_stack([w.net(W21[k], full=True) for k in NAMES])   # the sleeves as the desk will hold them (21-day share counts)
    m, _ = B.multipliers(Ru21, EVERY)
    cov = [None] * T
    for t in range(60, T):
        cov[t] = np.cov(Ru21[t - 60:t + 1], rowvar=False)
    # shadows
    raw = G4.allocate(Ru21, "raw")
    guarded = G4.allocate(Ru21, "all_guards")
    dial = O5.states(O5.vol20(g.mkt))
    shadow = {"raw": raw, "guarded": guarded, "dial": dial}
    book = EnsembleBook(w.market, W21, Ru21, m, cov, shadow)
    dm = DayMap.from_gtm_dates(g.dates)
    runner = DeskRunner(w.market, dm, book, RunConfig(equity=EQUITY, seed=0, n_slices=3, delay_minutes=lambda rng: float(rng.choice([0, 5, 15, 30, 60], p=[0.7, 0.1, 0.1, 0.07, 0.03]))), SimConfig())
    logs = runner.run(dates=[dm.session(d).date for d in range(FIRST, last_day + 1)])
    print(f"desk run done: {len(logs)} days in {time.time() - t_start:.0f} s")
    if smoke:
        nav = np.array([runner.nav[d] for d in range(FIRST, last_day + 1)])
        print("smoke: nav start/end", nav[0], nav[-1], "targets", len(book.targets), "telemetry rows", len(book.telemetry))
        return

    nav = np.array([runner.nav[d] for d in range(FIRST, T)])
    desk_ret = nav[1:] / nav[:-1] - 1.0                                # return of day FIRST+1 ... T-1
    days = np.arange(FIRST + 1, T)
    sel = days >= START
    desk_e = desk_ret[sel]
    # vectorised twin: the same combined weights through gtm.pnl_from_weights (decided at the close, next open)
    Wb = np.zeros_like(g.r)
    for t in range(FIRST, T):
        Wb[t] = sum(m[t][j] * np.nan_to_num(W21[k][t]) for j, k in enumerate(NAMES)) if t >= FIRST else 0
    vec_all = gtm.pnl_from_weights(g, Wb, "t+1_open")["net"]
    vec_e = vec_all[START:]
    # overlay-on shadow: dial halves the whole book (vectorised twin x exposure of the previous close)
    expo = np.where(dial, 0.5, 1.0)
    shadow_on = vec_all * np.concatenate([[1.0], expo[:-1]])
    shadow_on_e = shadow_on[START:]
    # sleeves stand-alone
    tel = pd.DataFrame(book.telemetry)
    tel = tel[tel.day >= START].reset_index(drop=True)
    C.save_csv("book_telemetry_daily", tel.round(5))
    L = [l for l in logs if l.day is not None and l.day >= START]
    agg = {"intended_shares": sum(l.intended_shares for l in L), "accepted_shares": sum(l.accepted_shares for l in L), "fill_shares": sum(l.fill_shares for l in L),
           "children": sum(l.children for l in L), "rejects": int(sum(sum(l.rejects.values()) for l in L)), "refused": int(sum(sum(l.refused.values()) for l in L)),
           "break_days": sum(1 for l in L if l.breaks), "breaks": int(sum(sum(l.breaks.values()) for l in L)), "adjustments": sum(l.adjustments for l in L)}
    from collections import Counter
    rj = Counter()
    for l in L:
        rj.update(l.rejects)
    agg["rejects_by_reason"] = {k: int(v) for k, v in rj.most_common()}
    agg["fill_rate_of_accepted_pct"] = agg["fill_shares"] / agg["accepted_shares"] * 100
    agg["accepted_of_intended_pct"] = agg["accepted_shares"] / agg["intended_shares"] * 100
    fn = sum(l.fill_notional for l in L)
    agg["realised_cost_bps"] = sum(l.realised_cost_notional_bps for l in L) / fn
    agg["model_cost_bps"] = sum(l.model_cost_notional_bps for l in L) / fn
    agg["traded_notional_x_nav_per_year"] = fn / np.mean(nav) / (len(L) / 252)
    exp_err = np.array([l.exposure_err_shares for l in L], dtype=float)
    tgt_sh = np.array([l.target_shares for l in L], dtype=float)
    agg["avg_exposure_error_pct_of_target"] = float(np.mean(exp_err[tgt_sh > 0] / tgt_sh[tgt_sh > 0]) * 100)
    cum = lambda x: np.cumprod(1 + x)
    mon = pd.DataFrame({"desk_nav": cum(desk_e), "vectorised_twin": cum(vec_e), "overlay_on_shadow": cum(shadow_on_e)})
    mon = mon.iloc[np.arange(20, len(mon), 21)].reset_index(drop=True)
    mon.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(mon))]
    mon.index.name = "month"
    C.save_csv("book_curves_monthly", mon.round(5), index=True)

    heldm = np.vstack([np.zeros((1, 3)), m[:-1]])
    contrib = {k: float(np.sum(heldm[START:, j] * Ru21[START:, j])) * 100 for j, k in enumerate(NAMES)}
    sl_rows = []
    for j, k in enumerate(NAMES):
        sl_rows.append({"sleeve": k, "vol_budget_pct": B.BUDGET[k] * 100, "avg_multiplier": float(tel[f"mult_{k}"].mean()), "avg_gross_x_nav": float(tel[f"gross_{k}"].mean()),
                        "avg_risk_share_pct": float(tel[f"risk_share_{k}"].mean() * 100), "stand_alone_unit_net_sharpe": C.sharpe(Ru21[START:, j]), "contribution_to_sum_of_returns_pct": contrib[k]})
    C.save_csv("book_sleeves", pd.DataFrame(sl_rows).round(4))
    a = tel.alpha_family_share
    conc = {"days_alpha_family_outside_40_60": int(((a < 0.4) | (a > 0.6)).sum()), "pct_days_outside": float(((a < 0.4) | (a > 0.6)).mean() * 100), "alpha_share_min": float(a.min()), "alpha_share_max": float(a.max()),
            "alpha_share_p05": float(a.quantile(0.05)), "alpha_share_p95": float(a.quantile(0.95)), "max_single_sleeve_share": float(tel[["risk_share_mom", "risk_share_trend", "risk_share_mkt"]].max(axis=1).max()),
            "days_any_family_above_60": int(((a > 0.6) | (tel.beta_family_share > 0.6)).sum())}
    cw = (tel.day >= C.CRASH[0]) & (tel.day < C.CRASH[1])
    crash = {"desk_return_pct": float(np.prod(1 + desk_ret[(days >= C.CRASH[0]) & (days < C.CRASH[1])]) * 100 - 100),
             "vectorised_return_pct": float(np.prod(1 + vec_all[C.CRASH[0]:C.CRASH[1]]) * 100 - 100), "overlay_on_shadow_return_pct": float(np.prod(1 + shadow_on[C.CRASH[0]:C.CRASH[1]]) * 100 - 100),
             "alpha_share_in_crash_window_mean": float(tel.alpha_family_share[cw].mean()), "alpha_share_in_crash_window_min": float(tel.alpha_family_share[cw].min()), "alpha_share_in_crash_window_max": float(tel.alpha_family_share[cw].max())}
    dsum = {"desk_net_sharpe": C.sharpe(desk_e), "desk_cagr_pct": float((np.prod(1 + desk_e) ** (252 / len(desk_e)) - 1) * 100), "desk_vol_pct": float(desk_e.std(ddof=1) * 15.8745 * 100), "desk_max_dd_pct": C.qk.max_drawdown(desk_e) * 100,
            "desk_longest_underwater_days": int(C.qk.longest_underwater_days(desk_e)), "vectorised_net_sharpe": C.sharpe(vec_e), "vectorised_cagr_pct": float((np.prod(1 + vec_e) ** (252 / len(vec_e)) - 1) * 100),
            "vectorised_max_dd_pct": C.qk.max_drawdown(vec_e) * 100, "overlay_on_shadow_net_sharpe": C.sharpe(shadow_on_e), "overlay_on_shadow_max_dd_pct": C.qk.max_drawdown(shadow_on_e) * 100,
            "market_net_sharpe": C.sharpe(w.mkt_eval), "gap_sharpe_desk_minus_vectorised": C.sharpe(desk_e) - C.sharpe(vec_e),
            "daily_return_correlation_desk_vs_vectorised": float(np.corrcoef(desk_e, vec_e)[0, 1]), "days": int(len(desk_e)), "mom_unit_sharpe": C.sharpe(Ru21[START:, 0]), "equal_capital_twin_sharpe": C.sharpe(Ru21[START:].mean(axis=1)),
            "enb_sleeve_streams": C.enb_part(Ru21[START:]), "enb_weighted_by_held_multiplier": C.enb_weighted(np.asarray(tel[["mult_mom", "mult_trend", "mult_mkt"]].mean()), np.cov(Ru21[START:], rowvar=False)),
            "avg_book_vol_pct_from_telemetry": float(tel.book_vol_pct.mean()), "avg_turnover_nav_per_day": float(tel.turnover_nav.mean()), "turnover_nav_per_year": float(tel.turnover_nav.sum() / (len(tel) / 252)),
            "shadow_adaptive_mom_share_min": float(tel.shadow_adaptive_share_mom.min()), "shadow_adaptive_mom_share_max": float(tel.shadow_adaptive_share_mom.max()),
            "shadow_guarded_mom_share_min": float(tel.shadow_guarded_share_mom.min()), "shadow_guarded_mom_share_max": float(tel.shadow_guarded_share_mom.max()),
            "shadow_dial_on_share_pct": float(tel.shadow_dial_on.mean() * 100)}
    C.log_trial(reg, "A3.6", "ensemble_book_v1_desk", dsum["desk_net_sharpe"], role="desk run", equity=EQUITY)
    C.log_trial(reg, "A3.6", "ensemble_book_v1_vectorised_twin", dsum["vectorised_net_sharpe"], role="twin")
    C.log_trial(reg, "A3.6", "overlay_on_shadow", dsum["overlay_on_shadow_net_sharpe"], role="shadow")
    ok, msg = reg.verify()
    C.save_json("book_summary", {"desk": dsum, "process": agg, "concentration": conc, "crash_window": crash, "sleeves": sl_rows, "equity_usd": EQUITY, "first_day": FIRST, "registry": {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())},
                                 "runtime_seconds_note": "several minutes on 1 CPU"})
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(dsum); print(agg); print(conc); print(crash); print(pd.DataFrame(sl_rows).round(3).to_string()); print(msg)
    print(f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
