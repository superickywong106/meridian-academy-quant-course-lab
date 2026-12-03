"""A3.3 - Risk budgets and hierarchical allocation, LIVE: the budget table, drift between rebalances, drawdown triggers, and '5% of what?'.

Run (numpy + pandas; about 20 s, deterministic):
    python3 course_lab/experiments/a3_3_budgets.py

The three sleeves (a3_common): mom (alpha, market-neutral), trend and mkt (long-only beta; correlation 0.99 with each other).
Budget table written BEFORE the run (volatility budgets; the families are uncorrelated so variance shares follow the squares):
    sleeve  family  vol budget  variance share
    mom     alpha   6%          50%
    trend   beta    3%          12.5%   (trend and mkt share the beta family's 50%; they are one bet at 0.99)
    mkt     beta    3%          12.5%   -> the pair behaves like one 6% beta sleeve: 50% of the variance
Live mechanics: the sleeve multiplier m_k = vol budget / trailing 60-day volatility of the sleeve's unit book (capped at 3x), decided at the close of a REBALANCE day and
held as share counts until the next one (so risk drifts between rebalances). Applied from the next day (T+1). Costs: the sleeve's own trading cost scales with m_k;
moving the multiplier by dm costs |dm| x average gross exposure x 18.9 bps extra (the I8.4 convention, outputs/L2/i8/streams_summary.json).
Outputs (course_lab/outputs/L3/a3/)
  bud_summary.json      headline numbers
  bud_equal_vs_budget.csv   equal capital (1/3 each) vs the budget: Sharpe, drawdown, ex-post risk shares
  bud_cadence.csv       rebalance every 1, 5, 21, 63, 252 days: risk-share drift from the budget, realised/targeted volatility, cost, Sharpe
  bud_drift_daily.csv   day-by-day risk share of each sleeve (rebalance every 21 days)
  bud_triggers.csv      drawdown triggers on sleeves (1.0, 1.5, 2.0 x the vol budget; cut to half, resume after recovering half of the drawdown): book result and whipsaw counts
  bud_denominators.csv  the same loss against three denominators; trigger days for a 5% limit
  trials_a3_3.jsonl     registry (fixed clock)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402

BUDGET = {"mom": 0.06, "trend": 0.03, "mkt": 0.03}
CAP = 3.0


def trailing_vol(x, win=60):
    return pd.Series(x).rolling(win, min_periods=40).std().to_numpy() * np.sqrt(252)


def multipliers(R, every, vols=None):
    """m[t, k]: decided at the close of t (t % every == 0), held until the next rebalance. Values before the first usable vol are 0."""
    T, K = R.shape
    names = list(BUDGET)
    V = np.column_stack([trailing_vol(R[:, j]) for j in range(K)])
    m = np.zeros((T, K))
    cur = np.zeros(K)
    for t in range(T):
        if t % every == 0:
            tgt = np.array([BUDGET[n] for n in names]) / np.where(V[t] > 0.01, V[t], np.nan)
            cur = np.where(np.isfinite(tgt), np.minimum(tgt, CAP), 0.0)
        m[t] = cur
    return m, V


def book_returns(R, m, cost_bps):
    """Sleeve k earns m[t-1,k] * R[t,k]; reallocation cost on |dm| x gross x half-spread. R is the sleeves' unit NET returns."""
    held = np.vstack([np.zeros((1, R.shape[1])), m[:-1]])
    gross = held * R
    dm = np.abs(np.diff(np.vstack([np.zeros((1, R.shape[1])), held]), axis=0))
    extra = dm * (np.array([cost_bps[k] for k in BUDGET]) / 1e4)
    return gross, extra


def risk_shares(m_row, cov):
    wv = m_row * (cov @ m_row)
    return wv / (m_row @ cov @ m_row)


def main() -> None:
    w = C.world()
    reg = C.fresh_registry("a3_3")
    R = w.sleeve_returns(full=True).to_numpy()
    names = list(BUDGET)
    T = len(R)
    cost_bps = w.realloc_cost_bps()
    budget_share = np.array([0.5, 0.125, 0.125])      # alpha 50%, beta pair 50%

    # 1. equal capital vs the budget
    cov_full = np.cov(R[START:], rowvar=False)
    eq = np.full(3, 1 / 3)
    book_eq = (R * eq).sum(axis=1)[START:]
    m21, V = multipliers(R, 21)
    g21, x21 = book_returns(R, m21, cost_bps)
    book_b = (g21.sum(axis=1) - x21.sum(axis=1))[START:]
    rs_eq = risk_shares(eq, cov_full)
    rs_b = risk_shares(m21[START:].mean(axis=0), cov_full)
    ebt = pd.DataFrame([
        {"split": "equal capital 1/3 each", "capital_or_scale": "33 / 33 / 33", "risk_share_mom": rs_eq[0], "risk_share_trend": rs_eq[1], "risk_share_mkt": rs_eq[2], "risk_share_beta_pair": rs_eq[1] + rs_eq[2],
         "net_sharpe": C.sharpe(book_eq), "vol_pct": book_eq.std(ddof=1) * 15.8745 * 100, "max_dd_pct": C.qk.max_drawdown(book_eq) * 100},
        {"split": "volatility budget 6 / 3 / 3", "capital_or_scale": " / ".join(f"{v:.2f}x" for v in m21[START:].mean(axis=0)), "risk_share_mom": rs_b[0], "risk_share_trend": rs_b[1], "risk_share_mkt": rs_b[2],
         "risk_share_beta_pair": rs_b[1] + rs_b[2], "net_sharpe": C.sharpe(book_b), "vol_pct": book_b.std(ddof=1) * 15.8745 * 100, "max_dd_pct": C.qk.max_drawdown(book_b) * 100}])
    C.save_csv("bud_equal_vs_budget", ebt.round(4))
    C.log_trial(reg, "A3.3", "equal_capital", C.sharpe(book_eq), role="baseline")
    C.log_trial(reg, "A3.3", "vol_budget_6_3_3_every21", C.sharpe(book_b), role="budget")

    # 2. cadence and drift. Family level: the alpha family should carry 50% of the variance; the beta pair splits its half arbitrarily (0.99 correlation), so only the family share is judged.
    design_vol = float(np.sqrt(BUDGET["mom"] ** 2 + (BUDGET["trend"] + BUDGET["mkt"]) ** 2))
    cad_rows, drift21 = [], None
    for every in (1, 5, 21, 63, 252):
        m, V = multipliers(R, every)
        gr, ex = book_returns(R, m, cost_bps)
        net = gr.sum(axis=1) - ex.sum(axis=1)
        held = np.vstack([np.zeros((1, 3)), m[:-1]])            # held[t]: multiplier that earned day t; held[t+1] is what is carried into day t+1
        rsd = np.full((T, 3), np.nan)
        for t in range(START, T - 1):
            cov_t = np.cov(R[t - 60:t + 1], rowvar=False)      # known at the close of t
            rsd[t] = risk_shares(held[t + 1], cov_t)
        rsd_e = rsd[START:T - 1]
        alpha = rsd_e[:, 0]
        q_ratio = [gr.sum(axis=1)[q0:q0 + 63].std(ddof=1) * np.sqrt(252) / design_vol for q0 in range(START + 63, T - 63, 63)]
        cad_rows.append({"rebalance_every_days": every, "mean_abs_dev_alpha_share_pts": np.abs(alpha - 0.5).mean() * 100, "p05_alpha_share": np.percentile(alpha, 5) * 100,
                         "p95_alpha_share": np.percentile(alpha, 95) * 100, "max_abs_dev_alpha_share_pts": np.abs(alpha - 0.5).max() * 100, "days_alpha_share_outside_40_60_pct": float(((alpha < 0.4) | (alpha > 0.6)).mean() * 100),
                         "realised_over_design_vol_mean": float(np.mean(q_ratio)), "realised_over_design_vol_worst": float(np.max(q_ratio)), "realloc_cost_bps_per_year": ex[START:].sum(axis=1).mean() * 252 * 1e4,
                         "net_sharpe": C.sharpe(net[START:]), "max_dd_pct": C.qk.max_drawdown(net[START:]) * 100})
        C.log_trial(reg, "A3.3", f"cadence_{every}", C.sharpe(net[START:]), role="cadence")
        if every == 21:
            drift21 = pd.DataFrame({"eval_day": np.arange(len(rsd_e)), "risk_share_mom": rsd_e[:, 0], "risk_share_trend": rsd_e[:, 1], "risk_share_mkt": rsd_e[:, 2]})
    cad = pd.DataFrame(cad_rows)
    C.save_csv("bud_cadence", cad.round(4))
    C.save_csv("bud_drift_daily", drift21.iloc[::5].round(4))

    # 3. drawdown triggers on sleeves. Sleeve equity = the sleeve's own contribution to NAV, compounded from START. Trigger: drawdown from the sleeve's high-water mark <= -k x its vol budget
    # (mom 6%: -6 / -9 / -12 points of NAV; trend and mkt 3%: -3 / -4.5 / -6). Action: halve the sleeve. Cool-off 63 days, then back to full and the high-water mark is re-set.
    m_base, _ = multipliers(R, 21)
    cb = np.array([cost_bps[k] for k in names]) / 1e4
    trig_rows = []
    for kmult in (None, 1.0, 1.5, 2.0):
        scale = np.ones(3)
        E, hwm = np.ones(3), np.ones(3)
        cut_until = np.full(3, -1)
        cut_start = np.full(3, -1)
        events = days_cut = 0
        foregone = 0.0
        events_helped = 0
        ev_pnl = np.zeros(3)
        net = np.zeros(T)
        prev = np.zeros(3)
        for t in range(1, T):
            held = m_base[t - 1] * scale
            gr_t = held * R[t]
            net[t] = gr_t.sum() - (np.abs(held - prev) * cb).sum()
            prev = held
            if t < START:
                continue
            E *= 1 + gr_t
            for j, n in enumerate(names):
                if scale[j] < 1.0:
                    days_cut += 1
                    ev_pnl[j] += (1 - scale[j]) * m_base[t - 1, j] * R[t, j]       # what the cut half would have earned
                    if t >= cut_until[j]:
                        scale[j] = 1.0
                        hwm[j] = E[j]
                        foregone += ev_pnl[j]
                        events_helped += int(ev_pnl[j] < 0)
                        ev_pnl[j] = 0.0
                    continue
                hwm[j] = max(hwm[j], E[j])
                if kmult is not None and E[j] / hwm[j] - 1 <= -kmult * BUDGET[n]:
                    scale[j] = 0.5
                    cut_until[j] = t + 63
                    events += 1
        trig_rows.append({"trigger": "none" if kmult is None else f"{kmult:.1f} x vol budget", "cut_events": events, "sleeve_days_at_half": days_cut,
                          "pnl_of_the_cut_halves_pct_of_nav": foregone * 100, "cuts_that_avoided_a_loss": events_helped,
                          "net_sharpe": C.sharpe(net[START:]), "max_dd_pct": C.qk.max_drawdown(net[START:]) * 100, "return_in_crash_window_pct": float(np.prod(1 + net[C.CRASH[0]:C.CRASH[1]]) * 100 - 100)})
        C.log_trial(reg, "A3.3", f"dd_trigger_{kmult}", C.sharpe(net[START:]), role="trigger")
    trg = pd.DataFrame(trig_rows)
    C.save_csv("bud_triggers", trg.round(4))

    # 4. denominators
    sl_book = (book_returns(R, m_base, cost_bps)[0])[START:]
    eq_b = np.cumprod(1 + (sl_book.sum(axis=1) - book_returns(R, m_base, cost_bps)[1][START:].sum(axis=1)))
    pk = np.maximum.accumulate(eq_b)
    dd_book = eq_b / pk - 1
    tr = int(np.argmin(dd_book))
    pk_i = int(np.argmax(eq_b[:tr + 1]))
    contrib = {n: float(np.sum(sl_book[pk_i + 1:tr + 1, j])) * 100 for j, n in enumerate(names)}
    sleeve_dd = {}
    for j, n in enumerate(names):
        cu = np.cumprod(1 + sl_book[:, j])
        hw = np.maximum.accumulate(cu)
        sleeve_dd[n] = float((cu / hw - 1).min() * 100)
    limit = 0.05
    year_start = np.array([eq_b[(t // 252) * 252 - 1] if t >= 252 else 1.0 for t in range(len(eq_b))])
    den = {"peak equity (running high-water mark)": eq_b / pk - 1, "start-of-year equity": eq_b / year_start - 1, "initial capital": eq_b / 1.0 - 1}
    drows = []
    for nm, s in den.items():
        hit = np.flatnonzero(s <= -limit)
        drows.append({"denominator": nm, "days_beyond_minus_5pct": int(len(hit)), "first_day": int(hit[0]) if len(hit) else -1, "worst_pct": float(s.min() * 100)})
    dtab = pd.DataFrame(drows)
    C.save_csv("bud_denominators", dtab.round(3))

    ok, msg = reg.verify()
    summ = {"cost_bps_per_unit_moved": cost_bps, "equal_vs_budget": ebt.round(4).to_dict("records"), "cadence": cad.round(4).to_dict("records"), "triggers": trg.round(4).to_dict("records"),
            "denominators": dtab.round(3).to_dict("records"), "book_trough_day": tr, "book_peak_day": pk_i, "book_max_dd_pct": float(dd_book.min() * 100), "book_contrib_pts_peak_to_trough": contrib,
            "sleeve_own_max_dd_pct_unit_book": sleeve_dd, "registry": {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}}
    C.save_json("bud_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(ebt.round(3).to_string()); print(cad.round(3).to_string()); print(trg.round(3).to_string()); print(dtab.round(3).to_string()); print(contrib, sleeve_dd, tr, pk_i, msg)


if __name__ == "__main__":
    main()
