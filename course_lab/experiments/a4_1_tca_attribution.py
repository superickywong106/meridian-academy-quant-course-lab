"""A4.1: TCA (implementation shortfall) and daily P&L attribution for the A1.6 chaos week, tied out to the simulated broker's P&L.

Run:   python3 course_lab/experiments/a4_1_tca_attribution.py        (numpy + pandas, about 1 minute)

The question: the A1.6 desk survived its chaos week. The book made (or lost) money. Which part was alpha, which was market beta, which was
what we paid to trade, and does every dollar tie to the broker's statement?

Design (written before the runs):
  * The same week as a1_chaos_week.py: Mon 21 to Fri 25 Dec 2026, US$2m simulated paper account, book built in thirds, 6 children per order,
    every control on (the DESK), and the same combined fault plan (disconnect, reject storms, stale feed, recall, duplicate fills, reordering,
    lost acks, a 95-minute clock skew, a kill -9). Ground-Truth days 143-151 stand in for the sessions (ILLUSTRATIVE mapping).
  * Attribution (a4_common.attribute_day): broker P&L = PAPER - opportunity - shortfall, shortfall = delay + timing + spread + forced buy-in,
    PAPER = beta + alpha. Beta uses a trailing 252-day regression of each slot on the market factor, known at the previous close.
  * Tie-out: the sum of the lines must equal the broker's change in NAV to the cent (residual). Then the desk's OWN P&L (its books before the
    end-of-day resync) is compared with the broker's, and the difference is explained from the two fill records.
  * A clean week (no faults) runs next to it as the control.
  * Noise: a 5-day window of the vectorised book has a 5th-95th percentile band of -1.83% to +2.40% (ladder_gap.json, A1.3). A week's alpha line is
    only a number until it is set against that.

What each output means (course_lab/outputs/L3/a4/)
  tca_waterfall_days.csv   one row per (week, day): the lines of the waterfall in US$, the broker P&L, the residual, the notional traded
  tca_waterfall_week.csv   the same lines summed over the week (chaos and clean)
  tca_flash_vs_broker.csv  the desk's own P&L against the broker's, per day, and how much of the difference the fill records explain
  tca_summary.json         headline numbers for the script
ILLUSTRATIVE: fault sizes (a1_chaos_week.py), execution assumptions (a4_common.py). Dollars are SYNTHETIC.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from a1_chaos_week import EQUITY, MON, TUE, WED, THU, FRI, at, run as a1_run, world  # noqa: F401
from a4_common import (LedgerRunner, attribute_day, flash_vs_broker, save_csv, save_json, trailing_beta, FaultPlan, RunConfig, SimConfig)
from desk import Outage, RejectWindow, StaleWindow, stale_quote

LINES = ["beta", "alpha", "not_filled", "delay", "timing", "spread", "forced_buyin", "fees_stamp"]


def run_week(w, faults, equity=EQUITY, **over):
    market, dm, dates, book = w
    cfg = dict(equity=equity, n_slices=6, seed=7, keep_orders=True, top_up="calendar", use_quotes=True, gate_checks=[stale_quote(120.0)])
    cfg.update(over)
    r = LedgerRunner(market, dm, book.fresh(), RunConfig(**cfg), SimConfig(), faults)
    r.run(dates=dates)
    return r


def table(r, label, beta, w):
    market, dm, dates, book = w
    rows, fl = [], []
    for dt in dates:
        d = dm.day_of_date(dt)
        if d is None:
            continue
        a = attribute_day(r, d, beta, equity0=EQUITY)
        rows.append({"week": label, "date": dt.isoformat(), **{k: round(v, 2) if isinstance(v, float) else v for k, v in a.items() if k != "day"}})
        f = flash_vs_broker(r, d, equity0=EQUITY)
        fl.append({"week": label, "date": dt.isoformat(), **{k: round(v, 2) for k, v in f.items() if k != "day"}})
    return pd.DataFrame(rows), pd.DataFrame(fl)


def main():
    w = world()
    market = w[0]
    beta = __import__("a4_common").trailing_beta(market.g)
    clean = run_week(w, FaultPlan())
    short = min(clean.broker.pos, key=clean.broker.pos.get)
    allf = FaultPlan(outages=[Outage(at(MON, "10:36"), at(MON, "10:56"), replay=False, visible_gap=True)],
                     reject_windows=[RejectWindow(at(TUE, "09:15"), at(TUE, "13:30")), RejectWindow(at(THU, "09:15"), at(THU, "11:00"))],
                     stale_windows=[StaleWindow(at(TUE, "11:00"), at(TUE, "14:00"))], recalls=[(at(TUE, "11:00"), short)],
                     p_dup_fill=0.15, p_dup_new_exec=0.02, p_reorder=0.2, p_ack_lost=0.02)
    chaos = run_week(w, allf, skew_by_date={WED: timedelta(minutes=95)}, restarts=[at(TUE, "14:05")])

    d_chaos, f_chaos = table(chaos, "chaos", beta, w)
    d_clean, f_clean = table(clean, "clean", beta, w)
    days = pd.concat([d_clean, d_chaos], ignore_index=True)
    flash = pd.concat([f_clean, f_chaos], ignore_index=True)
    save_csv("tca_waterfall_days", days)
    save_csv("tca_flash_vs_broker", flash)
    cols = ["pnl_broker", *LINES, "residual", "traded_notional", "n_fills"]
    wk = days.groupby("week")[cols].sum().reset_index()
    wk["pnl_bps_of_equity"] = wk.pnl_broker / EQUITY * 1e4
    wk["alpha_bps_of_equity"] = wk.alpha / EQUITY * 1e4
    wk["cost_total"] = wk[["delay", "timing", "spread"]].sum(axis=1)
    wk["cost_bps_of_traded"] = -wk.cost_total / wk.traded_notional * 1e4
    wk["spread_bps_of_traded"] = -wk.spread / wk.traded_notional * 1e4
    wk["delay_bps_of_traded"] = -wk.delay / wk.traded_notional * 1e4
    wk["timing_bps_of_traded"] = -wk.timing / wk.traded_notional * 1e4
    save_csv("tca_waterfall_week", wk)

    # model cost: half-spread bps of the clean week's fills (what the research simulator would have charged)
    mk = market
    model = 0.0
    for e in clean.broker.ledger:
        hit = clean.daymap.session_at(e["t"])
        if hit:
            model += abs(e["qty"] * e["price"]) * float(mk.hs[hit[0], mk.slot(hit[0], e["symbol"])]) / 1e4
    cw = wk[wk.week == "clean"].iloc[0]
    xw = wk[wk.week == "chaos"].iloc[0]
    fx = f_chaos
    fx_all = flash[flash.week == "chaos"]
    summ = {
        "equity": EQUITY, "week": "2026-12-21..25", "short_recall_victim": short,
        "clean": {"pnl": cw.pnl_broker, "pnl_bps": cw.pnl_bps_of_equity, "beta": cw.beta, "alpha": cw.alpha, "not_filled": cw.not_filled, "delay": cw.delay,
                  "timing": cw.timing, "spread": cw.spread, "cost_bps_of_traded": cw.cost_bps_of_traded, "residual": cw.residual, "traded_notional": cw.traded_notional,
                  "model_spread_cost_usd": model, "max_abs_daily_residual": float(d_clean.residual.abs().max())},
        "chaos": {"pnl": xw.pnl_broker, "pnl_bps": xw.pnl_bps_of_equity, "beta": xw.beta, "alpha": xw.alpha, "not_filled": xw.not_filled, "delay": xw.delay,
                  "timing": xw.timing, "spread": xw.spread, "forced_buyin": xw.forced_buyin, "cost_bps_of_traded": xw.cost_bps_of_traded,
                  "residual": xw.residual, "traded_notional": xw.traded_notional, "max_abs_daily_residual": float(d_chaos.residual.abs().max())},
        "flash": {"chaos_days_with_residual_over_1usd": int((fx_all.residual.abs() > 1.0).sum()), "chaos_max_abs_flash_residual": float(fx_all.residual.abs().max()),
                  "chaos_max_abs_unexplained": float(fx_all.unexplained.abs().max()), "clean_max_abs_flash_residual": float(flash[flash.week == "clean"].residual.abs().max())},
        "noise_band_5d_pct": {"p05": -1.83, "p95": 2.40, "source": "outputs/L3/a1/ladder_gap.json window_noise.5d"},
        "as_of": __import__("a4_common").FIXED_CLOCK(),
    }
    save_json("tca_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(days[["week", "date", "pnl_broker", *LINES, "residual", "traded_notional"]].to_string(index=False))
    print(wk.T.to_string())
    print(flash.to_string(index=False))
    print({k: summ[k] for k in ("clean", "chaos", "flash")})


if __name__ == "__main__":
    main()
