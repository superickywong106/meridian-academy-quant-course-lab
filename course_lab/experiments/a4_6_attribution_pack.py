"""A4.6 (lab): the attribution pack for a paper/live hybrid week on the desk simulator.

Run:   python3 course_lab/experiments/a4_6_attribution_pack.py        (numpy + pandas, about 1 minute)

The week: Ground-Truth sessions 442-446 (synthetic dates in Y02), the week after the book's rebalance decided at the close of day 441 (441 = 21 x 21).
The book (Course 2 momentum, rebalance every 21 days, exit buffer 1.0) is already built: the desk starts flat at day 140 and runs to day 446.
Two accounts get the SAME decisions on the same market, US$5m each (the pilot-sleeve size):
  PAPER  a paper broker: no latency, full fills, mid-price (SimConfig cost_mult = 0), the way a paper account flatters you
  LIVE   the simulated broker with the A1 frictions (latency, partial fills, 10% participation cap, late job) and the half-spread
Both run 6 child orders per parent. The pack = (1) both waterfalls (a4_common.attribute_day, tied to the broker's P&L), (2) the paper-minus-live gap by line,
(3) TCA of the live fills, (4) the gap budget check, (5) three fixes proposed, one re-simulated (LIVE_FIX: 12 children and a catch-up wave 30 minutes before the close),
(6) the harness test the fix ends as. A week is 5 days: the alpha line is set against the 5-day noise band from A1.3, not read as skill.
Outputs (course_lab/outputs/L3/a4/): pack_waterfall.csv, pack_gap.csv, pack_tca.json, pack_fix.csv, pack_summary.json
ILLUSTRATIVE: execution assumptions (a1_common.py). Dollars are SYNTHETIC.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from a1_common import FIRST, late_job
from a4_common import (DayMap, FIXED_CLOCK, LedgerRunner, RunConfig, SimConfig, SimMarket, LiveBook, attribute_day, gtm, save_csv, save_json, trailing_beta)

EQ = 5_000_000.0
WEEK = range(442, 447)
PAPER = SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9, cost_mult=0.0)
LINES = ["beta", "alpha", "not_filled", "delay", "timing", "spread", "forced_buyin", "fees_stamp"]
BUDGET_BPS = {"shortfall_bps_of_traded": 30.0, "not_filled_pct_of_intended": 5.0}     # agreed before the run


def run(market, dm, book, sim, **cfg):
    r = LedgerRunner(market, dm, book.fresh(), RunConfig(equity=EQ, keep_orders=True, seed=11, **cfg), sim)
    r.run(dates=[dm.session(d).date for d in range(FIRST, 447)])
    return r


def pack(r, beta, cm):
    rows = [{"date": r.daymap.session(d).date.isoformat(), **{k: v for k, v in attribute_day(r, d, beta, cost_mult=cm).items() if k != "day"}} for d in WEEK]
    df = pd.DataFrame(rows)
    return df


def main():
    g = gtm.generate()
    market = SimMarket(g)
    dm = DayMap.from_gtm_dates(g.dates)
    book = LiveBook(market)
    beta = trailing_beta(g)
    paper = run(market, dm, book, PAPER, n_slices=6)
    live = run(market, dm, book, SimConfig(), n_slices=6, delay_minutes=late_job)
    fix = run(market, dm, book, SimConfig(), n_slices=12, delay_minutes=late_job, top_up="calendar")
    out, tot = [], {}
    for lab, r, cm in (("paper", paper, 0.0), ("live", live, 1.0), ("live_fix", fix, 1.0)):
        df = pack(r, beta, cm)
        df.insert(0, "account", lab)
        out.append(df)
        tot[lab] = df.drop(columns=["date", "account"]).sum()
    wf = pd.concat(out, ignore_index=True)
    save_csv("pack_waterfall", wf)
    gap = pd.DataFrame({"line": ["pnl_broker", *LINES, "residual"]})
    for lab in tot:
        gap[lab] = [tot[lab][k] for k in gap.line]
    gap["paper_minus_live"] = gap.paper - gap.live
    save_csv("pack_gap", gap)
    L = tot["live"]; P = tot["paper"]; F = tot["live_fix"]
    intended = sum(abs(q) for d in WEEK for q in live.intended.get(d, {}).values())
    filled = {k: sum(f["qty"] for d in WEEK for f in live.fills_by_day().get(d, [])) for k in ("live",)}
    def tca(r, t):
        intended_ = sum(abs(q) for d in WEEK for q in r.intended.get(d, {}).values())
        fills_ = sum(f["qty"] for d in WEEK for f in r.fills_by_day().get(d, []))
        sf = -(t["delay"] + t["timing"] + t["spread"]) / t["traded_notional"] * 1e4
        return {"intended_shares": int(intended_), "filled_shares": int(fills_), "fill_rate": fills_ / intended_ if intended_ else None, "n_fills": int(t["n_fills"]),
                "traded_notional": float(t["traded_notional"]), "shortfall_bps_of_traded": float(sf), "delay_bps": float(-t["delay"] / t["traded_notional"] * 1e4),
                "timing_bps": float(-t["timing"] / t["traded_notional"] * 1e4), "spread_bps": float(-t["spread"] / t["traded_notional"] * 1e4),
                "not_filled_usd": float(t["not_filled"]), "not_filled_pct_of_intended": float(100 * (1 - fills_ / intended_)) if intended_ else None}
    summ = {"week": "sessions 442-446 (Y02, synthetic dates)", "equity": EQ, "live": tca(live, L), "paper": tca(paper, P), "live_fix": tca(fix, F), "budget": BUDGET_BPS,
            "pnl": {k: float(tot[k]["pnl_broker"]) for k in tot}, "alpha": {k: float(tot[k]["alpha"]) for k in tot}, "beta": {k: float(tot[k]["beta"]) for k in tot},
            "max_abs_residual": float(wf.residual.abs().max()), "noise_band_5d_pct": {"p05": -1.83, "p95": 2.40},
            "alpha_pct_of_equity_live": float(L["alpha"] / EQ * 100), "pnl_pct_of_equity_live": float(L["pnl_broker"] / EQ * 100),
            "paper_minus_live_pnl": float(P["pnl_broker"] - L["pnl_broker"]), "fix_minus_live_pnl": float(F["pnl_broker"] - L["pnl_broker"]), "as_of": FIXED_CLOCK()}
    for k in ("live", "live_fix"):
        s = summ[k]
        s["within_budget"] = bool(s["shortfall_bps_of_traded"] <= BUDGET_BPS["shortfall_bps_of_traded"] and s["not_filled_pct_of_intended"] <= BUDGET_BPS["not_filled_pct_of_intended"])
    fx = pd.DataFrame([{"version": k, **{kk: v for kk, v in summ[k].items() if kk != "within_budget"}, "pnl": summ["pnl"][k], "within_budget": summ[k].get("within_budget")} for k in ("live", "live_fix")])
    save_csv("pack_fix", fx)
    save_json("pack_tca", {k: summ[k] for k in ("live", "paper", "live_fix")})
    save_json("pack_summary", summ)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(wf.round(0).to_string(index=False)); print(gap.round(1).to_string(index=False)); print(fx.round(3).T.to_string())
    print({k: summ[k] for k in ("max_abs_residual", "alpha_pct_of_equity_live", "pnl_pct_of_equity_live", "paper_minus_live_pnl", "fix_minus_live_pnl")})

if __name__ == "__main__":
    main()
