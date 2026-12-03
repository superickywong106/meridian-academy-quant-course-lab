"""A1.2 / A1.3: what if the shorts you need are the shorts you cannot borrow?

Run:   python3 course_lab/experiments/a1_locate_stress.py        (numpy + pandas, about 2 minutes on 4 CPUs)

Why: I4.1 found that 64.2% of the WEEKLY momentum book's gross profit came from the delisting day of stocks it was short (distress
delistings carry a -50% final-day return in the Ground-Truth Market), and the median net Sharpe over ten fresh markets was 0.13. The
live candidate is the same signal with the I7.5 turnover control. A vectorised backtest assumes every short can be borrowed. A real
desk needs a locate (R6 section 2.5: Rule 203(b)(1), [V-search]; Hong Kong short sales only in designated securities, R6 section 1.5, [V]).
R6 has NO borrow-availability or borrow-fee data (R6 section 2.9), so the scenarios below are STRESSES, not estimates:
  A  every short can be located (the vectorised assumption)
  B  5% of names, picked by a hash of the symbol, cannot be located
  C  a name more than 50% below its running peak cannot be located (an opening or increased short is refused; an existing short is kept)
  D  the same at 70% below its peak
The desk runs the SAME book through the simulated broker (US$1m, no execution noise beyond the default model) for 5 seeds per scenario.
A delisting-day attribution of the pick is computed separately with ideal fills (the machinery-free reference in desk/tests/reference_book.py).

Outputs (course_lab/outputs/L3/a1/): locate_stress.csv (one row per scenario x seed), locate_stress.json (scenario means, delisting share).
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from a1_common import FIRST, START, DeskRunner, RunConfig, SimConfig, aggregate, desk_returns, qk, save_csv, save_json, setup
from desk.tests.reference_book import reference_nav

SCEN = {"A_all_locatable": None, "B_5pct_random": 0.05, "C_50pct_off_peak": 0.50, "D_70pct_off_peak": 0.70}
SEEDS = range(5)
EQUITY = 1_000_000.0
G = MARKET = DM = BOOK = DD = None


def locate_for(scen):
    p = SCEN[scen]
    if p is None or scen.startswith("B"):
        return None
    def fn(day, sym):
        slot = MARKET.slot(day - 1, sym)
        return slot < 0 or DD[day - 1, slot] < p
    return fn


def one(args):
    scen, seed = args
    sim = SimConfig(htb_share=SCEN[scen] if scen.startswith("B") else 0.0, locate_fn=locate_for(scen))
    runner = DeskRunner(MARKET, DM, BOOK.fresh(), RunConfig(equity=EQUITY, seed=seed), sim)
    T = G.r.shape[0]
    logs = runner.run(dates=[DM.session(d).date for d in range(FIRST, T)])
    ret = desk_returns(runner, FIRST, T)[START - FIRST - 1:]
    a = aggregate(logs, START)
    sheet = qk.tear_sheet(ret)
    nolocate = sum(l.rejects["NO_LOCATE"] for l in logs if l.day >= START)
    return {"scenario": scen, "seed": seed, "net_sharpe": sheet["sharpe"], "cagr_pct": sheet["cagr_pct"], "max_dd_pct": sheet["max_dd_pct"],
            "no_locate_rejects": nolocate, "orders": a["children"], "fill_rate_vs_intended": round(a["fill_shares"] / a["intended_shares"], 4), "breaks": a["breaks"]}


def main():
    global G, MARKET, DM, BOOK, DD
    G, MARKET, DM, BOOK = setup()
    close, age = MARKET.close, G.age
    run_peak, DD = close[0].copy(), np.zeros_like(close)
    for t in range(close.shape[0]):
        run_peak = np.where(age[t] == 0, close[t], np.maximum(run_peak, close[t]))
        DD[t] = 1.0 - close[t] / run_peak
    jobs = [(s, k) for s in SCEN for k in SEEDS]
    with mp.get_context("fork").Pool(4) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    save_csv("locate_stress", df)

    nav, gross_pnl, delist_pnl = reference_nav(MARKET, BOOK.scores, BOOK.uni, FIRST, G.r.shape[0], EQUITY, attribution=True)
    sel = slice(START - FIRST, None)
    share = float(delist_pnl[sel].sum() / gross_pnl[sel].sum())
    summary = {s: {"net_sharpe_mean": round(float(d.net_sharpe.mean()), 2), "net_sharpe_min": round(float(d.net_sharpe.min()), 2), "net_sharpe_max": round(float(d.net_sharpe.max()), 2),
                   "cagr_pct_mean": round(float(d.cagr_pct.mean()), 1), "no_locate_rejects_mean": int(round(d.no_locate_rejects.mean())),
                   "fill_rate_mean": round(float(d.fill_rate_vs_intended.mean()), 3), "breaks": int(d.breaks.sum())}
               for s, d in df.groupby("scenario")}
    save_json("locate_stress", {"scenarios": summary, "equity": EQUITY, "seeds": list(SEEDS),
                                "delisting_day_share_of_gross_pnl_pick": round(share, 3), "delisting_day_gross_pnl_usd": round(float(delist_pnl[sel].sum())),
                                "gross_pnl_usd": round(float(gross_pnl[sel].sum())), "i4_1_weekly_book_share": 0.642, "assumption": "STRESS scenarios, not estimates: R6 has no borrow data"})
    print(pd.DataFrame(summary).T.to_string())
    print("delisting-day share of the pick's gross P&L (ideal fills):", round(share, 3))


if __name__ == "__main__":
    main()
