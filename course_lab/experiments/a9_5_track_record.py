"""A9.5 experiment: rebuild a month of the desk's track record from raw fills, tie it to NAV, and report it with the worst drawdown first.

Run (numpy + pandas; about 1 to 2 minutes, deterministic):
    python3 course_lab/experiments/a9_5_track_record.py

Part A  RAW FILLS -> NAV. The A3.6 ensemble book (US$5m simulated paper account) is run on the desk simulator for 21 sessions (days 190-210, the first month after its first
        rebalance on day 189), exactly as a4_1b_ensemble_week.py runs its first five. The BROKER'S fill ledger (a4_common.LedgerRunner, an independent record of every real
        execution) is the only input to the rebuild: positions = signed cumulative fills, cash = start cash minus signed fill value, NAV = cash + positions x the day's close.
        The rebuilt NAV is tied to the NAV the runner reports. Then four errors are injected on purpose (a dropped fill, a mispriced fill, a duplicated fill, a stale mark) and
        the tie-out is run again: each must break by the right amount.
Part B  THREE LANES. The same book in the backtest lane (the A3.6 vectorised twin: ideal fills at the next open) and the paper lane (the desk simulator). There is NO live lane in the
        course simulator and none is invented. A splice (backtest up to a join month, paper after it) is computed at several join points to show that the headline depends on where you
        join. Lanes never merge: each is reported on its own row.
Part C  WORST FIRST. The paper lane's report card, ordered worst drawdown first, from outputs/L3/a3/book_curves_monthly.csv and book_summary.json.

Simulated data. Fees and stamp are zero in the simulator (no fee model). Not investment advice. Not legal, tax or regulatory advice.
Outputs (course_lab/outputs/L3/a9/): a9_5_fills_month.csv  a9_5_tieout.csv  a9_5_injected_breaks.csv  a9_5_lanes.csv  a9_5_splice.csv  a9_5_worst_first.csv  a9_5_summary.json
"""
import json
import os

import numpy as np
import pandas as pd

import a9_common as C
import a3_6_ensemble_book as A36
from a4_4c_order_sequencing import build
from a4_common import LedgerRunner, RunConfig, SimConfig
from desk import DayMap, Side

FIRST, LAST = A36.FIRST, 210


def rebuild_nav(fills: pd.DataFrame, market, days, equity, drop=None, bad_price=None, dup=None, stale_mark=None):
    """The whole tie-out in 12 lines: positions and cash from raw fills only, marked at each close."""
    f = fills.copy()
    if drop is not None:
        f = f.drop(index=drop)
    if bad_price is not None:
        f.loc[bad_price[0], "price"] += bad_price[1]
    if dup is not None:
        f = pd.concat([f, f.loc[[dup]]], ignore_index=True)
    f["signed_qty"] = np.where(f.side == Side.BUY.value, f.qty, -f.qty)
    f["cash_flow"] = -f.signed_qty * f.price
    out = []
    for d in days:
        upto = f[f.day <= d]
        pos = upto.groupby("symbol").signed_qty.sum()
        cash = equity + upto.cash_flow.sum()
        mark_day = d - 1 if (stale_mark is not None and d == stale_mark) else d
        value = sum(q * market.last_price(s, mark_day) for s, q in pos.items() if q)
        out.append({"day": d, "cash": cash, "positions_value": value, "nav_rebuilt": cash + value})
    return pd.DataFrame(out)


def pct_stats(r, ppy):
    r = np.asarray(r, float)
    w = np.cumprod(1 + r)
    n = len(r)
    return {"cagr_pct": 100 * (w[-1] ** (ppy / n) - 1), "sharpe": C.sharpe(r, ppy), "max_dd_pct": 100 * C.max_dd(r), "months": n if ppy == 12 else None}


def main():
    c = build()
    w = c["w"]
    book = A36.EnsembleBook(w.market, c["W21"], c["Ru21"], c["m"], c["cov"], c["shadow"])
    dm = DayMap.from_gtm_dates(w.g.dates)
    late = lambda rng: float(rng.choice([0, 5, 15, 30, 60], p=[0.7, 0.1, 0.1, 0.07, 0.03]))  # noqa: E731
    r = LedgerRunner(w.market, dm, book, RunConfig(equity=A36.EQUITY, seed=0, n_slices=3, delay_minutes=late, keep_orders=True), SimConfig())
    r.run(dates=[dm.session(d).date for d in range(FIRST, LAST + 1)])
    days = list(range(FIRST, LAST + 1))
    rows = []
    for d, es in sorted(r.fills_by_day().items()):
        for e in es:
            rows.append({"day": d, "exec_id": e["exec_id"], "symbol": e["symbol"], "side": e["side"], "qty": e["qty"], "price": e["price"], "reason": e["reason"]})
    fills = pd.DataFrame(rows)
    fills = fills[fills.day <= LAST].reset_index(drop=True)
    C.save_csv("a9_5_fills_month", fills)

    reb = rebuild_nav(fills, w.market, days, A36.EQUITY)
    rep = pd.DataFrame({"day": days, "nav_reported": [r.nav_of(r.eod[d][0], r.eod[d][1], d) for d in days]})
    tie = reb.merge(rep, on="day")
    tie["break_usd"] = tie.nav_rebuilt - tie.nav_reported
    C.save_csv("a9_5_tieout", tie)
    nf = len(fills)
    # ---- injected errors
    big = int(fills.assign(v=fills.qty * fills.price).v.idxmax())
    mid = int(len(fills) // 2)
    lastday = days[-1]
    tests = []
    for name, kw in [("clean rebuild", {}), ("one fill dropped (the largest)", dict(drop=[big])), ("one fill mispriced by 0.05 per share", dict(bad_price=(mid, 0.05))),
                     ("one fill counted twice (a duplicate message)", dict(dup=mid)), ("stale mark on the last day", dict(stale_mark=lastday))]:
        t = rebuild_nav(fills, w.market, days, A36.EQUITY, **kw)
        b = (t.nav_rebuilt.to_numpy() - rep.nav_reported.to_numpy())
        tests.append({"case": name, "max_abs_break_usd": float(np.abs(b).max()), "last_day_break_usd": float(b[-1]), "ties_within_1_cent": bool(np.abs(b).max() < 0.01),
                      "detail": {"fill_row": mid if "mispriced" in name or "twice" in name else (big if "dropped" in name else None)}})
    tests_df = pd.DataFrame([{k: v for k, v in t.items() if k != "detail"} for t in tests])
    C.save_csv("a9_5_injected_breaks", tests_df)

    # ---- lanes (monthly curves, A3.6)
    cv = pd.read_csv(os.path.join(C.LAB, "outputs", "L3", "a3", "book_curves_monthly.csv"))
    twin = cv["vectorised_twin"].to_numpy(float)
    desk = cv["desk_nav"].to_numpy(float)
    rt = twin / np.concatenate([[1.0], twin[:-1]]) - 1
    rd = desk / np.concatenate([[1.0], desk[:-1]]) - 1
    lanes = [{"lane": "BACKTEST (vectorised twin, ideal fills; monthly closes)", **pct_stats(rt, 12)}, {"lane": "PAPER (desk simulator, realistic execution; monthly closes)", **pct_stats(rd, 12)},
             {"lane": "LIVE", "cagr_pct": None, "sharpe": None, "max_dd_pct": None, "months": 0}]
    C.save_csv("a9_5_lanes", pd.DataFrame(lanes))
    sp = []
    for j in (12, 36, 72, 108):
        rs = np.concatenate([rt[:j], rd[j:]])
        s = pct_stats(rs, 12)
        sp.append({"backtest_months": j, "paper_months": 144 - j, "spliced_cagr_pct": s["cagr_pct"], "spliced_sharpe": s["sharpe"], "spliced_max_dd_pct": s["max_dd_pct"]})
    C.save_csv("a9_5_splice", pd.DataFrame(sp))

    # ---- worst first
    ds = json.load(open(os.path.join(C.LAB, "outputs", "L3", "a3", "book_summary.json")))["desk"]
    yr = [(1 + rd[i * 12:(i + 1) * 12]).prod() - 1 for i in range(12)]
    wf = pd.DataFrame([
        {"order": 1, "item": "Worst drawdown (peak to trough, daily)", "value": f"{ds['desk_max_dd_pct']:.1f}%"},
        {"order": 2, "item": "Longest time below a previous peak", "value": f"{ds['desk_longest_underwater_days']} days"},
        {"order": 3, "item": "Worst calendar year", "value": f"{100 * min(yr):.1f}% (Y{int(np.argmin(yr)) + 1:02d})"},
        {"order": 4, "item": "Worst month", "value": f"{100 * rd.min():.1f}% ({cv.month[int(np.argmin(rd))]})"},
        {"order": 5, "item": "Losing years", "value": f"{sum(1 for v in yr if v < 0)} of 12"},
        {"order": 6, "item": "Net Sharpe, paper lane, 12 simulated years", "value": f"{ds['desk_net_sharpe']:.2f}"},
        {"order": 7, "item": "CAGR, paper lane", "value": f"{ds['desk_cagr_pct']:.1f}%"},
    ])
    C.save_csv("a9_5_worst_first", wf)

    base = tie.set_index("day")
    summ = {"first_day": FIRST, "last_day": LAST, "sessions_after_first_rebalance": LAST - FIRST, "fills": nf, "symbols": int(fills.symbol.nunique()),
            "fills_by_reason": fills.reason.value_counts().to_dict(),
            "start_nav": A36.EQUITY, "reported_nav_last": float(base.nav_reported.iloc[-1]), "rebuilt_nav_last": float(base.nav_rebuilt.iloc[-1]),
            "max_abs_break_usd_clean": float(tie.break_usd.abs().max()), "month_return_pct": 100 * float(base.nav_reported.iloc[-1] / A36.EQUITY - 1),
            "injected": json.loads(tests_df.to_json(orient="records")), "lanes": json.loads(pd.DataFrame(lanes).to_json(orient="records")),
            "splice": sp, "worst_first": json.loads(wf.to_json(orient="records")), "yearly_pct_paper": [round(100 * v, 2) for v in yr], "label": "SIMULATED; fees and stamp zero (no fee model)"}
    C.save_json("a9_5_summary", summ)
    pd.set_option("display.width", 250)
    print(tie.round(2).to_string(index=False))
    print(tests_df.to_string())
    print(pd.DataFrame(lanes).round(2).to_string())
    print(pd.DataFrame(sp).round(2).to_string())
    print(wf.to_string())
    print({k: v for k, v in summ.items() if k in ("fills", "symbols", "fills_by_reason", "reported_nav_last", "rebuilt_nav_last", "max_abs_break_usd_clean", "month_return_pct")})


if __name__ == "__main__":
    main()
