"""A4.4: live vs sim, closing the gap systematically. A gap report by category, a pre-registered gap budget, and a re-simulation after each fix.

Run:   python3 course_lab/experiments/a4_4_gap_report.py        (numpy + pandas, about 2 minutes on 4 CPUs)

A1.3's ladder found that the live-vs-vectorised gap of the Course 2 momentum book (net Sharpe 1.23 -> 1.11) was the MODEL (share counts drift between
rebalances; the vectorised simulator holds constant weights for free), not execution noise. This script turns that finding into a method.

Design (the gap budget was written before the runs; see BUDGET):
  1. The ladder, re-run at the US$5m pilot-sleeve size (Morgan's small-live size) with a SIMULATED broker:
        vectorised factory (1.23) -> share-count simulator (new, 1 s) -> desk ideal fills (11 s) -> desk realistic fills (3 seeds).
     The share-count simulator is the FIX for the biggest line: it holds share counts between rebalances. Parity with the desk's ideal-fill run is asserted
     to the last decimal (max absolute daily difference 0.0).
  2. Year-by-year gap (vectorised minus desk, 12 years): a gap with the same sign every year is a model error, not noise.
  3. Category what-ifs on the desk, each ALONE against the realistic baseline, 3 execution seeds each. These are things that go wrong live; the base simulation
     has none of them switched on:
        costs     the broker charges twice the half-spread the model assumes (SimConfig.cost_mult = 2)
        fills     a tight participation cap (2% of volume per slice instead of 10%)
        latency   the daily job runs hours late on half the days (0/60/180/300 min), and 2 s of network latency
        data      the signal is built from data three days old (a stale feed)
        bugs      the A1.6 retry bug: a lost acknowledgement is retried under a NEW client order id (2% of orders)
  4. Diagnostics per run: realised minus model cost (bps), fill rate vs intended, orders sent vs intended, reconciliation break days.
  5. The same costs what-if run in the share-count simulator (1 s per run): the cheap simulator agrees with the desk on the sign and size of the cost effect.
  6. After the fix, the remaining gap (share-count simulator vs desk realistic) is the execution line.

What each output means (course_lab/outputs/L3/a4/)
  gap_ladder.csv         the steps: net Sharpe, CAGR, final wealth, with the change from the previous step
  gap_years.csv          year by year: vectorised, desk realistic, gap in return (points)
  gap_categories.csv     the what-ifs: change in net Sharpe and CAGR vs baseline, the diagnostic, the budget and the verdict
  gap_summary.json       headline numbers
ILLUSTRATIVE: all execution assumptions (a1_common.py) and the what-if sizes above. Dollars are SYNTHETIC.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from a1_common import FIRST, START, aggregate, desk_returns, late_job, qk, setup
from a4_common import FIXED_CLOCK, FaultPlan, RunConfig, SimConfig, save_csv, save_json
from desk import DeskRunner, live_strategy
from factory import FactoryConfig, GTMData, evaluate

EQ = 5_000_000.0
SEEDS = (0, 1, 2)
IDEAL = SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9)
BUDGET = {"model": 0.05, "costs": 0.05, "fills": 0.02, "latency": 0.02, "data": 0.03, "bugs": 0.03}      # net Sharpe points, agreed before the runs
G = MARKET = DM = BOOK = None
T = 0


def heavy_late(rng) -> float:
    return float(rng.choice([0, 60, 180, 300], p=[0.5, 0.2, 0.2, 0.1]))


class StaleBook:
    """The LiveBook with its signal lagged by `lag` days: a stale data feed. Uses the book's own decide(); only the score array is shifted."""

    @staticmethod
    def make(book, lag: int):
        b = book.fresh()
        s = b.scores
        b.scores = np.vstack([np.full((lag, s.shape[1]), np.nan), s[:-lag]])
        b.uni = b.panel.pit & np.isfinite(b.scores)
        return b


SCEN = {
    "baseline_realistic": dict(sim=SimConfig(), cfg=dict(delay_minutes=late_job)),
    "costs_2x": dict(sim=SimConfig(cost_mult=2.0), cfg=dict(delay_minutes=late_job)),
    "fills_cap_2pct": dict(sim=SimConfig(pov_cap=0.02), cfg=dict(delay_minutes=late_job)),
    "latency_hours_late": dict(sim=SimConfig(latency_ms=2000.0), cfg=dict(delay_minutes=heavy_late)),
    "data_3_days_stale": dict(sim=SimConfig(), cfg=dict(delay_minutes=late_job), stale=3),
    "bugs_retry_new_id": dict(sim=SimConfig(), cfg=dict(delay_minutes=late_job, new_id_on_retry=True), faults=dict(p_ack_lost=0.02)),
}


def one(args):
    name, seed, ideal = args
    sc = SCEN[name] if not ideal else dict(sim=IDEAL, cfg={})
    book = StaleBook.make(BOOK, sc["stale"]) if sc.get("stale") else BOOK.fresh()
    faults = FaultPlan(**sc["faults"]) if sc.get("faults") else None
    runner = DeskRunner(MARKET, DM, book, RunConfig(equity=EQ, seed=seed, **sc["cfg"]), sc["sim"], faults)
    logs = runner.run(dates=[DM.session(d).date for d in range(FIRST, T)])
    ret = desk_returns(runner, FIRST, T)[START - FIRST - 1:]
    a = aggregate(logs, START)
    over = sum(1 for l in logs if l.day is not None and l.day >= START and l.intended_shares and l.accepted_shares > 1.02 * l.intended_shares)
    return {"name": "ideal" if ideal else name, "seed": seed, "ret": ret, "fill_rate": a["fill_shares"] / a["intended_shares"], "slip_vs_model": a["realised_cost_bps"] - a["model_cost_bps"],
            "realised_cost_bps": a["realised_cost_bps"], "model_cost_bps": a["model_cost_bps"], "over_sent_days": over, "break_days": a["break_days"],
            "sent_over_intended": a["accepted_shares"] / a["intended_shares"]}


def share_count_sim(book, market, equity, cost_mult=1.0, first=FIRST):
    """The research simulator, FIXED: holds SHARE COUNTS between rebalances (decided at the close, traded at the next open at the half-spread)."""
    g = market.g
    Tn = g.r.shape[0]
    cash, pos, pending, nav = float(equity), {}, [], {}
    for d in range(first, Tn):
        for sym, sign, q in pending:
            slot = market.slot(d, sym)
            if slot < 0 or not market.tradable(d, sym):
                continue
            px = market.open[d, slot] * (1 + sign * market.hs[d, slot] * cost_mult / 1e4)
            pos[sym] = pos.get(sym, 0) + sign * q
            cash -= sign * q * px
        for sym, final in market.delisted(d).items():
            q = pos.pop(sym, 0)
            if q:
                cash += q * final
        v = cash
        for sym, q in pos.items():
            if q:
                p = market.last_price(sym, d)
                v += q * (p if np.isfinite(p) else 0.0)
        nav[d] = v
        tg = book.decide(d, v)
        pending = []
        if d + 1 < Tn:
            for sym in sorted(set(tg) | {s for s, q in pos.items() if q}):
                diff = tg.get(sym, 0) - pos.get(sym, 0)
                if diff:
                    pending.append((sym, 1 if diff > 0 else -1, abs(diff)))
    a = np.array([nav[d] for d in range(first, Tn)])
    return (a[1:] / a[:-1] - 1.0)[START - first - 1:]


def main():
    global G, MARKET, DM, BOOK, T
    G, MARKET, DM, BOOK = setup()
    T = G.r.shape[0]
    cfg = FactoryConfig(cost_mult=1.0)
    ts = evaluate(live_strategy(), cfg, data=GTMData().load(cfg))
    vec = ts.net_returns
    vs = qk.tear_sheet(vec)
    assert (ts.gross["sharpe"], ts.net["sharpe"]) == (1.39, 1.23)

    jobs = [("ideal", 0, True)] + [(n, s, False) for n in SCEN for s in SEEDS]
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(one, jobs, chunksize=1)
    by: dict = {}
    for r in res:
        by.setdefault(r["name"], []).append(r)

    def sheet(name):
        shs = [qk.tear_sheet(r["ret"]) for r in by[name]]
        return {k: float(np.mean([s[k] for s in shs])) for k in ("sharpe", "cagr_pct", "max_dd_pct", "final_wealth")}

    # --- the fix: the share-count simulator, parity with the desk's ideal fills
    sc1bn = share_count_sim(BOOK.fresh(), MARKET, 1e9)
    sc5m = share_count_sim(BOOK.fresh(), MARKET, EQ)
    ideal1bn = share_count_sim(BOOK.fresh(), MARKET, 1e9)
    runner = DeskRunner(MARKET, DM, BOOK.fresh(), RunConfig(equity=1e9, seed=0), IDEAL)
    runner.run(dates=[DM.session(d).date for d in range(FIRST, T)])
    desk_ideal_1bn = desk_returns(runner, FIRST, T)[START - FIRST - 1:]
    parity = float(np.abs(ideal1bn - desk_ideal_1bn).max())
    assert parity == 0.0, parity

    steps = [("1 vectorised factory: constant weights, free daily rebalance", qk.tear_sheet(vec)),
             ("2 share-count simulator: hold shares between rebalances (US$1bn, no rounding)", qk.tear_sheet(sc1bn)),
             ("3 + whole shares at US$5m", qk.tear_sheet(sc5m)),
             ("4 desk, ideal fills at US$5m (the broker simulation with the frictions off)", sheet("ideal")),
             ("5 desk, realistic fills at US$5m (latency, partial fills, 10% cap, late job; 3 seeds)", sheet("baseline_realistic"))]
    lad = pd.DataFrame([{"step": n, "sharpe": s["sharpe"], "cagr_pct": s["cagr_pct"], "max_dd_pct": s["max_dd_pct"], "final_wealth": s["final_wealth"]} for n, s in steps])
    lad["d_sharpe"] = lad.sharpe.diff()
    lad["d_cagr_pct"] = lad.cagr_pct.diff()
    save_csv("gap_ladder", lad)

    # --- year by year
    desk_b = np.mean([r["ret"] for r in by["baseline_realistic"]], axis=0)
    yrs = []
    for y in range(12):
        sl = slice(y * 252, (y + 1) * 252)
        a = float(np.prod(1 + vec[sl]) - 1)
        b = float(np.prod(1 + desk_b[sl]) - 1)
        c = float(np.prod(1 + sc5m[sl]) - 1)
        yrs.append({"year": f"Y{y + 1:02d}", "vectorised_pct": a * 100, "desk_realistic_pct": b * 100, "gap_points": (b - a) * 100, "share_count_sim_pct": c * 100,
                    "gap_after_fix_points": (b - c) * 100})
    yd = pd.DataFrame(yrs)
    save_csv("gap_years", yd)

    # --- categories
    base = sheet("baseline_realistic")
    rows = []
    for name, cat in (("costs_2x", "costs"), ("fills_cap_2pct", "fills"), ("latency_hours_late", "latency"), ("data_3_days_stale", "data"), ("bugs_retry_new_id", "bugs")):
        s = sheet(name)
        runs = by[name]
        rows.append({"category": cat, "what_if": name, "d_sharpe": s["sharpe"] - base["sharpe"], "d_cagr_pts": s["cagr_pct"] - base["cagr_pct"],
                     "slippage_vs_model_bps": float(np.mean([r["slip_vs_model"] for r in runs])), "fill_rate": float(np.mean([r["fill_rate"] for r in runs])),
                     "sent_over_intended": float(np.mean([r["sent_over_intended"] for r in runs])), "over_sent_days": float(np.mean([r["over_sent_days"] for r in runs])),
                     "break_days": float(np.mean([r["break_days"] for r in runs])), "budget_sharpe": BUDGET[cat]})
    mdl = lad.sharpe.iloc[1] - lad.sharpe.iloc[0]
    rows.insert(0, {"category": "model", "what_if": "constant weights vs share counts", "d_sharpe": mdl, "d_cagr_pts": lad.cagr_pct.iloc[1] - lad.cagr_pct.iloc[0],
                    "slippage_vs_model_bps": float("nan"), "fill_rate": float("nan"), "sent_over_intended": float("nan"), "over_sent_days": float("nan"),
                    "break_days": float("nan"), "budget_sharpe": BUDGET["model"]})
    cat = pd.DataFrame(rows)
    cat["over_budget"] = cat.d_sharpe.abs() > cat.budget_sharpe
    cat["rank_by_impact"] = cat.d_sharpe.abs().rank(ascending=False).astype(int)
    save_csv("gap_categories", cat)

    # --- the cheap simulator agrees with the desk on the costs what-if
    sc_cost = qk.tear_sheet(share_count_sim(BOOK.fresh(), MARKET, EQ, cost_mult=2.0))
    base_sc = qk.tear_sheet(sc5m)
    vec2 = evaluate(live_strategy(), FactoryConfig(cost_mult=2.0), data=GTMData().load(FactoryConfig(cost_mult=2.0)))

    total = lad.sharpe.iloc[-1] - lad.sharpe.iloc[0]
    summ = {"equity": EQ, "seeds": list(SEEDS), "parity_max_abs_daily_diff": parity, "ladder": lad.to_dict("records"), "total_gap_sharpe": total,
            "model_line_share_of_gap_pct": float(100 * mdl / total), "years_negative": int((yd.gap_points < 0).sum()), "years": 12,
            "gap_points_by_year_min": float(yd.gap_points.min()), "gap_points_by_year_max": float(yd.gap_points.max()), "gap_points_mean": float(yd.gap_points.mean()),
            "gap_after_fix_points_by_year_abs_max": float(yd.gap_after_fix_points.abs().max()),
            "categories": cat.to_dict("records"), "budget": BUDGET,
            "costs2x": {"desk_sharpe": sheet("costs_2x")["sharpe"], "share_count_sim_sharpe_1x": base_sc["sharpe"], "share_count_sim_sharpe_2x": sc_cost["sharpe"],
                        "vectorised_sharpe_2x": vec2.net["sharpe"]},
            "tracking_error_bps_yr_before_fix": float((desk_b - vec).std(ddof=1) * np.sqrt(252) * 1e4), "tracking_error_bps_yr_after_fix": float((desk_b - sc5m).std(ddof=1) * np.sqrt(252) * 1e4),
            "as_of": FIXED_CLOCK()}
    save_json("gap_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(lad.round(3).to_string(index=False))
    print(yd.round(2).to_string(index=False))
    print(cat.round(3).to_string(index=False))
    print({k: summ[k] for k in ("parity_max_abs_daily_diff", "total_gap_sharpe", "model_line_share_of_gap_pct", "years_negative", "gap_points_mean", "gap_after_fix_points_by_year_abs_max",
                                "costs2x", "tracking_error_bps_yr_before_fix", "tracking_error_bps_yr_after_fix")})


if __name__ == "__main__":
    main()
