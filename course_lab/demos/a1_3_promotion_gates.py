"""A1.3: the gap-band card, written before the first order, and a promotion gate that reads process metrics, not the month's P&L.

Run:   python3 course_lab/demos/a1_3_promotion_gates.py        (numpy + pandas, about 20 seconds)
Needs course_lab/outputs/L3/a1/ladder_gap.json (run experiments/a1_ladder_gap.py first). Output captured 2026-10-27.

The card takes its EXPECTED values from the 20-seed ladder experiment (Alex, US$50k). The TOLERANCES are ILLUSTRATIVE house rules chosen here, before
the candidates run, and wider than the simulator's own seed-to-seed noise: that noise is for 12 years of fills, a month has about 1/144 of them, and the simulator is not the world.
Five candidate 'small-live months' (21 sessions after the book is built, simulated broker, US$50k):
  clean (seed 100) and three more clean seeds; a hidden locate problem (30% of names cannot be shorted); a reject storm every morning with no catch-up job;
  a silent message loss on one day. The month's net return is printed next to the verdict to show it is not what the gate reads.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from a1_common import OUT, FIRST, DeskRunner, RunConfig, SimConfig, aggregate, desk_returns, late_job, qk, setup  # noqa: E402
from desk import FaultPlan, Outage, RejectWindow  # noqa: E402

CARD_DATE = "2026-10-27"
WINDOW = (253, 274)          # 21 sessions after the rebalance decided at the close of day 252


def month(g, market, dm, book, seed, sim=None, faults=None, **cfg):
    r = DeskRunner(market, dm, book.fresh(), RunConfig(equity=50_000.0, seed=seed, delay_minutes=late_job, **cfg), sim or SimConfig(), faults)
    logs = r.run(dates=[dm.session(d).date for d in range(FIRST, WINDOW[1])])
    ret = desk_returns(r, FIRST, WINDOW[1])[WINDOW[0] - FIRST - 1:]
    a = aggregate([l for l in logs if WINDOW[0] <= l.day < WINDOW[1]], WINDOW[0])
    nav = r.nav[WINDOW[1] - 1] / r.nav[WINDOW[0] - 1] - 1
    return {"fill_rate": a["fill_shares"] / a["accepted_shares"] if a["accepted_shares"] else 0.0, "reject_share": a["rejects"] / max(a["children"] + a["rejects"], 1),
            "slippage_bps": a["realised_cost_bps"] - a["model_cost_bps"], "break_days": a["break_days"], "month_return_pct": 100 * nav}


def main():
    band = json.load(open(os.path.join(OUT, "ladder_gap.json")))["gap_band"]["alex_50k"]
    card = {"expected_slippage_vs_model_bps": band["slippage_vs_model_bps"]["mean"], "seed_band_bps": (band["slippage_vs_model_bps"]["p05"], band["slippage_vs_model_bps"]["p95"]),
            "expected_fill_rate": band["fill_rate_vs_accepted"]["mean"], "expected_net_cagr_gap_pts": band["cagr_gap_pct"]["mean"],
            "expected_tracking_error_bps_yr": band["tracking_error_bps_yr"]["mean"], "unreconciled_break_days": 0}
    gate = {"slippage_vs_model_bps": 10.0, "min_fill_rate": 0.95 * card["expected_fill_rate"], "max_reject_share": 0.01, "max_break_days": 0}
    print(f"GAP-BAND CARD  written {CARD_DATE}, before the first order  (book: momentum 120/5, 21-day rebalance, exit buffer 1.0; Alex US$50k)")
    for k, v in card.items():
        print(f"   {k:<34} {v}")
    print(f"GATE (illustrative tolerances, set now): |slippage vs model| <= {gate['slippage_vs_model_bps']} bps, fill rate >= {gate['min_fill_rate']:.2f}, "
          f"rejects <= {gate['max_reject_share']:.0%} of orders, break days == {gate['max_break_days']}. Month's P&L is NOT in the gate.")
    g, market, dm, book = setup()
    sess = lambda day: dm.session(day).open_utc                                                                              # noqa: E731
    storms = [RejectWindow(sess(d) - timedelta(minutes=30), sess(d) + timedelta(hours=1), "SESSION_BLOCKED") for d in range(WINDOW[0], WINDOW[1])]
    cands = [("clean, seed 100", month(g, market, dm, book, 100)),
             ("clean, seed 101", month(g, market, dm, book, 101)), ("clean, seed 102", month(g, market, dm, book, 102)), ("clean, seed 103", month(g, market, dm, book, 103)),
             ("30% of names cannot be shorted", month(g, market, dm, book, 100, SimConfig(htb_share=0.30))),
             ("reject storm every morning, no catch-up job", month(g, market, dm, book, 100, faults=FaultPlan(reject_windows=storms))),
             ("silent message loss on one day", month(g, market, dm, book, 100, faults=FaultPlan(outages=[Outage(sess(WINDOW[0]) + timedelta(minutes=5), sess(WINDOW[0]) + timedelta(hours=2), replay=False, visible_gap=False)])))]
    print(f"{'candidate month':<46} {'fill':>5} {'rejects':>8} {'slip bps':>9} {'breaks':>7} {'month P&L':>10}   verdict")
    for name, m in cands:
        why = []
        if abs(m["slippage_bps"]) > gate["slippage_vs_model_bps"]:
            why.append("slippage")
        if m["fill_rate"] < gate["min_fill_rate"]:
            why.append("fill rate")
        if m["reject_share"] > gate["max_reject_share"]:
            why.append("rejects")
        if m["break_days"] > gate["max_break_days"]:
            why.append("breaks")
        print(f"{name:<46} {m['fill_rate']:>5.2f} {m['reject_share']:>8.1%} {m['slippage_bps']:>9.2f} {m['break_days']:>7d} {m['month_return_pct']:>9.2f}%   {'PASS' if not why else 'FAIL: ' + ', '.join(why)}")


if __name__ == "__main__":
    main()
