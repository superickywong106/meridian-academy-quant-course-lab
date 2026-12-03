"""Shared helpers for the Module A1 experiments (Live Trading Stack: From Signals to Broker Reality).

Not run directly. Imported by a1_ladder_gap.py, a1_locate_stress.py, a1_chaos_week.py, a1_state_machine_property.py and
a1_calendar_replay.py, and by the demos a1_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a1_state_machine_property.py

Conventions (same as the I7 experiments):
  * Ground-Truth Market, seed 3, 13 synthetic years of 252 days. Statistics cover Y01-Y12 (index 252 onward, START = 252).
  * The live candidate is the Course 2 momentum book with the pre-registered I7.5 turnover control (rebalance every 21 days,
    exit buffer 1.0): course_lab/desk/book.py, read-only on the factory. Its vectorised result is in
    course_lab/outputs/L2/i7/turnover_grid.csv (gross 1.39, net 1.23 at 1x, 1.07 at 2x).
  * Everything here runs against the SIMULATED broker in course_lab/desk/. No network, no real broker.
  * Execution assumptions that are NOT measured anywhere (ILLUSTRATIVE, labelled in every script that uses them):
    latency (lognormal, median 40 ms), each slice fills a random 50-100% of what is left, at most 10% of expected volume per
    slice, the desk's job runs late on 30% of days (5/15/30/60 minutes), margin limit 2.5x gross, no borrow fees.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are imported or read, never edited.
    Outputs of this module go to course_lab/outputs/L3/a1/.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
from desk import DayMap, DeskRunner, LiveBook, RunConfig, SimConfig, SimMarket  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L3", "a1")
START = 252          # first evaluation day; the year before it is warm-up
FIRST = 140          # the desk starts flat here; the first rebalance is day 147
os.makedirs(OUT, exist_ok=True)


def setup():
    g = gtm.generate()
    market = SimMarket(g)
    return g, market, DayMap.from_gtm_dates(g.dates), LiveBook(market)


def late_job(rng) -> float:
    """ILLUSTRATIVE: the desk's daily job runs late on 30% of days (minutes)."""
    return float(rng.choice([0, 5, 15, 30, 60], p=[0.7, 0.1, 0.1, 0.07, 0.03]))


def desk_returns(runner: DeskRunner, first: int, last: int) -> np.ndarray:
    """Daily return of day d is nav[d] / nav[d-1] - 1, for d in (first, last)."""
    nav = np.array([runner.nav[d] for d in range(first, last)])
    return nav[1:] / nav[:-1] - 1.0


def aggregate(logs, start_day: int) -> dict:
    """Operational totals over days >= start_day."""
    L = [l for l in logs if l.day is not None and l.day >= start_day]
    fn = sum(l.fill_notional for l in L)
    out = {"intended_shares": sum(l.intended_shares for l in L), "accepted_shares": sum(l.accepted_shares for l in L),
           "fill_shares": sum(l.fill_shares for l in L), "fill_notional": fn, "children": sum(l.children for l in L),
           "rejects": sum(sum(l.rejects.values()) for l in L), "refused": sum(sum(l.refused.values()) for l in L),
           "break_days": sum(1 for l in L if l.breaks), "breaks": sum(sum(l.breaks.values()) for l in L),
           "fill_before_ack": sum(l.notes["FILL_BEFORE_ACK"] for l in L)}
    out["realised_cost_bps"] = sum(l.realised_cost_notional_bps for l in L) / fn if fn else float("nan")
    out["model_cost_bps"] = sum(l.model_cost_notional_bps for l in L) / fn if fn else float("nan")
    return out


def save_json(name: str, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=default)


def save_csv(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
