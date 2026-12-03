"""E7.2 demo: a lag-test harness you can paste into any project, run on the three course strategies.

Run (numpy + pandas only; about 10 seconds):
    python3 course_lab/demos/e7_2_lag_harness.py

lag_table() runs ONE weight matrix through four execution timings and returns the gross Sharpe of each:
    same_bar   (T+0)  weights decided at close t earn day t        <- the bug; never a headline number
    t+1_close         trade at close t, earn t+1 onward
    t+1_open          trade at the next open
    t+2_open          one more day of delay
diagnose() turns a row into two words: which way the same-bar bug points, and what shape the honest columns have.
The thresholds in diagnose() are STARTING POINTS chosen by eye on exactly three strategies. Re-calibrate them on strategies
whose truth you know before you rely on them. The table itself (which needs no thresholds) is the deliverable.
Every cell is rechecked against outputs/L1/tplus_table.json, which the course published in lesson E1.2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
TIMINGS = ["same_bar", "t+1_close", "t+1_open", "t+2_open"]


def lag_table(g, books: dict) -> pd.DataFrame:
    rows = {name: {ex: gtm.stats(gtm.pnl_from_weights(g, w, ex)["gross"], start=START)["sharpe"] for ex in TIMINGS}
            for name, w in books.items()}
    return pd.DataFrame(rows).T[TIMINGS]


def diagnose(row, bug_tol=0.5):
    bonus = row["same_bar"] - row["t+1_close"]                     # what the bug adds (or takes away)
    bug = "none" if abs(bonus) <= bug_tol else ("INFLATES" if bonus > 0 else "CHARGES YOU")
    fill_loss = (row["t+1_close"] - row["t+1_open"]) / abs(row["t+1_close"])         # cost of trading at the open, not the close
    decay = row["t+2_open"] / row["t+1_open"]                                        # what one more day of delay does
    shape = "flat" if (decay >= 0.95 and fill_loss <= 0.10) else "decays"
    return bonus, fill_loss, decay, bug, shape


def stamp(signal_time, fill_time, price):
    return f"signal time: {signal_time} | fill time: {fill_time} | price used: {price}"


def main():
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    idx = g.adjusted_index()
    N = idx.shape[1]
    elig = pit & (g.age >= 130)
    past = np.vstack([np.full((125, N), np.nan), idx[:-125]])
    skip5 = np.vstack([np.full((5, N), np.nan), idx[:-5]])
    rev_ok = pit & (g.age >= 6)
    books = {
        "Strategy Zero (breakout 20/10)": S.breakout(g, 20, 10, pit),
        "Slow momentum 120/5": S.decile_long_short(np.where(elig, skip5 / past - 1, np.nan), elig, 0.1, 5),
        "5-day reversal": S.decile_long_short(np.where(rev_ok, -(idx / skip5 - 1), np.nan), rev_ok, 0.1, 1),
    }
    table = lag_table(g, books)

    published = json.loads((LAB / "outputs" / "L1" / "tplus_table.json").read_text())["rows"]
    for (name, row), pub in zip(table.iterrows(), published.values()):
        assert row.to_dict() == pub, (name, row.to_dict(), pub)

    print(stamp("close of day t", "next open (t+1)", "open t+1") + "  <- the headline columns")
    print("\nLAG TABLE: gross Sharpe, Y01-Y12, point-in-time universe, T+0 = same bar")
    print(f"{'strategy':32s} {'same_bar':>9s} {'t+1_close':>9s} {'t+1_open':>9s} {'t+2_open':>9s} | {'bonus':>7s} {'fill loss':>9s} {'decay':>6s} | bug, shape")
    for name, row in table.iterrows():
        bonus, fill_loss, decay, bug, shape = diagnose(row)
        print(f"{name:32s} {row['same_bar']:9.2f} {row['t+1_close']:9.2f} {row['t+1_open']:9.2f} {row['t+2_open']:9.2f} | "
              f"{bonus:7.2f} {fill_loss:8.0%} {decay:6.2f} | {bug}, {shape}")
    print("\nbonus = same_bar - t+1_close | fill loss = share of the t+1_close Sharpe lost by trading at the open | decay = t+2_open / t+1_open")
    print("matches outputs/L1/tplus_table.json cell by cell: True")


if __name__ == "__main__":
    main()
