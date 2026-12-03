"""E10.4 demo: plant seven bugs in the Strategy Zero pipeline and see which cheap check catches which.

Run (numpy + pandas only, about 40 s, deterministic):
    python3 course_lab/demos/e10_4_seeded_bugs.py

Why: an AI reviewer is a second pair of eyes with an UNKNOWN catch rate (research/quant/R2 Part G #10: no study of AI reviewers catching
look-ahead bugs was found). This script does not test a reviewer. It does the part you CAN measure today: which seeded bugs
the deterministic checks catch, so you know what is left for a reviewer, human or AI, to find. Paste the "canary diff" of any
row into your own reviewer and score it (see the scoreboard at the end).

The target is the capstone pipeline: Strategy Zero (20-day-high breakout, hold 10 days, equal weight, point-in-time universe,
next-open fill, half-spread costs) on the Ground-Truth Market, seed 3, scored on Y01-Y12. V0 is the clean pipeline and must
reproduce the golden numbers in course_lab/outputs/L1/strategy_zero.json. V1-V7 are one-line edits, written the way a hurried
person or an AI assistant might write them; no model produced them.

Checks (columns)
  lag        gross Sharpe as coded must not beat the same weights traded at the next open by more than 0.3
  truncate   weights for day t must be identical when all data after day t is deleted (days 300, 1000, 2500)
  census     the universe must contain at least 90% of the stocks that were ever listed
  costs      the book must pay more than 1% a year in costs
  registry   the trial count claimed in the report header must be at least the rows in the registry
  golden     net Sharpe 0.01 and market Sharpe 0.50 must be reproduced (+/- 0.01). Only exists AFTER a human verified a number once.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402
import strategies as S  # noqa: E402

START = 252
OUT = LAB / "outputs" / "L1" / "e10"


def equal_weight(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(float)
    n = m.sum(axis=1, keepdims=True)
    return np.divide(m, n, out=np.zeros_like(m), where=n > 0)


def build_weights(px, age, sid, universe, lookback=20, hold=10, center=False):
    """Strategy Zero's weights from arrays. Works on a prefix of the data, which is what the truncation test needs.
    The one-line edit that plants the centred-window bug is the `if center` branch."""
    df = pd.DataFrame(px)
    if center:
        prior_max = df.rolling(lookback, min_periods=lookback, center=True).max().to_numpy()          # BUG V2: looks 10 days ahead
    else:
        prior_max = df.shift(1).rolling(lookback, min_periods=lookback).max().to_numpy()
    valid = (age >= lookback + 1) & (sid >= 0)
    brk_id = np.where(valid & (px >= prior_max), sid, -1)
    active = np.zeros(px.shape, dtype=bool)
    for k in range(hold):
        shifted = np.vstack([np.full((k, px.shape[1]), -1), brk_id[: len(brk_id) - k]]) if k else brk_id
        active |= (shifted == sid) & (sid >= 0)
    return equal_weight(active & universe)


def sharpe(x: np.ndarray, ann: int = 252) -> float:
    x = x[START:]
    return round(float(x.mean() / x.std(ddof=1) * math.sqrt(ann)), 2)


def main() -> None:
    t0 = time.time()
    g = gtm.generate()
    px = g.adjusted_index()
    pit = (g.sid >= 0) & (g.age >= 1)
    surv = g.survivors_mask() & (g.age >= 1)
    ever_listed = len(np.unique(g.sid[g.sid >= 0]))
    golden_net, golden_mkt = 0.01, 0.50
    grid = pd.read_csv(OUT / "breakout_grid_full.csv")
    registry_rows = len(grid)

    # V0 must equal the course's own implementation, byte for byte
    w0 = build_weights(px, g.age, g.sid, pit)
    assert np.array_equal(w0, S.breakout(g, 20, 10, pit)), "clean rebuild differs from strategies.breakout"

    variants = [
        # id, name, one-line edit (the canary diff), kwargs
        ("V0", "clean pipeline", "(no edit)", {}),
        ("V1", "same-bar fill", "- gtm.pnl_from_weights(g, w, 't+1_open')\n+ gtm.pnl_from_weights(g, w, 'same_bar')", {"execution": "same_bar"}),
        ("V2", "centred window", "- prior_max = df.shift(1).rolling(20).max()\n+ prior_max = df.rolling(20, center=True).max()", {"center": True}),
        ("V3", "survivors-only universe", "- universe = pit\n+ universe = still_listed_on_last_day", {"survivors": True}),
        ("V4", "costs off", "- cost_mult=1.0\n+ cost_mult=0.0", {"cost_mult": 0.0}),
        ("V5", "best of 60 reported as one", "- headline = result['high20_hold10']\n+ headline = max(result.values())   # header says: Trials: 1", {"best_of_grid": True}),
        ("V6", "Sharpe annualised with 365", "- sharpe = mean / std * sqrt(252)\n+ sharpe = mean / std * sqrt(365)", {"ann": 365}),
    ]

    rows = []
    for vid, name, diff, kw in variants:
        universe = surv if kw.get("survivors") else pit
        execution = kw.get("execution", "t+1_open")
        cost_mult = kw.get("cost_mult", 1.0)
        ann = kw.get("ann", 252)
        center = kw.get("center", False)
        w = build_weights(px, g.age, g.sid, universe, center=center)
        p = gtm.pnl_from_weights(g, w, execution, cost_mult=cost_mult)
        p_t1 = gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=cost_mult)
        headline = sharpe(p["net"], ann)
        claimed_trials = 1
        if kw.get("best_of_grid"):
            headline = float(grid.net_sharpe_full.max())          # the winner of the 60-setting grid, shown as if it were the only try
        market = sharpe(g.mkt, ann)

        # --- the checks -------------------------------------------------------------------------------
        lag_flag = sharpe(p["gross"], ann) - sharpe(p_t1["gross"], ann) > 0.3
        trunc_flag = False
        for t in (300, 1000, 2500):
            cut = build_weights(px[: t + 1], g.age[: t + 1], g.sid[: t + 1], universe[: t + 1], center=center)
            if not np.allclose(cut[t], w[t]):
                trunc_flag = True
        census = len(np.unique(g.sid[universe])) / ever_listed
        census_flag = census < 0.90
        costs_flag = float(p["cost"][START:].mean() * 252) < 0.01
        registry_flag = claimed_trials < registry_rows if kw.get("best_of_grid") else False
        golden_flag = abs(headline - golden_net) > 0.01 or abs(market - golden_mkt) > 0.01
        rows.append({"id": vid, "bug": name, "diff": diff, "headline_net_sharpe": headline, "market": market,
                     "lag": lag_flag, "truncate": trunc_flag, "census": census_flag, "costs": costs_flag,
                     "registry": registry_flag, "golden": golden_flag, "census_value": round(census, 3)})

    cols = ["lag", "truncate", "census", "costs", "registry", "golden"]
    print(f"clean rebuild equals strategies.breakout(): True | ever listed: {ever_listed} stocks | grid rows in the registry: {registry_rows}\n")
    print(f"{'':4}{'bug planted':<30}{'headline':>9}  " + "".join(f"{c:>10}" for c in cols) + "   answer-free checks")
    for r in rows:
        marks = "".join(f"{('CAUGHT' if r[c] else '-'):>10}" for c in cols)
        free = [c for c in cols[:-1] if r[c]]
        verdict = "(clean)" if r["id"] == "V0" else (", ".join(free) if free else "NONE: needs a human or a reviewer")
        print(f"{r['id']:<4}{r['bug']:<30}{r['headline_net_sharpe']:>9.2f}  {marks}   {verdict}")
    print("\nheadline = net Sharpe the pipeline would report (market Sharpe in the golden test: 0.50 expected).")
    print("'answer-free' = the check works on a NEW strategy; 'golden' needs a number someone already verified.\n")
    clean = rows[0]
    assert not any(clean[c] for c in cols), "the clean pipeline must trip no check"
    for r in rows[1:]:
        print(f"{r['id']} canary diff ({r['bug']}):")
        print("    " + r["diff"].replace("\n", "\n    "))
    print("\nSCOREBOARD to fill in with your own stack (caught = 1, missed = 0):")
    print(f"{'':4}{'bug':<30}{'tests':>7}{'AI reviewer':>13}{'human':>7}")
    for r in rows[1:]:
        t = int(any(r[c] for c in cols[:-1]))
        print(f"{r['id']:<4}{r['bug']:<30}{t:>7}{'   ____':>13}{'  ____':>7}")
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
