"""Shared helpers for the Module A9 experiments (Firm Building, Course 3). Not run directly.

Imported by a9_1_waterfall.py ... a9_6_nasty_month.py and by the demos a9_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a9_1_waterfall.py

Conventions (same as the A3 to A8 experiments)
  * Ground-Truth Market, seed 3, 13 synthetic years of 252 days. Statistics cover Y01-Y12 (index 252 onward). The Y05 crash window is absolute days [1335, 1380).
  * The desk's daily returns are READ from outputs/L3/a3/book_telemetry_daily.csv (the A3.6 ensemble book v1, US$5m simulated paper account, net of simulated
    trading costs). Nothing is re-simulated, so the Module A9 numbers tie to A3.6 exactly. The I8.6 book is read from outputs/L2/i8/book_curves_monthly.csv.
  * desk/, riskdesk/, factory/, evalkit/, toolkit/, gtm.py, strategies.py and every existing output are READ, never edited.
  * Every fee, expense, threshold or timing in Module A9 is an [ILLUSTRATIVE] or [MATH] input chosen for teaching. None of them is real fee data.
  * Any registry or log written to outputs uses a FIXED clock: 2026-11-05T00:00:00Z. Deterministic: seeded np.random.default_rng only.
Simulated data. Not investment advice. Not legal, tax or regulatory advice.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = os.path.join(LAB, "outputs", "L3", "a9")
START = 252
PPY = 252
CRASH = (1335, 1380)
FIXED_CLOCK = "2026-11-05T00:00:00Z"
EQUITY = 5_000_000.0


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}.json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
        f.write("\n")
    return p


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> str:
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"{name}.csv")
    df.to_csv(p, index=index, float_format="%.6g")
    return p


def desk_monthly() -> pd.DataFrame:
    """A3.6 ensemble book v1, month-end growth of $1 (outputs/L3/a3/book_curves_monthly.csv, column desk_nav) and the monthly net return. 144 rows, Y01-Y12."""
    c = pd.read_csv(os.path.join(LAB, "outputs", "L3", "a3", "book_curves_monthly.csv"))
    w = c["desk_nav"].to_numpy(float)
    prev = np.concatenate([[1.0], w[:-1]])
    return pd.DataFrame({"month": c["month"], "wealth": w, "ret": w / prev - 1})


def desk_daily_returns() -> np.ndarray:
    """Daily NAV returns of the A3.6 desk from the telemetry file (days 253..3274: 3,022 returns). The telemetry file lacks the first and last evaluation day of
    book_summary.json, so its statistics differ slightly from the A3.6 headline (used only for the bootstrap check in A9.3)."""
    t = pd.read_csv(os.path.join(LAB, "outputs", "L3", "a3", "book_telemetry_daily.csv"), usecols=["day", "nav"])
    nav = t["nav"].to_numpy(float)
    return nav[1:] / nav[:-1] - 1


def i8_book_monthly() -> pd.DataFrame:
    """I8.6 book (six limits, no-trade zone): month label and monthly net return from the month-end growth-of-$1 curve."""
    c = pd.read_csv(os.path.join(LAB, "outputs", "L2", "i8", "book_curves_monthly.csv"))
    w = c["book (six limits, no-trade zone)"].to_numpy(float)
    prev = np.concatenate([[1.0], w[:-1]])
    return pd.DataFrame({"month": c["month"], "wealth": w, "ret": w / prev - 1})


def sharpe(x, ppy=PPY) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan")


def max_dd(r) -> float:
    w = np.cumprod(1 + np.asarray(r, float))
    return float((w / np.maximum.accumulate(np.maximum(w, 1.0)) - 1).min())


def longest_underwater(r) -> int:
    w = np.cumprod(1 + np.asarray(r, float))
    dd = w / np.maximum.accumulate(np.maximum(w, 1.0)) - 1
    run = best = 0
    for v in dd:
        run = run + 1 if v < 0 else 0
        best = max(best, run)
    return int(best)
