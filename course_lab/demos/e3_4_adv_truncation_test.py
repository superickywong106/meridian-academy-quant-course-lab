"""E3.4 demo: the liquidity filter that quietly uses the future, caught by the truncation test from lesson E1.2.

Run (Python 3.12; numpy + pandas only):
    python3 course_lab/demos/e3_4_adv_truncation_test.py

The Ground-Truth Market's `adv_musd` is each stock's average daily dollar volume in simulated US$ millions.
Two ways to pick "the 100 most liquid stocks" on each day:
  full-sample : groupby(stock).transform("mean")  -> each stock's ADV averaged over its WHOLE life (includes the future)
  trailing    : the mean of the last 60 trading days, window ends at t
The truncation test: rebuild the picks for day t using only data up to day t. If today's picks change, the future leaked in.
Performance numbers for both screens (and 8 market seeds) are in course_lab/experiments/e3_microstructure.py -> outputs/L1/e3/adv_screen_leak.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

g = gtm.generate()
listed = (g.sid >= 0) & (g.age >= 1)
T, N = g.r.shape
long = pd.DataFrame({"day": np.repeat(np.arange(T), N), "sid": g.sid.ravel(), "adv": np.where(listed, g.adv_musd, np.nan).ravel()}).dropna()
long = long.sort_values(["sid", "day"]).reset_index(drop=True)


def top100_picks(df: pd.DataFrame, how: str) -> pd.DataFrame:
    """Flag the 100 highest-ADV stocks each day. `how` is 'full' (the bug) or 'trailing' (the fix)."""
    df = df.copy()
    if how == "full":
        df["score"] = df.groupby("sid")["adv"].transform("mean")                                  # ◀ averages over the stock's whole life
    else:
        df["score"] = df.groupby("sid")["adv"].transform(lambda s: s.rolling(60, min_periods=60).mean())   # ◀ window ends at t
    df = df.dropna(subset=["score"])
    df["picked"] = df.groupby("day")["score"].rank(ascending=False, method="first") <= 100
    return df[df["picked"]][["day", "sid"]]


def truncation_test(how: str, cut_day: int = 1000) -> int:
    """How many of day `cut_day`'s 100 picks change when every row after `cut_day` is deleted?"""
    full = top100_picks(long, how)
    cut = top100_picks(long[long["day"] <= cut_day], how)
    a = set(full[full["day"] == cut_day]["sid"])
    b = set(cut[cut["day"] == cut_day]["sid"])
    return len(a - b)


for how, label in (("full", "full-sample ADV"), ("trailing", "trailing 60-day ADV")):
    changed = truncation_test(how)
    print(f"{label:<22} picks for day 1000 that change when the future is deleted: {changed:>3} of 100   -> {'FAIL: the future leaked in' if changed else 'pass'}")
