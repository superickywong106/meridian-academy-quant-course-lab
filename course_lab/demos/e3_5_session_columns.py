"""E3.5 demo: keep overnight and intraday returns as separate columns, check the identity, and see how raw prices fake a gap.

Run (Python 3.12; numpy + pandas only):
    python3 course_lab/demos/e3_5_session_columns.py

Ground-Truth Market, seed 3, Y01-Y12 (simulated). `r_on` = open / previous close - 1, `r_id` = close / open - 1, `r` = close / previous close - 1.
Part 1  the identity (1 + r_on)(1 + r_id) - 1 == r, checked on every stock-day
Part 2  how much of a stock-day's move is overnight? (variance share, typical size) [the lab sets the split with overnight_share = 0.4]
Part 3  the trap: build "overnight" from RAW prices across a 2-for-1 split and the stock gaps down 50% overnight, with no news
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

START = 252
g = gtm.generate()
listed = (g.sid >= 0) & (g.age >= 1)
listed[:START] = False

print("PART 1: the identity")
ron, rid, rcc = g.r_on[listed], g.r_id[listed], g.r[listed]
err = np.abs((1 + ron) * (1 + rid) - 1 - rcc)
print(f"  max |(1 + r_on)(1 + r_id) - 1 - r| over {listed.sum():,} stock-days = {err.max():.1e}   (floating-point noise: the identity holds)")
add_err = np.abs(ron + rid - rcc)
print(f"  the additive shortcut r_on + r_id is off by {1e4 * add_err.mean():.1f} bps on average and {1e4 * add_err.max():.0f} bps at worst (the cross term): compound, never add")

print("\nPART 2: overnight vs intraday")
share = np.var(ron) / (np.var(ron) + np.var(rid))
print(f"  overnight share of variance: {100 * share:.1f}%   (the lab's dial overnight_share = 0.4)")
print(f"  mean |overnight return| {1e4 * np.abs(ron).mean():.0f} bps   mean |intraday return| {1e4 * np.abs(rid).mean():.0f} bps   per stock-day")
w = listed / np.maximum(listed.sum(axis=1, keepdims=True), 1)               # equal-weight every listed stock
ew_on, ew_id = (np.nan_to_num(g.r_on) * w).sum(axis=1)[START:], (np.nan_to_num(g.r_id) * w).sum(axis=1)[START:]
print(f"  equal-weight market, mean per day: overnight {1e4 * ew_on.mean():.2f} bps   intraday {1e4 * ew_id.mean():.2f} bps")

print("\nPART 3: raw prices across a split")
ev = g.events
sp = ev[(ev.event == "split_2for1") & (ev.day >= START + 5)].iloc[0]
d, stock = int(sp.day), int(sp.stock_id)
slot = int(np.where(g.sid[d] == stock)[0][0])
rows = slice(d - 2, d + 2)
raw_close = pd.Series(g.close[rows, slot], index=range(d - 2, d + 2))
implied_open = raw_close / (1 + pd.Series(g.r_id[rows, slot], index=raw_close.index))
tab = pd.DataFrame({"raw close": raw_close, "raw open (implied)": implied_open,
                    "overnight from raw prices": implied_open / raw_close.shift(1) - 1,
                    "overnight r_on (lab)": pd.Series(g.r_on[rows, slot], index=raw_close.index)})
print(f"  stock {stock} (a numeric ID), 2-for-1 split effective on day {d}:")
print(tab.round(4).to_string())
close, valid = g.close, (g.sid[1:] == g.sid[:-1]) & (g.age[1:] >= 2) & np.isfinite(g.r_on[1:])
naive = (close / (1 + np.nan_to_num(g.r_id, nan=0.0)))[1:] / close[:-1] - 1
valid[: START - 1] = False
n_splits = int((ev[ev.event == "split_2for1"].day >= START).sum())
print(f"  over Y01-Y12: {n_splits} splits.  Overnight gaps below -40%: {int(((naive < -0.4) & valid).sum())} from raw prices, {int((g.r_on[START:][listed[START:]] < -0.4).sum())} from the lab's own r_on.")
print("  The extra ones are splits, not news. Use split-adjusted prices for BOTH legs, or the vendor's return columns (lesson E5.4).")
