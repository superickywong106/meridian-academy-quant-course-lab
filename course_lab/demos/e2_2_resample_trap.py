"""E2.2 demo: a resample LABEL can stamp data earlier than the data existed.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_2_resample_trap.py

Two traps, both with synthetic, hand-checkable data (close = 100 + trading-day number):
  1) Monthly bars labelled at the START of the month ("MS") carry the month's LAST close,
     so a daily strategy that forward-fills them sees the future for ~3-4 weeks.
     Month-END labels ("ME") are stamped on or after the last observation: safe.
  2) Intraday bars: pandas stamps a 5-minute bar with its LEFT edge by default. The bar
     labelled 09:30 holds data through 09:34, so it is only known at 09:35.
"""
import pandas as pd

# ---------- Trap 1: monthly labels ----------
days = pd.bdate_range("2024-01-01", "2024-03-29")                 # business days, synthetic calendar
close = pd.Series(range(100, 100 + len(days)), index=days, dtype="float64", name="close")
date_of_value = pd.Series(close.index, index=close.values)         # value -> date it was observed

print("TRAP 1: monthly bars forward-filled onto a daily calendar")
for alias in ["MS", "ME"]:
    monthly = close.resample(alias).last()                         # label depends on alias
    seen = monthly.reindex(close.index, method="ffill").dropna()   # what a daily strategy 'sees'
    src_date = seen.map(date_of_value)                             # date the shown value was really observed
    leak = src_date > seen.index                                   # observed AFTER the day it is shown
    print(f"  resample('{alias}'): bar labels = {[d.strftime('%Y-%m-%d') for d in monthly.index]}")
    print(f"    days showing a FUTURE close: {int(leak.sum())} of {len(seen)}")
    if leak.any():
        d = pd.Timestamp("2024-03-01")                             # first trading day of March
        print(f"    e.g. on {d:%Y-%m-%d} the feature = {seen[d]:.0f}, which is the close of {src_date[d]:%Y-%m-%d}")

# ---------- Trap 2: intraday bar labels ----------
print()
print("TRAP 2: 5-minute bars (NY time), default label vs label at the bar END")
minutes = pd.date_range("2024-03-04 09:30", periods=15, freq="min", tz="America/New_York")
px = pd.Series(range(15), index=minutes, dtype="float64")          # value = minute number
default = px.resample("5min").last()                               # closed='left', label='left'
fixed = px.resample("5min", closed="left", label="right").last()   # label = time the bar is complete
for name, bars in [("default (label left)", default), ("label=right      ", fixed)]:
    print(f"  {name}:")
    for ts, v in bars.items():
        last_min = minutes[int(v)]
        print(f"    bar {ts:%H:%M}  holds data through {last_min:%H:%M}  -> usable only from {last_min + pd.Timedelta('1min'):%H:%M}")
