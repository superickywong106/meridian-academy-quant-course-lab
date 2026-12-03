"""E2.2 demo: two silent data-loss traps, and the explicit versions that make them loud.

Run under BOTH pandas versions to see the difference (Python 3.12, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_2_missing_and_alignment.py
    uv run --no-project --python 3.12 --with pandas==2.2.3 --with numpy==2.5.4 python course_lab/demos/e2_2_missing_and_alignment.py

Trap 1: one missing price. pandas 2.x pct_change() forward-filled the hole by default, pandas 3.0 does not,
        so the hole now deletes TWO days of return and compounding skips the NaNs without a word.
Trap 2: weights and returns on different calendars. Multiplying them aligns on the union of dates, makes NaNs,
        and sum() skips them: the day simply vanishes from the P&L.
Trap 3: a blank can mean "not listed yet", "delisted" or "data gap". Prices alone cannot tell you which, so make the policy explicit.
Synthetic numbers, checkable by hand.
"""
import pandas as pd

print(f"pandas {pd.__version__}")

# ---------- Trap 1: a missing price ----------
days = pd.bdate_range("2024-03-04", periods=4)
px = pd.Series([100.0, 101.0, float("nan"), 103.0], index=days)        # Wednesday's price is missing
ret = px.pct_change()                                                   # default fill_method differs by version
print("\nTRAP 1: pct_change() around a missing price   (true move 100 -> 103 = +3.00%)")
print("  returns :", [None if pd.isna(x) else round(float(x), 4) for x in ret])
print(f"  compounded (NaNs skipped): {(1 + ret).prod() - 1:+.2%}")
explicit = px.ffill(limit=1).pct_change()                               # explicit, limited, and you can log it
stale = px.isna()
print("  explicit px.ffill(limit=1).pct_change():", [None if pd.isna(x) else round(float(x), 4) for x in explicit],
      f"-> {(1 + explicit).prod() - 1:+.2%}  | stale-price days flagged: {int(stale.sum())}")

# ---------- Trap 2: different calendars ----------
cal_w = pd.bdate_range("2024-03-04", periods=6)                         # our weights: every business day
cal_r = cal_w.delete(2)                                                 # vendor returns: Wednesday missing
w = pd.Series(0.5, index=cal_w)
r = pd.Series([0.01, 0.02, 0.00, 0.03, 0.01], index=cal_r)
pnl = w * r
print("\nTRAP 2: weights x returns on different calendars")
print(f"  rows: weights={len(w)} returns={len(r)} product={len(pnl)}  NaN rows={int(pnl.isna().sum())}  sum()={pnl.sum():.4f}  (a day vanished)")
try:
    pd.testing.assert_index_equal(w.index, r.index)
except AssertionError as e:
    print("  assert_index_equal ->", str(e).splitlines()[0])
aligned_w, aligned_r = w.align(r, join="inner")
print(f"  explicit inner align keeps {len(aligned_w)} of {len(w)} weight days: you CHOSE to drop one, and can log it")

# ---------- Trap 3: what does a blank mean? ----------
days3 = pd.bdate_range("2024-03-04", periods=6)
panel = pd.DataFrame({"S01": [10.0, 10.2, None, None, None, 10.9],     # S01: a three-day data gap
                      "S02": [None, None, 5.0, 5.1, 5.2, 5.1]},         # S02: lists on day 3
                     index=days3)
filled = panel.ffill(limit=2)                                           # at most 2 stale days, never bfill
stale = filled.notna() & panel.isna()                                   # True where WE filled: flag it
print("\nTRAP 3: what does a blank mean?  (S01 has a 3-day data gap, S02 lists on day 3)")
print("  stale-price days flagged by ffill(limit=2):", {c: int(v) for c, v in stale.sum().items()})
print("  still blank after the limit (do not trade, do not fill):", {c: int(v) for c, v in filled.isna().sum().items()})
print("  first price per stock (not listed before this date):", {c: f"{panel[c].first_valid_index():%Y-%m-%d}" for c in panel})
