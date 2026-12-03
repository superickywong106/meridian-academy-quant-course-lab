"""E2.1 demo: shrink the problem. A dense AI-style one-liner vs the same logic in named steps, on a 3-stock x 8-day panel.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_1_toy_panel.py

Rule under test: "buy the single best 5-day-momentum stock, decided at the close, held from the NEXT day".
Stock ids and prices are synthetic and small enough to check by hand.
The last two lines show why labels beat positions when columns get re-ordered.
"""
import pandas as pd

px = pd.DataFrame(
    {"S01": [100, 101, 102, 103, 104, 105, 106, 107],
     "S02": [50, 52, 51, 53, 52, 54, 53, 55],
     "S03": [20, 19, 18, 19, 20, 21, 22, 23]},
    index=pd.bdate_range("2024-03-04", periods=8), dtype="float64")

# ---- what an AI coding assistant often hands you: correct, but you cannot see the clock ----
w = (px.pct_change(5).rank(axis=1, ascending=False) <= 1).astype(float).pipe(lambda x: x.div(x.sum(axis=1), axis=0)).fillna(0).shift(1)
pnl_dense = (w * px.pct_change()).sum(axis=1)

# ---- the same logic, one idea per line, with the clock in the name ----
ret_1d = px.pct_change()                                  # earned DURING day t (close t-1 -> close t)
mom_5d = px.pct_change(5)                                 # known at the close of day t
rank_t = mom_5d.rank(axis=1, ascending=False)             # 1 = best, known at the close of day t
is_top = rank_t <= 1
w_decided_t = is_top.astype(float).div(is_top.sum(axis=1), axis=0).fillna(0.0)   # decided at close t
w_held_t = w_decided_t.shift(1)                           # T+1: held during day t+1
pnl_named = (w_held_t * ret_1d).sum(axis=1)

print("decided at close (last 3 days):")
print(w_decided_t.tail(3).to_string())
print("held the NEXT day (T+1):")
print(w_held_t.tail(3).to_string())
print("daily P&L, named steps:", [round(float(x), 4) for x in pnl_named.tail(3)])
pd.testing.assert_series_equal(pnl_dense, pnl_named)      # raises if the refactor changed anything
print("dense one-liner and named steps give the same P&L: assert_series_equal passed")
print("hand check, 13 Mar: held S03 (rank 1 at the 12 Mar close), S03 went 22 -> 23 =", round(23 / 22 - 1, 4))

bug = (w_decided_t * ret_1d).sum(axis=1)                  # same-bar bug: today's weights earn today's return
print(f"sum of P&L over the 3 days  T+1: {pnl_named.tail(3).sum():.4f}   same-bar bug: {bug.tail(3).sum():.4f}")

# ---- why labels: the same cell by POSITION and by LABEL after the columns are re-ordered (a join or a sort does this) ----
arr = px.to_numpy()
reordered = px[["S03", "S01", "S02"]]
last = px.index[-1]
print("by position  arr[-1, 2]: original =", arr[-1, 2], "| re-ordered =", reordered.to_numpy()[-1, 2], "<- a different stock, no error")
print("by label     S03 on 13 Mar: original =", px.loc[last, "S03"], "| re-ordered =", reordered.loc[last, "S03"])
