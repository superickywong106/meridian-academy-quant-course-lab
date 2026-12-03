"""E2.2 demo: merge_asof direction (and the join KEY) decide whether an earnings number leaks.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_2_asof_direction.py

Synthetic example, one stock, three earnings releases (EPS values are made up).
Decision time = 16:00 New York each day. The Q4 release lands at 16:30, AFTER the close on 15 Feb.
We ask: what EPS does the 16:00 decision row see?
  correct   : merge_asof on known_at (when the world could know), direction="backward"
  period_end: joined on the fiscal period end date (a column called "date" looks harmless)
  forward   : direction="forward"  (the NEXT release)
  date-only : both sides cut to calendar dates, same-day matches allowed
A row LEAKS if the EPS it attached was not public at its 16:00 decision time.
The last block shows a fifth trap: an as-of join on a multi-stock table without by=.
"""
import pandas as pd

NY = "America/New_York"
decisions = pd.DataFrame({"decision_time": pd.bdate_range("2024-02-13", "2024-02-20", tz=NY) + pd.Timedelta(hours=16)})
eps = pd.DataFrame({
    "period_end": pd.to_datetime(["2023-09-30", "2023-12-31", "2024-03-31"]).tz_localize(NY),
    "known_at": pd.to_datetime(["2023-11-02 16:30", "2024-02-15 16:30", "2024-05-02 16:30"]).tz_localize(NY),
    "eps": [0.90, 1.20, 0.80],
})

def attach(label, **kw):
    out = pd.merge_asof(decisions, eps, **kw)
    out[label] = out["eps"]
    out[label + "_leak"] = out["known_at"] > out["decision_time"]
    return out[[label, label + "_leak"]]

correct = attach("correct", left_on="decision_time", right_on="known_at", direction="backward")
by_period = attach("period_end", left_on="decision_time", right_on="period_end", direction="backward")
forward = attach("forward", left_on="decision_time", right_on="known_at", direction="forward")

d_left = decisions.assign(day=decisions["decision_time"].dt.tz_localize(None).dt.normalize())
d_right = eps.assign(day=eps["known_at"].dt.tz_localize(None).dt.normalize())
date_only = pd.merge_asof(d_left, d_right, on="day", direction="backward")      # allow_exact_matches=True is the default
date_only = pd.DataFrame({"date-only": date_only["eps"], "date-only_leak": date_only["known_at"] > date_only["decision_time"]})

table = pd.concat([decisions["decision_time"].dt.strftime("%b %d"), correct, by_period, forward, date_only], axis=1)
show = table.copy()
for col in ["correct", "period_end", "forward", "date-only"]:
    show[col] = show[col].map("{:.2f}".format) + show[col + "_leak"].map({True: " LEAK", False: " ok  "})
print("EPS seen by the 16:00 decision row (release for 31 Dec quarter lands 15 Feb at 16:30)")
print(show[["decision_time", "correct", "period_end", "forward", "date-only"]].to_string(index=False))
print()
print("leaking rows out of", len(table), ":", {c: int(table[c + "_leak"].sum()) for c in ["correct", "period_end", "forward", "date-only"]})

# ---------- A fifth trap: forgetting by= on a multi-stock panel ----------
both = pd.DataFrame({"stock": ["S01", "S02"], "decision_time": [pd.Timestamp("2024-02-16 16:00", tz=NY)] * 2})
rel = pd.DataFrame({"stock": ["S01", "S02"],
                    "known_at": [pd.Timestamp("2024-02-15 16:30", tz=NY), pd.Timestamp("2024-02-16 09:00", tz=NY)],
                    "eps": [1.20, 0.55]})
no_by = pd.merge_asof(both, rel, left_on="decision_time", right_on="known_at", direction="backward", suffixes=("", "_matched"))
with_by = pd.merge_asof(both, rel, left_on="decision_time", right_on="known_at", direction="backward", by="stock")
print()
print("Two stocks, as-of join WITHOUT by=: each row takes the latest release of ANY stock")
print(no_by[["stock", "stock_matched", "eps"]].to_string(index=False))
print("WITH by='stock':")
print(with_by[["stock", "eps"]].to_string(index=False))
