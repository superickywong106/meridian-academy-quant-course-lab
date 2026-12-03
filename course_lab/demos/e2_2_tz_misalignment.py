"""E2.2 demo: tz-naive "same date" joins pair a Hong Kong close with a US close that happens LATER.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_2_tz_misalignment.py

Synthetic calendar (business days, no holidays), closes at 16:00 local time on each exchange:
  Hong Kong 16:00 HKT = 08:00 UTC.   New York 16:00 = 21:00 UTC in winter (EST), 20:00 UTC in summer (EDT).
  US daylight saving began on 10 March 2024, so the gap changes inside this sample.
Question: for each HK close, which US close is the latest one that has ALREADY happened?
"""
import pandas as pd

days = pd.bdate_range("2024-03-04", "2024-03-13")                        # tz-naive dates
hk = pd.DataFrame({"hk_close": (days + pd.Timedelta(hours=16)).tz_localize("Asia/Hong_Kong")})
us = pd.DataFrame({"us_close": (days + pd.Timedelta(hours=16)).tz_localize("America/New_York")})
hk["day"], us["day"] = days, days                                          # the tempting join key: calendar date

# 1) Naive join on calendar date
naive = hk.merge(us, on="day")
naive["us_minus_hk_hours"] = (naive["us_close"] - naive["hk_close"]).dt.total_seconds() / 3600
# 2) As-of join on the real instant. merge_asof refuses mixed zones, so convert both keys to UTC first.
try:
    pd.merge_asof(hk.sort_values("hk_close"), us.sort_values("us_close"),
                  left_on="hk_close", right_on="us_close", direction="backward")
except pd.errors.MergeError:
    print("merge_asof on mixed time zones -> MergeError (convert both keys to UTC)")
    print()
hk["utc"], us["utc"] = hk["hk_close"].dt.tz_convert("UTC"), us["us_close"].dt.tz_convert("UTC")
asof = pd.merge_asof(hk.sort_values("utc"), us.sort_values("utc"), on="utc", direction="backward", suffixes=("", "_us"))
asof["us_minus_hk_hours"] = (asof["us_close"] - asof["hk_close"]).dt.total_seconds() / 3600

fmt = lambda s: s.dt.strftime("%a %d %H:%M")
print("NAIVE same-date join: HK close paired with the US close of the same calendar date")
print(pd.DataFrame({"HK close": fmt(naive["hk_close"]), "paired US close": fmt(naive["us_close"]),
                    "US minus HK (h)": naive["us_minus_hk_hours"].round(1)}).to_string(index=False))
print(f"  -> US close is AFTER the HK close in {int((naive['us_minus_hk_hours'] > 0).sum())} of {len(naive)} pairs (future information)")
print()
print("AS-OF join on the UTC instant, direction='backward': latest US close already finished")
print(pd.DataFrame({"HK close": fmt(asof["hk_close"]), "latest US close": fmt(asof["us_close"]),
                    "US minus HK (h)": asof["us_minus_hk_hours"].round(1)}).to_string(index=False))
print(f"  -> US close is AFTER the HK close in {int((asof['us_minus_hk_hours'] > 0).sum())} of {len(asof)} pairs")

# 3) pandas refuses to mix naive and aware, which is the loud failure you WANT
print()
try:
    pd.Timestamp("2024-03-04 16:00") - pd.Timestamp("2024-03-04 16:00", tz="Asia/Hong_Kong")
except TypeError as e:
    print("naive minus aware ->", type(e).__name__)
# ...and pandas 3 refuses to invent a clock time that does not exist (US clocks skipped 02:00-03:00 on 10 Mar 2024)
try:
    pd.Timestamp("2024-03-10 02:30", tz="America/New_York")
except ValueError as e:
    print("nonexistent local time ->", type(e).__name__)
