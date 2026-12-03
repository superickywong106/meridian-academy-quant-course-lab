"""I1.4 demo: the stacked-panel shift bug, and the two-ticker test that catches it.

Run (pandas 3.0.5, about 1 s):
    python3 course_lab/demos/i1_4_stacked_shift.py

A long ('stacked') panel has one row per (ticker, date). A bare df.shift(1) moves every row down one place across the whole table,
so ticker B's first row receives ticker A's last value. The fix is groupby(level='ticker').shift(1). The test uses two tickers with
DISTINCT values, so a leaked value is recognisable on sight. Tickers here are labels A and B, not real symbols.
"""
import pandas as pd

idx = pd.MultiIndex.from_product([["A", "B"], pd.date_range("2024-01-01", periods=4, freq="D")], names=["ticker", "date"])
px = pd.Series([10.0, 11.0, 12.0, 13.0, 100.0, 101.0, 102.0, 103.0], index=idx, name="close")

bad = px.shift(1)                                              # what a quick AI-written 'lag the feature' line does
good = px.groupby(level="ticker").shift(1)                     # the fix
print(pd.DataFrame({"close": px, "bare shift(1)": bad, "grouped shift(1)": good}).to_string())


def test_first_row_of_each_ticker_has_no_lagged_value(lagged):
    first_rows = lagged.groupby(level="ticker").head(1)
    assert first_rows.isna().all(), f"leak: {first_rows.dropna().to_dict()}"


for label, lagged in (("bare shift(1)", bad), ("grouped shift(1)", good)):
    try:
        test_first_row_of_each_ticker_has_no_lagged_value(lagged)
        print(f"{label:<17} test PASSED")
    except AssertionError as e:
        print(f"{label:<17} test FAILED  {e}")
