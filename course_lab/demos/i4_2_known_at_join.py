"""I4.2 demo: join fundamentals on `known_at`, never on the period end. Three rows of toy data, two engines.

Run (needs pandas and duckdb; Python 3.12):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with duckdb python course_lab/demos/i4_2_known_at_join.py

The data are TOY numbers for one made-up company (illustrative, not market data): a book value per share for three quarters,
each with the date the quarter ended and the date the filing was accepted (`known_at`). We ask: what book value could a
strategy have used on each of four decision dates?
"""
import duckdb
import pandas as pd

facts = pd.DataFrame({
    "period_end": pd.to_datetime(["2024-03-31", "2024-06-30", "2024-09-30"]),
    "known_at":   pd.to_datetime(["2024-05-09", "2024-08-08", "2024-11-07"]),      # the filing was accepted ~40 days after the quarter ended
    "book_per_share": [20.0, 21.0, 19.5],
})
days = pd.DataFrame({"t": pd.to_datetime(["2024-05-08", "2024-05-09", "2024-08-07", "2024-11-06"])})

# 1) the wrong join: on period_end (what a column called `date` invites)
wrong = pd.merge_asof(days, facts.rename(columns={"period_end": "key"})[["key", "known_at", "book_per_share"]], left_on="t", right_on="key", direction="backward")
wrong = wrong.rename(columns={"book_per_share": "book_if_joined_on_period_end"})[["t", "book_if_joined_on_period_end"]]

# 2) the right join in pandas: on known_at. allow_exact_matches=True means a filing accepted at the same instant IS usable on that day.
right = pd.merge_asof(days, facts[["known_at", "book_per_share"]], left_on="t", right_on="known_at", direction="backward", allow_exact_matches=True)
right = right.rename(columns={"book_per_share": "book_known_at"})[["t", "book_known_at"]]
strict = pd.merge_asof(days, facts[["known_at", "book_per_share"]], left_on="t", right_on="known_at", direction="backward", allow_exact_matches=False)
strict = strict.rename(columns={"book_per_share": "book_strict_next_day"})[["t", "book_strict_next_day"]]

# 3) the same in DuckDB: ASOF JOIN uses an inequality; `>=` includes the equal timestamp
con = duckdb.connect()
con.register("days", days)
con.register("facts", facts)
duck = con.sql("""
    SELECT d.t, f.book_per_share AS book_duckdb_ge, f.known_at AS matched_known_at
    FROM days d ASOF LEFT JOIN facts f ON d.t >= f.known_at
    ORDER BY d.t
""").df()
duck_strict = con.sql("""
    SELECT d.t, f.book_per_share AS book_duckdb_gt
    FROM days d ASOF LEFT JOIN facts f ON d.t > f.known_at
    ORDER BY d.t
""").df()

out = days.merge(wrong, on="t").merge(right, on="t").merge(strict, on="t").merge(duck, on="t").merge(duck_strict, on="t")
pd.set_option("display.width", 200)
print(out.to_string(index=False))
print()
print("2024-05-08: the filing is not out until 05-09. Joined on period_end the strategy 'knows' 20.0 a day early.")
print("2024-05-09: the filing is accepted on that day. >= (and allow_exact_matches=True) use it the same day; > (or False) waits a day.")
print("Decide per source what 'same instant' means, then write it in the data card. A filing accepted after the close is not usable at that close.")
