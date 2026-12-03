"""E2.2 demo: the same as-of rules in Polars 2.0 and DuckDB 1.5, plus two Polars defaults worth knowing.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, polars 2.0.0, duckdb 1.5.6):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 --with polars==2.0.0 --with duckdb==1.5.6 python course_lab/demos/e2_2_polars_duckdb_asof.py

All timestamps are stored as UTC wall-clock without a zone (the safest habit for files and databases).
Synthetic data: three earnings releases (EPS values are made up) and four decision times.
Note the third decision time equals a release time to the minute: does a tie count as "known"?
"""
from datetime import datetime as dt

import duckdb
import polars as pl

decisions = pl.DataFrame({"decision_time": [dt(2024, 2, 14, 16, 0), dt(2024, 2, 15, 16, 0), dt(2024, 2, 15, 16, 30), dt(2024, 2, 16, 16, 0)]})
eps = pl.DataFrame({"known_at": [dt(2023, 11, 2, 16, 30), dt(2024, 2, 15, 16, 30), dt(2024, 5, 2, 16, 30)],
                    "eps": [0.90, 1.20, 0.80]})

print("POLARS join_asof (defaults: strategy='backward', allow_exact_matches=True, tolerance=None)")
default = decisions.join_asof(eps, left_on="decision_time", right_on="known_at")
strict = decisions.join_asof(eps, left_on="decision_time", right_on="known_at", allow_exact_matches=False)
fwd = decisions.join_asof(eps, left_on="decision_time", right_on="known_at", strategy="forward")
print(pl.DataFrame({"decision_time": decisions["decision_time"],
                    "default": default["eps"], "exact_matches=False": strict["eps"], "forward (leaks)": fwd["eps"]}))

print("\nDUCKDB ASOF LEFT JOIN with >= (equality is a match). Select known_at yourself to see how stale the value is.")
con = duckdb.connect()
con.execute("CREATE TABLE decisions(decision_time TIMESTAMP)")
con.executemany("INSERT INTO decisions VALUES (?)", [(t,) for t in decisions["decision_time"].to_list()])
con.execute("CREATE TABLE eps(known_at TIMESTAMP, eps DOUBLE)")
con.executemany("INSERT INTO eps VALUES (?, ?)", list(zip(eps["known_at"].to_list(), eps["eps"].to_list())))
print(con.sql("""
    SELECT d.decision_time, e.known_at, e.eps, d.decision_time - e.known_at AS age
    FROM decisions d ASOF LEFT JOIN eps e ON d.decision_time >= e.known_at
    ORDER BY d.decision_time
"""))

print("\nPOLARS missing data: NaN is NOT null")
s = pl.Series("px", [1.0, float("nan"), None])
print("  null_count:", s.null_count(), "| is_nan:", s.is_nan().to_list(), "| after fill_null(0.0):", s.fill_null(0.0).to_list())

print("\nPOLARS group_by_dynamic defaults to label='left' (same trap as pandas resample)")
bars = pl.DataFrame({"ts": pl.datetime_range(dt(2024, 3, 4, 14, 30), dt(2024, 3, 4, 14, 44), "1m", eager=True)})
for label, kwargs in [("default", {}), ("right", {"label": "right"})]:
    out = bars.group_by_dynamic("ts", every="5m", **kwargs).agg(last_minute=pl.col("ts").last())
    print(f"  {label:>7}:", [f"{a:%H:%M} holds data through {b:%H:%M}" for a, b in zip(out["ts"], out["last_minute"])])
