"""I7.4 demo: a sourced, dated fee table in DuckDB, validated with pandera, with a lookup that refuses to guess.

Run (needs duckdb and pandera; uv fetches them; about 5 s):
    python3 course_lab/experiments/i7_fees.py
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with duckdb --with pandera python course_lab/demos/i7_4_fee_table.py

(Versions printed by the last line of the output. The table is course_lab/outputs/L2/i7/fee_table.csv, written by i7_fees.py from research/quant/R6.)
Every row is as of 2026-10-20 (R6's date). Hong Kong rows are tag V, US rows tag V-search ([FACT-TBC]), and one row is UNVERIFIED on purpose.
No blended or all-in fee exists anywhere in this file. Broker commission is not in R6, so it is not in the table.
"""
import os

import duckdb
import numpy as np
import pandas as pd
import pandera
import pandera.pandas as pa

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(LAB, "outputs", "L2", "i7", "fee_table.csv")

schema = pa.DataFrameSchema({
    "line": pa.Column(str), "venue": pa.Column(str, pa.Check.isin(["HK", "US"])), "side": pa.Column(str, pa.Check.isin(["both", "buy", "sell"])),
    "unit": pa.Column(str), "rate": pa.Column(float, nullable=True),
    "valid_from": pa.Column("datetime64[us]", nullable=True), "valid_to": pa.Column("datetime64[us]"),
    "source_url": pa.Column(str, pa.Check.str_startswith("http")),                                   # a row without a source does not load
    "retrieved_on": pa.Column("datetime64[us]"), "as_of": pa.Column("datetime64[us]"),               # a row without a date does not load
    "tag": pa.Column(str, pa.Check.isin(["V", "V-search", "UNVERIFIED"])),
}, coerce=True, strict=False)

con = duckdb.connect()
con.execute(f"CREATE TABLE fees AS SELECT * FROM read_csv_auto('{CSV}', header=true, types={{'valid_from':'DATE','valid_to':'DATE','retrieved_on':'DATE','as_of':'DATE'}})")


def fee_rate(line: str, day: str) -> float:
    """Exactly one sourced rate must cover the day. Unknown start, unverified rate, overlap, gap: all raise."""
    rows = con.execute("SELECT rate, tag FROM fees WHERE line = ? AND valid_from <= CAST(? AS DATE) AND CAST(? AS DATE) <= valid_to", [line, day, day]).fetchall()
    if len(rows) != 1:
        raise LookupError(f"{line} on {day}: {len(rows)} sourced rows cover this day (need exactly 1)")
    rate, tag = rows[0]
    if rate is None or (isinstance(rate, float) and np.isnan(rate)):
        raise LookupError(f"{line} on {day}: the row exists but its rate is {tag}")
    return rate


df = con.execute("SELECT * FROM fees ORDER BY line, valid_from NULLS FIRST").df()
schema.validate(df)
print(f"Part A. schema ok: {len(df)} rows, {df.line.nunique()} lines | tags: {df.tag.value_counts().to_dict()}")
bad = df.copy()
bad.loc[3, "source_url"] = ""
try:
    schema.validate(bad, lazy=True)
except pa.errors.SchemaErrors as e:
    print(f"        a row with a blank source_url is refused: {len(e.failure_cases)} failure case(s), column {e.failure_cases['column'].iloc[0]}")
print()

print("Part B. the lookup")
for line, day in [("hk_stamp_duty", "2021-06-01"), ("hk_stamp_duty", "2022-06-01"), ("hk_stamp_duty", "2024-06-03"),
                  ("hk_ccass_settlement_fee", "2025-06-30"), ("us_sec_section31", "2026-04-03"), ("us_sec_section31", "2026-04-04"),
                  ("hk_hkex_trading_fee", "2022-06-01"), ("hk_afrc_levy", "2021-06-01"), ("us_finra_taf", "2027-03-01")]:
    try:
        print(f"  {line:<26} {day}  rate {fee_rate(line, day)}")
    except LookupError as e:
        print(f"  {line:<26} {day}  REFUSED: {e}")
print()

overlap = con.execute("""SELECT count(*) FROM fees a JOIN fees b ON a.line = b.line AND a.side = b.side AND a.valid_from < b.valid_from
                         AND b.valid_from <= a.valid_to WHERE a.valid_from IS NOT NULL AND b.valid_from IS NOT NULL""").fetchall()[0][0]
no_src = con.execute("SELECT count(*) FROM fees WHERE source_url IS NULL OR retrieved_on IS NULL OR as_of IS NULL").fetchall()[0][0]
unknown_start = con.execute("SELECT count(*) FROM fees WHERE valid_from IS NULL").fetchall()[0][0]
print(f"Part C. tests: overlapping rows = {overlap} | rows without source, retrieval date or as-of = {no_src} | rows with an unknown start = {unknown_start}")
print()

days = pd.DataFrame({"d": pd.bdate_range("2021-01-04", "2026-10-20")})
con.register("days", days)
dated = con.execute("""SELECT sum(f.rate / 100) AS stamp_fraction_per_unit FROM days d JOIN fees f ON f.line = 'hk_stamp_duty'
                       AND f.valid_from <= d.d AND d.d <= f.valid_to""").fetchall()[0][0]
units_per_day = 38.7 / 252
print("Part D. a book that trades 38.7 units a year, 2021-01-04 to 2026-10-20 (weekdays), Hong Kong stamp duty only")
print(f"  dated table      : {100 * dated * units_per_day:6.2f}% of capital")
print(f"  today's 10 bps   : {100 * len(days) * 0.0010 * units_per_day:6.2f}% of capital   <- the single-constant mistake")
print(f"  difference       : {100 * (dated - len(days) * 0.0010) * units_per_day:6.2f} points, from {int((days.d.between('2021-08-01', '2023-11-16')).sum())} weekdays at 0.13%")
print()
missing = ["broker commission", "platform fees", "FX conversion", "exchange access fees and rebates", "borrow and locate fees", "ADR fees"]
print("Part E. lines NOT in the table (R6 does not source them):", ", ".join(missing))
print(f"versions: duckdb {duckdb.__version__}, pandera {pandera.__version__}, pandas {pd.__version__}")
