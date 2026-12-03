"""E5.2 demo: build a point-in-time universe table in DuckDB, count the hole, and tell "not listed yet" from "delisted" from "data gap".

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 1.5.6):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==1.5.6 python course_lab/demos/e5_2_universe_table.py

Ground-Truth Market, seed 3 (synthetic labels: dates are a made-up calendar, stocks are numbers).
Part 1  one row per stock ever listed: listed_on, delisted_on, reason  (built from the simulator's event ledger)
Part 2  the one-line survivorship test: names ever listed vs names on the last day
Part 3  the same test run on a "survivors only" file: it fires
Part 4  point-in-time membership on a chosen date, cross-checked against the price file
Part 5  the E2.2 promise: a blank price is one of three things; the universe table says which
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

print(f"duckdb {duckdb.__version__} | pandas {pd.__version__} | numpy {np.__version__}")
g = gtm.generate()                                            # seed 3, 13 synthetic years
T = g.r.shape[0]

# ---- the "price file": one row per (date, stock) that actually traded or was listed that day -------------------------
tt, ii = np.nonzero(g.sid >= 0)
prices = pd.DataFrame({"date": g.dates[tt], "stock_id": g.sid[tt, ii].astype("int64"), "close": g.close[tt, ii]})
print(f"price file: {len(prices):,} rows, {prices.stock_id.nunique()} different stock ids")

# ---- Part 1: the universe table -------------------------------------------------------------------------------------
ev = g.events.copy()
ev["date"] = g.dates[np.minimum(ev.day.to_numpy(), T - 1)]
ipo = ev[ev.event == "ipo"].set_index("stock_id")["date"].rename("listed_on")
gone = ev[ev.event.str.startswith("delist")].set_index("stock_id")[["date", "event"]]
universe = pd.concat([ipo, gone["date"].rename("delisted_on"), gone["event"].str.replace("delist_", "", regex=False).rename("reason")], axis=1)
universe["reason"] = universe["reason"].fillna("still listed")
universe = universe.reset_index().rename(columns={"index": "stock_id"})

con = duckdb.connect()
con.register("prices", prices)
con.register("universe_raw", universe)
con.execute("CREATE TABLE universe AS SELECT stock_id::INTEGER AS stock_id, listed_on::DATE AS listed_on, delisted_on::DATE AS delisted_on, reason FROM universe_raw")
print("\nPART 1: universe table (one row per stock EVER listed)")
print(con.sql("SELECT * FROM universe ORDER BY stock_id LIMIT 3").df().to_string(index=False))
print(con.sql("SELECT * FROM universe WHERE reason <> 'still listed' ORDER BY delisted_on LIMIT 3").df().to_string(index=False))
print(con.sql("SELECT reason, count(*) AS names FROM universe GROUP BY reason ORDER BY names DESC").df().to_string(index=False))

# does the universe table agree with the price file? (min date = listed_on, max date = delisted_on or the last day)
bad = con.sql("""
    WITH span AS (SELECT stock_id, min(date)::DATE AS first_px, max(date)::DATE AS last_px FROM prices GROUP BY stock_id),
         last_day AS (SELECT max(date)::DATE AS d FROM prices)
    SELECT count(*) FROM universe u JOIN span s USING (stock_id), last_day l
    WHERE s.first_px <> u.listed_on OR s.last_px <> coalesce(u.delisted_on, l.d)
""").fetchone()[0]
print(f"universe vs price file: {bad} stocks disagree (0 = the table reconciles)")

# ---- Part 2: the survivorship test ----------------------------------------------------------------------------------
print("\nPART 2: the desk trick, names ever listed vs names on the last day")
ever, last_day_n, share = con.sql("""
    SELECT count(DISTINCT stock_id) AS ever,
           count(DISTINCT stock_id) FILTER (WHERE date = (SELECT max(date) FROM prices)) AS on_last_day,
           round(100.0 * (count(DISTINCT stock_id) - count(DISTINCT stock_id) FILTER (WHERE date = (SELECT max(date) FROM prices))) / count(DISTINCT stock_id), 1) AS missing_pct
    FROM prices
""").fetchone()
print(f"  ever listed = {ever} | on the last day = {last_day_n} | missing from a survivor list = {share}%")


def survivorship_alarm(px: pd.DataFrame) -> str:
    n_ever = px.stock_id.nunique()
    n_last = px.loc[px.date == px.date.max(), "stock_id"].nunique()
    return "SURVIVORS ONLY: every name ever seen is still listed on the last day" if n_ever == n_last else f"ok: {n_ever - n_last} names left the file before the last day"


# ---- Part 3: the same alarm on the file a free source would hand you ------------------------------------------------
print("\nPART 3: run the alarm on both files")
last_ids = set(prices.loc[prices.date == prices.date.max(), "stock_id"])
survivor_file = prices[prices.stock_id.isin(last_ids)]
print(f"  honest file     ({len(prices):,} rows): {survivorship_alarm(prices)}")
print(f"  survivors file  ({len(survivor_file):,} rows): {survivorship_alarm(survivor_file)}")

# ---- Part 4: point-in-time membership on a date ---------------------------------------------------------------------
print("\nPART 4: who was in the universe on a given date? (listed_on <= d AND (delisted_on IS NULL OR d <= delisted_on))")
probe = g.dates[252]
members = con.execute("SELECT count(*) FROM universe WHERE listed_on <= ? AND (delisted_on IS NULL OR ? <= delisted_on)", [probe.date(), probe.date()]).fetchone()[0]
in_px = con.execute("SELECT count(DISTINCT stock_id) FROM prices WHERE date = ?", [probe]).fetchone()[0]
surv_members = con.execute(
    "SELECT count(*) FROM universe WHERE listed_on <= ? AND (delisted_on IS NULL OR ? <= delisted_on) AND delisted_on IS NULL", [probe.date(), probe.date()]).fetchone()[0]
print(f"  on {probe.date()} (first evaluation day): {members} names traded; the price file has {in_px}; a survivors-only list has {surv_members}")
print(f"  -> {members - surv_members} of {members} names ({100 * (members - surv_members) / members:.1f}%) that traded that day are missing from today's list")

# ---- Part 5: a blank is one of three things --------------------------------------------------------------------------
print("\nPART 5: classify every blank price cell (calendar x universe LEFT JOIN prices)")
# pick the distress delisting with the most history, delete 3 days from the middle of its price history to simulate a vendor gap
cand = universe[universe.reason == "distress"].assign(span=lambda d: (d.delisted_on - d.listed_on).dt.days).sort_values("span").iloc[-1]
sid_ = int(cand.stock_id)
mask_dates = prices.loc[prices.stock_id == sid_, "date"].iloc[400:403]
holed = prices[~((prices.stock_id == sid_) & prices.date.isin(mask_dates))]
con.register("holed", holed)
con.execute("CREATE OR REPLACE TABLE cal AS SELECT DISTINCT date::DATE AS date FROM prices")
res = con.execute("""
    SELECT CASE WHEN p.close IS NOT NULL                         THEN 'has a price'
                WHEN c.date <  u.listed_on                       THEN 'not listed yet'
                WHEN u.delisted_on IS NOT NULL AND c.date > u.delisted_on THEN 'delisted'
                ELSE 'DATA GAP' END AS cell, count(*) AS cells
    FROM cal c CROSS JOIN universe u
    LEFT JOIN holed p ON p.stock_id = u.stock_id AND p.date::DATE = c.date
    GROUP BY cell ORDER BY cells DESC
""", ).df()
print(f"  (stock {sid_}: three days deleted from the middle of its history, as a vendor gap)")
print(res.to_string(index=False))
gap = con.execute("""
    SELECT c.date FROM cal c JOIN universe u ON u.stock_id = ? AND c.date BETWEEN u.listed_on AND coalesce(u.delisted_on, DATE '9999-01-01')
    LEFT JOIN holed p ON p.stock_id = u.stock_id AND p.date::DATE = c.date
    WHERE p.close IS NULL ORDER BY c.date
""", [sid_]).df()
print("  the gap days found for that stock:", [str(d.date()) for d in gap["date"]], "| deleted:", [str(d.date()) for d in mask_dates])
