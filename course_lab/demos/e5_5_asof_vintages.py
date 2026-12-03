"""E5.5 demo: DuckDB ASOF JOIN of SYNTHETIC earnings onto monthly decisions, with receipts, and the restatement trap.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 1.5.6):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==1.5.6 python course_lab/demos/e5_5_asof_vintages.py

*** The earnings are SYNTHETIC (made by course_lab/experiments/e5_pit_fundamentals.py, canonical world: seed 2); the prices' calendar is the Ground-Truth Market's.
Part 1  the facts table is BITEMPORAL: one row per (stock, quarter, version): period_end = what the number is about, known_at = when the world could read it
Part 2  the plain ASOF JOIN on known_at, with the matched timestamp selected and checked (receipts)
Part 3  the leak: the same join on period_end
Part 4  the restatement trap: "latest published row" is not "latest quarter"; one window function fixes it
Part 5  name the joined field with its known-at time
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import gtm  # noqa: E402
import e5_pit_fundamentals as E  # noqa: E402

CANON = json.loads((LAB / "outputs" / "L1" / "e5" / "pit_fundamentals.json").read_text())["canonical_earnings_seed"]
g = gtm.generate()
e = E.make_earnings(g, CANON)
print(f"duckdb {duckdb.__version__} | pandas {pd.__version__} | synthetic earnings world seed {CANON}")

# ---------- Part 1: the bitemporal facts table ----------
first = e[["stock_id", "period_end", "known_at", "surprise"]].rename(columns={"surprise": "eps_surprise"}).assign(version=1)
rest = e[e.restated_known_at.notna()][["stock_id", "period_end", "restated_known_at", "restated_surprise"]].rename(
    columns={"restated_known_at": "known_at", "restated_surprise": "eps_surprise"}).assign(version=2)
facts = pd.concat([first, rest], ignore_index=True).sort_values(["known_at", "stock_id"]).reset_index(drop=True)
print(f"\nPART 1: facts table: {len(facts):,} rows = {len(first):,} first reports + {len(rest):,} restatements")
print(facts[facts.stock_id.isin(rest.stock_id.head(1))].head(4).to_string(index=False))

# decisions: every 21st trading day at 16:00 (the close), one row per listed stock
T = len(g.dates)
days = np.arange(252, T, 21)
tt, ii = np.nonzero(((g.sid >= 0) & (g.age >= 1))[days])
decisions = pd.DataFrame({"stock_id": g.sid[days[tt], ii].astype("int64"), "decision_time": g.dates[days[tt]] + pd.Timedelta(hours=16)})
con = duckdb.connect()
con.register("facts_df", facts)
con.register("decisions_df", decisions)
con.execute("CREATE TABLE facts AS SELECT stock_id::INTEGER AS stock_id, period_end::DATE AS period_end, known_at::TIMESTAMP AS known_at, eps_surprise, version FROM facts_df")
con.execute("CREATE TABLE decisions AS SELECT stock_id::INTEGER AS stock_id, decision_time::TIMESTAMP AS decision_time FROM decisions_df")
print(f"decisions: {len(decisions):,} (stock, month-end close) pairs")

# ---------- Part 2: ASOF JOIN on known_at, with receipts ----------
print("\nPART 2: ASOF JOIN on known_at (backward, >=). Select the matched timestamp: DuckDB hides it with USING.")
ASOF_NAIVE = """
    SELECT d.stock_id, d.decision_time, f.period_end, f.known_at AS eps_known_at, f.eps_surprise, f.version
    FROM decisions d ASOF LEFT JOIN facts f ON d.stock_id = f.stock_id AND d.decision_time >= f.known_at
"""
naive = con.sql(ASOF_NAIVE).df()
future = int((naive.eps_known_at > naive.decision_time).sum())
unmatched = int(naive.eps_known_at.isna().sum())
age_days = (naive.decision_time - naive.eps_known_at).dt.days
print(f"  rows {len(naive):,} (= decisions {len(decisions):,}: {len(naive) == len(decisions)}) | no value yet (NULL): {unmatched:,} | matched a FUTURE known_at: {future}")
print(f"  age of the number at decision time, days: median {int(age_days.median())} | 95th percentile {int(age_days.quantile(0.95))} | max {int(age_days.max())}")
assert future == 0 and len(naive) == len(decisions)

# ---------- Part 3: the leak ----------
print("\nPART 3: the column called `date` holds the period end. Same join, wrong clock.")
leak = con.sql("""
    SELECT d.stock_id, d.decision_time, f.period_end, f.known_at AS eps_known_at
    FROM decisions d ASOF LEFT JOIN (SELECT * FROM facts WHERE version = 1) f
      ON d.stock_id = f.stock_id AND d.decision_time >= f.period_end::TIMESTAMP
""").df()
saw_future = int((leak.eps_known_at > leak.decision_time).sum())
lead = (leak.eps_known_at - leak.decision_time)[leak.eps_known_at > leak.decision_time].dt.days
print(f"  rows that attach a number NOT YET PUBLIC at the decision: {saw_future:,} of {len(leak):,} ({100 * saw_future / len(leak):.1f}%)")
print(f"  how early they see it, days: median {int(lead.median())} | max {int(lead.max())}")

# ---------- Part 4: the restatement trap ----------
print("\nPART 4: an OLD quarter restated AFTER the next quarter was published")
trap = con.sql("""
    WITH latest_row AS (
        SELECT d.stock_id, d.decision_time, f.period_end AS pe_published_last, f.eps_surprise AS v_published_last
        FROM decisions d ASOF LEFT JOIN facts f ON d.stock_id = f.stock_id AND d.decision_time >= f.known_at),
    current_view AS (
        SELECT * FROM (SELECT *, max(period_end) OVER (PARTITION BY stock_id ORDER BY known_at, version ROWS UNBOUNDED PRECEDING) AS cur_pe FROM facts)
        WHERE period_end = cur_pe),
    right_row AS (
        SELECT d.stock_id, d.decision_time, f.period_end AS pe_latest_quarter, f.eps_surprise AS v_latest_quarter
        FROM decisions d ASOF LEFT JOIN current_view f ON d.stock_id = f.stock_id AND d.decision_time >= f.known_at)
    SELECT l.stock_id, l.decision_time, pe_published_last, pe_latest_quarter, v_published_last, v_latest_quarter
    FROM latest_row l JOIN right_row r USING (stock_id, decision_time)
""").df()
bad = trap[trap.pe_published_last != trap.pe_latest_quarter]
print(f"  decisions where 'latest published row' is an OLDER quarter than the latest quarter: {len(bad):,} of {len(trap):,} ({100 * len(bad) / len(trap):.2f}%)")
if len(bad):
    r0 = bad.iloc[0]
    print(f"  e.g. stock {int(r0.stock_id)} at {r0.decision_time}: plain ASOF returns the number for the quarter ended {pd.Timestamp(r0.pe_published_last).date()}; "
          f"the latest quarter ended {pd.Timestamp(r0.pe_latest_quarter).date()}")
print("  fix: keep only rows that advance (or restate) the CURRENT quarter, then ASOF JOIN:  max(period_end) OVER (PARTITION BY stock ORDER BY known_at, version) = period_end")

# cross-check against the experiment's signal builder (honest_latest_vintage)
sig = E.build_signals(g, e)["honest_latest_vintage"]
d_ix = {pd.Timestamp(t): k for k, t in enumerate(g.dates)}
fixed = trap.dropna(subset=["pe_latest_quarter"]).copy()
fixed["day"] = (fixed.decision_time.dt.normalize().map(d_ix)).astype(int)
tt2, ii2 = np.nonzero(g.sid >= 0)
slot_lookup = pd.Series(ii2, index=pd.MultiIndex.from_arrays([tt2, g.sid[tt2, ii2]]))
idx = pd.MultiIndex.from_arrays([fixed.day.to_numpy(), fixed.stock_id.to_numpy()])
fixed["slot"] = slot_lookup.reindex(idx).to_numpy()
np_vals = sig[fixed.day.to_numpy(), fixed.slot.astype(int).to_numpy()]
match = np.isclose(np_vals, fixed.v_latest_quarter.to_numpy(), atol=1e-9)
print(f"  DuckDB fixed join vs numpy signal builder: {int(match.sum()):,} of {len(match):,} decisions identical")

# ---------- Part 5: name the field with its known-at time ----------
print("\nPART 5: keep the clock next to the number")
cols = ["stock_id", "decision_time", "eps_surprise", "eps_known_at"]
print(naive[naive.eps_surprise.notna()].head(3)[cols].to_string(index=False))
print("  rule: every joined field travels with <field>_known_at; a test asserts  eps_known_at <= decision_time  on every row.")

