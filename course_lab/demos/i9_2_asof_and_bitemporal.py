"""I9.2 demo: how DuckDB's ASOF JOIN really behaves (equal timestamps, ties, staleness), a two-clock fundamentals table, time travel by system time, snapshots, and a truncation
test for the database itself.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 2.0.0, pyarrow 26.0.0; about 20 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 \
        python course_lab/demos/i9_2_asof_and_bitemporal.py

*** The fundamentals are the SYNTHETIC earnings world of lesson E5.5 (canonical seed 2, from course_lab/experiments/e5_pit_fundamentals.py); the toy tables in Part 1 are hand-made.
The full 144-date truncation test is course_lab/experiments/i9_pit_db.py (about 50 s); this demo reruns it on 6 dates and prints the saved full result beside it.
"""
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import gtm  # noqa: E402
import e5_pit_fundamentals as E  # noqa: E402
import i9_pit_db as P  # noqa: E402

pd.set_option("display.width", 220)


def q(sql, **tabs):
    con = duckdb.connect()
    for k, v in tabs.items():
        con.register(k, v.copy())                      # .copy(): see the last line of Part 1
    return con.sql(sql).fetchall()


print(f"duckdb {duckdb.__version__} | pandas {pd.__version__}\n")
print("PART 1  ASOF JOIN edge cases (hand-made toy tables; decision at 16:00)")
probe = pd.DataFrame({"stock_id": [1, 1, 1], "decision_time": pd.to_datetime(["2020-03-02 15:59", "2020-03-02 16:00", "2020-03-03 16:00"])})
facts = pd.DataFrame({"stock_id": [1, 1], "known_at": pd.to_datetime(["2020-03-02 16:00", "2020-03-02 16:30"]), "eps": [1.0, 2.0]})
for op in (">=", ">"):
    rows = q(f"SELECT p.decision_time, f.eps FROM probe p ASOF LEFT JOIN facts f ON p.stock_id = f.stock_id AND p.decision_time {op} f.known_at ORDER BY 1", probe=probe, facts=facts)
    print(f"  decision_time {op} known_at :", [(str(a)[5:16], b) for a, b in rows], "   <- the 16:00 decision and the 16:00 fact: matched" if op == ">=" else "   <- not matched")
pr = pd.DataFrame({"stock_id": [1], "decision_time": pd.to_datetime(["2020-03-01 16:00"])})
for order in (0, 1):
    t = pd.DataFrame({"stock_id": [1, 1, 1], "known_at": pd.to_datetime(["2020-03-01 09:00"] * 2 + ["2020-03-02 09:00"]), "eps": [10.0, 20.0, 30.0]})
    if order:
        t = t.iloc[::-1].reset_index(drop=True)
    print(f"  two facts at the SAME timestamp, rows inserted in order {order}:", q("SELECT f.eps FROM pr p ASOF JOIN t f ON p.stock_id = f.stock_id AND p.decision_time >= f.known_at", pr=pr, t=t), " <- the answer depends on row order")
old = pd.DataFrame({"stock_id": [1], "known_at": pd.to_datetime(["2019-01-02 16:30"]), "eps": [5.0]})
print("  a fact 424 days old:", q("SELECT f.eps, date_diff('day', f.known_at, p.decision_time) AS age_days FROM pr p ASOF LEFT JOIN old f ON p.stock_id = f.stock_id AND p.decision_time >= f.known_at", pr=pr, old=old),
      " <- no tolerance option: select the matched timestamp and filter on its age yourself")
print("  USING (stock_id, decision_time) returns:", q("SELECT * FROM pr ASOF LEFT JOIN old2 USING (stock_id, decision_time)", pr=pr, old2=old.rename(columns={"known_at": "decision_time"})), " <- the matched timestamp is hidden")
try:
    c = duckdb.connect()
    c.register("rev", pd.DataFrame({"a": pd.to_datetime(["2020-01-01", "2020-01-02"]), "b": [1.0, 2.0]}).iloc[::-1])
    print("  register(reversed frame): ok")
except Exception as e:  # noqa: BLE001
    print(f"  register(df.iloc[::-1]) with pandas {pd.__version__}: {type(e).__name__}: {e}  <- df.iloc[::-1].copy() works")

print("\nPART 2  a two-clock table: valid_time = the quarter the number is ABOUT, system_time = when the database could first show it")
g = gtm.generate()
e = E.make_earnings(g, P.CANON_SEED)
facts = P.build_facts(g, e)
decisions = P.build_decisions(g)
print(f"  {len(facts):,} rows = {(facts.version == 1).sum():,} first reports + {(facts.version == 2).sum():,} restatements; nothing is ever updated or deleted")
sid = int(facts[facts.version == 2].stock_id.iloc[0])
vt = facts[(facts.stock_id == sid) & (facts.version == 2)].valid_time.iloc[0]
print(facts[(facts.stock_id == sid) & (facts.valid_time == vt)].to_string(index=False))
ts_between = (facts[(facts.stock_id == sid) & (facts.valid_time == vt) & (facts.version == 1)].system_time.iloc[0] + pd.Timedelta(days=5))
con = duckdb.connect()
con.register("facts_df", facts.copy())
con.execute("CREATE TABLE facts AS SELECT stock_id::INTEGER AS stock_id, valid_time::DATE AS valid_time, system_time::TIMESTAMP AS system_time, eps_surprise, version FROM facts_df")
print(f"\n  the table as the database showed it on {str(ts_between)[:10]} (before the restatement), then as it shows now:")
for label, ts in (("then", str(ts_between)), ("now ", "2100-01-01")):
    r = con.sql(P.AS_OF_SYSTEM_TIME.format(ts=ts) + f" ORDER BY valid_time").df()
    row = r[(r.stock_id == sid) & (pd.to_datetime(r.valid_time) == pd.Timestamp(vt))]
    print(f"    AS OF SYSTEM TIME {ts[:10]} ({label}): eps_surprise {row.eps_surprise.iloc[0]:+.4f} (version {int(row.version.iloc[0])})")
print("\n  snapshots = a system time + a row count + a content hash (not a copy of the data). Append-only vs UPDATE-in-place:")
import json  # noqa: E402
snap = pd.read_csv(LAB / "outputs" / "L2" / "i9" / "pit_snapshots.csv")
print(snap[["store", "snapshot", "rows_at_the_time", "hash_at_the_time", "hash_recomputed_now", "match", "cells_that_changed_since"]].to_string(index=False))

print("\nPART 3  the truncation test for the database: delete every row recorded after T, ask the same question, the answer must not move")
dates = sorted(decisions.decision_time.unique())[::24]
sub = decisions[decisions.decision_time.isin(dates)]
for name, sql in P.VARIANTS.items():
    r = P.truncation_test(facts, sub, sql)
    print(f"  {name:<42} {r['mismatches']:>5} of {r['probes']:>6} answers move  ({len(dates)} dates, live)")
full = pd.read_csv(LAB / "outputs" / "L2" / "i9" / "pit_truncation_test.csv")
print("\n  the full run on all 144 decision dates (outputs/L2/i9/pit_truncation_test.csv):")
print(full.to_string(index=False))
rec = json.load(open(LAB / "outputs" / "L2" / "i9" / "pit_inflation_recap.json"))
print(f"\n  E5.5 recap, gross Sharpe of the same three joins as a trading signal: {rec['gross_sharpe_canonical_world']}")
