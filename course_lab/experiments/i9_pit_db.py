"""I9.2 experiment: a bitemporal fundamentals store in DuckDB, snapshots by system time, and a TRUNCATION TEST FOR THE DATABASE.

Run (about 20 s; deterministic):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 \
        --with pyarrow==26.0.0 python course_lab/experiments/i9_pit_db.py

*** The Ground-Truth Market has no fundamentals. The "earnings surprise" facts are the SYNTHETIC extension from lesson E5.5
*** (course_lab/experiments/e5_pit_fundamentals.py, canonical world seed 2, imported read-only): every stock reports a quarter 20-35 trading days after it
*** ends, at 16:30, and 12% of quarters are restated 40-120 days later. Nothing here is a real company or a real filing.

Two clocks on every row (the lesson's vocabulary; E5.5 called the second one known_at):
  valid_time    the period the number is ABOUT (the quarter end)
  system_time   when the database could first show it (the first report's, or the restatement's, publication time)
A restatement is a NEW ROW with a later system_time and version 2. Nothing is ever updated or deleted.

What this adds to E5.5 (which showed the joins and their Sharpe ratios):
  1. snapshots: a named (system_time, row count, content hash) triple instead of a copy of the data, and the proof that an append-only store keeps every
     past snapshot reproducible while an UPDATE-in-place store does not
  2. the database truncation test: delete every row recorded after time T and ask the same question; the answer must not move. Run on three queries
  3. the numbers for the lab: how many decisions each wrong query corrupts, and how early the corrupted value arrives

Outputs (course_lab/outputs/L2/i9/):
  pit_store.json           row counts, restatement share, the three snapshots, append-only vs overwrite reproducibility
  pit_snapshots.csv        the same as a table (store x snapshot: hash at the time, hash recomputed now, match)
  pit_truncation_test.csv  query x mismatching decisions (of the 20,000+ asked), share, days early
  pit_inflation_recap.json the E5.5 Sharpe ratios for the same three joins, read from course_lab/outputs/L1/e5/pit_fundamentals.json
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import e5_pit_fundamentals as E  # noqa: E402  (read-only: the synthetic earnings world of lesson E5.5)
import gtm  # noqa: E402

warnings.filterwarnings("ignore")
CANON_SEED = json.load(open(os.path.join(C.L1, "e5", "pit_fundamentals.json")))["canonical_earnings_seed"]
SNAPSHOT_DAYS = {"S1": 1200, "S2": 2200, "S3": 3275}           # three system times: the close of these trading days (16:00)

# --------------------------------------------------------------------------------------------- the queries (the demo prints these)
CURRENT_VIEW = """
CREATE OR REPLACE TABLE facts_current AS
SELECT * FROM (SELECT *, max(valid_time) OVER (PARTITION BY stock_id ORDER BY system_time, version ROWS UNBOUNDED PRECEDING) AS cur_valid FROM facts)
WHERE valid_time = cur_valid"""                                                       # the E5.5 fix: an old quarter's restatement must not look like the newest quarter

Q_HONEST = """
SELECT d.stock_id, d.decision_time, f.valid_time, f.eps_surprise, f.system_time AS eps_system_time
FROM decisions d ASOF LEFT JOIN facts_current f ON d.stock_id = f.stock_id AND d.decision_time >= f.system_time"""

Q_PERIOD_END = """
SELECT d.stock_id, d.decision_time, f.valid_time, f.eps_surprise, f.system_time AS eps_system_time
FROM decisions d ASOF LEFT JOIN (SELECT * FROM facts WHERE version = 1) f ON d.stock_id = f.stock_id AND d.decision_time >= f.valid_time::TIMESTAMP"""

Q_LATEST_VALUE = """
SELECT d.stock_id, d.decision_time, f.valid_time, f.eps_surprise, f.system_time AS eps_system_time
FROM decisions d ASOF LEFT JOIN (
    SELECT f1.stock_id, f1.valid_time, f1.system_time, coalesce(f2.eps_surprise, f1.eps_surprise) AS eps_surprise
    FROM facts f1 LEFT JOIN facts f2 ON f1.stock_id = f2.stock_id AND f1.valid_time = f2.valid_time AND f2.version = 2
    WHERE f1.version = 1) f ON d.stock_id = f.stock_id AND d.decision_time >= f.system_time"""

VARIANTS = {"honest ASOF on system_time": Q_HONEST, "join on the period end (valid_time)": Q_PERIOD_END, "'latest value' (final restated number)": Q_LATEST_VALUE}

AS_OF_SYSTEM_TIME = """
SELECT * FROM facts WHERE system_time <= TIMESTAMP '{ts}'
QUALIFY row_number() OVER (PARTITION BY stock_id, valid_time ORDER BY system_time DESC) = 1"""     # the table as the database showed it at {ts}


def build_facts(g, e: pd.DataFrame) -> pd.DataFrame:
    first = e[["stock_id", "period_end", "known_at", "surprise"]].rename(columns={"period_end": "valid_time", "known_at": "system_time", "surprise": "eps_surprise"}).assign(version=1)
    rest = e[e.restated_known_at.notna()][["stock_id", "period_end", "restated_known_at", "restated_surprise"]].rename(
        columns={"period_end": "valid_time", "restated_known_at": "system_time", "restated_surprise": "eps_surprise"}).assign(version=2)
    f = pd.concat([first, rest], ignore_index=True).sort_values(["system_time", "stock_id", "version"]).reset_index(drop=True)
    f["valid_time"] = pd.to_datetime(f.valid_time).dt.normalize()
    return f.astype({"stock_id": "int64", "version": "int64"}).copy()


def build_decisions(g) -> pd.DataFrame:
    days = np.arange(C.START, len(g.dates), 21)
    tt, ii = np.nonzero(((g.sid >= 0) & (g.age >= 1))[days])
    return pd.DataFrame({"stock_id": g.sid[days[tt], ii].astype("int64"), "decision_time": g.dates[days[tt]] + pd.Timedelta(hours=16)}).copy()


def run(sql: str, facts: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("facts_df", facts.copy())
    con.register("decisions_df", decisions.copy())
    con.execute("CREATE TABLE facts AS SELECT stock_id::INTEGER AS stock_id, valid_time::DATE AS valid_time, system_time::TIMESTAMP AS system_time, eps_surprise, version FROM facts_df")
    con.execute("CREATE TABLE decisions AS SELECT stock_id::INTEGER AS stock_id, decision_time::TIMESTAMP AS decision_time FROM decisions_df")
    con.execute(CURRENT_VIEW)
    return con.sql(sql).df().sort_values(["decision_time", "stock_id"]).reset_index(drop=True)


def snapshot(facts: pd.DataFrame, ts: pd.Timestamp) -> dict:
    """A snapshot is a name for 'the table as of system time ts', plus a fingerprint. It is not a copy of the data."""
    view = facts[facts.system_time <= ts]
    h = C.content_hash(view.assign(valid_time=view.valid_time.astype(str), system_time=view.system_time.astype(str)), ["stock_id", "valid_time", "version"])
    return {"as_of_system_time": str(ts), "rows": int(len(view)), "content_hash": h[:16]}


def same_cells(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    m = a.merge(b, on=["stock_id", "decision_time"], suffixes=("_a", "_b"))
    same_v = (m.eps_surprise_a == m.eps_surprise_b) | (m.eps_surprise_a.isna() & m.eps_surprise_b.isna())
    same_t = (m.eps_system_time_a == m.eps_system_time_b) | (m.eps_system_time_a.isna() & m.eps_system_time_b.isna())
    return (same_v & same_t).set_axis(pd.MultiIndex.from_frame(m[["stock_id", "decision_time"]]))


def truncation_test(facts: pd.DataFrame, decisions: pd.DataFrame, sql: str) -> dict:
    """For each decision date T: delete every fact recorded after T, rerun the query for that date's decisions, compare with the full-database answer.
    'days early' = how long BEFORE the decision the database first showed the number the full-database answer used (positive = the answer used the future)."""
    full = run(sql, facts, decisions)
    first_seen = facts.groupby(["stock_id", "valid_time", "eps_surprise"]).system_time.min()
    bad, total, early = 0, 0, []
    for ts, grp in decisions.groupby("decision_time"):
        cut = run(sql, facts[facts.system_time <= ts], grp)
        f_ = full.merge(grp[["stock_id", "decision_time"]], on=["stock_id", "decision_time"])
        ok = same_cells(f_, cut)
        total += len(ok)
        bad += int((~ok).sum())
        for (sid, t), flag in ok.items():
            if flag:
                continue
            row = f_[(f_.stock_id == sid) & (f_.decision_time == t)].iloc[0]
            if pd.notna(row.eps_surprise):
                early.append((first_seen[(sid, pd.Timestamp(row.valid_time), row.eps_surprise)] - t).total_seconds() / 86400)
    ea = pd.Series(early).dropna()
    fut = ea[ea > 0]
    return {"probes": total, "mismatches": bad, "share_pct": round(100 * bad / total, 2), "answers_using_a_not_yet_recorded_number": int(len(fut)),
            "median_days_early": round(float(fut.median()), 1) if len(fut) else None, "max_days_early": round(float(fut.max()), 1) if len(fut) else None}


def main():
    g = gtm.generate()
    e = E.make_earnings(g, CANON_SEED)
    facts, decisions = build_facts(g, e), build_decisions(g)
    n1, n2 = int((facts.version == 1).sum()), int((facts.version == 2).sum())
    snaps = {k: pd.Timestamp(g.dates[d]) + pd.Timedelta(hours=16) for k, d in SNAPSHOT_DAYS.items()}
    # --- append-only vs UPDATE-in-place --------------------------------------------------------------------------------
    overwrite = facts[facts.version == 1].merge(facts[facts.version == 2][["stock_id", "valid_time", "eps_surprise"]], on=["stock_id", "valid_time"], how="left", suffixes=("", "_final"))
    overwrite["eps_surprise"] = overwrite.eps_surprise_final.fillna(overwrite.eps_surprise)
    overwrite = overwrite.drop(columns="eps_surprise_final")
    rows = []
    store_json: dict = {"earnings_world_seed": CANON_SEED, "facts_rows": int(len(facts)), "first_reports": n1, "restatements": n2, "restated_share_pct": round(100 * n2 / n1, 1),
                        "decisions": int(len(decisions)), "decision_dates": int(decisions.decision_time.nunique()), "snapshots": {}}
    for k, ts in snaps.items():
        past_world = facts[facts.system_time <= ts]                                    # the database as it stood at ts: only rows that existed then
        pub_rest = facts[(facts.version == 2) & (facts.system_time <= ts)][["stock_id", "valid_time", "eps_surprise"]]
        # what the overwrite store showed at ts: first reports published by ts, with the restated number only if the restatement was already out
        orig = facts[facts.version == 1].set_index(["stock_id", "valid_time"]).eps_surprise
        ow_at_ts = facts[(facts.version == 1) & (facts.system_time <= ts)].copy()
        fix = ow_at_ts.merge(pub_rest, on=["stock_id", "valid_time"], how="left", suffixes=("", "_r"))
        ow_at_ts["eps_surprise"] = fix.eps_surprise_r.fillna(fix.eps_surprise).to_numpy()
        ow_now = overwrite[overwrite.system_time <= ts]                                  # the SAME question asked today of the overwritten table
        def h(df):
            d = df.assign(valid_time=df.valid_time.astype(str), system_time=df.system_time.astype(str))
            return C.content_hash(d[["stock_id", "valid_time", "system_time", "eps_surprise"]], ["stock_id", "valid_time"])[:16]
        # append-only: the rows visible at ts today are exactly the rows that existed at ts (same predicate, same rows)
        rows.append({"store": "append-only (restatement = new row)", "snapshot": k, "as_of": str(ts), "rows_at_the_time": int(len(past_world)),
                     "hash_at_the_time": snapshot(past_world, ts)["content_hash"], "hash_recomputed_now": snapshot(facts, ts)["content_hash"],
                     "match": snapshot(past_world, ts)["content_hash"] == snapshot(facts, ts)["content_hash"], "cells_that_changed_since": 0})
        changed = int((ow_at_ts.sort_values(["stock_id", "valid_time"]).eps_surprise.to_numpy() != ow_now.sort_values(["stock_id", "valid_time"]).eps_surprise.to_numpy()).sum())
        rows.append({"store": "UPDATE in place (restatement overwrites)", "snapshot": k, "as_of": str(ts), "rows_at_the_time": int(len(ow_at_ts)), "hash_at_the_time": h(ow_at_ts),
                     "hash_recomputed_now": h(ow_now), "match": h(ow_at_ts) == h(ow_now), "cells_that_changed_since": changed})
        store_json["snapshots"][k] = snapshot(facts, ts)
    snap_df = pd.DataFrame(rows)
    # --- the database truncation test ---------------------------------------------------------------------------------
    tt = []
    for name, sql in VARIANTS.items():
        r = truncation_test(facts, decisions, sql)
        tt.append({"query": name, **r})
    tt_df = pd.DataFrame(tt)
    # --- recap of the E5.5 Sharpe ratios for the same three joins -------------------------------------------------------
    l1 = json.load(open(os.path.join(C.L1, "e5", "pit_fundamentals.json")))
    res = l1["canonical_world_gross_results_t1_open_decile_long_short"]
    recap = {"source": "course_lab/outputs/L1/e5/pit_fundamentals.json (E5.5)", "gross_sharpe_canonical_world": {
        "honest ASOF on system_time (latest vintage known)": res["honest_latest_vintage"]["sharpe"], "join on the period end": res["join_on_period_end"]["sharpe"],
        "'latest value' (final restated number)": res["join_latest_value"]["sharpe"]}, "twenty_world_mean": {k: l1["twenty_worlds_gross_sharpe_summary"][k]["mean"] for k in
                                                                                                         ("honest_latest_vintage", "join_on_period_end", "join_latest_value")}}
    C.save_json("pit_store", store_json | {"append_only_reproduces_every_snapshot": bool(snap_df[snap_df.store.str.startswith("append")].match.all()),
                                           "overwrite_reproduces_every_snapshot": bool(snap_df[snap_df.store.str.startswith("UPDATE")].match.all())})
    C.save_csv("pit_snapshots", snap_df)
    C.save_csv("pit_truncation_test", tt_df)
    C.save_json("pit_inflation_recap", recap)
    print(f"facts: {len(facts):,} rows = {n1:,} first reports + {n2:,} restatements ({100 * n2 / n1:.1f}%) | decisions {len(decisions):,} on {decisions.decision_time.nunique()} dates")
    print(snap_df.to_string(index=False))
    print(tt_df.to_string(index=False))
    print(json.dumps(recap, indent=1))


if __name__ == "__main__":
    main()
