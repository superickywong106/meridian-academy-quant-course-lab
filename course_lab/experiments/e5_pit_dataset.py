"""E5.6 lab: build a point-in-time research dataset (raw -> validated -> research table) with Parquet + DuckDB and data-quality gates.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 1.5.6, pyarrow 26.0.0, pandera 0.34.1):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==1.5.6 --with pyarrow==26.0.0 --with pandera==0.34.1 \\
        python course_lab/experiments/e5_pit_dataset.py [--workdir DIR]

The big Parquet files go to a work directory (default: a fresh temporary one); only small artefacts are written into the repo.

The pipeline (the same layout lesson E1.5 set up: data/raw -> data/interim -> data/processed):
  0  a simulated "vendor delivery" from the Ground-Truth Market (seed 3): unadjusted daily closes for all 783 stocks ever listed (1,638,000 rows),
     an events file (listings, delistings, 2-for-1 splits), and SYNTHETIC quarterly earnings with report timestamps and restatements
     (course_lab/experiments/e5_pit_fundamentals.py, canonical world seed 2). Faults are injected into the prices with a seeded RNG (seed 2610):
     exact and conflicting duplicates, null prices, bad prints, stale runs, missing days, one whole missing market day.
  1  raw -> Parquet, typed, read-only, fingerprinted (rows, sha256 of the CSV bytes)
  2  validate: the gates from e5_dq_gates.py; quarantine, never repair; a gap ledger for every cell that is missing
  3  research table in DuckDB: universe dates, split-aware returns from the event ledger, and an ASOF JOIN of earnings on known_at
  4  acceptance tests, including the target: 783 names ever listed, 500 on the last day, 151 distress and 132 takeover delistings
  5  data card: licence, survivorship, point-in-time, adjustment, cost, limitations, plus the sha256 of the research table
Outputs (course_lab/outputs/L1/e5/): pit_dataset_card.json, pit_dataset_checks.json, pit_dataset_gate_report.csv, pit_dataset_sample.csv, lab_universe.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments")]
import gtm  # noqa: E402
import e5_dq_gates as dq  # noqa: E402
import e5_pit_fundamentals as fund  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e5")
SEED_FAULTS = 2610
EARNINGS_SEED = json.load(open(os.path.join(OUT, "pit_fundamentals.json")))["canonical_earnings_seed"]


# ---------------------------------------------------------------------------------------------------------
# 0. the simulated vendor delivery
# ---------------------------------------------------------------------------------------------------------
def vendor_delivery(g: gtm.GTM) -> dict[str, pd.DataFrame]:
    T = len(g.dates)
    tt, ii = np.nonzero(g.sid >= 0)
    clean = pd.DataFrame({"date": g.dates[tt], "stock_id": g.sid[tt, ii].astype("int64"), "close": np.round(g.close[tt, ii], 4)})
    ev = g.events.copy()
    ev["date"] = g.dates[np.minimum(ev.day.to_numpy(), T - 1)]
    events = ev[["stock_id", "date", "event", "price"]].astype({"stock_id": "int64"})
    e = fund.make_earnings(g, EARNINGS_SEED)
    first = e[["stock_id", "period_end", "known_at", "surprise"]].rename(columns={"surprise": "eps_surprise"}).assign(version=1)
    rest = e[e.restated_known_at.notna()][["stock_id", "period_end", "restated_known_at", "restated_surprise"]].rename(
        columns={"restated_known_at": "known_at", "restated_surprise": "eps_surprise"}).assign(version=2)
    earnings = pd.concat([first, rest], ignore_index=True).sort_values(["known_at", "stock_id"]).reset_index(drop=True)
    return {"clean_prices": clean, "events": events, "earnings": earnings}


def inject_faults(clean: pd.DataFrame, calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Seeded faults on the full 783-stock panel. Every event sits on its own stock so footprints never overlap."""
    rng = np.random.default_rng(SEED_FAULTS)
    c = clean.sort_values(["stock_id", "date"]).reset_index(drop=True)
    n_rows = c.groupby("stock_id").size()
    long_ids = list(rng.permutation(n_rows[n_rows > 600].index.to_numpy()))
    pos_of = c.groupby("stock_id").indices
    counts = {}
    drop, extra = [], []

    def take(n):
        return [long_ids.pop() for _ in range(n)]

    def at(sid):                                           # a row index well inside this stock's history
        p = pos_of[sid]
        return int(p[rng.integers(30, len(p) - 30)])

    for sid in take(30):
        drop.append(at(sid))
    counts["missing_single_days"] = 30
    for sid in take(40):
        extra.append(c.loc[[at(sid)]])
    counts["exact_duplicate_rows"] = 40
    for sid in take(8):
        r = c.loc[[at(sid)]].copy(); r["close"] = np.round(r["close"] * 1.015, 4); extra.append(r)
    counts["conflicting_duplicate_rows"] = 8
    for sid in take(25):
        c.loc[at(sid), "close"] = np.nan
    counts["null_prices"] = 25
    for sid in take(6):
        i = at(sid); c.loc[i, "close"] = np.round(c.loc[i, "close"] * 10, 4)
    counts["bad_print_x10"] = 6
    for sid in take(4):
        i = at(sid); c.loc[i, "close"] = np.round(c.loc[i, "close"] * 0.0003, 4)
    counts["bad_print_down_99.97"] = 4
    for sid in take(8):
        i = at(sid)
        c.loc[i + 1:i + 5, "close"] = c.loc[i, "close"]
    counts["stale_runs_of_6"] = 8
    dead = int(rng.integers(500, len(calendar) - 500))
    drop.extend(c.index[c.date == calendar[dead]].tolist())
    counts["whole_market_day_missing"] = 1
    dirty = c.drop(index=sorted(set(drop)))
    dirty = pd.concat([dirty.sort_values(["date", "stock_id"], kind="stable")] + extra, ignore_index=True)    # re-deliveries land at the end of the file
    return dirty, counts


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------
def table_sha256(df: pd.DataFrame) -> str:
    """Content hash of a table, independent of the Parquet writer: sorted rows, fixed column order, NaN as a sentinel, floats at the stored precision."""
    d = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
    h = hashlib.sha256()
    for col in d.columns:
        h.update(col.encode())
        s = d[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            h.update(s.astype("datetime64[ns]").astype("int64").to_numpy().tobytes())
        elif pd.api.types.is_bool_dtype(s):
            h.update(s.to_numpy().astype("int8").tobytes())
        elif pd.api.types.is_float_dtype(s):
            h.update(np.nan_to_num(s.to_numpy(dtype="float64"), nan=-9.999999e9).tobytes())
        elif pd.api.types.is_integer_dtype(s):
            h.update(s.fillna(-1).to_numpy(dtype="int64").tobytes())
        else:
            h.update("\x1f".join(map(str, s.fillna("<null>"))).encode())
    return h.hexdigest()


def build(workdir: str, verbose: bool = True) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    raw_dir, interim_dir, proc_dir = (os.path.join(workdir, p) for p in ("data/raw", "data/interim", "data/processed"))
    for d_ in (raw_dir, interim_dir, proc_dir):
        os.makedirs(d_, exist_ok=True)
    g = gtm.generate()
    calendar = g.dates
    v = vendor_delivery(g)
    dirty, injected = inject_faults(v["clean_prices"], calendar)

    # ---- 1. raw: bytes as delivered, then typed Parquet; fingerprint ----
    raw_csv = os.path.join(raw_dir, "prices_delivery.csv")
    dirty.to_csv(raw_csv, index=False, float_format="%.4f")
    v["events"].to_csv(os.path.join(raw_dir, "events.csv"), index=False)
    v["earnings"].to_csv(os.path.join(raw_dir, "earnings.csv"), index=False)
    fp = {"rows": len(dirty), "names": int(dirty.stock_id.nunique()), "first_date": str(dirty.date.min().date()), "last_date": str(dirty.date.max().date()),
          "sha256_of_csv": hashlib.sha256(open(raw_csv, "rb").read()).hexdigest()}
    os.chmod(raw_csv, 0o444)                                                             # raw is evidence: read-only
    raw = pd.read_csv(raw_csv, parse_dates=["date"]).astype({"stock_id": "int64", "close": "float64"})
    raw["date"] = raw["date"].astype("datetime64[ns]")
    pq.write_table(pa.Table.from_pandas(raw, preserve_index=False), os.path.join(interim_dir, "prices_raw.parquet"), compression="zstd")
    say(f"[1 raw]       {fp['rows']:,} rows, {fp['names']} names, sha256 {fp['sha256_of_csv'][:16]}..., file mode read-only")

    # ---- 2. validate: gates, quarantine, gap ledger ----
    ledger = pd.concat([
        v["events"][v["events"].event == "split_2for1"][["stock_id", "date"]],
        v["events"][v["events"].event.str.startswith("delist")][["stock_id", "date"]],
    ]).drop_duplicates()                                                                  # a big move on a split day or a delisting day is explained
    report_before = dq.dq_report(raw, calendar, ledger)
    validated, qlog, gap_ledger = dq.quarantine(raw, calendar, ledger)
    report_after = dq.dq_report(validated, calendar, ledger, acknowledged=gap_ledger)
    big = dq.gate_big_move_not_in_ledger(validated, ledger=ledger.assign(event="explained"))
    blocking_after = int(report_after[(report_after.severity == "block")].cells_flagged.sum())
    pq.write_table(pa.Table.from_pandas(validated, preserve_index=False), os.path.join(interim_dir, "prices_validated.parquet"), compression="zstd")
    gap_ledger.to_parquet(os.path.join(interim_dir, "gap_ledger.parquet"), index=False)
    say(f"[2 validate]  blocking cells before {int(report_before[report_before.severity == 'block'].cells_flagged.sum()):,} -> after {blocking_after}; "
        f"validated rows {len(validated):,}; gap ledger {len(gap_ledger):,} cells; unexplained big moves (warn) {len(big)}")

    # ---- 3. research table in DuckDB ----
    con = duckdb.connect()
    con.register("ev", v["events"])
    con.register("earn", v["earnings"])
    con.register("cal_df", pd.DataFrame({"date": calendar, "day_no": np.arange(len(calendar))}))
    con.execute(f"CREATE VIEW prices AS SELECT stock_id::INTEGER AS stock_id, date::DATE AS date, close FROM read_parquet('{interim_dir}/prices_validated.parquet')")
    con.execute("CREATE TABLE cal AS SELECT date::DATE AS date, day_no FROM cal_df")
    con.execute("""
        CREATE TABLE universe AS
        SELECT i.stock_id::INTEGER AS stock_id, i.date::DATE AS listed_on, d.date::DATE AS delisted_on,
               coalesce(replace(d.event, 'delist_', ''), 'still listed') AS reason
        FROM ev i LEFT JOIN ev d ON d.stock_id = i.stock_id AND d.event LIKE 'delist_%'
        WHERE i.event = 'ipo'""")
    con.execute("CREATE TABLE splits AS SELECT stock_id::INTEGER AS stock_id, date::DATE AS ex_date, 2.0 AS ratio FROM ev WHERE event = 'split_2for1'")
    con.execute("""
        CREATE TABLE facts AS
        SELECT stock_id::INTEGER AS stock_id, period_end::DATE AS period_end, known_at::TIMESTAMP AS known_at, eps_surprise, version FROM earn""")
    con.execute("""
        CREATE TABLE facts_current AS
        SELECT * FROM (SELECT *, max(period_end) OVER (PARTITION BY stock_id ORDER BY known_at, version ROWS UNBOUNDED PRECEDING) AS cur_pe FROM facts)
        WHERE period_end = cur_pe""")
    con.execute("""
        CREATE TABLE px AS
        SELECT p.stock_id, p.date, p.close, c.day_no,
               lag(p.close)  OVER w AS prev_close,
               lag(c.day_no) OVER w AS prev_day_no,
               p.date::TIMESTAMP + INTERVAL 16 HOUR AS decision_time
        FROM prices p JOIN cal c USING (date)
        WINDOW w AS (PARTITION BY p.stock_id ORDER BY p.date)""")
    con.execute("""
        CREATE TABLE research AS
        SELECT x.stock_id, x.date, x.close,
               CASE WHEN x.prev_close IS NULL OR x.day_no - x.prev_day_no > 1 THEN NULL
                    ELSE x.close / (x.prev_close / coalesce(s.ratio, 1.0)) - 1 END AS ret,
               (x.prev_day_no IS NOT NULL AND x.day_no - x.prev_day_no > 1) AS gap_before,
               u.listed_on, u.delisted_on, u.reason,
               (u.delisted_on IS NOT NULL AND x.date = u.delisted_on) AS is_delisting_row,
               f.eps_surprise, f.known_at AS eps_known_at
        FROM px x
        JOIN universe u USING (stock_id)
        LEFT JOIN splits s ON s.stock_id = x.stock_id AND s.ex_date = x.date
        ASOF LEFT JOIN facts_current f ON f.stock_id = x.stock_id AND x.decision_time >= f.known_at
        ORDER BY x.stock_id, x.date""")
    con.execute(f"COPY research TO '{proc_dir}/research_table.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.execute(f"COPY universe TO '{proc_dir}/universe.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)")
    research = con.sql("SELECT * FROM research ORDER BY stock_id, date").df()
    research["ret"] = research["ret"].round(8)
    research["date"] = research["date"].astype("datetime64[ns]")
    research["eps_known_at"] = research["eps_known_at"].astype("datetime64[ns]")
    research["listed_on"] = research["listed_on"].astype("datetime64[ns]")
    research["delisted_on"] = research["delisted_on"].astype("datetime64[ns]")
    miss_df = con.sql("""
        SELECT e.stock_id, e.date FROM (
            SELECT u.stock_id, c.date FROM universe u JOIN cal c ON c.date >= u.listed_on AND c.date <= coalesce(u.delisted_on, (SELECT max(date) FROM cal))) e
        ANTI JOIN prices p ON p.stock_id = e.stock_id AND p.date = e.date""").df()
    expected_cells = len(research) + len(miss_df)
    miss_df["date"] = miss_df["date"].astype("datetime64[ns]")
    in_ledger = miss_df.merge(gap_ledger.assign(date=gap_ledger["date"].astype("datetime64[ns]")), on=["stock_id", "date"]).shape[0]
    edge_only = len(miss_df) - in_ledger
    digest = table_sha256(research)
    say(f"[3 research]  {len(research):,} rows x {research.shape[1]} columns, sha256 {digest[:16]}...")

    # ---- 4. acceptance tests ----
    clean = v["clean_prices"]
    ever = int(research.stock_id.nunique())
    last_ids = set(research.loc[research.date == research.date.max(), "stock_id"])
    reasons = con.sql("SELECT reason, count(*) AS n FROM universe GROUP BY reason").df().set_index("reason")["n"].to_dict()
    outside = int(((research.date < research.listed_on) | (research.delisted_on.notna() & (research.date > research.delisted_on))).sum())
    leak = int((research.eps_known_at > research.date + pd.Timedelta(hours=16)).sum())
    truth_cells = len(clean)
    miss = truth_cells - len(research)
    # returns agree with the simulator's own close-to-close returns wherever the table has one
    tt, ii = np.nonzero(g.sid >= 0)
    gr = pd.DataFrame({"date": g.dates[tt], "stock_id": g.sid[tt, ii].astype("int64"), "gtm_ret": g.r[tt, ii]})
    cmp_ = research.dropna(subset=["ret"]).merge(gr, on=["date", "stock_id"])
    err = (cmp_.ret - cmp_.gtm_ret).abs()
    checks = {
        "names_ever_listed": {"got": ever, "want": 783, "ok": ever == 783},
        "names_on_last_day": {"got": len(last_ids), "want": 500, "ok": len(last_ids) == 500},
        "distress_delistings": {"got": int(reasons.get("distress", 0)), "want": 151, "ok": reasons.get("distress", 0) == 151},
        "takeover_delistings": {"got": int(reasons.get("takeover", 0)), "want": 132, "ok": reasons.get("takeover", 0) == 132},
        "missing_from_survivor_list_pct": {"got": round(100 * (ever - len(last_ids)) / ever, 1), "want": 36.1, "ok": round(100 * (ever - len(last_ids)) / ever, 1) == 36.1},
        "rows_outside_listing_window": {"got": outside, "want": 0, "ok": outside == 0},
        "earnings_known_after_decision": {"got": leak, "want": 0, "ok": leak == 0},
        "duplicate_keys": {"got": int(research.duplicated(["stock_id", "date"]).sum()), "want": 0, "ok": not research.duplicated(["stock_id", "date"]).any()},
        "blocking_gate_cells_after_quarantine": {"got": blocking_after, "want": 0, "ok": blocking_after == 0},
        "rows_plus_missing_cells_equal_listing_calendar": {"got": expected_cells, "want": truth_cells, "ok": expected_cells == truth_cells},
        "missing_cells_vs_universe_table": {"got": len(miss_df), "want": f"{in_ledger} in the gap ledger + {edge_only} at the edge of a history (first or last row): only the universe table sees those", "ok": True},
        "returns_match_simulator_max_abs_error": {"got": float(err.max()), "want": "< 1e-3 (closes are rounded to 4 decimals)", "ok": bool(err.max() < 1e-3)},
        "surviving_prices_equal_truth": {"got": int((research.merge(clean, on=["stock_id", "date"], suffixes=("", "_t")).eval("close != close_t")).sum()), "want": 0, "ok": True},
    }
    checks["surviving_prices_equal_truth"]["ok"] = checks["surviving_prices_equal_truth"]["got"] == 0
    survivors_only = research[research.stock_id.isin(last_ids)]
    say("[4 tests]    " + " | ".join(f"{k}: {'PASS' if c['ok'] else 'FAIL'}" for k, c in checks.items()))
    say(f"              survivors-only slice of the same table: {survivors_only.stock_id.nunique()} names, {len(survivors_only):,} rows ({100 * len(survivors_only) / len(research):.1f}% of the rows)")

    # ---- 5. data card ----
    card = {
        "dataset": "course_lab research table, version 1",
        "built_from": {"market": "Ground-Truth Market, seed 3 (simulated, no real prices)", "earnings": f"SYNTHETIC, seed {EARNINGS_SEED}, e5_pit_fundamentals.py",
                       "faults": f"seeded injection, seed {SEED_FAULTS}: {injected}"},
        "licence": "synthetic data generated by this repository: no third-party terms; redistribution follows the repository's own licence",
        "survivorship": f"includes delisted names: {ever} names ever listed, {len(last_ids)} on the last day, {reasons.get('distress')} distress and {reasons.get('takeover')} takeover delistings kept through their final row",
        "point_in_time": "universe dated by listed_on / delisted_on; earnings joined with ASOF JOIN on known_at (16:30 report time vs 16:00 decision time); restatements as later versions of the same quarter",
        "adjustment": "prices as traded (unadjusted); splits live in the event ledger; ret divides the previous close by the split ratio on the ex-date; no vendor adjusted close is stored",
        "cost": "$0 licence; build time on a 4 vCPU cloud container is in the run log (not stored: it varies by machine)",
        "rows": {"raw_delivery": fp["rows"], "validated": len(validated), "research_table": len(research), "gap_ledger_cells": len(gap_ledger),
                 "missing_cells_vs_universe": len(miss_df), "of_which_edge_cells_no_gap_gate_can_see": edge_only},
        "raw_fingerprint": fp,
        "dq": {"blocking_cells_before": int(report_before[report_before.severity == "block"].cells_flagged.sum()), "blocking_cells_after": blocking_after,
               "quarantine_log": qlog, "unexplained_big_moves_warn": len(big)},
        "research_table_sha256": digest,
        "hash_rule": "sha256 over the table sorted by (stock_id, date); fixed column order; NaN as a sentinel; floats at stored precision (closes 4 dp, ret 8 dp)",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "duckdb": duckdb.__version__, "pyarrow": pa.__version__},
        "limitations": [
            "Simulated market: no dividends, no halts, no holidays, no intraday data; one corporate action type (2-for-1 splits).",
            "Earnings are synthetic with a one-off price reaction; they say nothing about real fundamentals.",
            "Quarantined cells are never repaired: they stay missing (gap ledger), and ret is NULL across any gap.",
            "The V-spike gate catches bad prints that revert the next day; a bad print that persists looks like a real move and only a second source would catch it.",
            "Stale-run threshold (5 identical closes) suits liquid names; thinly traded real stocks need their own threshold.",
        ],
    }
    secs = time.time() - t0
    say(f"[done]        {secs:.0f} s")
    return {"card": card, "checks": checks, "report_before": report_before, "report_after": report_after, "research": research,
            "universe": con.sql("SELECT * FROM universe ORDER BY stock_id").df(), "work": proc_dir, "secs": secs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    tmp1 = a.workdir or tempfile.mkdtemp(prefix="e5_pit_lab_")
    r1 = build(tmp1)
    tmp2 = tempfile.mkdtemp(prefix="e5_pit_lab_again_")
    r2 = build(tmp2, verbose=False)
    same = r1["card"]["research_table_sha256"] == r2["card"]["research_table_sha256"]
    print(f"[rebuild]     second build in a fresh directory: same sha256 = {same}")
    r1["checks"]["rebuild_gives_same_hash"] = {"got": same, "want": True, "ok": bool(same)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pit_dataset_card.json"), "w") as f:
        json.dump(r1["card"], f, indent=2, default=str)
    with open(os.path.join(OUT, "pit_dataset_checks.json"), "w") as f:
        json.dump(r1["checks"], f, indent=2, default=str)
    rep = r1["report_before"].rename(columns={"cells_flagged": "cells_before"}).merge(
        r1["report_after"][["gate", "cells_flagged"]].rename(columns={"cells_flagged": "cells_after_quarantine"}), on="gate")
    rep.to_csv(os.path.join(OUT, "pit_dataset_gate_report.csv"), index=False)
    cols = ["stock_id", "date", "close", "ret", "reason", "eps_surprise", "eps_known_at"]
    r1["research"][r1["research"].eps_surprise.notna()][cols].iloc[[0, 1, 2, 500]].to_csv(os.path.join(OUT, "pit_dataset_sample.csv"), index=False, float_format="%.4f")
    u = r1["universe"].copy()
    u.to_parquet(os.path.join(OUT, "lab_universe.parquet"), index=False)
    print("\nGATE REPORT (raw delivery -> after quarantine)")
    print(rep.to_string(index=False))
    print("\nACCEPTANCE TESTS")
    for k, c in r1["checks"].items():
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {k}: got {c['got']} (want {c['want']})")
    for d_ in (tmp1, tmp2):
        if a.workdir is None or d_ != a.workdir:
            shutil.rmtree(d_, ignore_errors=True)
    if not all(c["ok"] for c in r1["checks"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
