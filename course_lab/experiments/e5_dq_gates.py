"""E5.3 experiment: inject faults into a clean price file, run data-quality gates, and show which gate catches which fault.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, pandera 0.34.1):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pandera==0.34.1 python course_lab/experiments/e5_dq_gates.py

The "vendor file" is GTM-derived: 100 never-delisted stocks x 3,276 days of UNADJUSTED daily closes (seed 3), long format
(date, stock_id, close), 327,600 rows, rounded to 4 decimals like a CSV from a vendor. Then a seeded RNG (2610) injects 12 families of faults,
68 fault events in total, each at a known place, so we can ask every gate: did you see it?
Dates are synthetic labels (a made-up business-day calendar with no holidays). Faults are SIMULATED, not copies of any real vendor error.

Outputs (course_lab/outputs/L1/e5/):
  dq_gates.json          headline numbers: faults injected, events caught per gate, false alarms, silent-handling traps, index-level damage
  dq_gate_matrix.csv     rows = fault family, columns = gate, cells = "caught/injected"
  dq_report.csv          the data-quality report on the dirty file (one row per gate: severity, cells flagged, first example)
  dq_index_impact.csv    equal-weight index of the 100 stocks built from the clean file, from each single-fault file, from the all-faults file (no gates) and from the cleaned file:
                         CAGR, vol, worst day, best day, Sharpe, max drawdown, and whether every statistic is a finite number
The gate functions are imported by course_lab/demos/e5_3_test_ingest_dq.py (the "DQ report as a test" desk trick).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB)
import gtm  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e5")
SEED_INJECT = 2610
STALE_RUN = 5          # a run of 5+ identical closes in a row is a stalled feed (2 in a row happens by chance at 4 decimals; 5 does not)
BIG_MOVE = 0.35        # a one-day close-to-close move beyond 35% needs an explanation
MAX_GAP_DAYS = 4       # the gap rule from lesson E2.4's check_prices
START = 252


# ---------------------------------------------------------------------------------------------------------------
# 1. the clean file
# ---------------------------------------------------------------------------------------------------------------
def clean_file(g: gtm.GTM, n_stocks: int = 100, seed: int = 7) -> tuple[pd.DataFrame, pd.DatetimeIndex, pd.DataFrame]:
    """100 stocks that never delisted (slots that never changed stock), long format, sorted by (date, stock_id)."""
    lifelong = np.where((g.sid == g.sid[0]).all(axis=0))[0]
    slots = np.sort(np.random.default_rng(seed).choice(lifelong, size=n_stocks, replace=False))
    ids = g.sid[0, slots].astype("int64")
    T = len(g.dates)
    df = pd.DataFrame({
        "date": np.repeat(g.dates.to_numpy(), n_stocks),
        "stock_id": np.tile(ids, T),
        "close": np.round(g.close[:, slots].reshape(-1), 4),
    })
    ledger = g.events[(g.events.event == "split_2for1") & g.events.stock_id.isin(ids)].copy()
    ledger["date"] = g.dates[np.minimum(ledger.day.to_numpy(), T - 1)]
    return df, g.dates, ledger[["stock_id", "date", "event"]].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# 2. fault injection (seeded, known places)
# ---------------------------------------------------------------------------------------------------------------
FAMILIES = [  # (family, number of events)
    ("gap_single_day", 12), ("gap_block_5_days", 3), ("gap_whole_market_day", 1), ("off_calendar_date", 3),
    ("null_price", 8), ("zero_or_negative_price", 3), ("stale_run_6_days", 10),
    ("duplicate_exact", 15), ("duplicate_conflicting", 5), ("files_in_wrong_order", 2),
    ("bad_print_down_99.97", 3), ("bad_print_up_x10", 3),
]


def inject(clean: pd.DataFrame, calendar: pd.DatetimeIndex, only: set[str] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Inject the faults. `only` applies just those families (the random draws are identical, so events sit in the same places)."""
    rng = np.random.default_rng(SEED_INJECT)
    T = len(calendar)
    stock_pool = list(rng.permutation(clean.stock_id.unique()))
    day_taken: list[int] = []

    def pick_day(lo=60, hi=T - 60, weekday: int | None = None) -> int:
        while True:
            k = int(rng.integers(lo, hi))
            if weekday is not None and calendar[k].weekday() != weekday:
                continue
            if all(abs(k - d) > 12 for d in day_taken):
                day_taken.append(k)
                return k

    w = clean.copy()
    drop: set[int] = set()
    extra_rows: list[pd.DataFrame] = []
    events: list[dict] = []
    d = lambda k: calendar[k]  # noqa: E731

    def cell(sid, k) -> int:
        return int(w.index[(w.stock_id == sid) & (w.date == calendar[k])][0])

    for fam, n in FAMILIES:
        apply = only is None or fam in only
        for j in range(n):
            if fam == "gap_whole_market_day":
                k = pick_day()
                if apply:
                    drop.update(w.index[w.date == d(k)].tolist())
                events.append(dict(family=fam, stocks="ALL", d0=d(k), d1=d(k + 1)))
            elif fam == "files_in_wrong_order":
                k = pick_day()
                events.append(dict(family=fam, stocks="ALL", d0=d(k), d1=d(k + 1), swap=(k, k + 1), apply=apply))
            else:
                sid = int(stock_pool.pop())
                k = pick_day(weekday=4) if fam == "off_calendar_date" else pick_day()
                if fam == "gap_single_day":
                    if apply: drop.add(cell(sid, k))
                    e = (d(k), d(k + 1))
                elif fam == "gap_block_5_days":
                    if apply: drop.update(cell(sid, k + i) for i in range(5))
                    e = (d(k), d(k + 5))
                elif fam == "off_calendar_date":
                    if apply: w.loc[cell(sid, k), "date"] = d(k) + pd.Timedelta(days=1)
                    e = (d(k), d(k) + pd.Timedelta(days=1))
                elif fam == "null_price":
                    if apply: w.loc[cell(sid, k), "close"] = np.nan
                    e = (d(k), d(k))
                elif fam == "zero_or_negative_price":
                    if apply:
                        i = cell(sid, k); w.loc[i, "close"] = 0.0 if j < 2 else -abs(w.loc[i, "close"])
                    e = (d(k), d(k))
                elif fam == "stale_run_6_days":
                    if apply:
                        base = w.loc[cell(sid, k), "close"]
                        for i in range(1, 6):
                            w.loc[cell(sid, k + i), "close"] = base
                    e = (d(k), d(k + 6))
                elif fam == "duplicate_exact":
                    if apply: extra_rows.append(w.loc[[cell(sid, k)], ["date", "stock_id", "close"]])
                    e = (d(k), d(k))
                elif fam == "duplicate_conflicting":
                    if apply:
                        r = w.loc[[cell(sid, k)], ["date", "stock_id", "close"]].copy()
                        r["close"] = np.round(r["close"] * 1.015, 4); extra_rows.append(r)
                    e = (d(k), d(k))
                elif fam == "bad_print_down_99.97":
                    if apply:
                        i = cell(sid, k); w.loc[i, "close"] = np.round(w.loc[i, "close"] * 0.0003, 4)
                    e = (d(k), d(k + 1))
                elif fam == "bad_print_up_x10":
                    if apply:
                        i = cell(sid, k); w.loc[i, "close"] = np.round(w.loc[i, "close"] * 10, 4)
                    e = (d(k), d(k + 1))
                else:  # pragma: no cover
                    raise ValueError(fam)
                events.append(dict(family=fam, stocks=[sid], d0=e[0], d1=e[1]))

    dirty = w.drop(index=sorted(drop))[["date", "stock_id", "close"]]
    # two "Tuesday's file loaded before Monday's file" swaps: whole day-blocks change places in the file
    for ev in [e for e in events if e["family"] == "files_in_wrong_order" and e.get("apply")]:
        a, b = (calendar[ev["swap"][0]], calendar[ev["swap"][1]])
        ia, ib = dirty.index[dirty.date == a], dirty.index[dirty.date == b]
        order = dirty.index.to_list()
        pa_, pb_ = order.index(ia[0]), order.index(ib[0])
        blk_a, blk_b = order[pa_:pa_ + len(ia)], order[pb_:pb_ + len(ib)]
        order[pa_:pb_ + len(ib)] = blk_b + blk_a
        dirty = dirty.loc[order]
    # re-delivered rows appended at the end of the file
    dirty = pd.concat([dirty] + extra_rows, ignore_index=True)
    return dirty, events


# ---------------------------------------------------------------------------------------------------------------
# 3. gates: each returns the (stock_id, date) cells it flags
# ---------------------------------------------------------------------------------------------------------------
def _cells(df: pd.DataFrame) -> pd.DataFrame:
    return df[["stock_id", "date"]].drop_duplicates().reset_index(drop=True)


def _sorted_unique(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["stock_id", "date"], kind="stable").drop_duplicates(["stock_id", "date"], keep="first")


def gate_gap_rule(df, **_):            # lesson E2.4's check_prices rule, per stock: a gap of more than 4 calendar days
    s = _sorted_unique(df)
    gap = s.groupby("stock_id")["date"].diff().dt.days
    return _cells(s[gap > MAX_GAP_DAYS])


def _missing_vs(df: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """For each stock, every day of `days` between its first and last row that has no row."""
    s = _sorted_unique(df)
    s = s[s.date.isin(days)]
    ids = np.sort(s.stock_id.unique())
    present = np.zeros((len(ids), len(days)), dtype=bool)
    present[pd.Index(ids).get_indexer(s.stock_id), days.get_indexer(s.date)] = True
    first = present.argmax(axis=1)
    last = len(days) - 1 - present[:, ::-1].argmax(axis=1)
    col = np.arange(len(days))[None, :]
    missing = (col >= first[:, None]) & (col <= last[:, None]) & ~present
    r, c = np.nonzero(missing)
    return pd.DataFrame({"stock_id": ids[r], "date": days[c]})


def gate_calendar_from_file(df, **_):  # completeness against the dates most stocks have in the file itself
    n = df.drop_duplicates(["stock_id", "date"]).groupby("date")["stock_id"].nunique()
    return _missing_vs(df, pd.DatetimeIndex(n[n >= 0.5 * n.max()].index))


def gate_calendar_reference(df, calendar, **_):   # completeness against an independent reference calendar
    return _missing_vs(df, calendar)


def gate_off_calendar(df, calendar, **_):
    return _cells(df[~df.date.isin(calendar)])


def gate_key_unique(df, **_):
    return _cells(df[df.duplicated(["stock_id", "date"], keep=False)])


def gate_order(df, **_):               # file order: within a stock, dates must increase
    back = df.groupby("stock_id")["date"].diff().dt.days < 0
    return _cells(df[back])


def gate_null_or_nonpositive(df, **_):
    return _cells(df[df.close.isna() | (df.close <= 0)])


def gate_stale_run(df, **_):
    s = _sorted_unique(df)
    s = s[s.close.notna() & (s.close > 0)]
    same = s.close.eq(s.groupby("stock_id")["close"].shift(1))
    run_id = (~same).groupby(s.stock_id).cumsum()
    run_len = same.groupby([s.stock_id, run_id]).transform("size")
    return _cells(s[same & (run_len >= STALE_RUN)])


def _returns(df: pd.DataFrame) -> pd.DataFrame:
    s = _sorted_unique(df)
    s = s[s.close.notna() & (s.close > 0)].copy()
    s["ret"] = s.groupby("stock_id")["close"].pct_change(fill_method=None)
    s["next_ret"] = s.groupby("stock_id")["ret"].shift(-1)
    return s


def gate_big_move(df, **_):
    s = _returns(df)
    return _cells(s[s.ret.abs() > BIG_MOVE])


def gate_big_move_not_in_ledger(df, ledger=None, **_):
    s = _returns(df)
    big = s[s.ret.abs() > BIG_MOVE]
    if ledger is not None and len(ledger):
        big = big.merge(ledger.assign(explained=True)[["stock_id", "date", "explained"]], on=["stock_id", "date"], how="left")
        big = big[big.explained.isna()]
    return _cells(big)


def gate_v_spike(df, **_):             # a big move that is almost exactly undone the next day: a bad print, not news
    s = _returns(df)
    undone = ((1 + s.ret) * (1 + s.next_ret) - 1).abs() < 0.25
    return _cells(s[(s.ret.abs() > BIG_MOVE) & undone])


GATES = [  # (id, name, severity, function)
    ("G0", "gap rule from E2.4 (> 4 calendar days)", "warn", gate_gap_rule),
    ("G1", "completeness vs dates found in the file", "block", gate_calendar_from_file),
    ("G2", "completeness vs reference calendar", "block", gate_calendar_reference),
    ("G3", "date not on the reference calendar", "block", gate_off_calendar),
    ("G4", "key (date, stock) unique", "block", gate_key_unique),
    ("G5", "dates increase in file order", "block", gate_order),
    ("G6", "price present and > 0", "block", gate_null_or_nonpositive),
    ("G7", f"stale run >= {STALE_RUN} identical closes", "block", gate_stale_run),
    ("G8", f"one-day move beyond {int(BIG_MOVE * 100)}%", "warn", gate_big_move),
    ("G9", "V-shaped spike (move undone next day)", "block", gate_v_spike),
]


def dq_report(df: pd.DataFrame, calendar: pd.DatetimeIndex, ledger: pd.DataFrame | None = None,
              acknowledged: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per gate. 'block' gates must be zero before a file may leave data/raw.
    `acknowledged` = the gap ledger: cells already known to be missing (halts, quarantined prints); completeness gates ignore them."""
    rows = []
    for gid, name, sev, fn in GATES:
        c = fn(df, calendar=calendar, ledger=ledger)
        if acknowledged is not None and gid in ("G1", "G2") and not c.empty:
            k = pd.MultiIndex.from_frame(c[["stock_id", "date"]])
            c = c[~k.isin(pd.MultiIndex.from_frame(acknowledged[["stock_id", "date"]]))]
        first = "" if c.empty else f"stock {int(c.iloc[0].stock_id)} on {pd.Timestamp(c.iloc[0].date).date()}"
        rows.append(dict(gate=gid, check=name, severity=sev, cells_flagged=len(c), first_example=first))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# 4. which gate saw which event?
# ---------------------------------------------------------------------------------------------------------------
def in_footprint(cells: pd.DataFrame, ev: dict) -> bool:
    if cells.empty:
        return False
    m = (cells.date >= ev["d0"]) & (cells.date <= ev["d1"])
    if ev["stocks"] != "ALL":
        m &= cells.stock_id.isin(ev["stocks"])
    return bool(m.any())


def detection_matrix(dirty, calendar, events, ledger):
    flagged = {gid: fn(dirty, calendar=calendar, ledger=ledger) for gid, _, _, fn in GATES}
    fam_order = [f for f, _ in FAMILIES]
    caught = {f: {gid: 0 for gid, *_ in GATES} for f in fam_order}
    total = {f: 0 for f in fam_order}
    only_one = {f: 0 for f in fam_order}
    for ev in events:
        total[ev["family"]] += 1
        hits = [gid for gid in flagged if in_footprint(flagged[gid], ev)]
        for gid in hits:
            caught[ev["family"]][gid] += 1
    # false alarms: flagged cells outside every event footprint
    false_alarms = {}
    for gid, c in flagged.items():
        if c.empty:
            false_alarms[gid] = 0
            continue
        inside = np.zeros(len(c), dtype=bool)
        for ev in events:
            m = (c.date >= ev["d0"]) & (c.date <= ev["d1"])
            if ev["stocks"] != "ALL":
                m &= c.stock_id.isin(ev["stocks"])
            inside |= m.to_numpy()
        false_alarms[gid] = int((~inside).sum())
    return flagged, caught, total, false_alarms


# ---------------------------------------------------------------------------------------------------------------
# 5. cleaning policy: quarantine, do not repair
# ---------------------------------------------------------------------------------------------------------------
def quarantine(dirty: pd.DataFrame, calendar, ledger) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Quarantine, do not repair: nothing is filled, averaged or guessed. Returns (validated rows, log, gap ledger)."""
    log = {}
    gaps_before = gate_calendar_reference(dirty, calendar=calendar)
    n0 = len(dirty)
    d = dirty.drop_duplicates(keep="first")                                   # exact re-deliveries are harmless: keep one
    log["exact_duplicate_rows_dropped"] = n0 - len(d)
    conflict = gate_key_unique(d)
    d2 = d[~pd.MultiIndex.from_frame(d[["stock_id", "date"]]).isin(pd.MultiIndex.from_frame(conflict))]
    log["conflicting_rows_quarantined"] = len(d) - len(d2)
    srt = d2.sort_values(["date", "stock_id"], kind="stable")
    log["file_was_out_of_order"] = bool(not d2.reset_index(drop=True).equals(srt.reset_index(drop=True)))
    d3 = srt[srt.date.isin(calendar)]                                        # a date that is not a trading day is not data
    log["off_calendar_rows_quarantined"] = len(srt) - len(d3)
    bad = pd.concat([gate_null_or_nonpositive(d3), gate_v_spike(d3), gate_stale_run(d3)]).drop_duplicates()
    d4 = d3[~pd.MultiIndex.from_frame(d3[["stock_id", "date"]]).isin(pd.MultiIndex.from_frame(bad))]
    log["bad_value_rows_quarantined"] = len(d3) - len(d4)
    d4 = d4.reset_index(drop=True)
    # the gap ledger: every cell that is now known to be missing, whatever the reason
    gaps_after = gate_calendar_reference(d4, calendar=calendar)
    log["gap_ledger_cells"] = len(gaps_after)
    return d4, log, gaps_after


def ew_index_stats(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:  # noqa: E501
    """Equal-weight index of the 100 stocks from a long price file the careless way: pivot_table, reindex, pct_change, mean."""
    wide = df.pivot_table(index="date", columns="stock_id", values="close").reindex(calendar)    # NOTE: aggfunc defaults to the MEAN
    ret = wide.pct_change(fill_method=None)
    x = ret.mean(axis=1, skipna=True).fillna(0.0).to_numpy()[START:]
    with np.errstate(all="ignore"):
        s = gtm.stats(x)
    s["worst_day_pct"] = round(float(x.min() * 100), 2)
    s["best_day_pct"] = round(float(x.max() * 100), 2)
    return s


# ---------------------------------------------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    g = gtm.generate()
    clean, calendar, ledger = clean_file(g)
    dirty, events = inject(clean, calendar)
    n_ev = {f: sum(1 for e in events if e["family"] == f) for f, _ in FAMILIES}
    print(f"clean file: {len(clean):,} rows, {clean.stock_id.nunique()} stocks, {len(calendar):,} days | splits in the ledger for these stocks: {len(ledger)}")
    print(f"dirty file: {len(dirty):,} rows | fault events injected: {len(events)}")
    print("faults:", n_ev)

    # --- what Python says about the dirty file: nothing ---
    silent = {}
    try:
        dirty.pivot(index="date", columns="stock_id", values="close")
        silent["pivot_raises"] = False
    except ValueError as e:
        silent["pivot_raises"] = True
        silent["pivot_error"] = str(e)[:60]
    pt = dirty.pivot_table(index="date", columns="stock_id", values="close")          # looks harmless: aggfunc defaults to the MEAN
    conflicting = [e for e in events if e["family"] == "duplicate_conflicting"]
    averaged = 0
    gaps_pct = []
    for e in conflicting:
        rows = dirty[(dirty.stock_id == e["stocks"][0]) & (dirty.date == e["d0"])].close.to_list()   # [original, re-published value]
        val = float(pt.loc[e["d0"], e["stocks"][0]])
        averaged += int(abs(val - np.mean(rows)) < 1e-6 and val not in rows)
        gaps_pct.append(abs(rows[1] / rows[0] - 1) * 100)
    silent["conflicting_duplicate_pairs"] = len(conflicting)
    silent["pivot_table_cells_silently_averaged"] = averaged
    silent["conflicting_pair_max_gap_pct"] = round(max(gaps_pct), 2)

    # --- the report on the dirty file ---
    report = dq_report(dirty, calendar, ledger)
    print("\nDQ REPORT on the dirty file")
    print(report.to_string(index=False))

    flagged, caught, total, false_alarms = detection_matrix(dirty, calendar, events, ledger)
    gate_ids = [gid for gid, *_ in GATES]
    matrix = pd.DataFrame({gid: {f: f"{caught[f][gid]}/{total[f]}" for f, _ in FAMILIES} for gid in gate_ids})
    matrix.index.name = "fault_family"
    print("\nEVENTS CAUGHT / INJECTED, by gate")
    print(matrix.to_string())
    any_caught = {f: sum(1 for ev in events if ev["family"] == f and any(in_footprint(flagged[gid], ev) for gid in gate_ids)) for f, _ in FAMILIES}
    print("caught by at least one gate:", {f: f"{any_caught[f]}/{total[f]}" for f, _ in FAMILIES})
    print("false alarms (flagged cells outside every fault):", false_alarms)
    big_not_ledger = gate_big_move_not_in_ledger(dirty, ledger=ledger)
    inside_not_ledger = sum(1 for _, r in big_not_ledger.iterrows() if any(in_footprint(pd.DataFrame([r]), ev) for ev in events))
    print(f"G8 big moves: {len(flagged['G8'])} cells flagged, {false_alarms['G8']} outside every fault (real splits in the ledger: {len(ledger)}); "
          f"after removing ledger-explained splits: {len(big_not_ledger)} cells flagged, {len(big_not_ledger) - inside_not_ledger} outside every fault")

    # --- quarantine, re-run gates ---
    cleaned, log, gap_ledger = quarantine(dirty, calendar, ledger)
    print("\nQUARANTINE LOG", log)
    report2 = dq_report(cleaned, calendar, ledger, acknowledged=gap_ledger)
    print("DQ REPORT after quarantine")
    print(report2.to_string(index=False))
    m = cleaned.merge(clean, on=["stock_id", "date"], how="left", suffixes=("", "_clean"))
    exact = bool((m.close == m.close_clean).all())
    print(f"cleaned file: {len(cleaned):,} rows; every surviving row equals the clean file exactly: {exact}; rows missing vs clean: {len(clean) - len(cleaned)}")

    # --- damage to a simple index, one fault family at a time ---
    cols = ["cagr_pct", "vol_pct", "worst_day_pct", "best_day_pct", "sharpe", "max_dd_pct"]
    rows = {"clean file": ew_index_stats(clean, calendar)}
    for fam, _ in FAMILIES:
        one, _ev = inject(clean, calendar, only={fam})
        rows[fam] = ew_index_stats(one, calendar)
    rows["all faults, no gates"] = ew_index_stats(dirty, calendar)
    rows["cleaned file"] = ew_index_stats(cleaned, calendar)
    imp = pd.DataFrame(rows).T
    imp["finite"] = np.isfinite(imp[cols].astype(float)).all(axis=1)
    print("\nEQUAL-WEIGHT INDEX OF THE 100 STOCKS, one fault family at a time (years 1-12; pivot_table -> pct_change -> mean)")
    print(imp[cols + ["finite"]].to_string())

    # --- save ---
    os.makedirs(OUT, exist_ok=True)
    matrix.to_csv(os.path.join(OUT, "dq_gate_matrix.csv"))
    report.to_csv(os.path.join(OUT, "dq_report.csv"), index=False)
    imp[cols + ["finite"]].to_csv(os.path.join(OUT, "dq_index_impact.csv"), float_format="%.4g")
    out = {
        "file": {"clean_rows": len(clean), "stocks": int(clean.stock_id.nunique()), "days": len(calendar), "dirty_rows": len(dirty),
                 "fault_events": len(events), "events_by_family": n_ev, "real_splits_in_ledger": len(ledger)},
        "thresholds": {"stale_run": STALE_RUN, "big_move": BIG_MOVE, "max_gap_days_e2_4": MAX_GAP_DAYS},
        "caught_by_gate": {f: {gid: caught[f][gid] for gid in gate_ids} for f, _ in FAMILIES},
        "caught_by_any_gate": any_caught,
        "false_alarms_by_gate": false_alarms,
        "big_move_flags": {"cells": len(flagged["G8"]), "outside_every_fault": false_alarms["G8"], "ledger_splits": len(ledger),
                           "cells_after_removing_ledger_splits": len(big_not_ledger), "outside_every_fault_after_ledger": len(big_not_ledger) - inside_not_ledger},
        "silent_traps": silent,
        "quarantine_log": log,
        "report_after_quarantine": report2.to_dict(orient="records"),
        "cleaned": {"rows": len(cleaned), "rows_missing_vs_clean": len(clean) - len(cleaned), "surviving_rows_equal_clean": exact},
        "index_impact": {k: {c: (None if not np.isfinite(float(v[c])) else float(v[c])) for c in cols} | {"finite": bool(v["finite"])} for k, v in imp.iterrows()},
    }
    with open(os.path.join(OUT, "dq_gates.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\ndone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
