"""I9.1 experiment: idempotent ingestion, a half-failed run that resumes, and daily DQ monitors with calibrated alert thresholds.

Run (about 1 minute; deterministic; writes only to course_lab/outputs/L2/i9/ and a scratch folder it deletes):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 \
        --with pyarrow==26.0.0 python course_lab/experiments/i9_ingest.py

*** The vendor, its files and its faults are a SYNTHETIC extension built in i9_ingest_lib.py from the Ground-Truth Market (seed 3). Dates are synthetic labels.
*** P&L errors are measured on the I3.6 lab candidate (lab_mom_21d_neutral_tradable), marked simply: weights held on day t are the weights decided at the
*** close of t-1, times that day's close-to-close return. The real simulator marks overnight and intraday separately; this is the right size, not the same bits.

Parts and outputs (course_lab/outputs/L2/i9/):
  A  idempotence   ingest_idempotence.json   20 days (days 1000-1019): run twice, re-run into a fresh store, re-delivery in a different row order,
                                             a late correction, and the naive write_to_dataset loader run twice (rows, files, and the careless-return error)
  B  resume        ingest_resume.json        the 13th day is killed mid-load: naive 'folder exists = done' resume vs the atomic store
  C  calibration   ingest_calibration.csv    how often the stale-quote and spike monitors fire on CLEAN history (Y01-Y12, 500 slots), by threshold
  D  faults        ingest_faults.csv         a duplicate day, a 6-day stale run and a x10 print injected into a 140-day store: which monitor fires, at what level,
                   ingest_alerts.csv         and the lab book's P&L error if nobody was watching
  E  boundaries    ingest_boundaries.json    a vendor header change is refused; timestamp unit and pandas metadata change Parquet bytes
  ingest_summary.json collects the headline numbers used in the lesson script.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402
import i9_ingest_lib as L  # noqa: E402
import gtm  # noqa: E402

warnings.filterwarnings("ignore")
DAYS = list(range(1000, 1020))                 # the 20-day window for parts A and B
CRASH_DAY_INDEX = 12                           # the 13th file
MON_START, MON_END = 820, 1020                 # the 200-day store for part D (the monitors judge the last 140 days; the first 60 are history for sigma)
D_DUP, D_STALE, D_S10, D_X10, STALE_LEN = 1007, 1009, 1016, 1018, 6


def lab_book(g):
    """Lab candidate weights W (T x slots), the weights HELD on each day, and the per-stock lookup the faults need."""
    from factory import FactoryConfig, GTMData
    from i3_lab_ship import make_strategy, pipeline_weights
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    W = pipeline_weights(make_strategy(21, True, True), panel, cfg)
    held = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
    held = np.where(g.sid == np.vstack([g.sid[:1], g.sid[:-1]]), held, 0.0)         # a slot that changed stock holds nothing in the new stock
    return W, held


def ledger_cells(g, lo: int, hi: int) -> set:
    ev = g.events[g.events.event.isin(["split_2for1", "delist_distress", "delist_takeover"]) & g.events.day.between(lo, hi - 1)]
    return {(g.dates[int(r.day)].strftime("%Y-%m-%d"), int(r.stock_id)) for r in ev.itertuples()}


def tree_of(store: L.Store) -> dict:
    return store.tree_hashes()


def part_a(g, tmp: str) -> dict:
    raws = {d: L.vendor_csv(g, d) for d in DAYS}
    out: dict = {"days": len(DAYS), "rows_per_day": int(len(g.sid[0]))}
    sa = L.Store(os.path.join(tmp, "A"))
    first = [sa.ingest(raws[d])["status"] for d in DAYS]
    tree1 = tree_of(sa)
    second = [sa.ingest(raws[d])["status"] for d in DAYS]
    tree2 = tree_of(sa)
    out |= {"run1_statuses": {s: first.count(s) for s in set(first)}, "run2_statuses": {s: second.count(s) for s in set(second)},
            "same_store_rerun_identical_bytes": tree1 == tree2, "files_in_store": len(tree1), "tree_digest": L.tree_digest(tree1)}
    sb = L.Store(os.path.join(tmp, "B"))
    for d in DAYS:
        sb.ingest(raws[d])
    out["fresh_store_identical_bytes"] = tree_of(sb) == tree1
    sc = L.Store(os.path.join(tmp, "C"))
    for d in DAYS:
        sc.ingest(L.vendor_csv(g, d, shuffle_seed=d))                       # same day, rows in another order: the source bytes differ
    out["redelivery_shuffled_source_bytes_differ"] = any(L.vendor_csv(g, d, shuffle_seed=d) != raws[d] for d in DAYS)
    out["redelivery_shuffled_identical_store_bytes"] = tree_of(sc) == tree1
    # an unsorted writer: same content, different bytes
    t_sorted = L.normalise(L.parse(raws[DAYS[0]]))
    t_shuf = L.parse(L.vendor_csv(g, DAYS[0], shuffle_seed=1))
    for nm, t in (("sorted", t_sorted), ("unsorted", t_shuf)):
        L.write_parquet(t, os.path.join(tmp, f"w_{nm}.parquet"))
    out["unsorted_writer_same_content_different_bytes"] = C.sha256_file(os.path.join(tmp, "w_sorted.parquet")) != C.sha256_file(os.path.join(tmp, "w_unsorted.parquet"))
    # a late correction for day 1009: one close restated by +1.5%
    fixed = g.close.copy()
    fixed[1009, 7] *= 1.015
    class _G:  # a thin view so vendor_csv can read the corrected close
        dates, sid, adv_musd, close = g.dates, g.sid, g.adv_musd, fixed
    sd = L.Store(os.path.join(tmp, "D"))
    L.copy_tree(sa.root, sd.root)
    res = sd.ingest(L.vendor_csv(_G, 1009))
    t3 = tree_of(sd)
    changed = [k for k in t3 if t3[k] != tree1.get(k)]
    man = sd.manifest(g.dates[1009].strftime("%Y-%m-%d"))
    out["late_correction"] = {"status": res["status"], "partitions_changed": len({os.path.dirname(k) for k in changed}), "superseded_hashes_kept": len(man["superseded"])}
    # the naive loader, run twice
    nv = L.NaiveStore(os.path.join(tmp, "N"))
    for d in DAYS:
        nv.ingest(raws[d])
    n1 = L.rows_per_day(nv.glob(), hive=True)
    for d in DAYS:
        nv.ingest(raws[d])
    n2 = L.rows_per_day(nv.glob(), hive=True)
    out["naive"] = {"rows_after_run1": int(n1.rows.sum()), "rows_after_run2": int(n2.rows.sum()), "files_after_run2": len(list(__import__("glob").glob(nv.glob()))),
                    "distinct_keys_after_run2": int(n2.n_keys.sum()), "rows_per_day_after_run2": sorted(set(n2.rows.tolist()))}
    return out


def part_b(g, tmp: str, tree_clean: dict) -> dict:
    raws = {d: L.vendor_csv(g, d) for d in DAYS}
    exp = len(g.sid[0])
    out: dict = {"crash_day_index": CRASH_DAY_INDEX + 1, "days": len(DAYS), "expected_rows_total": exp * len(DAYS)}
    # naive: chunked writer, 'folder exists' resume
    nv = L.NaiveStore(os.path.join(tmp, "NB"))
    crashed_at = None
    for i, d in enumerate(DAYS):
        date = g.dates[d].strftime("%Y-%m-%d")
        try:
            nv.ingest_chunked(raws[d], crash_after=3 if i == CRASH_DAY_INDEX else None)
        except L.SimulatedCrash:
            crashed_at = date
            break
    for d in DAYS:                                                                 # the resume: skip every day whose folder exists
        date = g.dates[d].strftime("%Y-%m-%d")
        if not nv.day_done(date):
            nv.ingest_chunked(raws[d])
    rd = L.rows_per_day(nv.glob(), hive=True)
    short = rd[rd.rows != exp]
    out["naive"] = {"crashed_on": crashed_at, "rows_loaded": int(rd.rows.sum()), "rows_missing": int(exp * len(DAYS) - rd.rows.sum()),
                    "short_days": short.trade_date.tolist(), "rows_on_short_day": short.rows.tolist(), "error_raised": False}
    # atomic store
    st = L.Store(os.path.join(tmp, "AB"))
    done_before = 0
    for i, d in enumerate(DAYS):
        try:
            st.ingest(raws[d], crash="before_rename" if i == CRASH_DAY_INDEX else None)
            done_before += 1
        except L.SimulatedCrash:
            break
    orphans = len(list(__import__("glob").glob(os.path.join(st.root, "date=*", "*.tmp"))))
    committed_after_crash = len(st.committed_dates())
    cleaned = st.cleanup_orphans()
    statuses = [st.ingest(raws[d])["status"] for d in DAYS]                      # the resume is just 'run the whole job again'
    out["atomic"] = {"committed_before_crash": committed_after_crash, "orphan_tmp_files": orphans, "orphans_cleaned": cleaned,
                     "resume_statuses": {s: statuses.count(s) for s in sorted(set(statuses))},
                     "final_identical_to_uninterrupted_run": st.tree_hashes() == tree_clean, "rows_loaded": int(L.rows_per_day(st.glob(), hive=False).rows.sum())}
    return out


def calibration(g) -> pd.DataFrame:
    """Alert rates on CLEAN history for the two threshold monitors. Same arithmetic as run_monitors, vectorised on the (days x slots) grid."""
    T, N = g.close.shape
    same_stock = np.vstack([np.zeros((1, N), bool), g.sid[1:] == g.sid[:-1]])
    close = g.close
    ret = np.full((T, N), np.nan)
    ret[1:] = np.where(same_stock[1:], close[1:] / close[:-1] - 1, np.nan)
    explained = np.zeros((T, N), bool)
    for r in g.events[g.events.event.isin(["split_2for1", "delist_distress", "delist_takeover"])].itertuples():
        slot = np.flatnonzero(g.sid[int(r.day)] == r.stock_id)
        explained[int(r.day), slot] = True
    ret_clean = np.where(explained, np.nan, ret)
    roll = lambda a: pd.DataFrame(a).shift(1).rolling(L.SPIKE_WINDOW, min_periods=L.SPIKE_MIN_OBS).std().to_numpy()  # noqa: E731
    z1 = np.abs(ret) / roll(ret_clean)
    ret_masked = np.where(z1 >= L.THRESHOLDS["spike_sigma"]["ticket"], np.nan, ret_clean)       # flagged returns do not feed sigma
    z = np.abs(ret) / roll(ret_masked)
    z = np.where(explained, np.nan, z)
    ev = slice(C.START, T)
    years = (T - C.START) / 252
    rows = []
    for k in (4, 5, 6, 8, 10, 12, 15, 20):
        n = int(np.nansum(z[ev] >= k))
        rows.append({"monitor": "spike", "threshold": k, "unit": "sigma", "alerts_clean_history": n, "per_year": round(n / years, 1), "per_trading_day": round(n / (T - C.START), 3)})
    # stale runs: identical closes at 4 decimals, same stock
    c4 = np.round(close, 4)
    same = np.vstack([np.zeros((1, N), bool), (c4[1:] == c4[:-1]) & same_stock[1:]])
    run = np.zeros((T, N), int)
    for t in range(1, T):
        run[t] = np.where(same[t], run[t - 1] + 1, 0)
    for k in (2, 3, 4, 5, 6):
        n = int(((run[ev] == k - 1)).sum())                                      # count each run once, on the day it first reaches k identical closes
        rows.append({"monitor": "stale_quote", "threshold": k, "unit": "identical closes in a row", "alerts_clean_history": n, "per_year": round(n / years, 1),
                     "per_trading_day": round(n / (T - C.START), 3)})
    df = pd.DataFrame(rows)
    df.attrs["unexplained_big_moves"] = int(((np.abs(ret) > 0.4) & ~explained)[ev].sum())
    df.attrs["explained_cells"] = int(explained[ev].sum())
    return df


def naive_return_matrix(long_df: pd.DataFrame) -> pd.DataFrame:
    """The careless pipeline: per-stock pct_change on the stacked table, then pivot_table (its default aggregation is the mean)."""
    d = long_df.sort_values(["stock_id", "trade_date"]).copy()
    d["ret"] = d.groupby("stock_id").close.pct_change(fill_method=None)
    return d.pivot_table(index="trade_date", columns="stock_id", values="ret")


def part_d(g, tmp: str, held: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    days = list(range(MON_START, MON_END))
    dates = [g.dates[d].strftime("%Y-%m-%d") for d in days]
    dd = lambda d: g.dates[d].strftime("%Y-%m-%d")  # noqa: E731
    held_stock = {d: dict(zip(g.sid[d].tolist(), held[d].tolist())) for d in days}        # stock_id -> weight held during day d

    def biggest(d, exclude=()):                                                          # a fault on a name you do not hold costs you nothing
        w = {s_: v for s_, v in held_stock[d].items() if s_ not in exclude}
        return max(w, key=lambda s_: abs(w[s_]))
    x_stale = biggest(D_STALE)
    y10 = biggest(D_S10, exclude=(x_stale,))
    yx = biggest(D_X10, exclude=(x_stale, y10))

    def trailing_sigma(stock, day):                                                       # the same 60-day sigma the monitor uses, from the clean market arrays
        slot = int(np.flatnonzero(g.sid[day] == stock)[0])
        r_ = g.close[day - 60:day, slot] / g.close[day - 61:day - 1, slot] - 1
        return float(np.nanstd(r_, ddof=1))
    sig10 = trailing_sigma(y10, D_S10)
    expected = {dt: int((g.sid[d] >= 0).sum()) for d, dt in zip(days, dates)}
    explained = ledger_cells(g, MON_START, MON_END)
    # the clean table, loaded through the idempotent store
    st = L.Store(os.path.join(tmp, "MS"))
    for d in days:
        st.ingest(L.vendor_csv(g, d))
    retry = st.ingest(L.vendor_csv(g, D_DUP))                                              # the retry: the day is already there
    long_clean = L.load_long(st.glob(), hive=False)
    # three faults, each as an edit of the clean table (so each P&L error is isolated)
    def with_dup(df):
        return pd.concat([df, df[df.trade_date == dd(D_DUP)]], ignore_index=True)

    def with_stale(df):
        df = df.copy()
        frozen = df[(df.stock_id == x_stale) & (df.trade_date == dd(D_STALE - 1))].close.iloc[0]
        df.loc[(df.stock_id == x_stale) & df.trade_date.isin([dd(D_STALE + k) for k in range(STALE_LEN)]), "close"] = frozen
        return df

    def with_print(stock, day, factor):
        def f(df):
            df = df.copy()
            df.loc[(df.stock_id == stock) & (df.trade_date == dd(day)), "close"] *= factor
            return df
        return f
    with_s10, with_x10 = with_print(y10, D_S10, 1 + 10 * sig10), with_print(yx, D_X10, 10.0)
    long_bad = with_x10(with_s10(with_stale(with_dup(long_clean))))
    judge = dates[60:]
    clean_alerts = L.run_monitors(long_clean, expected, explained, judge)
    bad_alerts = L.run_monitors(long_bad, expected, explained, judge)
    bad_dedup = L.dedupe(bad_alerts, judge)

    def book_pnl(long_df):                                                                  # the lab book marked on returns computed the careless way
        rm = naive_return_matrix(long_df).fillna(0.0)
        out = {}
        for d, dt in zip(days[1:], dates[1:]):
            w = {s_: v for s_, v in held_stock[d].items() if v != 0.0}
            out[dt] = float(sum(v * rm.at[dt, s_] for s_, v in w.items() if s_ in rm.columns))
        return pd.Series(out)
    p_true = book_pnl(long_clean)
    e_dup = (book_pnl(with_dup(long_clean)) - p_true) * 1e4
    e_stale = (book_pnl(with_stale(long_clean)) - p_true) * 1e4
    e_s10 = (book_pnl(with_s10(long_clean)) - p_true) * 1e4
    e_x10 = (book_pnl(with_x10(long_clean)) - p_true) * 1e4
    frozen_days = [dd(D_STALE + k) for k in range(STALE_LEN)]
    cum_stale = e_stale.cumsum()
    w_x, w_10, w_x10 = held_stock[D_STALE][x_stale], held_stock[D_S10][y10], held_stock[D_X10][yx]

    def first(mon, sid, lvl=None):
        a_ = bad_alerts[(bad_alerts.monitor == mon) & (bad_alerts.stock_id == sid) & ((bad_alerts.level == lvl) if lvl else True)]
        return a_.date.min()
    dup_alerts = bad_alerts[bad_alerts.date == dd(D_DUP)]
    s10 = bad_alerts[(bad_alerts.monitor == "spike") & (bad_alerts.stock_id == y10)]
    sx = bad_alerts[(bad_alerts.monitor == "spike") & (bad_alerts.stock_id == yx)]
    faults = [
        {"fault": "duplicate day (a retry re-loaded one day)", "day": dd(D_DUP), "monitors_fired": "completeness+duplicate_keys", "first_ticket": dd(D_DUP),
         "first_page": dd(D_DUP), "idempotent_store": "retry skipped" if retry["status"] == "skipped" else "NOT SKIPPED",
         "pnl_error_bps": round(float(e_dup[dd(D_DUP)]), 2), "context_bps": round(float(p_true[dd(D_DUP)] * 1e4), 2), "context": "the book's own P&L that day, bps"},
        {"fault": f"stale quotes ({STALE_LEN} days frozen on a held name)", "day": dd(D_STALE), "monitors_fired": "stale_quote", "first_ticket": first("stale_quote", x_stale, "ticket"),
         "first_page": first("stale_quote", x_stale, "page"), "idempotent_store": "unchanged: bad data, not a pipeline fault",
         "pnl_error_bps": round(float(cum_stale.loc[frozen_days].abs().max()), 2), "context_bps": round(float(abs(w_x)) * 1e4, 0), "context": "largest cumulative mark error; weight held in bps of NAV"},
        {"fault": f"+10 sigma bad print on a held name (+{100 * 10 * sig10:.0f}%), then normal", "day": dd(D_S10), "monitors_fired": "spike", "first_ticket": s10.date.min(),
         "first_page": "none: ticket level", "idempotent_store": "unchanged: bad data, not a pipeline fault",
         "pnl_error_bps": round(float(e_s10[dd(D_S10)]), 1), "context_bps": round(float(abs(w_10)) * 1e4, 0), "context": "one-day P&L error; weight held in bps of NAV"},
        {"fault": "x10 bad print on a held name, then normal", "day": dd(D_X10), "monitors_fired": "spike", "first_ticket": sx.date.min(),
         "first_page": sx[sx.level == "page"].date.min(), "idempotent_store": "unchanged: bad data, not a pipeline fault",
         "pnl_error_bps": round(float(e_x10[dd(D_X10)]), 1), "context_bps": round(float(abs(w_x10)) * 1e4, 0), "context": "one-day P&L error; weight held in bps of NAV"},
    ]
    meta = {"stale_stock": int(x_stale), "stale_weight": round(w_x, 4), "spike10_stock": int(y10), "spike10_weight": round(w_10, 4), "spike10_sigma_pct": round(100 * sig10, 2),
            "spike10_alert_values": [float(v) for v in s10.value.tolist()], "spike10_alert_levels": s10.level.tolist(), "spike10_alert_dates": s10.date.tolist(),
            "x10_stock": int(yx), "x10_alert_values": [float(v) for v in sx.value.tolist()], "x10_alert_levels": sx.level.tolist(), "x10_alert_dates": sx.date.tolist(),
            "x10_leg2_error_bps": round(float(e_x10[dd(D_X10 + 1)]), 1), "s10_leg2_error_bps": round(float(e_s10[dd(D_S10 + 1)]), 1),
            "alerts_on_clean_store": int(len(clean_alerts)), "alerts_on_faulty_store": int(len(bad_alerts)), "pages_on_faulty_store_deduped": int((bad_dedup.level == "page").sum()),
            "tickets_on_faulty_store_deduped": int((bad_dedup.level == "ticket").sum()), "alerts_on_clean_store_pages": int((clean_alerts.level == "page").sum()),
            "retry_skipped_by_idempotent_store": retry["status"] == "skipped", "monitor_days": len(judge),
            "dup_error_is_half_of_the_days_pnl": bool(abs(e_dup[dd(D_DUP)] + 0.5 * p_true[dd(D_DUP)] * 1e4) < 1e-6),
            "worst_day_pnl_bps_in_window": round(float(p_true.abs().max() * 1e4), 1), "worst_case_dup_error_bps": round(float(p_true.abs().max() * 0.5 * 1e4), 1),
            "stale_catchup_error_bps_day7": round(float(e_stale[dd(D_STALE + STALE_LEN)]), 2),
            "stale_final_cum_error_bps": round(float(cum_stale.iloc[-1]), 2), "clean_alert_levels": clean_alerts.level.value_counts().to_dict()}
    return pd.DataFrame(faults), bad_dedup, meta


def part_e(g, tmp: str) -> dict:
    out = {}
    try:
        L.Store(os.path.join(tmp, "E")).ingest(L.vendor_csv(g, 1000, extra_column=True))
        out["extra_column"] = "NOT REFUSED"
    except L.SchemaError as e:
        out["extra_column"] = f"refused: {e}"
    ns = pa.table({"t": pa.array(np.array(["2012-01-02"], dtype="datetime64[ns]"), type=pa.timestamp("ns")), "x": [1.0]})
    us = pa.table({"t": pa.array(np.array(["2012-01-02"], dtype="datetime64[us]"), type=pa.timestamp("us")), "x": [1.0]})
    for nm, t in (("ns", ns), ("us", us)):
        pq.write_table(t, os.path.join(tmp, f"ts_{nm}.parquet"), compression="zstd")
    out["same_instant_ns_vs_us_bytes_differ"] = C.sha256_file(os.path.join(tmp, "ts_ns.parquet")) != C.sha256_file(os.path.join(tmp, "ts_us.parquet"))
    out["pandas_to_datetime_default_unit"] = str(pd.to_datetime(["2012-01-02"]).dtype)
    base = L.parse(L.vendor_csv(g, 1000))
    via_pandas = pa.Table.from_pandas(base.to_pandas(), preserve_index=False)
    pq.write_table(base, os.path.join(tmp, "arrow.parquet"), compression="zstd")
    pq.write_table(via_pandas, os.path.join(tmp, "pandas.parquet"), compression="zstd")
    out["from_pandas_adds_metadata_bytes_differ"] = C.sha256_file(os.path.join(tmp, "arrow.parquet")) != C.sha256_file(os.path.join(tmp, "pandas.parquet"))
    out["pandas_metadata_keys"] = sorted(k.decode() for k in (via_pandas.schema.metadata or {}))
    out["parquet_created_by"] = pq.read_metadata(os.path.join(tmp, "arrow.parquet")).created_by
    return out


def main():
    g = gtm.generate()
    tmp = tempfile.mkdtemp(prefix="i9_ingest_")
    try:
        a = part_a(g, tmp)
        tree_clean = L.Store(os.path.join(tmp, "A")).tree_hashes()
        b = part_b(g, tmp, tree_clean)
        cal = calibration(g)
        W, held = lab_book(g)
        faults, alerts, meta = part_d(g, tmp, held)
        e = part_e(g, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C.save_json("ingest_idempotence", a)
    C.save_json("ingest_resume", b)
    C.save_csv("ingest_calibration", cal)
    C.save_csv("ingest_faults", faults)
    C.save_csv("ingest_alerts", alerts)                # faulty store, one alert per episode and level
    C.save_json("ingest_boundaries", e)
    C.save_json("ingest_summary", {"versions": C.versions(), "thresholds": L.THRESHOLDS, "calibration_unexplained_big_moves": cal.attrs["unexplained_big_moves"],
                                   "calibration_ledger_explained_cells": cal.attrs["explained_cells"], "faults_meta": meta})
    print("A idempotence:", a)
    print("B resume:", b)
    print(cal.to_string(index=False))
    print("unexplained |move| > 40% on clean history:", cal.attrs["unexplained_big_moves"], "| ledger-explained cells:", cal.attrs["explained_cells"])
    print(faults.to_string(index=False))
    print(alerts.to_string(index=False))
    print("D meta:", meta)
    print("E boundaries:", e)


if __name__ == "__main__":
    main()
