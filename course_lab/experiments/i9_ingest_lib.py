"""I9.1 engine: a SIMULATED vendor feed, an idempotent partition store, the naive loader everyone writes first, and four daily DQ monitors.

Imported by i9_ingest.py (the experiment) and by the demos i9_1_*.py. Not run directly. Needs numpy, pandas, pyarrow and duckdb:

    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 python ...

*** The Ground-Truth Market has no vendor. Everything here that looks like one (the daily CSV file, its columns, its re-deliveries, its faults) is a small
*** SYNTHETIC extension built from the market's own arrays: close = g.close rounded to 4 decimals, dollar_volume_musd = g.adv_musd rounded to 3.
*** Dates are the market's synthetic labels. None of this is a copy of any real vendor's format or errors.

THE IDEMPOTENT STORE (class Store) obeys five rules; each one blocks one way a re-run changes the data:
  1. one partition per trading day, written whole and REPLACED, never appended to          (a retry cannot add rows)
  2. bytes are a function of content only: rows sorted by key, explicit Arrow schema, date32 (no time-zone or unit), fixed writer options, no timestamps
  3. write to a temporary file in the same folder, then os.replace()                         (a crash leaves no half-written partition)
  4. a manifest (_manifest.json: rows, content hash, file hash, schema fingerprint) is written AFTER the data file; no manifest = not committed
  5. a day whose manifest and file hash already match the incoming content is skipped        (re-running is free); a different content REPLACES and records the old hash
THE MONITORS (function run_monitors) read the Parquet store with DuckDB and use only data up to the day they judge (a monitor must be point-in-time too).
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import shutil
import uuid

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

import i9_common as C

HEADER = "trade_date,stock_id,close,dollar_volume_musd"
SCHEMA = pa.schema([("trade_date", pa.date32()), ("stock_id", pa.int32()), ("close", pa.float64()), ("dollar_volume_musd", pa.float64())])
KEYS = ["trade_date", "stock_id"]


class SchemaError(ValueError):
    """The vendor changed the file's shape. Stop before anything is written."""


class ConflictError(ValueError):
    """Two rows with the same key and different values. The file cannot say which is right."""


class SimulatedCrash(RuntimeError):
    """Raised on purpose to kill a run half way."""


# --------------------------------------------------------------------------- the simulated vendor
def vendor_csv(g, day: int, shuffle_seed: int | None = None, extra_column: bool = False) -> bytes:
    """One vendor file: every stock listed on `day`. shuffle_seed re-orders the rows (a re-delivery rarely keeps the order)."""
    date = g.dates[day].strftime("%Y-%m-%d")
    sid, close, adv = g.sid[day], np.round(g.close[day], 4), np.round(g.adv_musd[day], 3)
    order = np.arange(len(sid)) if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(len(sid))
    head = HEADER + (",exchange_code" if extra_column else "")
    lines = [head] + [f"{date},{int(sid[i])},{close[i]:.4f},{adv[i]:.3f}" + (",XSIM" if extra_column else "") for i in order]
    return ("\n".join(lines) + "\n").encode()


def parse(raw: bytes) -> pa.Table:
    """Strict parse: the header must match exactly, every column gets an explicit type. A changed header raises SchemaError."""
    first = raw.split(b"\n", 1)[0].decode().strip()
    if first != HEADER:
        raise SchemaError(f"header changed: expected {HEADER!r}, got {first!r}")
    conv = pacsv.ConvertOptions(column_types={f.name: f.type for f in SCHEMA})
    return pacsv.read_csv(io.BytesIO(raw), convert_options=conv).cast(SCHEMA)


def normalise(tbl: pa.Table) -> pa.Table:
    """Sorted by key. Identical duplicate rows collapse to one; conflicting duplicates raise (we do not guess which price is right)."""
    df = tbl.to_pandas()
    n_unique_rows = len(df.drop_duplicates())
    if n_unique_rows != len(df.drop_duplicates(KEYS)):
        raise ConflictError("same (trade_date, stock_id) with different values")
    return pa.Table.from_pandas(df.drop_duplicates().sort_values(KEYS), schema=SCHEMA, preserve_index=False).replace_schema_metadata(None)


def write_parquet(tbl: pa.Table, path: str) -> None:
    pq.write_table(tbl, path, compression="zstd", compression_level=3, use_dictionary=False, write_statistics=True, row_group_size=1 << 20,
                   data_page_version="2.0")


def schema_fingerprint() -> str:
    return hashlib.sha256(json.dumps([(f.name, str(f.type)) for f in SCHEMA]).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- the idempotent store
class Store:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def part_dir(self, date: str) -> str:
        return os.path.join(self.root, f"date={date}")

    def manifest(self, date: str) -> dict | None:
        p = os.path.join(self.part_dir(date), "_manifest.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def cleanup_orphans(self) -> int:
        """Delete temporary files a crashed run left behind. They were never committed, so nothing depends on them."""
        n = 0
        for p in glob.glob(os.path.join(self.root, "date=*", "*.tmp")):
            os.remove(p)
            n += 1
        return n

    def ingest(self, raw: bytes, crash: str | None = None) -> dict:
        """crash = 'before_rename' simulates the process dying after the temporary file is written."""
        tbl = normalise(parse(raw))
        dates = tbl.column("trade_date").unique().to_pylist()
        if len(dates) != 1:
            raise SchemaError(f"a daily file must hold one trade date, found {len(dates)}")
        date = dates[0].isoformat()
        df = tbl.to_pandas()
        ch = C.content_hash(df.assign(trade_date=df.trade_date.astype(str)), ["stock_id"])
        d, final = self.part_dir(date), os.path.join(self.part_dir(date), "bars.parquet")
        os.makedirs(d, exist_ok=True)
        old = self.manifest(date)
        if old and old["content_hash"] == ch and os.path.exists(final) and C.sha256_file(final) == old["file_sha256"]:
            return {"date": date, "status": "skipped", "rows": old["rows"]}
        tmp = final + f".{uuid.uuid4().hex[:8]}.tmp"
        write_parquet(tbl, tmp)
        if crash == "before_rename":
            raise SimulatedCrash(f"killed while loading {date}")
        os.replace(tmp, final)                                                        # the data file appears all at once
        man = {"trade_date": date, "rows": tbl.num_rows, "content_hash": ch, "file_sha256": C.sha256_file(final),
               "schema_fingerprint": schema_fingerprint(), "superseded": ([old["content_hash"]] + old.get("superseded", [])) if old else []}
        mtmp = os.path.join(d, "_manifest.json.tmp")
        with open(mtmp, "w") as f:
            json.dump(man, f, sort_keys=True, indent=1)
            f.write("\n")
        os.replace(mtmp, os.path.join(d, "_manifest.json"))                           # committed: the manifest is written last
        return {"date": date, "status": "replaced" if old else "written", "rows": tbl.num_rows}

    def committed_dates(self) -> list[str]:
        return sorted(os.path.basename(os.path.dirname(p))[5:] for p in glob.glob(os.path.join(self.root, "date=*", "_manifest.json")))

    def tree_hashes(self) -> dict[str, str]:
        """sha256 of every committed file, keyed by relative path. Two stores with equal tree_hashes hold identical bytes."""
        out = {}
        for p in sorted(glob.glob(os.path.join(self.root, "date=*", "*"))):
            if not p.endswith(".tmp"):
                out[os.path.relpath(p, self.root)] = C.sha256_file(p)
        return out

    def glob(self) -> str:
        return os.path.join(self.root, "date=*", "bars.parquet")


def tree_digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- the naive loader (what the first draft looks like)
class NaiveStore:
    """pyarrow's write_to_dataset, one call per file. Looks right. Every run ADDS files (their names carry a random uuid), so a retry doubles the day."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def ingest(self, raw: bytes) -> None:
        pq.write_to_dataset(parse(raw), self.root, partition_cols=["trade_date"])

    def ingest_chunked(self, raw: bytes, chunks: int = 5, crash_after: int | None = None) -> None:
        """The same loader, but the day is written in `chunks` pieces (one per 100 stocks). crash_after=k dies after k pieces."""
        tbl = parse(raw)
        step = -(-tbl.num_rows // chunks)
        for i in range(chunks):
            if crash_after is not None and i == crash_after:
                raise SimulatedCrash("killed between chunks")
            pq.write_to_dataset(tbl.slice(i * step, step), self.root, partition_cols=["trade_date"])

    def day_done(self, date: str) -> bool:
        """The usual resume test: 'the folder exists, so that day is done'."""
        return os.path.isdir(os.path.join(self.root, f"trade_date={date}"))

    def glob(self) -> str:
        return os.path.join(self.root, "trade_date=*", "*.parquet")


def rows_per_day(glob_pattern: str, hive: bool) -> pd.DataFrame:
    con = duckdb.connect()
    col = "trade_date" if not hive else "trade_date"
    q = f"SELECT {col}::VARCHAR AS trade_date, count(*) AS rows, count(DISTINCT stock_id) AS n_keys FROM read_parquet('{glob_pattern}', hive_partitioning={str(hive).lower()}) GROUP BY 1 ORDER BY 1"
    return con.execute(q).df()


# --------------------------------------------------------------------------- the daily monitors
THRESHOLDS = {
    "completeness_ratio": {"ticket": (1.0, 1.0), "page": (0.995, 1.005)},        # rows today / stocks listed today: ticket if not exactly 1, page if outside the band
    "duplicate_keys": {"ticket": 1, "page": 1},                                  # any duplicate key pages: it silently zeroes returns
    "stale_run_days": {"ticket": 3, "page": 5},                                  # consecutive days with an unchanged close (calibrated in i9_ingest.py)
    "spike_sigma": {"ticket": 8.0, "page": 15.0},                                # |return| / trailing 60-day sigma (calibrated in i9_ingest.py)
}
SPIKE_WINDOW, SPIKE_MIN_OBS = 60, 30


def load_long(store_glob: str, hive: bool = False) -> pd.DataFrame:
    con = duckdb.connect()
    return con.execute(f"SELECT trade_date::VARCHAR AS trade_date, stock_id, close, dollar_volume_musd FROM read_parquet('{store_glob}', hive_partitioning={str(hive).lower()}) "
                       f"ORDER BY trade_date, stock_id").df()


def run_monitors(long_df: pd.DataFrame, expected_rows: dict[str, int], explained: set[tuple[str, int]], judge_dates: list[str]) -> pd.DataFrame:
    """Run the four monitors on `judge_dates` using only rows up to each date. Returns one row per alert:
    date, monitor, level (ticket|page), stock_id (or -1), value.  `explained` = (date, stock_id) pairs the event ledger already accounts for (splits, delistings)."""
    con = duckdb.connect()
    con.register("bars", long_df)
    alerts = []
    # 1 + 2: completeness and duplicate keys, per day
    day = con.execute("SELECT trade_date, count(*) AS rows, count(*) - count(DISTINCT stock_id) AS dup_keys FROM bars GROUP BY 1 ORDER BY 1").df()
    for r in day.itertuples():
        if r.trade_date not in judge_dates:
            continue
        ratio = r.rows / expected_rows[r.trade_date]
        lo, hi = THRESHOLDS["completeness_ratio"]["page"]
        if ratio < lo or ratio > hi:
            alerts.append((r.trade_date, "completeness", "page", -1, round(ratio, 4)))
        elif ratio != 1.0:
            alerts.append((r.trade_date, "completeness", "ticket", -1, round(ratio, 4)))
        if r.dup_keys >= THRESHOLDS["duplicate_keys"]["page"]:
            alerts.append((r.trade_date, "duplicate_keys", "page", -1, int(r.dup_keys)))
    # 3 + 4 use one row per (date, stock): the FIRST copy of a duplicated key, as a careless drop_duplicates would keep
    d = long_df.drop_duplicates(KEYS).sort_values(["stock_id", "trade_date"]).reset_index(drop=True)
    g = d.groupby("stock_id", sort=False)
    d["same"] = d.close.eq(g.close.shift(1))
    d["run"] = d.groupby("stock_id", sort=False)["same"].transform(lambda s: s.groupby((~s).cumsum()).cumsum())          # days the close has been unchanged so far
    d["ret"] = d.close / g.close.shift(1) - 1
    expl = pd.Series([(a, int(b)) in explained for a, b in zip(d.trade_date, d.stock_id)], index=d.index)
    d["ret_clean"] = d.ret.mask(expl)                                       # splits and delistings are in the ledger: they must not widen sigma
    sig = lambda col: d.groupby("stock_id", sort=False)[col].transform(lambda s: s.shift(1).rolling(SPIKE_WINDOW, min_periods=SPIKE_MIN_OBS).std())  # noqa: E731
    d["z1"] = d.ret.abs() / sig("ret_clean")
    d["ret_masked"] = d.ret_clean.mask(d.z1 >= THRESHOLDS["spike_sigma"]["ticket"])      # a flagged return must not feed sigma, or one bad print blinds the monitor for 60 days
    d["sigma"] = sig("ret_masked")
    d["z"] = d.ret.abs() / d.sigma
    j = d[d.trade_date.isin(judge_dates)]
    stale = j[j.run >= THRESHOLDS["stale_run_days"]["ticket"] - 1]                                        # run counts repeats: 3 unchanged closes = 2 repeats
    for r in stale.itertuples():
        lvl = "page" if r.run >= THRESHOLDS["stale_run_days"]["page"] - 1 else "ticket"
        alerts.append((r.trade_date, "stale_quote", lvl, int(r.stock_id), int(r.run) + 1))
    spk = j[j.z >= THRESHOLDS["spike_sigma"]["ticket"]]
    for r in spk.itertuples():
        if (r.trade_date, int(r.stock_id)) in explained:
            continue
        alerts.append((r.trade_date, "spike", "page" if r.z >= THRESHOLDS["spike_sigma"]["page"] else "ticket", int(r.stock_id), round(float(r.z), 1)))
    return pd.DataFrame(alerts, columns=["date", "monitor", "level", "stock_id", "value"]).sort_values(["date", "monitor", "stock_id"]).reset_index(drop=True)


def dedupe(alerts: pd.DataFrame, all_dates: list[str]) -> pd.DataFrame:
    """One alert per episode and level: a stale run that lasts a week pages once, not seven times. Episodes break when a day passes without an alert."""
    pos = {d: i for i, d in enumerate(all_dates)}
    keep, last = [], {}
    for r in alerts.sort_values(["monitor", "stock_id", "level", "date"]).itertuples():
        k = (r.monitor, r.stock_id, r.level)
        if k in last and pos[r.date] - last[k] == 1:
            last[k] = pos[r.date]
            continue
        last[k] = pos[r.date]
        keep.append(r.Index)
    return alerts.loc[keep].sort_values(["date", "monitor", "stock_id"]).reset_index(drop=True)


def copy_tree(src: str, dst: str) -> None:
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
