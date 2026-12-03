"""I9.2 demo: ArcticDB versions and snapshots on a local LMDB folder, checked against the DuckDB 'as of system time' answer for the same data.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 2.0.0, pyarrow 26.0.0, arcticdb 6.7.0, pytz; about 25 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 \
        --with arcticdb==6.7.0 --with pytz python course_lab/demos/i9_2_arcticdb_versions.py

WHAT WE FOUND WHEN WE INSTALLED IT (2026-10-26, uv): `--with arcticdb` next to pandas 3.0.5 resolves to 6.7.0, not the newest. The newest release on PyPI that R1 lists (6.28.1) declares
`pandas<3` (uv said so: "arcticdb==6.28.1 depends on pandas<3 and you require pandas==3.0.5"). And the package imports `pytz` without declaring it, so `--with pytz` is needed.
LICENCE: ArcticDB is BSL 1.1, not open source. Its README and LICENSE text disagree about production use (R1 section 3): get written confirmation from Man Group before production.
This demo is a non-production local test. If ArcticDB is not an option for you, the DuckDB/Parquet snapshot table in i9_2_asof_and_bitemporal.py does the same job.

*** The facts are the SYNTHETIC earnings world of lesson E5.5 (seed 2). Version timestamps in ArcticDB are wall-clock write times, so this demo prints version NUMBERS and snapshot NAMES only.
"""
import sys
import tempfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import arcticdb  # noqa: E402
import pandas as pd  # noqa: E402
import gtm  # noqa: E402
import e5_pit_fundamentals as E  # noqa: E402
import i9_pit_db as P  # noqa: E402

print(f"arcticdb {arcticdb.__version__} | pandas {pd.__version__}")
g = gtm.generate()
facts = P.build_facts(g, E.make_earnings(g, P.CANON_SEED))
snaps = {"S1": pd.Timestamp(g.dates[P.SNAPSHOT_DAYS["S1"]]) + pd.Timedelta(hours=16), "S2": pd.Timestamp(g.dates[P.SNAPSHOT_DAYS["S2"]]) + pd.Timedelta(hours=16),
         "S3": pd.Timestamp(g.dates[P.SNAPSHOT_DAYS["S3"]]) + pd.Timedelta(hours=16)}
store = tempfile.mkdtemp(prefix="i9_2_arctic_")
ac = arcticdb.Arctic("lmdb://" + store)
lib = ac.get_library("fundamentals", create_if_missing=True)
frame = lambda df: df.set_index("system_time")[["stock_id", "valid_time", "eps_surprise", "version"]]  # noqa: E731  (the index is the system time)

raw_dtype = None
prev = None
for name, ts in snaps.items():
    chunk = facts[(facts.system_time <= ts) & ((facts.system_time > prev) if prev is not None else True)]
    if prev is None:
        lib.write("eps_facts", frame(chunk))
    else:
        lib.append("eps_facts", frame(chunk))
    lib.snapshot(name)                                        # a named, immutable view of every symbol as it is right now
    prev = ts
    raw_dtype = lib.read("eps_facts").data.index.dtype
    print(f"  wrote up to {name}: +{len(chunk):,} rows | versions of eps_facts: {len(lib.list_versions('eps_facts'))} | snapshots: {sorted(lib.list_snapshots())}")

print(f"\nunits at the boundary: ArcticDB hands back {raw_dtype} for the index; the frame we wrote was {facts.system_time.dtype}")
print("READ BACK by snapshot name, and compare with DuckDB's 'system_time <= T' answer for the same data (content hash of the rows):")
for name, ts in snaps.items():
    raw = lib.read("eps_facts", as_of=name).data.reset_index()
    got = raw[list(facts.columns)].astype({"valid_time": "datetime64[us]", "system_time": "datetime64[us]"})       # ArcticDB returns datetime64[ns]; pandas 3 builds [us]: cast before you hash
    want = P.snapshot(facts, ts)
    mine = P.snapshot(got, pd.Timestamp("2100-01-01"))
    print(f"  {name}: ArcticDB rows {len(got):,} hash {mine['content_hash']} | DuckDB/pandas rows {want['rows']:,} hash {want['content_hash']} | equal = {mine['content_hash'] == want['content_hash']}")
v0 = lib.read("eps_facts", as_of=0).data
print(f"\nread by version number: as_of=0 holds {len(v0):,} rows (the S1 write); the latest holds {len(lib.read('eps_facts').data):,}")
print("rule: append only, never overwrite or prune a symbol your published results cite; a snapshot name goes in the run manifest next to the data hash.")
