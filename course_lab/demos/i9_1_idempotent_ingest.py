"""I9.1 demo: run the same nightly load twice. The loader everyone writes first doubles the day; the idempotent store does not move a byte.
Then kill a run half way and resume it.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 2.0.0, pyarrow 26.0.0; about 10 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 \
        python course_lab/demos/i9_1_idempotent_ingest.py

*** The vendor is SIMULATED (course_lab/experiments/i9_ingest_lib.py builds one CSV per day from the Ground-Truth Market, seed 3). Dates are synthetic labels.
The engine is i9_ingest_lib.py; the experiment i9_ingest.py (same folder level up, experiments/) runs the same steps and saves the numbers in outputs/L2/i9/.
"""
import os
import sys
import tempfile
import shutil
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import gtm  # noqa: E402
import i9_ingest_lib as L  # noqa: E402
import i9_ingest as X  # noqa: E402

g = gtm.generate()
print(f"duckdb {duckdb.__version__} | pandas {pd.__version__} | pyarrow {pa.__version__} | {len(X.DAYS)} trading days, {len(g.sid[0])} stocks each (simulated vendor, synthetic dates)")
tmp = tempfile.mkdtemp(prefix="i9_1_")
try:
    a = X.part_a(g, tmp)
    print("\nPART 1  the loader everyone writes first: pyarrow write_to_dataset, run twice")
    n = a["naive"]
    print(f"  run 1: {n['rows_after_run1']:,} rows | run 2: {n['rows_after_run2']:,} rows in {n['files_after_run2']} files | rows per day after run 2: {n['rows_per_day_after_run2'][0]:,} (expected {a['rows_per_day']})")
    print(f"  distinct (day, stock) keys per day after run 2: still {a['rows_per_day']} -> every key twice. No error was raised.")
    print("\nPART 2  the idempotent store, run twice")
    print(f"  run 1 statuses {a['run1_statuses']} | run 2 statuses {a['run2_statuses']}")
    print(f"  {a['files_in_store']} files, tree digest {a['tree_digest']} before and after run 2: identical bytes = {a['same_store_rerun_identical_bytes']}")
    print(f"  a fresh store, same inputs: identical bytes = {a['fresh_store_identical_bytes']}")
    print(f"  vendor re-delivers every day with the rows in another order: source bytes differ = {a['redelivery_shuffled_source_bytes_differ']}, store bytes identical = {a['redelivery_shuffled_identical_store_bytes']}")
    print(f"  the same content written WITHOUT sorting by key: file bytes differ = {a['unsorted_writer_same_content_different_bytes']}")
    lc = a["late_correction"]
    print("\nPART 3  a late correction: day 10's file is re-sent with one close restated by +1.5%")
    print(f"  status {lc['status']} | partitions whose bytes changed: {lc['partitions_changed']} of {a['days']} | superseded content hashes kept in the manifest: {lc['superseded_hashes_kept']}")
    b = X.part_b(g, tmp, L.Store(os.path.join(tmp, "A")).tree_hashes())
    nb, ab = b["naive"], b["atomic"]
    print(f"\nPART 4  kill the run on file {b['crash_day_index']} of {b['days']}")
    print(f"  naive loader (chunked writes, resume = 'skip a day whose folder exists'): crashed on {nb['crashed_on']} | rows loaded {nb['rows_loaded']:,} of {b['expected_rows_total']:,} | "
          f"short day(s) {nb['short_days']} with {nb['rows_on_short_day']} rows | error raised: {nb['error_raised']}")
    print(f"  atomic store: committed before the crash {ab['committed_before_crash']} | orphan temporary files {ab['orphan_tmp_files']} (cleaned: {ab['orphans_cleaned']}) | resume = run the whole job again: {ab['resume_statuses']}")
    print(f"  final store identical to the uninterrupted run: {ab['final_identical_to_uninterrupted_run']} | rows loaded {ab['rows_loaded']:,}")
    e = X.part_e(g, tmp)
    print("\nPART 5  boundaries")
    print(f"  vendor adds a column -> {e['extra_column']}")
    print(f"  the same instant as timestamp[ns] vs timestamp[us]: Parquet bytes differ = {e['same_instant_ns_vs_us_bytes_differ']} | pandas 3 pd.to_datetime default unit: {e['pandas_to_datetime_default_unit']}")
    print(f"  Arrow table built via pandas carries metadata {e['pandas_metadata_keys']}: bytes differ from the plain Arrow table = {e['from_pandas_adds_metadata_bytes_differ']} | writer: {e['parquet_created_by']}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
