"""E5.3 demo: a pandera data contract on the price file. Lazy validation returns EVERY failure at once, as a table.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, pandera 0.34.1):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pandera==0.34.1 python course_lab/demos/e5_3_pandera_contract.py

Uses the same seeded fault injection as course_lab/experiments/e5_dq_gates.py (100 simulated stocks x 3,276 days, 68 injected fault events, seed 2610).
The contract has two layers:
  column rules   : types, price > 0, no nulls, (date, stock_id) unique, no extra columns        (pandera built-ins)
  file rules     : no gaps against a reference calendar, no stale runs, no V-shaped spikes, dates increase  (our gates, wrapped as pandera checks)
Pandera raises SchemaErrors with lazy=True; `failure_cases` is a DataFrame, so the data-quality report is just a groupby.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import gtm  # noqa: E402
import e5_dq_gates as dq  # noqa: E402

g = gtm.generate()
clean, calendar, ledger = dq.clean_file(g)
dirty, events = dq.inject(clean, calendar)


def rows_not_in(cells: pd.DataFrame):
    """A pandera check function: True for rows that are NOT in the flagged cell list."""
    def check(df: pd.DataFrame) -> pd.Series:
        if cells_fn(df).empty:
            return pd.Series(True, index=df.index)
        bad = pd.MultiIndex.from_frame(cells_fn(df)[["stock_id", "date"]])
        return pd.Series(~pd.MultiIndex.from_frame(df[["stock_id", "date"]]).isin(bad), index=df.index)
    cells_fn = cells
    return check


contract = pa.DataFrameSchema(
    columns={
        "date": pa.Column(pa.DateTime),
        "stock_id": pa.Column(int, pa.Check.ge(0)),
        "close": pa.Column(float, pa.Check.gt(0), nullable=False),      # price present and > 0
    },
    unique=["stock_id", "date"],                                          # one row per stock per day
    strict=True,                                                          # no surprise extra columns
    checks=[
        pa.Check(rows_not_in(dq.gate_stale_run), name="no_stale_run_of_5", error="5+ identical closes in a row"),
        pa.Check(rows_not_in(dq.gate_v_spike), name="no_v_spike", error="move beyond 35% undone the next day"),
        pa.Check(rows_not_in(dq.gate_order), name="dates_increase_in_file_order", error="date goes backwards in file order"),
        pa.Check(lambda df: dq.gate_calendar_reference(df, calendar).empty, name="no_gap_vs_reference_calendar",
                 error="missing days against the reference calendar"),
    ],
)

for label, df in [("CLEAN file", clean), ("DIRTY file", dirty)]:
    print(f"\n{label}: {len(df):,} rows")
    try:
        contract.validate(df, lazy=True)
        print("  contract passed: 0 failures")
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        fc = fc.assign(check=fc["check"].astype(str))
        # pandera reports a whole-file check once per column, so count each (check, row) once
        rep = (fc.drop_duplicates(["check", "index"]).groupby("check", dropna=False).size().rename("rows_failing").reset_index()
               .sort_values("rows_failing", ascending=False))
        print(f"  contract FAILED across {len(rep)} checks, {int(rep.rows_failing.sum()):,} failing rows (a missing day has no row to fail: that check reports 1):")
        print(rep.to_string(index=False))
        ex = fc[fc["check"].str.contains("greater_than|not_nullable")].head(3)
        print("  first value-level examples (row index in the file, offending value):")
        print(ex[["column", "check", "index", "failure_case"]].to_string(index=False))
