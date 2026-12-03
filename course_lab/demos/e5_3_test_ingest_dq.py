"""E5.3 desk trick: the data-quality report as a test that runs on every ingest. A red test stops the file at the door.

Run the demo (Python 3.12, pandas 3.0.5, numpy 2.5.4, pandera 0.34.1, pytest 9.1.1):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with pandera==0.34.1 --with pytest==9.1.1 python course_lab/demos/e5_3_test_ingest_dq.py

Or run the tests directly, choosing which delivery to ingest:
    DQ_INGEST=clean uv run ... pytest course_lab/demos/e5_3_test_ingest_dq.py -q
    DQ_INGEST=dirty uv run ... pytest course_lab/demos/e5_3_test_ingest_dq.py -q

In a real repo the gates live in src/dq.py and the file comes from data/raw/. Here the "delivery" is the simulated 100-stock file from
course_lab/experiments/e5_dq_gates.py, either clean or with the 68 seeded fault events.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
import gtm  # noqa: E402
import e5_dq_gates as dq  # noqa: E402


@pytest.fixture(scope="module")
def delivery():
    g = gtm.generate()
    clean, calendar, ledger = dq.clean_file(g)
    df = dq.inject(clean, calendar)[0] if os.environ.get("DQ_INGEST", "clean") == "dirty" else clean
    return df, calendar, ledger


def test_no_blocking_gate_fires(delivery):                          # ◀ the whole trick: the report IS the assertion
    df, calendar, ledger = delivery
    report = dq.dq_report(df, calendar, ledger)
    blockers = report[(report.severity == "block") & (report.cells_flagged > 0)]
    assert blockers.empty, "\n" + blockers.to_string(index=False)


# Big moves that no corporate action explains but a human checked against a second source (an exceptions ledger, not a loosened threshold).
REVIEWED = {(53, "2020-08-28"), (89, "2020-10-01"), (368, "2023-07-06"), (405, "2019-03-19")}


def test_every_big_move_is_explained_or_reviewed(delivery):            # the warn-level gate, promoted to a test once the ledger exists
    df, calendar, ledger = delivery
    cells = dq.gate_big_move_not_in_ledger(df, ledger=ledger)
    todo = {(int(r.stock_id), str(r.date.date())) for r in cells.itertuples()} - REVIEWED
    assert not todo, f"{len(todo)} big move(s) no ledger entry or review explains, e.g. {sorted(todo)[:3]}"


if __name__ == "__main__":
    for which in ("clean", "dirty"):
        print(f"\n=== DQ_INGEST={which} ===")
        proc = subprocess.run([sys.executable, "-m", "pytest", __file__, "-q", "--no-header", "-p", "no:cacheprovider", "--tb=short", "-W", "ignore"],
                              env={**os.environ, "DQ_INGEST": which}, capture_output=True, text=True)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        print("\n".join(lines[-17:]))
