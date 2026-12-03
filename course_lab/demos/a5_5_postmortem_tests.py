"""A5.5 demo: every post-mortem ends with a new failing test. Three findings from the A5 decay-and-capacity case become three harness checks.

Run:  python3 course_lab/demos/a5_5_postmortem_tests.py     (python3, numpy + pandas; <1 s; needs a5_1/a5_3 outputs)
Plain asserts with a 10-line runner so it needs no pytest; each function is a drop-in pytest test. Clock FIXED at 2026-11-04.
The 'before' run is the harness as it stood; the 'after' run adds the fix for each finding (documented in the printout).
"""
import json
import os
from datetime import date
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a5")
TODAY = date(2026, 11, 4)
CURRENT_AUM_MUSD = 15.0                      # the A5.3 path ends here (synthetic dollars)
seg = pd.read_csv(os.path.join(OUT, "decay_segments.csv"))
memo = pd.read_csv(os.path.join(OUT, "capacity_memo.csv")).set_index("model")


def test_capacity_memo_covers_current_aum(aum=CURRENT_AUM_MUSD):                # finding 1: AUM tripled, memo never re-run
    tell = float(memo.loc["v2_refit_free", "tell_number_musd"])
    assert aum <= tell, f"AUM {aum} exceeds the tell number {tell:.2f} in the capacity memo"


def test_monitor_reports_pnl_ex_delisting(report_cols):                           # finding 2: the monitor watched a P&L that is mostly delisting-day shorts
    assert "sharpe_x" in report_cols and "delist_share" in report_cols, "monitor does not decompose out the delisting-day P&L"


def test_decay_thresholds_dated_before_data(written_on, first_monitored="2026-11-04"):   # finding 3: thresholds chosen after the drawdown
    assert written_on is not None and date.fromisoformat(written_on) <= date.fromisoformat(first_monitored), "thresholds not dated before monitoring began"


def run(tag, cases):
    print(tag)
    for name, fn, args in cases:
        try:
            fn(*args)
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")


run("BEFORE the post-mortem (harness as it stood)", [
    ("test_capacity_memo_covers_current_aum", test_capacity_memo_covers_current_aum, ()),
    ("test_monitor_reports_pnl_ex_delisting", test_monitor_reports_pnl_ex_delisting, (["sharpe", "ic"],)),
    ("test_decay_thresholds_dated_before_data", test_decay_thresholds_dated_before_data, (None,))])
run("AFTER the fixes (resize to the tell number; add the decomposition columns; commit the threshold file with a date)", [
    ("test_capacity_memo_covers_current_aum", test_capacity_memo_covers_current_aum, (2.9,)),
    ("test_monitor_reports_pnl_ex_delisting", test_monitor_reports_pnl_ex_delisting, (list(seg.columns),)),
    ("test_decay_thresholds_dated_before_data", test_decay_thresholds_dated_before_data, ("2026-11-04",))])
