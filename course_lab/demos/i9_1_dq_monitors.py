"""I9.1 demo: four daily data-quality monitors with alert thresholds calibrated on CLEAN history, then three faults injected into a 200-day store.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4, duckdb 2.0.0, pyarrow 26.0.0; about 15 s):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 --with pyarrow==26.0.0 \
        python course_lab/demos/i9_1_dq_monitors.py

*** SIMULATED vendor feed and faults (see i9_ingest_lib.py). P&L errors are for the I3.6 lab candidate marked simply (weights held on day t = weights decided at t-1, times that
*** day's close-to-close return), so read them as the right size, not the same bits as the simulator's P&L. Hypothetical backtest on simulated data. Not investment advice.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit"), str(LAB / "experiments")]
import pandas as pd  # noqa: E402
import gtm  # noqa: E402
import i9_ingest_lib as L  # noqa: E402
import i9_ingest as X  # noqa: E402

pd.set_option("display.width", 220, "display.max_colwidth", 70)
g = gtm.generate()
print("THRESHOLDS (named constants; each one has a calibration row below)")
for k, v in L.THRESHOLDS.items():
    print(f"  {k:<20} {v}")
cal = X.calibration(g)
print(f"\nCALIBRATION on clean history, Y01-Y12, 500 slots (ledger-explained splits and delistings removed; {cal.attrs['unexplained_big_moves']} genuine >40% moves remain)")
print(cal.to_string(index=False))
_, held = X.lab_book(g)
tmp = tempfile.mkdtemp(prefix="i9_1m_")
try:
    faults, alerts, meta = X.part_d(g, tmp, held)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nCLEAN STORE, {meta['monitor_days']} judged days: {meta['alerts_on_clean_store']} alerts ({meta['clean_alert_levels']}). Alerts cluster: this stretch is busier than the 12-year average.")
print("\nFAULTS injected (each as its own edit of the clean table, so each P&L error is isolated)")
print(faults.drop(columns=["idempotent_store", "context"]).to_string(index=False))
print(f"  idempotent store, the retry: {faults.idempotent_store.iloc[0]}")
print(f"\nALERTS on the faulty store, one per episode and level (pages: {meta['pages_on_faulty_store_deduped']}, tickets: {meta['tickets_on_faulty_store_deduped']}); the last ten days:")
print(alerts[alerts.date >= "2015-11-10"].to_string(index=False))
print(f"\nspike z-values for the +10 sigma print: {meta['spike10_alert_values']} ({meta['spike10_alert_levels']}); for the x10 print: {meta['x10_alert_values']} ({meta['x10_alert_levels']})")
print(f"second leg of the V costs: +10 sigma print {meta['s10_leg2_error_bps']} bps, x10 print {meta['x10_leg2_error_bps']} bps")
print(f"duplicate day: the error is exactly half of that day's P&L = {meta['dup_error_is_half_of_the_days_pnl']}; the worst day in the window made {meta['worst_day_pnl_bps_in_window']} bps, so a retry on that day costs {meta['worst_case_dup_error_bps']} bps")
