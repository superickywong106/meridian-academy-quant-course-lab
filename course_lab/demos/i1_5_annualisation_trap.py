"""I1.5 demo: annualisation inferred from the index, and the pandas 3 unit trap that broke our first version of the function.

Run (pandas 3.0.5, about 2 s):
    python3 course_lab/demos/i1_5_annualisation_trap.py

The first version of factory.infer_periods_per_year divided the index's integer values by 86,400e9 (nanoseconds per day). pandas 3
parses dates to microseconds (research/quant/R1 section 3.1 item 3), so every gap came out 1000x too small and a WEEKLY index was classed as
daily. A one-line test for weekly and monthly data caught it. Below: the broken and the fixed rule side by side.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factory import ContractError, GTMData, FactoryConfig, infer_periods_per_year, panel_from_gtm  # noqa: E402

weekly = pd.date_range("2020-01-03", periods=60, freq="W-FRI")
print("index unit:", weekly.dtype, "| first gap as integer:", int(np.diff(weekly.asi8)[0]))
broken = float(np.median(np.diff(weekly.asi8)) / 86_400e9)       # assumes nanoseconds
fixed = float(np.median(np.diff(weekly.values) / np.timedelta64(1, "D")))
print(f"median gap, nanosecond rule: {broken:.9f} days -> 'daily'   | timedelta rule: {fixed:.1f} days -> weekly")
for label, idx in (("daily", pd.bdate_range("2020-01-01", periods=300)), ("weekly", weekly), ("monthly", pd.date_range("2020-01-31", periods=24, freq="ME"))):
    print(f"{label:<8} inferred periods per year: {infer_periods_per_year(idx)}")
panel = GTMData().load(FactoryConfig(cost_mult=1.0))
print("Ground-Truth Market calendar:", infer_periods_per_year(panel.dates), "(declared", panel.periods_per_year, ")")
try:
    panel_from_gtm(panel.g, declared_periods_per_year=365)
except ContractError as e:
    print("REFUSED:", e)
