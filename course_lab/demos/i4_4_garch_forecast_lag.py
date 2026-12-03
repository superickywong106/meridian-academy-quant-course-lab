"""I4.4 demo: a GARCH forecast of volatility, and why it arrives after the loss.

Run (needs numpy, pandas, arch; Python 3.12, about 10 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with arch python course_lab/demos/i4_4_garch_forecast_lag.py

Fits GARCH(1,1) with Student-t errors to the Ground-Truth Market's daily market factor (Y01-Y12, in percent), then prints the one-day-ahead volatility forecast
made at the close BEFORE each of the first days of the synthetic crash, next to what the market then did. A short-variance seller who sets today's strike from
this forecast sells the crash day at the old price. (The fit uses the whole sample, so it is an in-sample best case for the forecaster.)
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import i4_common as C  # noqa: E402
import i4_volatility as V  # noqa: E402
from arch import arch_model  # noqa: E402
from factory import FactoryConfig  # noqa: E402
from factory.data import GTMData  # noqa: E402

g = GTMData().load(FactoryConfig(cost_mult=1.0)).g
x = 100 * g.mkt[C.START:]
res = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
p = res.params
print(f"GARCH(1,1)-t on {len(x)} days: alpha {p['alpha[1]']:.3f}  beta {p['beta[1]']:.3f}  persistence {p['alpha[1]'] + p['beta[1]']:.3f}  t df {p['nu']:.1f}")
sig = res.conditional_volatility
ewma = 100 * V.ewma_vol(g.mkt)[C.START:]
c0 = C.CRASH_START - C.START
print(f"\n{'day of crash':>12s} {'GARCH forecast %':>17s} {'EWMA forecast %':>16s} {'actual |move| %':>16s}   (forecast for day k is known at the close of day k-1)")
for k in (-5, 0, 1, 2, 5, 10, 20):
    t = c0 + k
    print(f"{k:12d} {sig[t]:17.2f} {ewma[t - 1]:16.2f} {abs(x[t]):16.2f}")
