"""E2.1 demo: ordinary-looking Python numbers and containers that mislead a quant, and the one-line fixes.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4; 64-bit CPython):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e2_1_numbers_that_lie.py

1) floats: weights that "sum to 1" may or may not equal 1, depending on which function added them up
2) NaN: not equal to itself, and max() depends on the ORDER of the list
3) ddof: np.std and pandas .std() are different formulas, so two "Sharpe" numbers
4) containers: one million prices as a list vs a NumPy array (memory is exact; timing is machine-dependent and never quoted)
5) records: a frozen dataclass
6) the three one-line fixes
"""
import math
import statistics
import sys
import time
from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pandas as pd

print("1) FLOATS")
w = [0.1] * 10
running = 0.0
for x in w:
    running += x
print("   0.1 + 0.2 == 0.3 ?          :", 0.1 + 0.2 == 0.3, "|", 0.1 + 0.2)
print("   ten 0.1 weights, summed by a loop / np.cumsum / built-in sum:", running, "/", float(np.cumsum(w)[-1]), "/", sum(w))
print("   '== 1.0' on the loop total   :", running == 1.0, "| math.isclose:", math.isclose(running, 1.0))

print("2) NaN")
nan = float("nan")
print("   nan == nan                  :", nan == nan)
print("   max([nan, 1.0]) / max([1.0, nan]):", max([nan, 1.0]), "/", max([1.0, nan]))
print("   np.mean([1, nan]) vs pd.Series([1, nan]).mean():", np.mean([1.0, nan]), "vs", pd.Series([1.0, nan]).mean())

print("3) DDOF  (12 monthly returns, annualised Sharpe = mean/std * sqrt(12), risk-free = 0)")
monthly = [0.021, -0.013, 0.034, 0.008, -0.027, 0.015, 0.011, -0.006, 0.029, 0.004, -0.018, 0.022]
sr0 = np.mean(monthly) / np.std(monthly) * math.sqrt(12)                   # numpy default ddof=0
sr1 = pd.Series(monthly).mean() / pd.Series(monthly).std() * math.sqrt(12)  # pandas default ddof=1
print(f"   np.std (ddof=0) Sharpe      : {sr0:.3f}")
print(f"   pandas .std (ddof=1) Sharpe : {sr1:.3f}   ratio = {sr0 / sr1:.4f} = sqrt(12/11) = {math.sqrt(12 / 11):.4f}")
print(f"   statistics.stdev (ddof=1) agrees with pandas: {math.isclose(statistics.stdev(monthly), pd.Series(monthly).std())}")

print("4) CONTAINERS  (one million float prices)")
n = 1_000_000
arr = np.arange(n, dtype="float64")
lst = arr.tolist()
list_bytes = sys.getsizeof(lst) + sum(sys.getsizeof(x) for x in lst)
print(f"   list of floats : {list_bytes / 1e6:.1f} MB   numpy float64 array : {arr.nbytes / 1e6:.1f} MB")
def best_of(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return min(times), result

def py_loop():
    total = 0.0
    for x in lst:
        total += x * x
    return total

t_loop, loop_total = best_of(py_loop)
t_vec, vec_total = best_of(lambda: float((arr * arr).sum()))
print("   same sum of squares   :", math.isclose(loop_total, vec_total))
print(f"   timing (machine-dependent, varies run to run, not quoted in the lesson): loop {t_loop * 1e3:.1f} ms vs array {t_vec * 1e3:.1f} ms")

print("5) RECORDS  (a frozen dataclass cannot be edited by accident)")
@dataclass(frozen=True)
class Order:
    stock_id: int
    side: str
    qty: int
    def __post_init__(self):
        if self.qty <= 0 or self.side not in ("buy", "sell"):
            raise ValueError("bad order")
o = Order(17, "buy", 100)
try:
    o.qty = 10_000
except FrozenInstanceError:
    print("   o.qty = 10_000 ->", "FrozenInstanceError")

print("6) THE THREE FIXES")
print("   floats : math.isclose(loop total, 1.0) ->", math.isclose(running, 1.0))
print("   blanks : pd.Series([1, nan]).mean(skipna=False) ->", pd.Series([1.0, nan]).mean(skipna=False))
print("   ddof   : np.std(monthly, ddof=1) agrees with pandas ->", bool(np.isclose(np.std(monthly, ddof=1), pd.Series(monthly).std())))
