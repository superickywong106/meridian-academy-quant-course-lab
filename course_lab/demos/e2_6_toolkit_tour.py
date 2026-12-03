"""E2.6 demo: your own toolkit reproduces Strategy Zero's Lie Ledger, and one return stream has many honest Sharpes.

Run (Python 3.12):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with pytest --with hypothesis python course_lab/demos/e2_6_toolkit_tour.py

Part 1  rebuild the four Lie Ledger lines + the market from the Ground-Truth Market and score them with quantkit.tear_sheet,
        then compare with course_lab/outputs/L1/strategy_zero.json
Part 2  the same 3,024 daily returns scored at different sampling frequencies (honest annualisation is a choice you must state)
Part 3  fast vs slow: vectorised longest-underwater against the obviously-correct loop (1,000,000 returns)
Part 4  the test suite itself
Timings are from one machine ("cloud container, 4 vCPU") and vary by machine.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies  # noqa: E402

print(f"machine: cloud container, {os.cpu_count()} vCPU | 1-min load average {os.getloadavg()[0]:.2f} (timings vary by machine and by load)")
START = 252                                               # Y00 is the warm-up year; scoring covers Y01-Y12 (3,024 days)

# ---------------------------------------------------------------------------
print("PART 1: the Lie Ledger, scored by quantkit (start=252) and checked against strategy_zero.json")
t0 = time.perf_counter()
g = gtm.generate()
pit = (g.sid >= 0) & (g.age >= 1)
surv = g.survivors_mask() & (g.age >= 1)
w_surv, w_pit = strategies.breakout(g, 20, 10, surv), strategies.breakout(g, 20, 10, pit)
C = gtm.pnl_from_weights(g, w_pit, "t+1_open")
stages = {
    "A_as_built_by_AI": gtm.pnl_from_weights(g, w_surv, "same_bar")["gross"],
    "B_fix_lookahead_T+1": gtm.pnl_from_weights(g, w_surv, "t+1_open")["gross"],
    "C_fix_survivorship_PIT": C["gross"],
    "D_add_costs": C["net"],
    "baseline_market_buy_hold": g.mkt,
}
published = json.loads((LAB / "outputs" / "L1" / "strategy_zero.json").read_text())["stages"]
print(f"  regenerated the market and four strategies in {time.perf_counter() - t0:.1f} s")
print(f"  {'stage':<26}{'Sharpe':>7}{'CAGR':>8}{'vol':>7}{'maxDD':>8}{'underwater':>12}{'$1 ->':>9}   matches JSON")
for name, ret in stages.items():
    ts = qk.tear_sheet(ret, start=START)
    print(f"  {name:<26}{ts['sharpe']:>7.2f}{ts['cagr_pct']:>7.1f}%{ts['vol_pct']:>6.1f}%{ts['max_dd_pct']:>7.1f}%{ts['longest_underwater_days']:>10} d"
          f"{ts['final_wealth']:>9.3f}   {ts == published[name]}")

# ---------------------------------------------------------------------------
print("\nPART 2: one return stream (Strategy Zero as built, 3,024 days), many Sharpes")
x = stages["A_as_built_by_AI"][START:]
wealth = qk.wealth_index(x)


def block_returns(k):                                      # compound k-day blocks: 5 = weekly, 21 = monthly, 252 = yearly
    ends = wealth[k - 1::k]
    return np.diff(np.concatenate(([1.0], ends))) / np.concatenate(([1.0], ends[:-1]))


rows = [
    ("daily returns, sqrt(252)  [the course]", qk.sharpe(x), qk.max_drawdown(x)),
    ("daily returns, sqrt(365)  [copied from crypto]", qk.sharpe(x, 365), qk.max_drawdown(x)),
    ("daily returns, NumPy std() with ddof=0", float(x.mean() / x.std() * math.sqrt(252)), qk.max_drawdown(x)),
    ("weekly blocks (5 days), sqrt(52)", qk.sharpe(block_returns(5), 52), qk.max_drawdown(block_returns(5))),
    ("monthly blocks (21 days), sqrt(12)", qk.sharpe(block_returns(21), 12), qk.max_drawdown(block_returns(21))),
    ("yearly blocks (252 days), sqrt(1), n=12", qk.sharpe(block_returns(252), 1), qk.max_drawdown(block_returns(252))),
]
for label, s, dd in rows:
    print(f"  {label:<48} Sharpe {s:>5.2f}   max drawdown {dd:>7.1%}")
xb = stages["B_fix_lookahead_T+1"][START:]
print(f"  'CAGR' as mean * 252:  as built {x.mean() * 252:.1%} vs true {qk.cagr(x):.1%} | T+1 version {xb.mean() * 252:.1%} vs true {qk.cagr(xb):.1%}   (the shortcut errs in both directions)")

# ---------------------------------------------------------------------------
print("\nPART 3: fast vs slow longest-underwater on 1,000,000 random daily returns")
rng = np.random.default_rng(7)
big = rng.normal(0.0003, 0.01, 1_000_000)


def slow(r):
    wealth_, peak, run, best = 1.0, 1.0, 0, 0
    for v in r:
        wealth_ *= 1.0 + v
        peak = max(peak, wealth_)
        run = run + 1 if wealth_ < peak else 0
        best = max(best, run)
    return best


t0 = time.perf_counter()
a = slow(big.tolist())
t_slow = time.perf_counter() - t0
t0 = time.perf_counter()
b = qk.longest_underwater_days(big)
t_fast = time.perf_counter() - t0
print(f"  loop {t_slow * 1000:,.0f} ms -> {a:,} days | quantkit {t_fast * 1000:,.1f} ms -> {b:,} days | same answer: {a == b} | speed-up {t_slow / t_fast:,.0f}x")

# ---------------------------------------------------------------------------
print("\nPART 4: the test suite (python -m pytest course_lab/toolkit -q)")
t0 = time.perf_counter()
out = subprocess.run([sys.executable, "-m", "pytest", str(LAB / "toolkit"), "-q", "-p", "no:cacheprovider"],
                     capture_output=True, text=True, cwd=LAB.parent, timeout=900)
print("  " + out.stdout.strip().splitlines()[-1], f"(wall {time.perf_counter() - t0:.1f} s, {os.cpu_count()} vCPU)")
