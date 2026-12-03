"""E2.4 demo: plausible PnL bugs that never raise an exception, and the cheap checks that catch them.

Run (Python 3.12; needs the course_lab folder next to it for the Ground-Truth Market):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with hypothesis python course_lab/demos/e2_4_silent_bug.py
Run it a second time with --with pandas==2.2.3 to watch bug 2 change with the pandas version.
Reference run: Python 3.12.3, pandas 3.0.5, numpy 2.5.4, hypothesis 6.170.5 (and pandas 2.2.3 for the second run).

Part 0  the function from lesson E2.3 (it SUMS daily returns) and the four-line law that catches it
Part A  assertions at the door   shapes, calendars, NaNs: five checks that stop bad data reaching the maths
Part B  four more silent bugs    each is plausible, runs without a warning, and moves a headline number
Part C  four laws                Hypothesis finds the shortest input it can that breaks each law (or finds none)
Part D  the mirror test          a test that copies the implementation passes on the buggy code
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import find, given, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "toolkit")]
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies  # noqa: E402

print(f"pandas {pd.__version__} | numpy {np.__version__} | python {sys.version.split()[0]}")

# ---------------------------------------------------------------------------
# Strategy Zero's daily returns (Y01-Y12) from the Ground-Truth Market
# ---------------------------------------------------------------------------
g = gtm.generate()
surv = g.survivors_mask() & (g.age >= 1)
w = strategies.breakout(g, 20, 10, surv)
as_built = gtm.pnl_from_weights(g, w, "same_bar")["gross"][252:]      # Sharpe 2.47 in the outputs
t_plus_1 = gtm.pnl_from_weights(g, w, "t+1_open")["gross"][252:]      # Sharpe 0.60 in the outputs

# ===========================================================================
# PART 0: the function from lesson E2.3
# ===========================================================================
returns_750 = np.random.default_rng(2026).normal(0.0004, 0.01, 750)           # the same 750 synthetic days as e2_3_run_manifest.py


def total_return(daily_returns):                                                # lesson E2.3: looks right, runs, is green in every commit
    return float(np.sum(daily_returns))


print("\nPART 0: the function from lesson E2.3")
print(f"  total return of 750 daily returns: sum {total_return(returns_750):+.2%} | compounded {qk.wealth_index(returns_750)[-1] - 1:+.2%}")


@settings(max_examples=2000, database=None, derandomize=True)
@given(st.lists(st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6)), min_size=1, max_size=3),
       st.lists(st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6)), min_size=1, max_size=3))
def law_glue_two_periods(a, b):                                                 # (1 + R_ab) must equal (1 + R_a)(1 + R_b)
    whole = total_return(a + b)
    assert math.isclose(1 + whole, (1 + total_return(a)) * (1 + total_return(b)), rel_tol=1e-9)


try:
    law_glue_two_periods()
    print("  law passed (unexpected)")
except AssertionError as exc:
    note = " ".join(" ".join(getattr(exc, "__notes__", [])).split())
    print(f"  Hypothesis, well under a second: {note}")
print("  the same law on the compounding version (quantkit.wealth_index): ", end="")


@settings(max_examples=2000, database=None, derandomize=True)
@given(st.lists(st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6)), min_size=1, max_size=3),
       st.lists(st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6)), min_size=1, max_size=3))
def law_glue_two_periods_fixed(a, b):
    assert math.isclose(qk.wealth_index(a + b)[-1], qk.wealth_index(a)[-1] * qk.wealth_index(b)[-1], rel_tol=1e-9)


law_glue_two_periods_fixed()
print("passes 2,000 examples")

# ===========================================================================
# PART A: assertions at the door
# ===========================================================================
def check_prices(px: pd.DataFrame, max_gap_days: int = 4, max_abs_return: float = 1.0) -> list[str]:
    """Return a list of problems. Empty list = safe to compute returns."""
    problems = []
    if not (px.index.is_monotonic_increasing and px.index.is_unique):
        problems.append(f"calendar: index not strictly increasing ({int((px.index.to_series().diff() <= pd.Timedelta(0)).sum())} places)")
    gaps = px.index.to_series().diff().dt.days
    if (gaps > max_gap_days).any():
        problems.append(f"calendar: {int((gaps > max_gap_days).sum())} gap(s) longer than {max_gap_days} days, first at {gaps[gaps > max_gap_days].index[0].date()}")
    if not px.columns.is_unique:
        problems.append("shape: duplicate column names")
    n_nan = int(px.isna().sum().sum())
    if n_nan:
        problems.append(f"nan: {n_nan} missing price(s) in {int(px.isna().any().sum())} column(s)")
    if (px <= 0).any().any():
        problems.append(f"values: {int((px <= 0).sum().sum())} non-positive price(s)")
    jumps = px.pct_change(fill_method=None).abs()
    if (jumps > max_abs_return).any().any():
        problems.append(f"values: {int((jumps > max_abs_return).sum().sum())} one-day move(s) beyond {max_abs_return:.0%}")
    return problems


full = pd.DataFrame(g.adjusted_index(), index=g.dates, columns=[f"s{i:03d}" for i in range(g.close.shape[1])])
never_replaced = (g.sid == g.sid[0]).all(axis=0)               # slots whose stock never delisted: one continuous price history each
panel = full.loc[:, never_replaced]
print("\nPART A: assertions at the door")
print(f"  all {full.shape[1]} slots ({full.shape[0]:,} days): problems = {check_prices(full)}   <- false alarm: a delisted stock's slot restarts at $1 for its replacement")
print(f"  {panel.shape[1]} slots that never change stock: problems = {check_prices(panel)}")
dirty = panel.copy()
dirty.iloc[500, 7] = np.nan                       # one missing price
dirty.iloc[900, 12] = 0.0                         # one zero price
dirty = dirty.drop(dirty.index[1500:1503])        # three missing days: a holiday the vendor skipped, or a bad merge
dirty = pd.concat([dirty.iloc[:2000], dirty.iloc[2001:2002], dirty.iloc[2000:2001], dirty.iloc[2002:]])   # two days swapped
for p in check_prices(dirty):
    print("  FAIL", p)

# ===========================================================================
# PART B: five silent bugs
# ===========================================================================
def sharpe_v1(r):                                  # copied from a crypto-bot tutorial: crypto trades 365 days a year
    r = np.asarray(r)
    return r.mean() / r.std(ddof=1) * math.sqrt(365)


def returns_v1(prices: pd.Series) -> pd.Series:    # the tidy-looking version
    return prices.pct_change().fillna(0)


def maxdd_v1(r):                                   # peak starts at the first day's wealth, not at your starting $1
    wealth = np.cumprod(1 + np.asarray(r))
    return (wealth / np.maximum.accumulate(wealth) - 1).min()


def sharpe_v2(r):                                  # no guard for a series with no variation
    r = np.asarray(r)
    sd = r.std(ddof=1)
    return r.mean() / sd * math.sqrt(252) if sd > 0 else float("nan")


print("\nPART B: four more silent bugs (none raises an exception)")
print(f"  1. annualisation   Strategy Zero Sharpe: correct sqrt(252) = {qk.sharpe(as_built):.2f} | copied sqrt(365) = {sharpe_v1(as_built):.2f}"
      f"   (ratio sqrt(365/252) = {math.sqrt(365 / 252):.4f})")
px = pd.Series([100.0, 101.0, float("nan"), 103.0], index=pd.bdate_range("2024-03-04", periods=4))
total_v1 = (1 + returns_v1(px)).prod() - 1
print(f"  2. a hole in prices    true move 100 -> 103 = +3.00% | returns_v1 compounds to {total_v1:+.2%}   (pandas {pd.__version__})")
print(f"  3. drawdown peak       series [-10%, 0, 0]: honest max drawdown = {qk.max_drawdown([-0.1, 0, 0]):.1%} | maxdd_v1 = {maxdd_v1([-0.1, 0, 0]):.1%}"
      f"   (Strategy Zero: {qk.max_drawdown(as_built):.1%} vs {maxdd_v1(as_built):.1%}, no difference)")
cash = [0.0002] * 252                              # a cash sleeve earning exactly 2 bp a day
print(f"  4. constant returns    cash sleeve Sharpe: sharpe_v2 = {sharpe_v2(cash):.3g} | quantkit = {qk.sharpe(cash)}")

# ===========================================================================
# PART C: five laws. Hypothesis hunts for the shortest input that breaks each one.
# ===========================================================================
S = settings(max_examples=2000, database=None, derandomize=True)
ret = st.floats(-0.2, 0.2, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 6))
price = st.floats(1.0, 1000.0)
prices_with_holes = st.tuples(price, st.lists(st.one_of(price, st.just(float("nan"))), min_size=1, max_size=5)).map(lambda t: [t[0], *t[1]])


def shortest(label, strategy, broken):
    try:
        print(f"  {label:<54} -> {find(strategy, broken, settings=S)}")
    except NoSuchExample:
        print(f"  {label:<54} -> no counterexample in 2,000 tries")


def gap_deletes_a_move(p):                         # law: compounded returns must equal last price / first price
    s = pd.Series(p)
    last = s.dropna().iloc[-1]
    return not math.isclose((1 + returns_v1(s)).prod(), last / p[0], rel_tol=1e-9)


print("\nPART C: four laws, shortest counterexample found by Hypothesis")
shortest("law 1  returns compound to last/first price", prices_with_holes, gap_deletes_a_move)
shortest("law 2  a falling series is under water by its loss", st.lists(st.floats(-0.2, 0).map(lambda v: round(v, 6)), min_size=1, max_size=3),
         lambda r: not math.isclose(maxdd_v1(r), np.cumprod(1 + np.array(r)).min() - 1, abs_tol=1e-12))
shortest("law 3  constant returns have no Sharpe", st.tuples(st.integers(2, 6), ret).map(lambda t: [t[1]] * t[0]),
         lambda r: math.isfinite(sharpe_v2(r)))
shortest("law 4  Sharpe ignores leverage (365 bug)", st.tuples(st.lists(ret, min_size=2, max_size=6), st.floats(0.1, 4.9)),
         lambda t: max(t[0]) != min(t[0]) and not math.isclose(sharpe_v1([t[1] * x for x in t[0]]), sharpe_v1(t[0]), rel_tol=1e-6))

# ===========================================================================
# PART D: the mirror test
# ===========================================================================
def mirror_test(prices: pd.Series) -> bool:        # sketch of a typical AI-written test: it re-states the implementation
    return returns_v1(prices).equals(prices.pct_change().fillna(0))


print("\nPART D: the mirror test")
print(f"  mirror test on the buggy function passes: {mirror_test(px)}")
print(f"  law 1 on the buggy function passes:       {not gap_deletes_a_move([100.0, 101.0, float('nan'), 103.0])}")
