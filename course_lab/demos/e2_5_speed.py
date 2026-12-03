"""E2.5 demo: the same 20-day breakout signal five ways, profiled, checked, and timed.

Run (Python 3.12; about two minutes, mostly the pure-Python loop at a 250-day window and the parameter sweeps):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with polars --with duckdb --with pyarrow python course_lab/demos/e2_5_speed.py

Task: on the Ground-Truth Market's 3,276 days x 500 stocks price panel, flag every stock-day whose price is at or above
its highest price of the previous W days (the Strategy Zero signal, without the warm-up mask).
Every method must return the IDENTICAL boolean panel before its time counts. (pyarrow is optional: without it the
pandas-reads-Parquet row in Part 5 is skipped.)

Timings are from one machine ("cloud container, 4 vCPU"; see the header line the script prints). Timings vary by machine,
by Python/library version and by what else is running: read the ratios and the shapes, not the milliseconds.
Best of N runs (N printed) with time.perf_counter() and garbage collection off; the first call of each method is a warm-up and is not counted.
"""
from __future__ import annotations

import cProfile
import gc
import io
import os
import pstats
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies  # noqa: E402

print(f"machine: cloud container, {os.cpu_count()} vCPU | python {sys.version.split()[0]} | pandas {pd.__version__} | numpy {np.__version__} "
      f"| polars {pl.__version__} | duckdb {duckdb.__version__} | 1-min load average {os.getloadavg()[0]:.2f}")


def best_of(fn, repeats):
    fn()                                                    # warm-up
    best, out = float("inf"), None
    for _ in range(repeats):
        gc.collect()
        gc.disable()                                        # like timeit: keep garbage collection out of the measurement
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
        gc.enable()
    return best, out


g = gtm.generate()
px = g.adjusted_index()                                     # total-return index per slot: 3,276 x 500 floats
T, N = px.shape
W = 20
print(f"panel: {T:,} days x {N} stocks = {T * N:,} prices, {px.nbytes / 1e6:.1f} MB as float64\n")


# ---------------------------------------------------------------------------
# Five implementations of the same signal
# ---------------------------------------------------------------------------
def breakout_loop(px, W):                                   # an honest pure-Python loop (plain lists, local names)
    T, N = px.shape
    cols = px.T.tolist()
    out = [[False] * T for _ in range(N)]
    for j in range(N):
        col, o = cols[j], out[j]
        for t in range(W, T):
            o[t] = col[t] >= max(col[t - W:t])
    return np.array(out).T


def breakout_pandas(df, W):
    return (df >= df.shift(1).rolling(W, min_periods=W).max()).to_numpy()


def breakout_numpy(px, W):
    prior_max = sliding_window_view(px[:-1], W, axis=0).max(axis=-1)     # row i = max of px[i : i+W]
    out = np.zeros(px.shape, dtype=bool)
    out[W:] = px[W:] >= prior_max
    return out


def breakout_polars(frame, W):
    return frame.select((pl.all() >= pl.all().shift(1).rolling_max(W)).fill_null(False)).to_numpy()


def breakout_duckdb(con, T, N, W):
    q = f"""SELECT t, s, CASE WHEN count(px) OVER w = {W} THEN px >= max(px) OVER w ELSE false END AS brk
            FROM prices WINDOW w AS (PARTITION BY s ORDER BY t ROWS BETWEEN {W} PRECEDING AND 1 PRECEDING)"""
    res = con.execute(q).fetchnumpy()
    out = np.zeros((T, N), dtype=bool)
    out[res["t"], res["s"]] = res["brk"]                                  # rows come back unordered: place by key
    return out


df = pd.DataFrame(px)
t_conv0 = time.perf_counter()
frame = pl.from_numpy(px, schema=[f"s{i}" for i in range(N)], orient="row")
t_polars_convert = time.perf_counter() - t_conv0
t_conv0 = time.perf_counter()
long = pd.DataFrame({"t": np.repeat(np.arange(T), N), "s": np.tile(np.arange(N), T), "px": px.ravel()})
con = duckdb.connect()
con.register("prices", long)
t_duck_convert = time.perf_counter() - t_conv0

print(f"PART 1: loop vs vectorised, window W = {W}")
runs = [
    ("pure Python loop", lambda: breakout_loop(px, W), 3),
    ("pandas  shift + rolling max", lambda: breakout_pandas(df, W), 7),
    ("NumPy   sliding_window_view", lambda: breakout_numpy(px, W), 7),
    ("Polars  rolling_max (wide)", lambda: breakout_polars(frame, W), 7),
    ("DuckDB  window max (long, query only)", lambda: breakout_duckdb(con, T, N, W), 5),
]
results, base = {}, None
for name, fn, reps in runs:
    secs, out = best_of(fn, reps)
    if base is None:
        base = out
    same = bool(np.array_equal(out, base))
    results[name] = secs
    print(f"  {name:<40}{secs * 1000:>10,.1f} ms   {results[runs[0][0]] / secs:>8,.0f}x   identical to loop: {same}   (best of {reps})")
print(f"  signals fired: {int(base.sum()):,} of {T * N:,} stock-days ({base.mean():.1%})")
print(f"  one-off conversions: wide -> Polars {t_polars_convert * 1000:.1f} ms | wide -> long table for DuckDB {t_duck_convert * 1000:.1f} ms")

# ---------------------------------------------------------------------------
# The whole same-bar P&L (weights x returns, summed per day): nested loops vs one vectorised line
# ---------------------------------------------------------------------------
surv = g.survivors_mask() & (g.age >= 1)
weights = strategies.breakout(g, 20, 10, surv)
rets = np.nan_to_num(g.r)


def pnl_loop(w, r):
    wl, rl = w.tolist(), r.tolist()
    out = []
    for t in range(len(wl)):
        acc, row_w, row_r = 0.0, wl[t], rl[t]
        for i in range(len(row_w)):
            acc += row_w[i] * row_r[i]
        out.append(acc)
    return np.array(out)


t_loop_pnl, pnl_a = best_of(lambda: pnl_loop(weights, rets), 3)
t_vec_pnl, pnl_b = best_of(lambda: (weights * rets).sum(axis=1), 7)
ref_pnl = gtm.pnl_from_weights(g, weights, "same_bar")["gross"]
print(f"\nPART 1b: the whole same-bar P&L, nested loops vs one vectorised line ({T * N:,} weight x return products)")
print(f"  nested Python loops {t_loop_pnl * 1000:,.1f} ms | (weights * rets).sum(axis=1) {t_vec_pnl * 1000:,.1f} ms ({t_loop_pnl / t_vec_pnl:,.0f}x)"
      f" | max |difference| {float(np.abs(pnl_a - pnl_b).max()):.1e} | equals gtm.pnl_from_weights: {bool(np.allclose(pnl_b, ref_pnl, rtol=0, atol=1e-12))}")

# ---------------------------------------------------------------------------
# Big-O: how does each method grow when the window grows from 20 to 250 days?
# ---------------------------------------------------------------------------
print("\nPART 2: window 20 -> 250 days (same panel)")
print(f"  {'method':<32}{'W=20':>12}{'W=250':>12}{'grows by':>10}")
for name, fn20, fn250, reps in [
    ("pure Python loop", None, lambda: breakout_loop(px, 250), 1),
    ("pandas rolling max", lambda: breakout_pandas(df, 20), lambda: breakout_pandas(df, 250), 7),
    ("NumPy sliding_window_view", lambda: breakout_numpy(px, 20), lambda: breakout_numpy(px, 250), 7),
]:
    a = results["pure Python loop"] if fn20 is None else best_of(fn20, reps)[0]
    b = best_of(fn250, reps)[0]
    print(f"  {name:<32}{a * 1000:>9,.0f} ms{b * 1000:>9,.0f} ms{b / a:>9.1f}x")

# ---------------------------------------------------------------------------
# The plausible "optimisation" that changes the answer
# ---------------------------------------------------------------------------
print("\nPART 3: a plausible speed-up that is wrong")
rewrite = (df >= df.rolling(W, min_periods=W).max()).to_numpy()                # forgot .shift(1): today is inside its own window
wrong = int((rewrite != base).sum())
print(f"  rolling(W).max() without shift(1): {int(rewrite.sum()):,} signals vs {int(base.sum()):,} correct | {wrong:,} cells differ "
      f"({wrong / base.sum():.1%} of the real signals) | no error, no warning")
a = px.ravel()
print(f"  float sums depend on order: sum of all prices = {float(a.sum())!r} | same numbers shuffled = {float(np.random.default_rng(0).permutation(a).sum())!r}")

# ---------------------------------------------------------------------------
# Profile before you optimise: where does an 8-combination parameter sweep spend its time?
# ---------------------------------------------------------------------------
combos = [(L, H) for L in (10, 20, 40, 80) for H in (10, 20)]


def sweep(price=None):
    out = []
    for L, H in combos:
        wts = strategies.breakout(g, L, H, surv, price=price)
        out.append(gtm.stats(gtm.pnl_from_weights(g, wts, "t+1_open")["gross"], start=252)["sharpe"])
    return out


print(f"\nPART 4: profile first. An {len(combos)}-combination parameter sweep, our own functions, by cumulative time")
prof = cProfile.Profile()
prof.enable()
sweep()
prof.disable()
buf = io.StringIO()
pstats.Stats(prof, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(r"gtm\.py|strategies\.py", 6)
lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
start_row = next(i for i, ln in enumerate(lines) if "ncalls" in ln)
print(" ", next(ln for ln in lines if "function calls" in ln).strip())
for ln in lines[start_row:start_row + 7]:
    print(" ", ln.strip()[:100])

t_before, before = best_of(sweep, 3)
cached = g.adjusted_index()                                 # loop-invariant work, done once
t_after, after = best_of(lambda: sweep(price=cached), 3)
print(f"  stopwatch, adjusted_index() rebuilt on every call: {t_before:.2f} s | built once and passed in: {t_after:.2f} s "
      f"({t_before / t_after:.2f}x) | identical Sharpes: {before == after}")

# ---------------------------------------------------------------------------
# Where Polars and DuckDB pay off: reading less
# ---------------------------------------------------------------------------
print("\nPART 5: the bottleneck is usually I/O and layout (average price per stock, last 504 days)")
tmp = Path(tempfile.mkdtemp(prefix="e2_5_"))
try:
    csv, by_date, by_stock = tmp / "px.csv", tmp / "by_date.parquet", tmp / "by_stock.parquet"
    long.to_csv(csv, index=False)
    con.execute(f"COPY (SELECT * FROM prices ORDER BY t, s) TO '{by_date}' (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM prices ORDER BY s, t) TO '{by_stock}' (FORMAT PARQUET)")
    cutoff = T - 504
    q = "SELECT s, avg(px) AS m FROM {src} WHERE t >= %d GROUP BY s ORDER BY s" % cutoff

    def pandas_csv():
        d = pd.read_csv(csv)
        return d[d.t >= cutoff].groupby("s").px.mean().to_numpy()

    def duck(src):
        return lambda: duckdb.connect().execute(q.format(src=src)).fetchnumpy()["m"]

    def polars_scan():
        return pl.scan_parquet(by_date).filter(pl.col("t") >= cutoff).group_by("s").agg(pl.col("px").mean()).sort("s").collect()["px"].to_numpy()

    io_runs = [
        (f"CSV  {csv.stat().st_size / 1e6:5.1f} MB  pandas read_csv + groupby", pandas_csv),
        (f"CSV  {csv.stat().st_size / 1e6:5.1f} MB  DuckDB query", duck(f"read_csv('{csv}')")),
    ]
    try:
        import pyarrow  # noqa: F401  (pandas needs it to read Parquet)

        def pandas_parquet():
            d = pd.read_parquet(by_date)
            return d[d.t >= cutoff].groupby("s").px.mean().to_numpy()

        io_runs.append((f"Parquet by date  {by_date.stat().st_size / 1e6:5.1f} MB  pandas read_parquet + groupby", pandas_parquet))
    except ImportError:
        print("  (pyarrow not installed: the pandas-reads-Parquet row is skipped)")
    io_runs += [
        (f"Parquet by date  {by_date.stat().st_size / 1e6:5.1f} MB  DuckDB", duck(f"'{by_date}'")),
        (f"Parquet by stock {by_stock.stat().st_size / 1e6:5.1f} MB  DuckDB", duck(f"'{by_stock}'")),
        (f"Parquet by date  {by_date.stat().st_size / 1e6:5.1f} MB  Polars scan", polars_scan),
    ]
    ref = None
    for name, fn in io_runs:
        secs, out = best_of(fn, 3)
        ref = out if ref is None else ref
        print(f"  {name:<52}{secs * 1000:>9,.1f} ms   same answer: {bool(np.allclose(out, ref))}")
finally:
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
