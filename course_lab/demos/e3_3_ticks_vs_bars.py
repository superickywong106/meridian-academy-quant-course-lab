"""E3.3 demo: the same trading day as ticks, as 1-minute bars and as one daily bar, and what the bars cannot tell you.

Run (Python 3.12; Part 5 needs duckdb and skips itself if it is missing):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy --with duckdb python course_lab/demos/e3_3_ticks_vs_bars.py
    (numpy + pandas alone also work: python3 course_lab/demos/e3_3_ticks_vs_bars.py skips Part 5)

EVERYTHING HERE IS SIMULATED (seeded, illustrative microstructure, zero edge by construction). No real prices or real tick counts.
Part 1  one simulated day of trades (ticks) -> 1-minute bars -> one daily bar; rows kept at each step; volume conserved
Part 2  two different days with the SAME daily open/high/low/close: one hits the target first, the other the stop
Part 3  2,000 simulated days: the bar cannot say which of target/stop was hit first; three bar-only rules vs the tick truth
Part 4  bid-ask bounce: tick-to-tick returns are strongly negatively autocorrelated, 1-minute bar returns are not
Part 5  store ticks once (Parquet), derive bars on demand (DuckDB), and check the result against pandas
Part 6  a typical first-draft tick-to-bar function (mean price, forward-filled) against four invariant checks, on a thinly traded stock
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SESSION_S = 23_400                    # a 6.5-hour session in seconds (09:30-16:00)
H = 0.05                              # half-spread in price units on a 100.00 stock = 5 bps
DAILY_VOL = 0.02                      # 2% a day


# ---------------------------------------------------------------------------
def simulate_ticks(rate_per_s: float = 0.8, seed: int = 21) -> pd.DataFrame:
    """Trades at random times. The latent mid is a random walk; each trade prints at the bid or ask (a coin flip)."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate_per_s * SESSION_S)
    t = np.sort(rng.uniform(0, SESSION_S, n))
    dt = np.diff(np.concatenate(([0.0], t)))
    mid = 100.0 * np.exp(np.cumsum(rng.normal(0, DAILY_VOL * np.sqrt(dt / SESSION_S))))
    side = rng.choice([-1, 1], n)                                       # -1: sell hits the bid, +1: buy lifts the ask
    price = np.round(mid + side * H, 2)
    size = (100 * (1 + rng.geometric(0.3, n))).astype(int)
    ts = pd.Timestamp("2026-10-20 13:30:00") + pd.to_timedelta(t, unit="s")        # naive UTC (09:30 New York in October)
    return pd.DataFrame({"ts": ts.astype("datetime64[us]"), "price": price, "size": size, "mid": mid})


def bars_from_ticks(ticks: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    g = ticks.set_index("ts").resample(freq, label="left", closed="left")
    out = g.agg(open=("price", "first"), high=("price", "max"), low=("price", "min"), close=("price", "last"), volume=("size", "sum"), n=("price", "size"))
    return out[out["n"] > 0]                                            # a minute with no trade is NOT a bar


def part1():
    print("PART 1: one SIMULATED day, three levels of detail")
    ticks = simulate_ticks()
    bars = bars_from_ticks(ticks)
    daily = dict(open=ticks.price.iloc[0], high=ticks.price.max(), low=ticks.price.min(), close=ticks.price.iloc[-1], volume=int(ticks["size"].sum()))
    print(f"  ticks          : {len(ticks):>7,} rows   first three: " + "; ".join(f"{r.ts:%H:%M:%S} {r.price:.2f} x{r.size}" for r in ticks.head(3).itertuples()))
    print(f"  1-minute bars  : {len(bars):>7,} rows   (the minutes with at least one trade)")
    print(f"  daily bar      : {1:>7,} row    O {daily['open']:.2f}  H {daily['high']:.2f}  L {daily['low']:.2f}  C {daily['close']:.2f}  V {daily['volume']:,}")
    print(f"  [MATH] rows kept: {len(ticks):,} -> {len(bars):,} -> 1   ({len(ticks) / len(bars):.0f} ticks per minute-bar, {len(ticks):,} per daily bar)")
    assert bars["volume"].sum() == daily["volume"] and bars["n"].sum() == len(ticks)
    print(f"  invariants hold: bar volume sums to tick volume ({int(bars['volume'].sum()):,}), bar counts sum to tick count; every high >= max(open, close): "
          f"{bool((bars.high >= bars[['open', 'close']].max(axis=1)).all())}")
    return ticks, bars


def part2():
    print("\nPART 2: two different days, one identical daily bar (ILLUSTRATIVE paths)")
    knots_a = [100.0, 102.0, 98.0, 100.5]          # open -> up to the high -> down to the low -> close
    knots_b = [100.0, 98.0, 102.0, 100.5]          # open -> down to the low -> up to the high -> close
    for name, k in (("day A", knots_a), ("day B", knots_b)):
        print(f"  {name}: path {' -> '.join(f'{x:.1f}' for x in k)}   daily bar: O {k[0]:.1f}  H {max(k):.1f}  L {min(k):.1f}  C {k[-1]:.1f}")
    print("  Long from the open with a +1.0% target (101.00) and a -1.0% stop (99.00):")
    print("    day A hits the TARGET first (+1.0%); day B hits the STOP first (-1.0%). The daily bar is identical.")


def part3(days: int = 2000, steps: int = 4680, seed: int = 13):
    print(f"\nPART 3: {days:,} SIMULATED days, intraday path sampled every 5 seconds, zero edge by construction (seed {seed}); long from the open, target +1.0%, stop -1.0%")
    rng = np.random.default_rng(seed)
    path = np.cumsum(rng.normal(0, DAILY_VOL / np.sqrt(steps), (days, steps)), axis=1)      # return from the open, additive
    tgt, stp = 0.010, -0.010
    hit_t, hit_s = path >= tgt, path <= stp
    any_t, any_s = hit_t.any(axis=1), hit_s.any(axis=1)
    first_t = np.where(any_t, hit_t.argmax(axis=1), steps + 1)
    first_s = np.where(any_s, hit_s.argmax(axis=1), steps + 1)
    both = any_t & any_s
    close = path[:, -1]
    high, low = path.max(axis=1), path.min(axis=1)

    def pnl(target_first_when_both):
        """Long from the open. If only one level was touched, the bar is unambiguous; if both, the rule decides."""
        out = np.where(any_t & ~any_s, tgt, np.where(any_s & ~any_t, stp, close))
        return np.where(both, np.where(target_first_when_both, tgt, stp), out)

    truth_target_first = first_t < first_s
    rules = {
        "tick truth": truth_target_first,
        "rule 1: target first (optimistic)": np.ones(days, bool),
        "rule 2: stop first (pessimistic)": np.zeros(days, bool),
        "rule 3: up bar => low came first": ~(close > 0),
    }
    print(f"  days where BOTH the target and the stop were touched (the bar cannot order them): {int(both.sum())} of {days:,} = {100 * both.mean():.1f}%")
    print(f"  of those, the target really came first on {100 * truth_target_first[both].mean():.1f}% of days")
    print(f"  {'rule':<36}{'order right on ambiguous days':>31}{'mean P&L per day':>18}{'Sharpe':>9}")
    for name, tf in rules.items():
        p = pnl(tf)
        acc = float((tf[both] == truth_target_first[both]).mean())
        sh = float(p.mean() / p.std(ddof=1) * np.sqrt(252))
        print(f"  {name:<36}{100 * acc:>30.1f}%{1e4 * p.mean():>14.1f} bps{sh:>9.2f}")
    print("  Sharpe standard error over 2,000 days is about 0.35 [MATH: 1/sqrt(years)], so the truth row is zero within noise.")


def pooled_lag1(returns_per_day: list) -> float:
    """Lag-1 autocorrelation over many days: pairs never straddle two days."""
    x = np.concatenate([r[:-1] for r in returns_per_day])
    y = np.concatenate([r[1:] for r in returns_per_day])
    return float(np.corrcoef(x, y)[0, 1])


def part4(n_days: int = 40):
    print(f"\nPART 4: bid-ask bounce. Lag-1 autocorrelation of returns, pooled over {n_days} SIMULATED days (seeds 100-{99 + n_days})")
    days = [simulate_ticks(seed=100 + i) for i in range(n_days)]
    rows = [("tick-to-tick, trade prices", [np.diff(np.log(d.price.to_numpy())) for d in days])]
    for freq in ("1min", "5min", "30min"):
        rows.append((f"{freq} bars, trade prices", [np.diff(np.log(bars_from_ticks(d, freq).close.to_numpy())) for d in days]))
    rows.append(("1min bars, MID prices", [np.diff(np.log(d.set_index("ts")["mid"].resample("1min", label="left", closed="left").last().dropna().to_numpy())) for d in days]))
    for name, r in rows:
        print(f"  {name:<28}{pooled_lag1(r):>+7.2f}")
    print("  Trades alternate between the bid and the ask, so tick returns bounce. Wider bars and the quote midpoint average the bounce away.")
    print("  A short-horizon 'reversal edge' measured on trade prices is mostly the bounce: you cannot buy at the bid and sell at the ask at once.")


def part5(ticks, bars):
    print("\nPART 5: store raw ticks once, derive bars on demand")
    try:
        import duckdb
    except ImportError:
        print("  (duckdb not installed: skipped. Install it with: uv run --with duckdb ...)")
        return
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ticks.parquet"
        duckdb.sql(f"COPY (SELECT * FROM ticks ORDER BY ts) TO '{path}' (FORMAT parquet)")
        q = f"""
            SELECT time_bucket(INTERVAL 1 MINUTE, ts) AS bar,
                   arg_min(price, ts) AS open, max(price) AS high, min(price) AS low, arg_max(price, ts) AS close,
                   sum(size)::BIGINT AS volume
            FROM read_parquet('{path}') GROUP BY 1 ORDER BY 1"""
        out = duckdb.sql(q).df()
        same = (out["open"].to_numpy() == bars["open"].to_numpy()).all() and (out["high"].to_numpy() == bars["high"].to_numpy()).all() \
            and (out["low"].to_numpy() == bars["low"].to_numpy()).all() and (out["close"].to_numpy() == bars["close"].to_numpy()).all() \
            and (out["volume"].to_numpy() == bars["volume"].to_numpy()).all()
        print(f"  duckdb {duckdb.__version__}: {len(out)} one-minute bars from the Parquet file; identical to pandas OHLCV: {bool(same)}")
        out5 = duckdb.sql(q.replace("INTERVAL 1 MINUTE", "INTERVAL 5 MINUTE")).df()
        print(f"  same file, different question: {len(out5)} five-minute bars with one word changed. The ticks were never touched.")


def part6():
    print("\nPART 6: a first-draft tick-to-bar function vs four invariants (a thinly traded SIMULATED stock, about 470 trades a day)")
    ticks = simulate_ticks(rate_per_s=0.02, seed=31)
    first_draft = ticks.set_index("ts")["price"].resample("1min").mean().ffill()          # what a quick prompt often returns
    good = bars_from_ticks(ticks)
    phantom = int(len(first_draft) - len(good))
    last_trade = ticks.set_index("ts")["price"].resample("1min").last().dropna()
    wrong_close = int((first_draft.reindex(last_trade.index) != last_trade).sum())
    print(f"  ticks: {len(ticks)}   minutes with at least one trade: {len(good)} of 390   first-draft 'bars': {len(first_draft)}")
    print(f"  invariant 1  every bar has at least one trade        : first draft has {phantom} phantom bars (prices copied forward, no trade)")
    print(f"  invariant 2  bar close == last trade price            : first draft is wrong on {wrong_close} of {len(last_trade)} bars (it averaged the prices)")
    print(f"  invariant 3  bar volume sums to tick volume            : first draft has no volume at all; the good bars sum to {int(good['volume'].sum()):,} == {int(ticks['size'].sum()):,}")
    print(f"  invariant 4  high >= max(open, close), low <= min(...) : first draft cannot be checked (no OHLC); good bars: {bool(((good.high >= good[['open','close']].max(axis=1)) & (good.low <= good[['open','close']].min(axis=1))).all())}")


if __name__ == "__main__":
    ticks, bars = part1()
    part2()
    part3()
    part4()
    part5(ticks, bars)
    part6()
