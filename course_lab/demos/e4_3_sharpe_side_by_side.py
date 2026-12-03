"""E4.3 demo: a ten-line Sharpe next to QuantStats, then the two tests that catch a flattered Sharpe.

Run (numpy + pandas + QuantStats; about 4 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with quantstats \
        python course_lab/demos/e4_3_sharpe_side_by_side.py

Tested with Python 3.12.3, numpy 2.5.4, pandas 3.0.5, quantstats 0.0.86 (pre-1.0: metric definitions can change between
versions, so pin it). Input: the Ground-Truth Market's daily return (g.mkt), seed 3, evaluation years Y01-Y12.
"Smoothed marks" = each day's reported return is the average of the last k days of true returns, a stylised stand-in for
stale or averaged valuations. The market is not an illiquid asset; the average is applied only to show the mechanism.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


# ---------------------------------------------------------------- the code on screen
def sharpe10(r, periods=252, rf=0.0):
    r = np.asarray(r, dtype=float)                      # simple returns, one per period
    ex = r - rf / periods                               # excess over cash (rf is an ANNUAL rate)
    return ex.mean() / ex.std(ddof=1) * np.sqrt(periods)


def sortino10(r, periods=252):
    r = np.asarray(r, dtype=float)
    down = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))    # downside deviation: only the bad days count
    return r.mean() / down * np.sqrt(periods)


def sharpe_by_horizon(r, days):
    """Same returns, measured on a longer clock: compound non-overlapping blocks of `days`."""
    r = np.asarray(r, dtype=float)
    n = len(r) // days
    blocks = np.prod(1 + r[: n * days].reshape(n, days), axis=1) - 1
    return sharpe10(blocks, periods=252 / days)
# ---------------------------------------------------------------- end of the code on screen


def main():
    import gtm
    import quantstats as qs
    g = gtm.generate()
    x = g.mkt[252:]
    s = pd.Series(x, index=g.dates[252:])

    print("SIDE BY SIDE on the market's 3,024 daily returns")
    print(f"  Sharpe   ours {sharpe10(x):.4f}   QuantStats {qs.stats.sharpe(s):.4f}")
    print(f"  Sortino  ours {sortino10(x):.4f}   QuantStats {qs.stats.sortino(s):.4f}")

    smooth5 = pd.Series(x).rolling(5).mean().dropna().to_numpy()
    smooth21 = pd.Series(x).rolling(21).mean().dropna().to_numpy()
    print("\nSMOOTHED MARKS: same market, averaged over k days")
    print("  series        Sharpe(1-day clock)  (5-day)  (21-day)   lag-1 autocorr   QuantStats smart")
    for label, r in [("raw", x), ("5-day marks", smooth5), ("21-day marks", smooth21)]:
        ac = float(np.corrcoef(r[:-1], r[1:])[0, 1])
        smart = qs.stats.sharpe(pd.Series(r, index=pd.RangeIndex(len(r)).map(lambda i: g.dates[0] + pd.Timedelta(days=int(i)))), smart=True)
        print(f"  {label:<12}  {sharpe_by_horizon(r, 1):>10.2f}  {sharpe_by_horizon(r, 5):>12.2f}  {sharpe_by_horizon(r, 21):>7.2f}   {ac:>12.2f}   {smart:>14.2f}")
    print("\nA real Sharpe barely moves when you lengthen the clock. A flattered one falls.")


if __name__ == "__main__":
    main()
