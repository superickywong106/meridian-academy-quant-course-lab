"""E3.5 demo: how an auction turns a pile of orders into ONE price, and how one big order moves the "close".

Run (Python 3.12; standard library only):
    python3 course_lab/demos/e3_5_call_auction.py

ILLUSTRATIVE toy order list with made-up sizes. Real exchanges add rules (price limits around a reference price, tie-breaks,
imbalance orders, random end times); read the venue's information book. The textbook core is what this shows:
  the auction price is the price that matches the MOST shares; everything that can trade, trades at that one price.
Part 1  the reference price Hong Kong's closing auction starts from: the median of five snapshots, 15 seconds apart [R6 section 1.1, V]
Part 2  the clearing price of a toy book, and what a single large sell-at-auction order does to it
"""
from __future__ import annotations

from statistics import median

# ---------------------------------------------------------------------------
print("PART 1: the median of five snapshots (illustrative prices)")
snapshots = [99.95, 100.05, 100.00, 100.10, 100.00]          # taken at 15:59:00, :15, :30, :45 and 16:00:00 (illustrative values)
print(f"  snapshots {snapshots} -> reference price {median(snapshots):.2f}. One late spike (100.10) does not move a median; it would move an average ({sum(snapshots) / 5:.2f}).")

# ---------------------------------------------------------------------------
BUYS = {100.20: 3000, 100.15: 4000, 100.10: 6000, 100.05: 8000, 100.00: 12000, 99.95: 9000, 99.90: 7000}     # limit buys: price -> shares
SELLS = {99.90: 2000, 99.95: 4000, 100.00: 7000, 100.05: 10000, 100.10: 9000, 100.15: 8000, 100.20: 6000}   # limit sells
MARKET_BUY, MARKET_SELL = 5000, 3000                                                                       # at-auction orders: trade at any price
REFERENCE = 100.00


def clear(buys, sells, mkt_buy, mkt_sell, reference=REFERENCE):
    """Return (price, matched shares, imbalance) and the whole candidate table."""
    prices = sorted(set(buys) | set(sells))
    table = []
    for p in prices:
        demand = mkt_buy + sum(q for px, q in buys.items() if px >= p)
        supply = mkt_sell + sum(q for px, q in sells.items() if px <= p)
        table.append((p, demand, supply, min(demand, supply), demand - supply))
    best = max(table, key=lambda r: (r[3], -abs(r[4]), -abs(r[0] - reference)))      # most volume, then least imbalance, then closest to the reference
    return best, table


def show(title, buys, sells, mb, ms):
    best, table = clear(buys, sells, mb, ms)
    print(f"\n{title}")
    print(f"  {'price':>8}{'buyers at or above':>20}{'sellers at or below':>21}{'matched':>10}{'imbalance':>11}")
    for p, d, s, m, imb in table:
        mark = "   <- clears here" if p == best[0] else ""
        print(f"  {p:>8.2f}{d:>20,}{s:>21,}{m:>10,}{imb:>+11,}{mark}")
    return best


print("\nPART 2: a toy closing book (reference price 100.00)")
a = show("Book as it stands:", BUYS, SELLS, MARKET_BUY, MARKET_SELL)
print(f"  Close = {a[0]:.2f}, {a[3]:,} shares matched, imbalance {a[4]:+,} (positive = more buyers than sellers at that price)")
b = show("Now one extra 20,000-share SELL-at-auction order arrives (a fund finishing a rebalance):", BUYS, SELLS, MARKET_BUY, MARKET_SELL + 20000)
print(f"  Close = {b[0]:.2f} instead of {a[0]:.2f}: {1e4 * (b[0] - a[0]) / a[0]:+.0f} bps from one order. Your daily bar's 'close' is this number.")
