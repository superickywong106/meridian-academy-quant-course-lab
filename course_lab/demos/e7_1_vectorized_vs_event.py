"""E7.1 demo: one strategy, two engines, and what changes when the engine's assumptions change.

Run (Python 3.13; numpy + pandas only; about 25 seconds, most of it the five pure-Python event loops):
    python3 course_lab/demos/e7_1_vectorized_vs_event.py

Strategy Zero (buy a new 20-day high, hold 10 days, equal weight, long-only; point-in-time universe, so delisted stocks
are included) runs through the SAME evaluation numbers the course already published: gross Sharpe 0.46 and net Sharpe 0.01
at the next open, 1x costs. The reference is the vectorized engine the whole course uses: gtm.pnl_from_weights().
Then a tiny pure-Python event loop (a Strategy that is handed ONE bar at a time, and a Broker that fills orders) runs the
same rules in four configurations. Each row of the printed ladder changes exactly one assumption:

  1. event loop, positions keyed by COLUMN (like the panel), weight accounting    -> identical to the vectorized engine
  2. event loop, positions keyed by SECURITY id                                    -> a vectorized-only bug disappears
  3. event loop, positions in DOLLARS (they drift; rebalancing is paid for)        -> a vectorized-only assumption disappears
  4. event loop with the four loop lines in the wrong order (fill at the signal bar's open)
                                                                                  -> an event-loop-only bug appears

Then a parity test states the tolerance each row has to meet (rows 1-3 pass; row 4 fails, which is the point of the test).

Columns: gross / net Sharpe (Y01-Y12, 3,024 days), the largest absolute difference in any one day's gross return versus the
vectorized engine, the cost drag in % of capital per year, and wall-clock seconds (timings vary by machine and run; read the
ratio, not the milliseconds).

Nothing here is a claim about how any named library behaves by default. The misordered loop is a deliberately broken
configuration that shows where such a bug would live; R1 carries no default-fill facts for any engine.
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402
import strategies  # noqa: E402

START = 252  # Y00 is the look-back warm-up year; all statistics cover Y01-Y12


# ---------------------------------------------------------------------------------------------------------------------
# The event-driven machine: a Strategy sees one bar at a time; a Broker fills orders and keeps the books.
# ---------------------------------------------------------------------------------------------------------------------
class Breakout:
    """Strategy Zero as an on_close handler. It sees today's bars and its OWN history. It cannot reach tomorrow."""

    def __init__(self, lookback=20, hold=10):
        self.L, self.H = lookback, hold
        self.hist: dict[int, deque] = {}      # security id -> last L prices BEFORE today
        self.last_hit: dict[int, int] = {}    # security id -> day of its last new high

    def on_close(self, t, bars):
        active = []
        for sid, slot, age, px in bars:
            h = self.hist.setdefault(sid, deque(maxlen=self.L))
            if age >= self.L + 1 and len(h) == self.L and px >= max(h):
                self.last_hit[sid] = t
            h.append(px)
            if sid in self.last_hit and t - self.last_hit[sid] < self.H:
                active.append(sid)
        return {sid: 1.0 / len(active) for sid in active}          # target weights, decided at today's close


class Broker:
    """Fills yesterday's orders at today's open, then marks the day. key = what a position is keyed by."""

    def __init__(self, g, key="security", accounting="weights"):
        self.g, self.key, self.acct = g, key, accounting
        self.ron, self.rid = np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
        self.hs = np.nan_to_num(g.half_spread_bps)
        self.held: dict = {}      # position key -> weight of start-of-day equity (or dollars)
        self.orders: dict = {}
        self.cash = self.equity = 1.0

    def _key(self, sid, slot):
        return slot if self.key == "column" else sid

    def submit(self, bars, target):
        self.orders = {self._key(sid, slot): target[sid] for sid, slot, _, _ in bars if sid in target}

    def trade_and_mark(self, t, bars):
        n = self.ron.shape[1]
        slot_of = {k: k for k in range(n)} if self.key == "column" else {sid: slot for sid, slot, _, _ in bars}
        if self.acct == "weights":                                             # same convention as the vectorized engine
            pnl = sum(w * self.ron[t, slot_of[k]] for k, w in self.held.items() if k in slot_of)   # overnight, old book
            cost = sum(abs(self.orders.get(k, 0.0) - self.held.get(k, 0.0)) * self.hs[t, slot_of[k]]
                       for k in set(self.orders) | set(self.held) if k in slot_of) / 1e4             # trades at the open
            pnl += sum(w * self.rid[t, slot_of[k]] for k, w in self.orders.items() if k in slot_of)  # intraday, new book
            self.held = {k: w for k, w in self.orders.items() if k in slot_of} if self.key != "column" else dict(self.orders)
            return pnl, cost
        e0 = self.equity                                                      # dollars: positions drift, trades are real
        pos = {k: d * (1 + self.ron[t, slot_of[k]]) for k, d in self.held.items() if k in slot_of}
        self.cash += sum(d for k, d in self.held.items() if k not in slot_of)   # a delisted name was closed at its last close
        value = self.cash + sum(pos.values())
        target = {k: w * value for k, w in self.orders.items() if k in slot_of}
        cost = sum(abs(target.get(k, 0.0) - pos.get(k, 0.0)) * self.hs[t, slot_of[k]]
                   for k in set(target) | set(pos)) / 1e4
        self.cash = value - cost - sum(target.values())
        self.held = {k: d * (1 + self.rid[t, slot_of[k]]) for k, d in target.items()}
        self.equity = self.cash + sum(self.held.values())
        return (self.equity - e0 + cost) / e0, cost / e0                       # gross of this day's cost, like the panel


def run_event_loop(g, idx, key="security", accounting="weights", order="honest"):
    strat, broker = Breakout(), Broker(g, key, accounting)
    T = g.r.shape[0]
    gross, cost = np.zeros(T), np.zeros(T)
    for t in range(T):
        alive = np.nonzero((g.sid[t] >= 0) & (g.age[t] >= 1))[0]
        bars = [(int(g.sid[t, s]), int(s), int(g.age[t, s]), float(idx[t, s])) for s in alive.tolist()]
        if order == "honest":
            gross[t], cost[t] = broker.trade_and_mark(t, bars)        # 1. yesterday's orders fill at today's open, day is marked
            broker.submit(bars, strat.on_close(t, bars))              # 2. THEN the strategy sees today's close and decides
        else:                                                         # the same four steps with 1 and 2 swapped:
            broker.submit(bars, strat.on_close(t, bars))              #    decide at the close ...
            gross[t], cost[t] = broker.trade_and_mark(t, bars)        #    ... and fill at this same bar's open
    return gross, cost


# ---------------------------------------------------------------------------------------------------------------------
def main():
    print(f"machine: {os.cpu_count()} vCPU | python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__}")
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    idx = g.adjusted_index()

    t0 = time.perf_counter()
    w = strategies.breakout(g, 20, 10, pit)                           # the vectorized engine: weights, then one function call
    t_w = time.perf_counter() - t0
    t0 = time.perf_counter()
    vec = gtm.pnl_from_weights(g, w, "t+1_open")
    t_pnl = time.perf_counter() - t0
    t_vec = t_w + t_pnl
    vg, vn = gtm.stats(vec["gross"], start=START)["sharpe"], gtm.stats(vec["net"], start=START)["sharpe"]
    vdrag = vec["cost"][START:].mean() * 252 * 100
    print("\nENGINE HEADER (print one of these at the top of every backtest):")
    print("  signal time: close of day t | fill time: next open (t+1) | price used: open t+1 | costs: half-spread x |dw| at 1x")
    print("  universe: point-in-time (delisted stocks included) | evaluation: Y01-Y12, 3,024 days")

    print(f"\n{'engine / assumption changed':58s} {'gross':>6s} {'net':>6s} {'max|dgross|':>12s} {'drag %/yr':>10s} {'seconds':>8s}")
    print(f"{'0. vectorized: weights.shift + one function (reference)':58s} {vg:6.2f} {vn:6.2f} {'-':>12s} {vdrag:10.2f} {t_vec:8.2f}")
    print(f"{'   (of which: signal and weights / P&L and costs)':58s} {'':6s} {'':6s} {'':>12s} {'':>10s} {t_w:4.2f}/{t_pnl:4.2f}")
    rows = [
        ("1. event loop, keyed by COLUMN, weight accounting", dict(key="column")),
        ("2. event loop, keyed by SECURITY id", dict(key="security")),
        ("3. event loop, SECURITY id, dollar accounting", dict(key="security", accounting="dollars")),
        ("4. event loop, loop lines misordered (fill at signal bar)", dict(key="security", order="bug")),
    ]
    results = {}
    for label, kw in rows:
        t0 = time.perf_counter()
        gross, cost = run_event_loop(g, idx, **kw)
        secs = time.perf_counter() - t0
        sg, sn = gtm.stats(gross, start=START)["sharpe"], gtm.stats(gross - cost, start=START)["sharpe"]
        diff = float(np.abs(gross - vec["gross"]).max())
        results[label[:1]] = dict(sharpe_gross=sg, sharpe_net=sn, max_diff=diff)
        print(f"{label:58s} {sg:6.2f} {sn:6.2f} {diff:12.2e} {cost[START:].mean() * 252 * 100:10.2f} {secs:8.1f}")

    print("\nPARITY TEST (a stated tolerance per row; a failing row is information, not an error):")
    checks = [("1", "identical assumptions -> daily returns equal to 1e-12", results["1"]["max_diff"] < 1e-12),
              ("2", "security-keyed: Sharpe equal to 2 decimals", abs(results["2"]["sharpe_net"] - vn) < 0.005
               and abs(results["2"]["sharpe_gross"] - vg) < 0.005),
              ("3", "dollar accounting: net Sharpe within 0.02", abs(results["3"]["sharpe_net"] - vn) < 0.02),
              ("4", "misordered loop: net Sharpe within 0.02", abs(results["4"]["sharpe_net"] - vn) < 0.02)]
    for k, text, ok in checks:
        print(f"  row {k}: {'PASS' if ok else 'FAIL'}  {text}")


if __name__ == "__main__":
    main()
