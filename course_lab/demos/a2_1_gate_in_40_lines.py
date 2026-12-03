"""A2.1 demo: the pre-trade gate in about 40 lines, and which plug-in refuses a runaway first.

Run (numpy not needed; Python 3.12):
    python3 course_lab/demos/a2_1_gate_in_40_lines.py
A toy day, ILLUSTRATIVE and made up: ONE parent order (BUY 600 shares at 25.00) is meant to go out as five slices of 120 shares. A retired build never counts
fills, so it sends the same 120-share child every 20 ms, forever. Part 1 runs that stream through each plug-in ALONE and prints the first child it refuses.
Part 2 runs it through the whole gate. The gate is desk.RiskGate plus the riskdesk plug-ins; the real replay (108 parents, 8 servers) is
course_lab/experiments/a2_1_runaway.py. Simulated data. Not investment advice.
"""
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from desk import Approved, OrderIntent, Side, max_order_notional                      # noqa: E402
from riskdesk import (DeployParity, DuplicateOrder, ExposureLedger, HardenedGate, Heartbeat, MessageRate, NodeContext,   # noqa: E402
                      NotionalPerWindow, ParentBudget, PositionLimits)

T0, PX, RELEASED, STALE = datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc), 25.0, "rel-2026.12.18", "rel-2026.07.27"


def build(which):
    """The ten-line recipe: pick plug-ins, hand them to the gate. A fresh gate (and fresh state) per run."""
    budget, hb = ParentBudget(), Heartbeat(timeout_s=2.0)
    parts = {"max order size ($10k)": max_order_notional(10_000), "message rate (8 per second)": MessageRate(8, 1.0),
             "notional per minute ($40k)": NotionalPerWindow(40_000, 60.0),
             "position limit ($20k per name)": PositionLimits(ExposureLedger({}, {"S1": PX}), 20_000, 1e6),
             "duplicate detection (6 repeats)": DuplicateOrder(6, 10.0), "orders sent vs intended": budget,
             "build parity": DeployParity(RELEASED), "heartbeat (2 s lease)": hb}
    gate = HardenedGate([parts[k] for k in which])
    hb.beat(T0, "supervisor")                                           # the supervisor beats once, then goes quiet
    budget.register("mom", "S1", Side.BUY, T0, 600, PX)                 # the signal layer states what it MEANS to do
    return gate


def stream(gate, n=300):
    """Returns (first refused child number, its time in ms, shares approved before it, shares approved in all)."""
    first, got = None, 0
    for k in range(n):
        t = T0 + timedelta(milliseconds=20 * k)
        res = gate.approve(OrderIntent("mom", "S1", Side.BUY, 120, T0, slice_no=k, ref_price=PX), NodeContext(t, {}, 1e6, {"S1": PX}, None, None, node="srv4", build=STALE))
        if isinstance(res, Approved):
            got += 120
        elif first is None:
            first, before = k + 1, got
    return first, (None if first is None else 20 * (first - 1)), (got if first is None else before), got


ALL = ["max order size ($10k)", "message rate (8 per second)", "notional per minute ($40k)", "position limit ($20k per name)",
       "duplicate detection (6 repeats)", "orders sent vs intended", "build parity", "heartbeat (2 s lease)"]
print(f"intended: 600 shares. The stale server sends a 120-share child every 20 ms; 300 children = 36,000 shares if nothing stops it.\n")
print(f"{'plug-in on its own':34} {'first refused':>13} {'at (ms)':>8} {'shares before':>14} {'shares in 300':>14}")
for name in ALL:
    first, ms, before, total = stream(build([name]))
    print(f"{name:34} {('child ' + str(first)) if first else 'never':>13} {ms if ms is not None else '-':>8} {before:>14,} {total:>14,}")
first, ms, before, total = stream(build(ALL))
print(f"{'ALL EIGHT':34} {'child ' + str(first):>13} {ms:>8} {before:>14,} {total:>14,}")
