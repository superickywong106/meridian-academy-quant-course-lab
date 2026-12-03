"""A2.1 demo: drill the kill switch and log the time to flat.

Run (numpy not needed; Python 3.12):
    python3 course_lab/demos/a2_1_kill_switch_drill.py
Part 1  a persistent kill switch in reduce-only mode: every order that shrinks a position passes, every order that adds is refused, and a RESTART does not forget it.
Part 2  time to flat for a toy book: software time is milliseconds, market time is |position| / (participation x ADV) per name, and the SLOWEST name sets the number.
Part 3  the drill log of the real replay (course_lab/outputs/L3/a2/kill_drill_log.csv): a normal book vs the book a runaway leaves behind.
ILLUSTRATIVE toy numbers in Parts 1-2; Part 3 is [SIM] and needs `python3 course_lab/experiments/a2_1_runaway.py` to have run. Simulated data. Not investment advice.
"""
import csv
import os
import sys
import tempfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from desk import Approved, OrderIntent, Side                                             # noqa: E402
from riskdesk import HardenedGate, PersistentKillSwitch                                  # noqa: E402

NOW = datetime(2026, 12, 21, 14, 31, tzinfo=timezone.utc)
BOOK = {"S1": (+12_000, 30.0, 2_400_000), "S2": (-8_000, 18.0, 900_000), "S3": (+500, 60.0, 40_000), "S4": (-30_000, 12.0, 700_000)}   # shares, price, ADV shares


def ctx(positions):
    from riskdesk import NodeContext
    return NodeContext(NOW, positions, 1e6, {s: v[1] for s, v in BOOK.items()}, None, None)


def intent(sym, side, qty, n):
    return OrderIntent("kill", sym, side, qty, NOW, slice_no=n, ref_price=BOOK[sym][1])


with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "kill.json")
    gate = HardenedGate([], kill=PersistentKillSwitch(path))
    gate.kill.engage("monthly drill", "risk officer", NOW, mode="reduce_only")
    pos = {s: v[0] for s, v in BOOK.items()}
    print("PART 1  kill switch engaged, mode reduce_only, by 'risk officer'")
    for n, (s, (q, px, adv)) in enumerate(BOOK.items()):
        out_side, in_side = (Side.SELL, Side.BUY) if q > 0 else (Side.BUY, Side.SELL)
        a = gate.approve(intent(s, out_side, abs(q), 2 * n), ctx(pos))
        b = gate.approve(intent(s, in_side, 100, 2 * n + 1), ctx(pos))
        print(f"  {s}: flatten {abs(q):>6} {out_side.value:4} -> {'APPROVED' if isinstance(a, Approved) else 'REFUSED'};  add 100 {in_side.value:4} -> {'APPROVED' if isinstance(b, Approved) else 'REFUSED ' + ','.join(b.codes)}")
    restarted = HardenedGate([], kill=PersistentKillSwitch(path))                          # kill -9 and start again
    r = restarted.approve(intent("S1", Side.BUY, 100, 99), ctx(pos))
    print(f"  after a restart the kill switch is still engaged: {restarted.kill.engaged} (mode {restarted.kill.mode}); an add is {'APPROVED' if isinstance(r, Approved) else 'REFUSED ' + ','.join(r.codes)}")

print("\nPART 2  time to flat at 10% of volume (session = 6.5 hours = 390 minutes)")
rows = []
for s, (q, px, adv) in BOOK.items():
    minutes = abs(q) / (0.10 * adv / 390.0)
    rows.append((s, abs(q), adv, minutes))
    print(f"  {s}: {abs(q):>6} shares vs ADV {adv:>9,} -> {minutes:>7.1f} minutes ({abs(q) / adv:.1%} of ADV)")
slow = max(rows, key=lambda r: r[3])
print(f"  time to flat = {slow[3]:.1f} minutes, set by {slow[0]} (the slowest name). Software time: engage -> first refusal is one function call.")

print("\nPART 3  the replay's drill log (course_lab/outputs/L3/a2/kill_drill_log.csv)")
with open(os.path.join(HERE, "..", "outputs", "L3", "a2", "kill_drill_log.csv")) as f:
    for row in csv.DictReader(f):
        print(f"  {row['book']:40s} positions {row['positions']:>3}  reduce ok {row['reduce_orders_approved']:>3}  adds leaked {row['add_orders_leaked']}  "
              f"flat p50 {float(row['minutes_to_flat_p50']):>6.1f} min  p95 {float(row['minutes_to_flat_p95']):>8.1f}  max {float(row['minutes_to_flat_max']):>9.1f} min ({float(row['trading_days_to_flat_max']):.1f} trading days)")
