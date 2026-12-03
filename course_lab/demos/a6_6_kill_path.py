"""A6.6 desk trick: a flag file the risk gate reads on every call. Fail-closed tests on a handful of orders, no market data needed.

Run (numpy + pandas + scipy; Python 3.12; a few seconds):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/demos/a6_6_kill_path.py
Uses FlagCheck and the flag helpers from course_lab/experiments/a6_6_lab.py with the desk's RiskGate (course_lab/desk/, read-only). The book holds +100 shares of S1.
A REDUCE_ONLY flag lets the sell through and refuses the buy; HALT refuses both; a missing, garbled or wrongly hashed flag refuses both (the gate fails closed).
"""
import os, sys, tempfile
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments")); sys.path.insert(0, os.path.join(HERE, ".."))
from a6_6_lab import Flag, FlagCheck, write_flag                                 # noqa: E402
from desk import GateContext, OrderIntent, RiskGate, Side                        # noqa: E402

NOW = datetime(2026, 11, 4, 14, 31, tzinfo=timezone.utc)
APPROVED = "1897a1566ecf"
d = tempfile.mkdtemp()
path = os.path.join(d, "sleeve.flag")
gate = RiskGate([FlagCheck(path, APPROVED, [])])
ctx = GateContext(NOW, {"S1": 100}, 1e6, {"S1": 50.0})


def probe(label):
    out = []
    for n, (side, q) in enumerate([(Side.SELL, 100), (Side.BUY, 100)]):
        r = gate.approve(OrderIntent("mom", "S1", side, q, NOW, slice_no=len(gate.audit), ref_price=50.0), ctx)
        out.append(f"{side.value:<4} {q}: " + ("APPROVED" if r.__class__.__name__ == "Approved" else "REFUSED " + ",".join(r.codes)))
    print(f"{label:<34} " + "   |   ".join(out))


write_flag(path, Flag("RUN", "on", APPROVED, "risk-officer", "approved v1")); probe("mode RUN")
write_flag(path, Flag("REDUCE_ONLY", "on", APPROVED, "on-call", "drill")); probe("mode REDUCE_ONLY")
write_flag(path, Flag("HALT", "on", APPROVED, "on-call", "drill")); probe("mode HALT")
write_flag(path, Flag("RUN", "on", "deadbeef0000", "someone", "hot-fix")); probe("model hash differs")
open(path, "w").write("{mode: RUN"); probe("flag file garbled")
os.remove(path); probe("flag file deleted")
write_flag(path, Flag("RUN", "on", APPROVED, "risk-officer", "released")); probe("released by a named person")
