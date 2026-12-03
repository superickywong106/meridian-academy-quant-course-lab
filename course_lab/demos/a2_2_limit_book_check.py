"""A2.2 demo: the limit book is YAML, and a test proves every breach produces its documented action.

Run (needs PyYAML; numpy not needed; Python 3.12):
    python3 course_lab/experiments/a2_2_limits.py   # once, writes the limit book and the replay
    python3 course_lab/demos/a2_2_limit_book_check.py
Part 1  load course_lab/outputs/L3/a2/limit_book_v1.yaml and print the lines
Part 2  the test: for every limit and every severity, put the metric exactly on the line and check the engine produces the documented owner, SLA and instruction
Part 3  break the file on purpose: six edits, and what the file test says about each
Part 4  nobody overrides a limit alone: the override rules, tried
Part 5  the first breach of the Y05 crash replay (closed loop), as a protocol timeline
The book, the loss lines (risk appetite in NAV) and the exposure lines (1.25 / 1.5 / 2 x p99 of Y01-Y04) are SIMULATED / illustrative inputs. Not investment advice.
"""
import copy
import csv
import os
import sys
from datetime import datetime, timedelta, timezone

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from riskdesk.limits import LimitBook, LimitEngine, OverrideError                       # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L3", "a2")
doc = yaml.safe_load(open(os.path.join(OUT, "limit_book_v1.yaml")))
book = LimitBook(doc)
T = datetime(2030, 1, 5, 14, 7, tzinfo=timezone.utc)

print(f"PART 1  limit book v1, digest {book.digest}, signed by {doc['signed_by']} on {doc['signed_on']}")
for s in book.specs:
    who = f"{s.scope}:{s.subject}" if s.subject else s.scope
    print(f"  {who:18} {s.metric:20} {s.direction:5}  yellow {s.yellow:>9g}  orange {s.orange:>9g}  red {s.red:>9g}")
print("  file problems:", book.problems() or "none")

print("\nPART 2  every breach produces its documented action")
n_ok = n = 0
for spec in book.specs:
    for sev, line in zip(("yellow", "orange", "red"), spec.lines()):
        eng = LimitEngine(book)
        eng.evaluate(T, {spec.key: line})
        a = eng.actions_taken[-1] if eng.actions_taken else None
        ok = bool(a) and a["severity"] == sev and a["owner"] == book.actions[sev].owner and a["do"] == book.actions[sev].do and a["sla_min"] == book.actions[sev].sla_min
        n += 1
        n_ok += ok
print(f"  {n_ok} of {n} breaches produced the documented owner, SLA and instruction")

print("\nPART 3  break it on purpose")
def edit(fn):
    d = copy.deepcopy(doc)
    fn(d)
    return LimitBook(d).problems()
cases = {
    "unsigned": lambda d: d.update(signed_by=""),
    "orange line looser than yellow": lambda d: d["limits"][0].update(orange=d["limits"][0]["yellow"] * 0.5),
    "red left to a human (discretion true)": lambda d: d["actions"]["red"].update(discretion=True),
    "red can be overridden": lambda d: d["overrides"].update(red_overridable=True),
    "orange has no owner": lambda d: d["actions"]["orange"].update(owner=""),
    "yellow action deleted": lambda d: d["actions"].pop("yellow"),
}
for name, fn in cases.items():
    p = edit(fn)
    print(f"  {'CAUGHT' if p else 'MISSED'}  {name:40} -> {p[0] if p else ''}")

print("\nPART 4  overrides")
eng = LimitEngine(book)
key = ("book", "", "gross")
i = eng.request_override(key, "yellow", "alex", "rebalance day, known and temporary", T, hours=2)
for who in ("alex", "intern", "pm"):
    try:
        eng.approve_override(i, who)
        print(f"  approver {who:7} -> accepted; expires {eng.overrides[i]['until']:%H:%M}")
    except OverrideError as e:
        print(f"  approver {who:7} -> refused: {e}")
for sev, hours, reason in (("red", 1, "it is only a gap"), ("yellow", 1, ""), ("yellow", 24, "keep it quiet")):
    try:
        eng.request_override(key, sev, "alex", reason, T, hours=hours)
    except OverrideError as e:
        print(f"  request {sev} / {hours} h / reason={reason!r:18} -> refused: {e}")

print("\nPART 5  the first breach of the Y05 replay (closed loop), as a protocol timeline")
rows = list(csv.DictReader(open(os.path.join(OUT, "limits_events.csv"))))
first = rows[0]
print(f"  day {first['day_in_Y05']} {first['time']}  {first['metric']} {first['kind']} {first['severity']}  value {float(first['value']):.4f} vs line {float(first['line']):g}")
print(f"    owner {first['owner']}; executed by the system: {first['executed']}")
print(f"    instruction: {first['action']}")
print(f"  rows in the replay's event log: {len(rows)}; reds: {sum(1 for r in rows if r['severity'] == 'red' and r['kind'] == 'OPEN')}")
