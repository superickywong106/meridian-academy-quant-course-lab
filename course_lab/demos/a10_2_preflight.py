"""A10.2 demo: the I10.5 pre-flight, re-run after Course 3. Each failed check is marked CLOSED, PARTIAL or OPEN with the evidence.

Run (numpy + pandas + PyYAML; about 5 s; run experiments/a10_capstone.py first):
    python3 course_lab/demos/a10_2_preflight.py ; echo "exit code $?"
Machine checks are recomputed live (hashes, registries, pins, secrets). Checks 8 and 9 look for a signed file and a second name; a script cannot supply either. Exit 1 while anything is OPEN or PARTIAL.
Simulated data. Not investment advice.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import a10_capstone as A  # noqa: E402

rows = A.preflight_rows()
for r in rows:
    print(f"{r['check']:>2} {r['now']:7} (was {r['i10_5_result']:4}) {r['name'][:62]:62s} {r['detail'][:150]}")
four = [r for r in rows if r["i10_5_result"] == "FAIL"]
c = {k: sum(1 for r in four if r["now"] == k) for k in ("CLOSED", "PARTIAL", "OPEN")}
print(f"\nThe four I10.5 failures: {c['CLOSED']} closed, {c['PARTIAL']} partial, {c['OPEN']} open. Research-ready: yes. Live-ready: no.")
sys.exit(1 if c["PARTIAL"] + c["OPEN"] else 0)
