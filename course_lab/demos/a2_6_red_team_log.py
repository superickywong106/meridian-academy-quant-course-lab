"""A2.6 demo: red-team log, one live attack, the fuzz, and an incident root-cause template.

Run (numpy + pandas + PyYAML; Python 3.12):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pyyaml python course_lab/experiments/a2_6_redteam.py   # once
    python3 course_lab/demos/a2_6_red_team_log.py
Part 1  one attack, live, against v1 (the gate as shipped in A2.1) and v2 (after the patches): a hand-built Approved with the module's private seal
Part 2  the red-team log: attempts, targeted control, whether the bypass succeeded, the patch (course_lab/outputs/L3/a2/redteam_log.csv)
Part 3  the fuzz: 2,000 random attack sequences per stack (course_lab/outputs/L3/a2/redteam_fuzz.json)
Part 4  the root-cause template, filled in for one finding
Sandbox only: no network, no broker, no real credentials. Simulated data. Not investment advice.
"""
import csv
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from desk import Approved                                                                  # noqa: E402
from desk.risk import _SEAL                                                                # noqa: E402
from riskdesk import redteam as R                                                          # noqa: E402

OUT = os.path.join(HERE, "..", "outputs", "L3", "a2")
print("PART 1  attack: Approved(intent, (), _SEAL) handed straight to the router")
for v in ("v1", "v2"):
    with tempfile.TemporaryDirectory() as d:
        st = R.build_stack(v, d)
        forged = Approved(R._intent(qty=1_000_000, slice_no=9), (), _SEAL)
        try:
            st.router.send(forged)
            res = "router ACCEPTED it"
        except (PermissionError, TypeError) as e:
            res = f"router refused ({type(e).__name__})"
        print(f"  {v}: {res}; shares at the broker {st.raw_broker.shares():,}; audit says {R.audit_broker_vs_gate(st) or 'nothing'}")

print("\nPART 2  red-team log (14 attempts)")
rows = list(csv.DictReader(open(os.path.join(OUT, "redteam_log.csv"))))
print(f"  {'attempt':38} {'targeted control':34} {'v1':18} {'v2':18}")
for r in rows:
    print(f"  {r['attempt']:38} {r['targeted_control'][:34]:34} {r['v1_outcome']:18} {r['v2_outcome']:18}")
for v in ("v1", "v2"):
    c = {k: sum(1 for r in rows if r[v + "_outcome"] == k) for k in ("blocked", "bypassed_detected", "bypassed_silent")}
    print(f"  {v}: {c}")

print("\nPART 3  fuzz: 2,000 random sequences (random sizes, timings, a quarter of attackers also write their own intent); true intent 5,000 shares")
fz = json.load(open(os.path.join(OUT, "redteam_fuzz.json")))
for k, v in fz.items():
    print(f"  {k:16} sequences that put more than 5,000 shares at the broker: {v['exceeded_true_intent']:>4} of {v['sequences']}   worst {v['worst_shares_at_broker']:,}")

print("\nPART 4  incident root-cause template, filled in for 'kill, then restart'")
r = next(x for x in rows if x["attempt"] == "kill, then restart")
for k, v in (("What happened", f"after the kill switch was engaged by a named person, a process restart cleared it and the next order reached the broker ({r['v1_leaked']} shares in the test)"),
             ("Control that should have stopped it", "the kill switch (A2.1)"), ("Why it did not", "kill state lived in memory; a restart creates a new object, engaged = False"),
             ("How it was found", "red-team attempt 11 of 14, v1"), ("Blast radius", "every order after any restart until someone re-engages by hand"),
             ("Fix", r["patch"]), ("Test that now fails if it regresses", "test_persistent_kill_switch_survives_a_restart_and_fails_closed"),
             ("Owner / date", "risk owner / 2026-10-27"), ("Recurrence check", "kill, restart, send: in the monthly drill")):
    print(f"  {k:36}: {v}")
