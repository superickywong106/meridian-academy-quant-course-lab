"""I10.4 demo: print the red-team attack from the saved files, then re-run one check live.

Run (pandas only; run course_lab/experiments/i10_redteam.py first):
    python3 course_lab/demos/i10_4_redteam.py
Part 1 the real book pack against the rubric (FOUND rows, with disposition fatal / fix / note) · Part 2 nine planted flaws, which the harness caught and which it missed ·
Part 3 the pack after fixes · Part 4 the canary scoreboard to fill in with your own AI reviewer and human. This harness is NOT an AI reviewer; no catch rate for AI reviewers is claimed.
Simulated data. Not investment advice.
"""
import json
import os

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L2", "i10")
pd.set_option("display.width", 220, "display.max_colwidth", 100)
s = json.load(open(os.path.join(OUT, "redteam_summary.json")))
v1 = pd.read_csv(os.path.join(OUT, "redteam_real_v1.csv")).fillna("")
print("PART 1  the real pack, before fixes:", s["real_v1"])
print(v1[v1.status != "NOT PRESENT"][["id", "status", "disposition", "evidence"]].to_string(index=False))
print("\nPART 2  nine planted flaws:", f"caught {s['seeded']['caught']} of {s['seeded']['planted']}; missed: {s['seeded']['missed']}")
for k, v in s["seeded"]["caught_map"].items():
    print(f"   {'CAUGHT' if v else 'MISSED':7s}{k}")
print("\nPART 3  after fixes:", s["real_v2"])
print("\nPART 4  canary scoreboard (fill in with your own stack)")
print(f"   {'planted flaw':45s}{'harness':>9}{'AI reviewer':>13}{'human':>8}")
for k, v in s["seeded"]["caught_map"].items():
    print(f"   {k:45s}{int(v):>9}{'   ____':>13}{'  ____':>8}")
