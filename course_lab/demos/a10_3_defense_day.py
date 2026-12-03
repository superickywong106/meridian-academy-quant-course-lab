"""A10.3 demo: the adversarial scoreboard, plus one new attack run live (the second signature).

Run (python 3.12 + pandas; instant; run experiments/a10_capstone.py first, it re-runs every attack):
    python3 course_lab/demos/a10_3_defense_day.py
Part 1 prints the scoreboard written by the experiment. Part 2 runs check 9 as shipped in I10.5 (two different names) and as patched (roster ids, author not the only signer).
Simulated sandbox. Not investment advice.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import a10_capstone as A  # noqa: E402

df = pd.read_csv(os.path.join(A.OUT, "a10_3_scoreboard.csv"))
print("PART 1  scoreboard (final stack)")
print(df.groupby("family").final_stack.value_counts().unstack(fill_value=0).to_string())
print(f"\n{len(df)} attacks. Missed: {', '.join(df[df.final_stack.isin(['missed', 'bypassed_silent'])].attack)}")
print("\nPART 2  attack S10: the author signs twice under two spellings")
roster = {"A. Lee": "p1", "Alex Lee": "p1", "R. Chan": "p2"}
for label, names in (("author twice", ["A. Lee", "Alex Lee"]), ("author and a second person", ["A. Lee", "R. Chan"])):
    print(f"  {label:28s} check 9 as shipped: {'PASS' if A.second_signature_v1(names) else 'FAIL'}   patched: {'PASS' if A.second_signature_v2(names, roster, 'p1') else 'FAIL'}")
print("  (a friend who signs without reading passes both: that is a people problem, not a code problem)")
