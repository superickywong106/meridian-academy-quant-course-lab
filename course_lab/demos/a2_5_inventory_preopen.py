"""A2.5 demo: the model inventory, the pre-open gate, change control, and the prompt-variation test.

Run (numpy + pandas; PyYAML not needed; Python 3.12):
    python3 course_lab/experiments/a2_5_model_risk.py   # once, writes the silent-change table
    python3 course_lab/demos/a2_5_inventory_preopen.py
Part 1  the inventory one-liner: ID, owner, materiality tier, last validated, kill switch (ILLUSTRATIVE entries for Alex's desk)
Part 2  the pre-open gate: a live process reports the hash of what it is running. One model was edited in a notebook; one component is not on the list at all
Part 3  what the silent edit did, from course_lab/outputs/L3/a2/model_silent_change.csv ([SIM], Ground-Truth Market, T+1 open, spread-only costs)
Part 4  change control: a ticket and a second person move the approved hash and RE-OPEN validation; an independent sign-off lets the open proceed; retire-on-breach
Part 5  an LLM component must survive rewording: a SIMULATED keyword scorer (no model is called) fails the prompt-variation test
The tier cadences (90 / 180 / 365 days) are a design choice, not a number from SR 26-2, PRA SS1/23 or any regulator. Simulated data. Not investment advice.
"""
import os
import sys
from datetime import date, datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from riskdesk.checks import StrategyHalt                                                  # noqa: E402
from riskdesk.modelrisk import CADENCE_DAYS, ChangeRequest, Inventory, ModelEntry, apply_change, prompt_variation_test, retire   # noqa: E402

TODAY, NOW = date(2026, 10, 27), datetime(2026, 10, 27, 7, 0, tzinfo=timezone.utc)
P = {"lookback": 120, "skip": 5, "every": 21, "buffer": 1.0, "frac": 0.1, "gross": 2.0}
inv = Inventory()
inv.add(ModelEntry("M01", "momentum rule 120/5", "rule", "Alex", 1, P, "1", "Morgan", date(2026, 9, 14), "strategy halt: mom"))
inv.add(ModelEntry("M03", "cost model", "rule", "Alex", 2, {"y": 0.5}, "1", "Morgan", date(2026, 2, 20), "strategy halt: mom"))
inv.add(ModelEntry("M04", "LightGBM ranker", "ml", "Alex", 1, {"model": "lgbm"}, "1", "Alex", date(2026, 10, 26), "revert to ridge", "shadow"))
inv.add(ModelEntry("M05", "LLM headline scorer", "llm", "Alex", 2, {"model": "pinned-id", "prompt": "p1"}, "1", "", None, "", "shadow"))
inv.add(ModelEntry("T01", "AI coding assistant", "ai_tool", "Alex", 3, {"permissions": "read-only + tests"}, "1", "Morgan", date(2026, 6, 1), "hooks + permissions"))
print(f"PART 1  inventory, tier cadence in days {CADENCE_DAYS}")
for e in inv.entries.values():
    print("  " + e.oneliner())

print("\nPART 2  pre-open gate")
live = {"M01": dict(P, lookback=60), "M03": {"y": 0.5}, "X99": {"job": "headline cache from a notebook"}}
code, fs = inv.preopen_gate(TODAY, live_params=live)
for f in fs:
    print(f"  {f.severity.upper():4} {f.code:20} {f.model_id}  {f.detail}")
print(f"  exit code {code}  ({'the open does not start' if code else 'clear to open'}; shadow models are findings, not blockers)")

print("\nPART 3  what the unreviewed edit did")
t = pd.read_csv(os.path.join(HERE, "..", "outputs", "L3", "a2", "model_silent_change.csv"))
for _, r in t.iterrows():
    print(f"  {r.edit:52} net Sharpe {r.net_sharpe:>5.2f}  turnover {r.turnover_x_per_year:>5.1f}x  cost drag {r.cost_drag_pct_per_year:>4.2f}%/yr  maxDD {r.max_dd_pct:>6.1f}%  gate: {r.pre_open_hash_gate}")

print("\nPART 4  change control")
inv2 = Inventory()
inv2.add(ModelEntry("M01", "momentum rule 120/5", "rule", "Alex", 1, P, "1", "Morgan", date(2026, 9, 14), "strategy halt: mom"))
new = dict(P, lookback=60)
for label, cr in (("no ticket", ChangeRequest("M01", new, "Alex", reviewer="Morgan")), ("self-review", ChangeRequest("M01", new, "Alex", reviewer="Alex", ticket="T-1"))):
    try:
        apply_change(inv2, cr, NOW)
    except PermissionError as e:
        print(f"  {label:12} -> refused: {e}")
apply_change(inv2, ChangeRequest("M01", new, "Alex", reviewer="Morgan", ticket="T-2"), NOW)
c1, f1 = inv2.preopen_gate(TODAY, live_params={"M01": new})
print(f"  ticket T-2 + second person -> approved hash moved; pre-open exit {c1}: {[f.code for f in f1]}  (the hash matches, the validation is gone)")
inv2.entries["M01"].validator, inv2.entries["M01"].last_validated = "Morgan", TODAY
print(f"  independent sign-off recorded -> pre-open exit {inv2.preopen_gate(TODAY, live_params={'M01': new})[0]}")
halt = StrategyHalt()
retire(inv2, "M01", "validation failed: net Sharpe below the approved band", "Morgan", NOW, halt)
print(f"  retire-on-breach: status {inv2.entries['M01'].status}, strategy halt {halt.halted}, log {inv2.log[-1][1:]}")

print("\nPART 5  prompt-variation test on a SIMULATED scorer (a keyword rule standing in for an LLM; no model is called)")
NEG = {"weak", "miss", "cut", "slump"}
scorer = lambda text: "neg" if any(w in text.lower().split() for w in NEG) else "pos"       # noqa: E731
SYN = {"weak": ["soft", "subdued", "weak", "lacklustre", "tepid"], "miss": ["fall short of", "disappoint", "miss", "undershoot", "trail"]}
def reword(text, k):
    for w, alts in SYN.items():
        text = text.replace(w, alts[k % len(alts)])
    return ("reportedly, " if k % 2 else "") + text
heads = ["demand looks weak into the quarter", "analysts expect results to miss estimates", "management raised the dividend", "orders are weak in europe"]
r = prompt_variation_test(scorer, heads, reword, n_variants=5, min_agreement=0.9)
print(f"  {r['pairs']} reworded pairs, agreement {r['agreement']:.0%}, threshold 90% -> {'PASS' if r['passes'] else 'FAIL'}")
print(f"  example flip: {r['example_flip'][0]!r} ({r['example_flip'][2]}) -> {r['example_flip'][1]!r} ({r['example_flip'][3]})")
