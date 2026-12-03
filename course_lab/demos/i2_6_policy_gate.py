"""I2.6 demo: print the dossier. Reads the frozen policy and the lab's evidence, prints one pass/fail table per candidate.

Run (numpy not needed; Python 3.12), after `python3 course_lab/experiments/i2_rescore.py`:
    python3 course_lab/demos/i2_6_policy_gate.py
The gate function below is the whole policy engine: thresholds come from the YAML file, not from the code.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
import i2_common as C  # noqa: E402

policy = C.parse_flat_yaml(os.path.join(HERE, "i2_6_policy_v1.yaml"))
res = json.load(open(os.path.join(C.OUT, "rescore_verdict.json")))
print(f"{policy['policy']}  frozen {policy['frozen_on']}  | baseline Sharpe {policy['evaluation']['baseline_sharpe']}  | N from registry = {res['n_registry']}\n")
for c in res["candidates"]:
    print(f"{c['name']}  ->  {c['verdict']}")
    for g in c["gates"]:
        mark = "pass" if g["passed"] else "FAIL"
        print(f"   {mark}  {g['kind']:7s} {g['gate']:42s} {g['value']:>8}   (threshold {g['threshold']})")
    print(f"   failed: {len(c['failed_gates'])}  {c['claim']}\n")
