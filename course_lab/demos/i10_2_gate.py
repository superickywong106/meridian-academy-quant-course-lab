"""I10.2 demo: gate-as-code. Exits 0 only if every candidate is PROMOTE, 1 on any HOLD or KILL, 2 if the policy file is not the one pre-registered.

Run (standard library only; reads course_lab/outputs/L2/i10/, so run course_lab/experiments/i10_gate.py first):
    python3 course_lab/demos/i10_2_gate.py --policy course_lab/demos/i10_2_policy_v1_1.yaml
    python3 course_lab/demos/i10_2_gate.py --selftest      # edit a copy of the policy after the fact: the gate must refuse
Simulated data. Not investment advice.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "L2", "i10")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def gate(policy_path):
    pre = json.load(open(os.path.join(OUT, "preregistration.json")))
    got = sha(policy_path)
    if got != pre["policy_v1_1_sha256"]:
        print(f"REFUSED: {os.path.basename(policy_path)} hash {got[:12]} is not the pre-registered {pre['policy_v1_1_sha256'][:12]}. Amend by dated version; never edit.")
        return 2
    d = json.load(open(os.path.join(OUT, "dossier.json")))
    print(f"policy-v1.1 adopted {pre['adopted_on']} | hash {got[:12]} matches the pre-registration | N = {d['n_for_dsr']} | registry: {d['registry']}")
    worst = 0
    for c in d["candidates"]:
        print(f"\n{c['candidate']}  ->  {c['verdict']}   ({len(c['blocking_lines'])} blocking line(s))")
        for l in c["lines"]:
            if l["status"] != "pass":
                print(f"   {l['status'][:60]:60s} {l['kind']:7s} {l['line']}")
        worst = max(worst, 0 if c["verdict"] == "PROMOTE" else 1)
    print(f"\nexit code {worst}")
    return worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        src = os.path.join(HERE, "i10_2_policy_v1_1.yaml")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "policy.yaml")
            shutil.copy(src, p)
            txt = open(p).read()
            open(p, "w").write(re.sub(r"(promote_only_if_tail_ratio_at_most:) 150", r"\1 400", txt))
            print("after-the-fact edit: tail limit 150 -> 400")
            sys.exit(gate(p))
    sys.exit(gate(a.policy or os.path.join(HERE, "i10_2_policy_v1_1.yaml")))
