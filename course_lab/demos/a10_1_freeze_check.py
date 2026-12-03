"""A10.1 demo: verify the dated capstone freeze, then show what a quiet edit does.

Run (python 3.12, standard library + the repo's factory package; instant; run experiments/a10_capstone.py first):
    python3 course_lab/demos/a10_1_freeze_check.py ; echo "exit code $?"
Checks: (1) the charter hash recomputed from the file equals the stored one; (2) the policy files equal the I10 pre-registration; (3) the freeze log chain is intact and equals the anchor.
Then it loosens one success line IN MEMORY and shows the hash no longer matches. Exit 2 = something changed after the freeze. Simulated data. Not investment advice.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LAB = os.path.join(ROOT, "course_lab")
sys.path.insert(0, LAB)
from factory import TrialRegistry  # noqa: E402

A10 = os.path.join(LAB, "outputs", "L3", "a10")
canon = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)          # noqa: E731
h12 = lambda o: hashlib.sha256(canon(o).encode()).hexdigest()[:12]                           # noqa: E731
f = json.load(open(os.path.join(A10, "a10_1_freeze_2026-11-05.json")))
body = {k: v for k, v in f.items() if k not in ("charter_sha256_12", "registry_anchor")}
pre = json.load(open(os.path.join(LAB, "outputs", "L2", "i10", "preregistration.json")))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()                              # noqa: E731
reg = TrialRegistry(os.path.join(A10, "a10_1_freeze_log.jsonl"))
ok_chain, msg = reg.verify()
rows = [("charter hash equals the file", h12(body) == f["charter_sha256_12"], f["charter_sha256_12"]),
        ("policy v1.1 equals the pre-registration", sha(os.path.join(LAB, "demos", "i10_2_policy_v1_1.yaml")) == pre["policy_v1_1_sha256"], pre["policy_v1_1_sha256"][:12]),
        ("freeze log chain intact", ok_chain, msg),
        ("log still holds the rows the freeze recorded", reg.n >= f["registry_anchor"][0], f"{reg.n} rows (anchor said {f['registry_anchor'][0]} at freeze; later rows are dated amendments)")]
for name, ok, det in rows:
    print(f"{'PASS' if ok else 'FAIL':4} {name:50s} {det}")
loose = json.loads(json.dumps(body))
loose["success_criteria"][0] = loose["success_criteria"][0].replace("0.50", "0.30")
print(f"\nquiet edit (0.50 -> 0.30 in success line 1): hash {h12(loose)} vs frozen {f['charter_sha256_12']} -> {'CHANGED' if h12(loose) != f['charter_sha256_12'] else 'same'}")
sys.exit(0 if all(r[1] for r in rows) else 2)
