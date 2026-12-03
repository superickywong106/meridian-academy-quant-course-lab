"""I10.5 demo: the pre-flight as a script that exits non-zero.

Run (standard library + the repo's factory package for registry checks; run the I10 experiments first):
    python3 course_lab/demos/i10_5_preflight.py ; echo "exit code $?"
Checks 1-7 and 11 are machine checks. 8 and 9 look for a signed file. 10 reads what the dossier says is not modelled. Any FAIL -> exit code 1.
Simulated data. Not investment advice.
"""
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LAB = os.path.join(ROOT, "course_lab")
OUT = os.path.join(LAB, "outputs", "L2", "i10")
sys.path.insert(0, LAB)
res = []


def rec(n, name, ok, detail):
    res.append((n, name, "PASS" if ok else "FAIL", detail))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


pre = json.load(open(os.path.join(OUT, "preregistration.json")))
rec(1, "policy-v1 and v1.1 equal the pre-registered hashes", sha(os.path.join(LAB, "demos", "i10_2_policy_v1_1.yaml")) == pre["policy_v1_1_sha256"] and sha(os.path.join(LAB, "demos", "i2_6_policy_v1.yaml")) == pre["policy_v1_sha256"], f"v1.1 {pre['policy_v1_1_sha256'][:12]}")
fz = json.load(open(os.path.join(OUT, "freeze_2026-10-27.json")))
import csv  # noqa: E402
vr = next(csv.DictReader(open(os.path.join(OUT, "freeze_universe_variants.csv"))))
rec(2, "frozen universe hash is the one the variants table calls 'pass'", vr["guard"] == "pass" and vr["sha256_12"] == fz["universe"]["sha256_12"], fz["universe"]["sha256_12"])
from factory import TrialRegistry  # noqa: E402
msgs = [TrialRegistry(os.path.join(OUT, f)).verify()[1] for f in ("trials_i10_2.jsonl", "freeze_log.jsonl")]
rec(3, "registries verify", all("intact" in m for m in msgs), "; ".join(msgs))
unpinned = {}
for f in sorted(glob.glob(os.path.join(LAB, "experiments", "i10_*.py"))) + [os.path.join(LAB, "experiments", "i8_book.py")]:
    doc = open(f).read().split('"""')[1]
    bad = re.findall(r"--with ([A-Za-z\-]+)(?=\s|\\|$)", doc)
    if bad:
        unpinned[os.path.basename(f)] = bad
rec(4, "every --with in a run command is pinned", not unpinned, "unpinned: " + "; ".join(f"{k}: {','.join(v)}" for k, v in unpinned.items()) if unpinned else "all pinned")
pat = re.compile(r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|(?i:api[_-]?key|secret|token)\s*[=:]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"])")
hits = []
for f in glob.glob(os.path.join(LAB, "**", "*.*"), recursive=True):
    if "outputs" in f or f.endswith((".parquet", ".pyc", ".lock")) or os.path.isdir(f):
        continue
    try:
        for i, l in enumerate(open(f, encoding="utf-8"), 1):
            if pat.search(l):
                hits.append(f"{os.path.relpath(f, ROOT)}:{i}")
    except (UnicodeDecodeError, OSError):
        pass
rec(5, "secret scan of course_lab/ (patterns for cloud keys, sk- keys, key=... strings)", not hits, f"{len(hits)} hit(s) {hits[:3]}")
env_keys = [k for k in os.environ if re.search(r"(IBKR|ALPACA|FUTU|TIGER|LONGBRIDGE|BROKER).*(KEY|SECRET|TOKEN)", k)]
rec(6, "no trading-scope key names in the environment", not env_keys, f"{len(env_keys)} found")
ps = json.load(open(os.path.join(LAB, "outputs", "L2", "i9", "parity_summary.json")))
rec(7, "research-live parity summary present", bool(ps), f"keys: {', '.join(list(ps)[:4])}")
rec(8, "kill-path worksheet signed (killpath_review.md)", os.path.exists(os.path.join(OUT, "killpath_review.md")), "file absent: the kill path is drawn in Course 3, lesson A1.1")
so = os.path.join(OUT, "signoff.json")
names = set(json.load(open(so)).values()) if os.path.exists(so) else set()
rec(9, "second reviewer signed (two different names)", len(names) >= 2, f"{len(names)} name(s) in signoff.json")
d = json.load(open(os.path.join(OUT, "dossier.json")))
rec(10, "borrow, financing, short-sale eligibility modelled", False, "not modelled (freeze rules, dossier, book page v2): a blocker for any live short book")
rec(11, "verdict allows the stage asked for (paper)", all(c["verdict"] in ("HOLD", "PROMOTE") for c in d["candidates"]), "HOLD allows paper and shadow only")
for n, name, r, det in res:
    print(f"{n:>2} {r:4} {name:78s} {det}")
fails = [n for n, _, r, _ in res if r == "FAIL"]
print(f"\n{len(fails)} FAIL(s): checks {fails}. Research-ready: yes. Live-ready: no.")
sys.exit(1 if fails else 0)
