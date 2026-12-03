"""I10.3 demo: the new-hire test for the Research Ops Manual.

Run (standard library only; run course_lab/experiments/i10_freeze.py and i10_gate.py first):
    python3 course_lab/demos/i10_3_new_hire_test.py [path/to/manual.md]
It checks (1) every course_lab/ path the manual cites exists, (2) every line of its `facts` block against the file it names, (3) it runs the manual's own promotion
command (marked `# run-in-test`) and checks the verdicts match the dossier, and (4) --selftest: a manual with one wrong number must FAIL (a check that never fails is decoration).
Simulated data. Not investment advice.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT = os.path.join(ROOT, "course_lab", "templates", "research_ops_manual.md")


def lookup(obj, dotted):
    for k in dotted.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def check(path):
    text = open(path, encoding="utf-8").read()
    fails = []
    paths = sorted(set(re.findall(r"course_lab/[\w./\-]+\.(?:jsonl|json|py|csv|md|yaml|lock)", text)))
    missing = [p for p in paths if not os.path.exists(os.path.join(ROOT, p))]
    fails += [f"path not found: {p}" for p in missing]
    print(f"1 paths cited: {len(paths)}; missing: {len(missing)}")
    block = re.search(r"```facts\n(.*?)```", text, re.S).group(1).strip().splitlines()
    ok = 0
    for line in block:
        fid, want, src = [s.strip() for s in line.split("|")]
        if src.startswith("sha256_12:"):
            got = hashlib.sha256(open(os.path.join(ROOT, src[10:]), "rb").read()).hexdigest()[:12]
        else:
            f, key = src.split("::")
            got = lookup(json.load(open(os.path.join(ROOT, f))), key)
        same = (str(got) == want) or (isinstance(got, float) and abs(got - float(want)) < 0.006)
        ok += same
        if not same:
            fails.append(f"fact {fid}: manual says {want}, file says {got}")
    print(f"2 facts checked against their files: {ok} of {len(block)}")
    cmd = re.search(r"COMMAND: `([^`]+)`\s+# run-in-test", text).group(1)
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
    verdicts = re.findall(r"^(.+?)\s+->\s+(\w+)", r.stdout, re.M)
    d = json.load(open(os.path.join(ROOT, "course_lab/outputs/L2/i10/dossier.json")))
    same = [(c["candidate"], c["verdict"]) for c in d["candidates"]] == verdicts
    print(f"3 ran the manual's command (exit {r.returncode}); verdicts reproduced: {verdicts}; match the dossier: {same}")
    if not same or r.returncode not in (0, 1):
        fails.append("promotion decision not reproduced")
    return fails


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        t = open(DEFAULT, encoding="utf-8").read().replace("n_book | 314", "n_book | 7")
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
            f.write(t)
        fl = check(f.name)
        print("selftest (a manual that says N = 7):", "caught" if fl else "NOT CAUGHT", fl)
        sys.exit(0 if fl else 1)
    fl = check(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    print("RESULT:", "FAIL " + str(fl) if fl else "pass: a new hire can reproduce the decision from the manual")
    sys.exit(1 if fl else 0)
