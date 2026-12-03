"""A8.3 demo: a link-rot audit for a research wiki, and the builder-is-not-the-attacker check on a kill ledger.

Run:  python3 course_lab/demos/a8_3_wiki_audit.py ; echo "exit code $?"     (python3 standard library; <1 s; exit 1 when it finds rot)
Reads the seeded example wiki in course_lab/demos/a8_3_wiki/ (planted rot, synthetic). Fixed clock 2026-11-04. Checks per note:
  front matter owner / reviewer / last_reviewed;  stale = not reviewed for more than 90 days (ILLUSTRATIVE house value);  every course_lab/ path mentioned exists;
  every run link `registry#trial@hash12` resolves in a registry file under outputs/L3/a8 (row exists and its hash starts with hash12);
  every `facts` line `id | value | file::key` still matches the file;  orphan = no other note links to it.
Part B reads kills.csv: builder and attacker must differ, evidence file must exist. Part A flags a one-owner wiki (bus factor 1).
"""
import csv
import json
import os
import re
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
ROOT = os.path.dirname(LAB)
WIKI = os.path.join(HERE, "a8_3_wiki")
TODAY = date(2026, 11, 4)
STALE_DAYS = 90
PATH_RE = re.compile(r"course_lab/[\w./\-]+\.(?:py|json|csv|md|jsonl)")


def front(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    fm = {}
    for ln in (m.group(1).splitlines() if m else []):
        k, _, v = ln.partition(":")
        fm[k.strip()] = v.strip()
    return fm


def get_key(path, key):
    d = json.load(open(os.path.join(ROOT, path)))
    for part in key.split("."):
        d = d[int(part)] if isinstance(d, list) else d[part]
    return d


def main():
    notes = {f: open(os.path.join(WIKI, f)).read() for f in sorted(os.listdir(WIKI)) if f.endswith(".md")}
    issues, owners = [], []
    linked = {t for txt in notes.values() for t in re.findall(r"\]\(([\w.]+\.md)\)", txt)}
    for f, txt in notes.items():
        fm = front(txt)
        if not fm.get("owner"):
            issues.append((f, "NO_OWNER", "no owner in the front matter"))
        else:
            owners.append(fm["owner"])
        age = (TODAY - date.fromisoformat(fm["last_reviewed"])).days if fm.get("last_reviewed") else None
        if age is None or age > STALE_DAYS:
            issues.append((f, "STALE", f"last reviewed {fm.get('last_reviewed')} ({age} days; limit {STALE_DAYS})"))
        for p in sorted(set(PATH_RE.findall(txt))):
            if not os.path.exists(os.path.join(ROOT, p)):
                issues.append((f, "BROKEN_PATH", p))
        for reg, trial, h in re.findall(r"([\w]+)#(\d+)@([0-9a-f]{12})", txt):
            rp = os.path.join(LAB, "outputs", "L3", "a8", reg + ".jsonl")
            rows = [json.loads(x) for x in open(rp)] if os.path.exists(rp) else []
            row = next((r for r in rows if r["trial"] == int(trial)), None)
            if row is None:
                issues.append((f, "DEAD_RUN_LINK", f"{reg}#{trial}: no such row"))
            elif not row["hash"].startswith(h):
                issues.append((f, "RUN_HASH_MISMATCH", f"{reg}#{trial}: row hash {row['hash'][:12]} is not {h}"))
        for fid, val, src in re.findall(r"^(\w+) \| ([^|]+) \| (\S+::\S+)$", txt, re.M):
            path, key = src.split("::")
            got = get_key(path, key)
            if abs(float(got) - float(val)) > 0.005 * max(1.0, abs(float(got))):
                issues.append((f, "STALE_NUMBER", f"{fid}: note says {val.strip()}, {path} says {got:.6g}"))
        if f != "index.md" and f not in linked:
            issues.append((f, "ORPHAN", "no note links here"))
    print(f"PART A  wiki audit, {len(notes)} notes, as of {TODAY}")
    for f, kind, why in issues:
        print(f"   {kind:<18} {f:<24} {why}")
    top = max(set(owners), key=owners.count)
    print(f"   owners: {dict((o, owners.count(o)) for o in set(owners))}; one person owns {100 * owners.count(top) // len(owners)}% of the notes with an owner -> knowledge bus factor 1" if len(set(owners)) == 1 else f"   owners: {set(owners)}")
    print(f"   {len(issues)} issues in {len({i[0] for i in issues})} of {len(notes)} notes")
    print("\nPART B  kill ledger (builder and attacker must be different people or agents; evidence must exist)")
    bad = 0
    for r in csv.DictReader(open(os.path.join(WIKI, "kills.csv"))):
        why = ([f"builder == attacker ({r['builder']})"] if r["builder"] == r["attacker"] else []) + ([f"evidence missing: {r['evidence']}"] if not os.path.exists(os.path.join(ROOT, r["evidence"])) else [])
        bad += bool(why)
        print(f"   {r['date']}  {r['idea']:<34} attacker {r['attacker']:<24} {'REJECTED: ' + '; '.join(why) if why else 'counts for the award'}")
    return 1 if issues or bad else 0


if __name__ == "__main__":
    sys.exit(main())
