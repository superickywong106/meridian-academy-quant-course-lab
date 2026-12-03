"""A10.6 demo: runway vs evidence in four lines, and a linter for the 90-day plan (stop date, extension criteria, three wins).

Run (python 3.12, standard library; instant):
    python3 course_lab/demos/a10_6_plan_lint.py                      # worked example, two built-in plans
    python3 course_lab/demos/a10_6_plan_lint.py docs/plan_90d.md     # your plan; exit 1 = fix first
Part 1 [MATH]: years to t = 2 is (2 / Sharpe)^2; runway ILLUSTRATIVE (24 months). The linter checks structure, not wisdom. Not investment advice.
"""
import datetime as dt
import re
import sys


def lint(text, today=dt.date(2026, 11, 5)):
    out = []
    m = re.search(r"STOP DATE:\s*(\d{4}-\d{2}-\d{2})", text)
    d = dt.date.fromisoformat(m.group(1)) if m else None
    out.append(("stop date is an ISO date after today", bool(d and d > today)))
    out.append(("stop date is within 24 months", bool(d and (d - today).days <= 730)))
    out.append(("extension criteria written (1 to 3 lines)", 1 <= len(re.findall(r"^\s*-\s*(?:EXTENSION|criterion)[^\n]*⟨?", text, re.M)) + len(re.findall(r"^- \d\) ", text, re.M)) <= 3 or "EXTENSION CRITERIA" in text and "⟨" not in text.split("EXTENSION CRITERIA")[1].split("\n")[0]))
    out.append(("no unfilled placeholders", "⟨" not in text))
    out.append(("three wins named (research, live-ops, risk-and-process)", all(k in text.lower() for k in ("research", "live-ops", "risk"))))
    out.append(("no promised return", not re.search(r"expected return|target return|\d+\s*%\s*(a|per)\s*(year|month)", text, re.I)))
    return out


GOOD = """STOP DATE: 2027-09-30
- EXTENSION CRITERIA: gap inside the card; process score at least 10 of 12; no unowned FAIL
research win: replication log with 3 rows. live-ops win: paper rung with daily reconciliation. risk win: contract signed."""
BAD = """STOP DATE: ⟨date⟩
research: improve the model. Target return 30% a year."""
print("PART 1  evidence time, years to t = 2 at a true Sharpe of:")
for s in (0.5, 1.0, 1.06, 1.5):
    print(f"   {s:4.2f} -> {(2 / s) ** 2:5.1f} years   (a 24-month runway reaches t = {s * (24 / 12) ** 0.5:.2f})")
print(f"   Sharpe needed for t = 2 inside 24 months: {2 / (24 / 12) ** 0.5:.2f}")
if len(sys.argv) > 1:
    res = lint(open(sys.argv[1]).read())
    for n, ok in res:
        print(f"  {'PASS' if ok else 'FAIL':4} {n}")
    sys.exit(0 if all(ok for _, ok in res) else 1)
for name, t in (("BAD plan", BAD), ("GOOD plan", GOOD)):
    print(f"--- {name}")
    for n, ok in lint(t):
        print(f"  {'PASS' if ok else 'FAIL':4} {n}")
