"""A5.4 demo: the lifecycle state machine and the state table, with a retire-by date that must be renewed with evidence.

Run:  python3 course_lab/demos/a5_4_lifecycle_states.py     (python3 standard library only; <1 s; deterministic)
State table: sqlite3 here so it runs anywhere; in production the same table lives in DuckDB or in MLflow tags (same columns).
Clock is FIXED at 2026-11-04. Strategy names are the course's own books. Retire-by dates are ILLUSTRATIVE house choices EXCEPT 2027-01-26, which is the
I10 review date of the paper-book HOLD (course_lab/outputs/L2/i10/freeze_2026-10-27.json). Carrying costs are ILLUSTRATIVE synthetic numbers.
Legal moves: Research->Paper->Live->Scaled, any state ->Retired, Scaled->Live (a demotion), Live->Paper (a demotion). Everything else raises.
"""
import sqlite3
from datetime import date

TODAY = date(2026, 11, 4)
LEGAL = {("Research", "Paper"), ("Paper", "Live"), ("Live", "Scaled"), ("Scaled", "Live"), ("Live", "Paper")} | {(s, "Retired") for s in ("Research", "Paper", "Live", "Scaled")}
db = sqlite3.connect(":memory:")
db.execute("create table state (name text primary key, state text, retire_by text, evidence text, cap_musd real, carry_k_per_month real)")
db.execute("create table history (name text, frm text, to_ text, on_ text, why text)")
rows = [("i86_winners_book", "Paper", "2027-01-26", "course_lab/outputs/L2/i10/dossier.md", 0.0, 3.0),
        ("mom_120_5_sleeve", "Paper", "2027-01-26", "course_lab/outputs/L2/i10/dossier.md", 0.0, 1.5),
        ("a1_live_candidate", "Live", "2027-02-01", "course_lab/outputs/L3/a5/lab_pack.json", 2.9, 2.0),
        ("old_reversal_5d", "Live", "2026-09-30", "", 1.0, 4.0)]
db.executemany("insert into state values (?,?,?,?,?,?)", rows)


def move(name, to, why):
    (cur,) = db.execute("select state from state where name=?", (name,)).fetchone()
    if (cur, to) not in LEGAL:
        raise ValueError(f"{name}: {cur} -> {to} is not a legal move")
    db.execute("update state set state=? where name=?", (to, name))
    db.execute("insert into history values (?,?,?,?,?)", (name, cur, to, TODAY.isoformat(), why))


def renew(name, new_date, evidence):
    if not evidence:
        raise ValueError(f"{name}: a retire-by date is renewed with an evidence file, not with a sentence")
    db.execute("update state set retire_by=?, evidence=? where name=?", (new_date, evidence, name))


print(f"STATE TABLE   as of {TODAY}")
print(f"{'strategy':<20} {'state':<9} {'retire_by':<11} {'days left':>9}  flag")
for n, s, rb, ev, cap, carry in db.execute("select * from state order by retire_by"):
    left = (date.fromisoformat(rb) - TODAY).days
    flag = "ZOMBIE: past its date, no renewal" if left < 0 else ("renew with evidence this month" if left <= 90 else "ok")
    print(f"{n:<20} {s:<9} {rb:<11} {left:9d}  {flag}")
for label, fn in (("Paper -> Scaled", lambda: move("i86_winners_book", "Scaled", "skip")),
                  ("renew with no evidence", lambda: renew("old_reversal_5d", "2027-06-30", ""))):
    try:
        fn()
    except ValueError as e:
        print(f"REFUSED  {label}: {e}")
move("old_reversal_5d", "Retired", "past retire-by, no evidence file")
carry = db.execute("select sum(carry_k_per_month) from state where state != 'Retired'").fetchone()[0]
print(f"retired old_reversal_5d: carrying cost removed 4.0k/month; remaining 'carry' on the table 3 strategies = {carry:.1f}k/month (ILLUSTRATIVE)")
print("history:", db.execute("select name, frm, to_, on_ from history").fetchall())
