"""A8.2 demo: a rules-based promotion/demotion committee that reads files, a dissent log, and the solo version (memo + 24-hour cool-off).

Run:  python3 course_lab/demos/a8_2_committee_vote.py        (python3 standard library + the factory's append-only log; <1 s; deterministic)
Writes course_lab/outputs/L3/a8/a8_2_dissent_log.jsonl and a8_2_minutes_example.md (fixed clock 2026-11-04). Re-running regenerates them byte for byte.
Reads: outputs/L2/i10/dossier_table.csv, outputs/L2/i8/book_summary.json, outputs/L3/a5/lab_pack.json and capacity_memo.csv, outputs/L3/a1/chaos_matrix.csv, outputs/L2/i10/redteam_summary.json.
The four members are RULES, written down before the agenda (see MEMBERS). Nobody 'argues'. A member with no evidence file votes HOLD (no file, no vote).
The log reuses factory.TrialRegistry as a generic hash-chained append-only file; it is NOT a trial registry and does not touch any N.
Simulated data. Not investment advice.
"""
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from factory import TrialRegistry  # noqa: E402  (read-only)

OUT = os.path.join(HERE, "..", "outputs")
A8 = os.path.join(OUT, "L3", "a8")
os.makedirs(A8, exist_ok=True)
CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
AGENDA = [("momentum 120/5 sleeve", "mom_120_5_sleeve"), ("event drift sleeve", "event_drift_sleeve"), ("I8.6 book", "i86_winners_book")]


def dossier(name):
    return [r for r in csv.DictReader(open(os.path.join(OUT, "L2", "i10", "dossier_table.csv"))) if r["candidate"] == name]


def evidence(name):
    rows = dossier(name)
    kills = [r for r in rows if r["kind"] == "kill" and r["status"].startswith("FAIL")]
    bad = [r for r in rows if r["kind"] == "promote" and (r["status"].startswith("FAIL") or r["status"].startswith("OPEN"))]
    if kills:
        return "KILL", f"{len(kills)} kill line(s) tripped: " + "; ".join(r["line"] for r in kills)
    if bad:
        return "HOLD", f"{len(bad)} promote line(s) not passed: " + "; ".join(f"{r['line'].split(' (')[0]} [{r['status'].split(':')[0]}]" for r in bad)
    return "PROMOTE", "every promote line passes"


def confirmation(name):
    r = [x for x in dossier(name) if "confirmation" in x["line"]][0]
    return ("PROMOTE", "pre-registered confirmation passed") if r["status"] == "pass" else ("HOLD", "confirmation " + r["status"].split(":")[0])


def skeptic(_):
    s = json.load(open(os.path.join(OUT, "L2", "i10", "redteam_summary.json")))["real_v2"]
    return ("PROMOTE" if s["fatal"] == 0 else "HOLD"), f"fresh-session review: {s['fatal']} fatal, {s['fix']} fix, {s['note']} note; {s['not_checked']} rubric items NOT CHECKED (caveat, not a veto)"


def operations(_):
    rows = list(csv.DictReader(open(os.path.join(OUT, "L3", "a1", "chaos_matrix.csv"))))
    rows = [r for r in rows if r["fault"] != "clean"]
    manual = [r["fault"] for r in rows if r["desk_recovered_without_manual_action"] != "True"]
    return ("PROMOTE" if not manual else "HOLD"), f"{len(rows) - len(manual)} of {len(rows)} chaos faults recovered with no manual action; open: " + ", ".join(manual)


def capacity(key):
    if key == "i86_winners_book":
        t = json.load(open(os.path.join(OUT, "L2", "i8", "book_summary.json")))["capacity"]["tell_the_allocator_musd"]
        return "PROMOTE", f"memo exists: tell number US${t:.2f}m; first live size must sit inside it (synthetic dollars)"
    return "HOLD", "no capacity memo file for this strategy (no file, no vote)"


MEMBERS = [("Evidence", lambda n, k: evidence(n)), ("Confirmation", lambda n, k: confirmation(n)), ("Skeptic", lambda n, k: skeptic(n)),
           ("Operations", lambda n, k: operations(n)), ("Capacity", lambda n, k: capacity(k))]


def decide(votes):
    if any(v == "KILL" for v, _ in votes.values()):
        return "KILL"
    return "PROMOTE" if all(v == "PROMOTE" for v, _ in votes.values()) else "HOLD"


def main():
    log_path = os.path.join(A8, "a8_2_dissent_log.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
    log = TrialRegistry(log_path, clock=CLOCK)
    minutes = ["# Promotion committee minutes (worked example, simulated data)", "", "Date: 2026-11-04 · Chair: rotating rule-engine · Quorum: all five rules · Rule: PROMOTE needs 5 of 5; any KILL line is a KILL; otherwise HOLD", ""]
    print("PROMOTION COMMITTEE 2026-11-04   rule: all five say PROMOTE, any KILL line is a KILL, otherwise HOLD (no file, no vote)")
    for name, key in AGENDA:
        votes = {m: fn(name, key) for m, fn in MEMBERS}
        out = decide(votes)
        print(f"\n{name}: Paper -> Live   =>  {out}")
        minutes += [f"## {name}: Paper -> Live => {out}", "", "| member | vote | evidence |", "|---|---|---|"]
        for m, (v, why) in votes.items():
            print(f"   {m:<13} {v:<8} {why}")
            minutes.append(f"| {m} | {v} | {why} |")
            if v != out:
                log.append(kind="dissent", item=name, member=m, vote=v, outcome=out, reason=why, scored_later=None)
        minutes.append("")
    # the demotion: mechanical, no vote
    pack = json.load(open(os.path.join(OUT, "L3", "a5", "lab_pack.json")))
    rules = json.load(open(os.path.join(OUT, "L3", "a5", "lab_rules.json")))
    fired = pack["aum_at_decision_musd"] > pack["tell_number_musd"]
    print(f"\na1_live_candidate (Live): resize rule '{rules['resize'].split(' -> ')[0]}': AUM {pack['aum_at_decision_musd']:.2f} vs tell {pack['tell_number_musd']:.2f} (US$m, synthetic) => "
          f"{'RESIZE to the tell number, no vote needed' if fired else 'no action'}")
    minutes += [f"## a1_live_candidate: demotion check => {'RESIZE' if fired else 'no action'}", "",
                f"Mechanical: AUM {pack['aum_at_decision_musd']:.2f} against tell number {pack['tell_number_musd']:.2f} (US$m, synthetic). The rule fired, so nobody votes.", ""]
    ok, msg = log.verify()
    print(f"\nDISSENT LOG: {log.n} entries, {msg}; head {log.anchor()[1]}")
    for r in log.rows():
        print(f"   #{r['trial']} {r['item']}: {r['member']} voted {r['vote']} against outcome {r['outcome']}")
    minutes += ["## Dissent log", "", f"{log.n} entries, hash-chained, head `{log.anchor()[1]}`. Each entry is scored later against what actually happened (column `scored_later`).", ""]
    open(os.path.join(A8, "a8_2_minutes_example.md"), "w").write("\n".join(minutes) + "\n")

    # the solo version: a pre-written memo plus a 24-hour cool-off
    print("\nSOLO VERSION: the memo is hashed when written; the decision is refused inside 24 hours, or if the memo changed")
    memo = "Promote only if t >= 3.0, DSR >= 0.95 at the registry N, 2x-cost Sharpe > 0, fresh-session review has 0 fatal findings. Kill if 2x-cost Sharpe <= 0."
    sha = hashlib.sha256(memo.encode()).hexdigest()[:12]
    written = datetime(2026, 11, 3, 9, 0)
    for label, decide_at, memo_now in (("decided next morning, memo untouched", datetime(2026, 11, 4, 10, 0), memo),
                                       ("decided 2 hours after the memo was written", datetime(2026, 11, 3, 11, 0), memo),
                                       ("memo edited after the result", datetime(2026, 11, 4, 10, 0), memo.replace("t >= 3.0", "t >= 2.0"))):
        hrs = (decide_at - written) / timedelta(hours=1)
        problems = ([f"only {hrs:.0f} h since the memo (needs 24)"] if hrs < 24 else []) + ([f"memo hash {hashlib.sha256(memo_now.encode()).hexdigest()[:12]} is not the one written ({sha})"] if hashlib.sha256(memo_now.encode()).hexdigest()[:12] != sha else [])
        print(f"   {label:<45} => {'REFUSED: ' + '; '.join(problems) if problems else 'allowed to decide'}")


if __name__ == "__main__":
    main()
