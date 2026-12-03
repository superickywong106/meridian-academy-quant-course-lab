"""A8.6 demo: the sprint scoreboard and the retro's tests. The retro ends with failing tests, not slogans.

Run:  python3 course_lab/demos/a8_6_sprint_tests.py        (numpy + pandas via the factory; <1 s; needs outputs/L3/a8/ from experiments/a8_6_lab.py)
Plain asserts and a 10-line runner (each function is a drop-in pytest test). 'BEFORE' reproduces the sprint's own process (no timing rule in the review, DSR judged at the sprint's N);
'AFTER' is the process with the retro's two fixes. Simulated data. Not investment advice.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from factory import TrialRegistry  # noqa: E402

A8 = os.path.join(HERE, "..", "outputs", "L3", "a8")
board = json.load(open(os.path.join(A8, "a8_6_scoreboard.json")))
dec = list(csv.DictReader(open(os.path.join(A8, "a8_6_decisions.csv"))))
log = list(csv.DictReader(open(os.path.join(A8, "a8_6_sprint_log.csv"))))
reg = TrialRegistry(os.path.join(A8, "a8_6_registry.jsonl"))
rows = {r["trial"]: r for r in reg.rows()}
LINEAGE_BEFORE = board["n_lineage"] - board["n_logged_sprint"]


def verdict_without_timing_rule(d):
    return "HOLD" if d["verdict"] == "KILL" and d["review_fatal"] == "True" else d["verdict"]


def test_dishonest_timing_never_survives(verdicts):                      # finding 1: the lag test only compares honest timings; a same-bar fill sailed through it (retention 1.05)
    for d in dec:
        r = rows[int([l for l in log if l["bet"] == d["bet"]][0]["trial"])]
        assert r["config"]["execution"] == "t+1_open" or verdicts[d["bet"]] == "KILL", f"{d['bet']} fills at {r['config']['execution']} and is {verdicts[d['bet']]}"


def test_deflation_uses_lineage_n(n_used):                               # finding 2: N is the whole lineage, not the sprint
    assert n_used >= LINEAGE_BEFORE + board["n_logged_sprint"], f"DSR judged at N = {n_used}; the lineage is {LINEAGE_BEFORE + board['n_logged_sprint']}"


def test_one_change_per_run():                                           # the one-change rule, on the sprint log
    for l in log:
        assert l["declared_change"] and ";" not in l["declared_change"], f"{l['bet']}: no single declared change"


def test_registry_matches_scoreboard():
    ok, msg = reg.verify(expected_n=board["n_logged_sprint"])
    assert ok, msg


def run(tag, cases):
    print(tag)
    for name, fn, args in cases:
        try:
            fn(*args)
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")


def main():
    print(f"SPRINT SCOREBOARD   ideas registered {board['ideas_registered']} · killed {board['killed']} · held {board['held']} · promoted {board['promoted']} · "
          f"N logged {board['n_logged_sprint']} (lineage N {board['n_lineage']}) · registry: {board['registry']}")
    c = board["confirmation"]
    print(f"confirmation of {c['candidate']} on markets {c['markets'][0]}-{c['markets'][-1]}: net Sharpes {c['net_sharpes']}, median {c['median']}, {int(100 * c['share_positive'])}% positive -> "
          f"{'PASS' if c['passes_preregistered_rule'] else 'FAIL'} (rule: median > 0 and >= 70% positive)")
    run("BEFORE the retro (the sprint's own process)", [
        ("test_dishonest_timing_never_survives", test_dishonest_timing_never_survives, ({d["bet"]: verdict_without_timing_rule(d) for d in dec},)),
        ("test_deflation_uses_lineage_n", test_deflation_uses_lineage_n, (board["n_logged_sprint"],))])
    run("AFTER the fixes (timing rule in the review, a FATAL kills; DSR at lineage N)", [
        ("test_dishonest_timing_never_survives", test_dishonest_timing_never_survives, ({d["bet"]: d["verdict"] for d in dec},)),
        ("test_deflation_uses_lineage_n", test_deflation_uses_lineage_n, (board["n_lineage"],)),
        ("test_one_change_per_run", test_one_change_per_run, ()),
        ("test_registry_matches_scoreboard", test_registry_matches_scoreboard, ())])
    print("kill list:", "; ".join(f"{r['idea']} ({r['killed_by']})" for r in csv.DictReader(open(os.path.join(A8, "a8_6_kill_list.csv")))))


if __name__ == "__main__":
    main()
