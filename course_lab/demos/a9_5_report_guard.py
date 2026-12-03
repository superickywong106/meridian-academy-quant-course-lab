"""A9.5 demo: a report guard. Lanes never merge, hypothetical results are labelled, the worst drawdown comes first, and the trial count is stated.

Run (standard library only; Python 3.12):
    python3 course_lab/demos/a9_5_report_guard.py

NOT legal, tax or regulatory advice. This is a house-rules checker for OUR OWN reports. It does not know what any regulator requires of you: the SEC Marketing Rule and GIPS
are [FACT-TBC] in this course (awareness only, UNVERIFIED in R3). Ask counsel what rules apply to your pitch. The two example reports are invented around the simulated desk numbers
in outputs/L3/a9/a9_5_summary.json; the trial count 319 is the lineage N in outputs/L3/a8/a8_6_scoreboard.json. Simulated. Not investment advice.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "L3")
LANES = {"BACKTEST", "PAPER", "LIVE"}


# ---------------------------------------------------------------- the code on screen
def check(report):
    """Return the list of house-rule failures. An empty list means 'passes our rules', not 'is compliant'."""
    fails = []
    lanes = {s["lane"] for s in report["series"]}
    if any(s["lane"] not in LANES for s in report["series"]):
        fails.append("every series needs a lane tag: BACKTEST, PAPER or LIVE")
    if any(len(s.get("splice_of", [])) > 1 for s in report["series"]):
        fails.append("a series is spliced from more than one lane: lanes never merge")                      # ◀ no splices
    for s in report["series"]:
        if s["lane"] in ("BACKTEST", "PAPER") and "hypothetical" not in s["label"].lower():
            fails.append(f"{s['lane']} series is not labelled hypothetical")                                 # ◀ label it
    if "LIVE" not in lanes and not any("no live record" in x.lower() for x in report["sections"]):
        fails.append("no LIVE lane and no 'No live record yet' line: say so, do not leave the reader to infer it")
    first = report["sections"][0].lower()
    if "drawdown" not in first:
        fails.append("the worst drawdown is not the first thing shown")                                      # ◀ worst first
    if not report.get("variants_tried"):
        fails.append("number of variants tried is missing")
    if re.search(r"guarantee|risk-free|can't lose|cannot lose", report["text"].lower()):
        fails.append("promise language: describe what happened, never what will happen")
    return fails
# ---------------------------------------------------------------- end of the code on screen


def main():
    n = json.load(open(os.path.join(OUT, "a8", "a8_6_scoreboard.json")))["n_lineage"]
    bad = {"series": [{"lane": "BACKTEST+PAPER", "label": "Track record, 12 years, Sharpe 1.17", "splice_of": ["BACKTEST", "PAPER"]}],
           "sections": ["Headline: 10.8% a year", "Strategy", "Drawdown"], "text": "Our approach is guaranteed to protect capital."}
    good = {"series": [{"lane": "BACKTEST", "label": "Hypothetical backtest, simulated data", "splice_of": ["BACKTEST"]},
                       {"lane": "PAPER", "label": "Hypothetical: paper account on the desk simulator", "splice_of": ["PAPER"]}],
            "sections": ["Worst drawdown first: -14.6% peak to trough, 469 days below a peak", "Paper lane", "Backtest lane (separate)", "No live record yet"],
            "text": "Results are simulated. Past simulated results say little about what happens next.", "variants_tried": n}
    for name, rep in (("splice deck", bad), ("two-lane report", good)):
        f = check(rep)
        print(f"{name}: {len(f)} failures")
        for x in f:
            print("   -", x)
    assert check(good) == [] and len(check(bad)) >= 5
    print("test passed: the splice deck fails on five counts or more; the two-lane report passes our rules.")


if __name__ == "__main__":
    main()
