"""A9.6 demo: the two-column scorecard. Followed the rule? and P&L. Rank by the first column.

Run (needs outputs/L3/a9/ from a9_6_nasty_month.py; standard library only; Python 3.12):
    python3 course_lab/experiments/a9_6_nasty_month.py     # once
    python3 course_lab/demos/a9_6_process_scorecard.py

Reads the scorecard and the month's P&L written by the lab. Four of the twelve lines are computed from each operator's size series against the ladder, eight are scripted role-play
(see the experiment's docstring). Path B is the three-sleeve cousin whose daily SHAPE is an ILLUSTRATIVE construction tied to the A2.3 stress total (-8.10%). Simulated. Not investment advice.
"""
import csv
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a9")


# ---------------------------------------------------------------- the code on screen
def score(card_rows, who):
    return sum(1 for r in card_rows if r[who] == "True"), len(card_rows)          # ◀ the score never looks at P&L


def table(card_rows, pnl, ops=("process", "hero", "panic")):
    print(f"{'operator':<9}{'followed the rule':>20}{'P&L, path B':>14}")
    for who in ops:
        n, d = score(card_rows, who)
        print(f"{who:<9}{f'{n} of {d}':>20}{pnl[who]:>13.2f}%")
    by_rule = sorted(ops, key=lambda w: -score(card_rows, w)[0])
    by_pnl = sorted(ops, key=lambda w: -pnl[w])
    return by_rule, by_pnl
# ---------------------------------------------------------------- end of the code on screen


def main():
    card = list(csv.DictReader(open(os.path.join(OUT, "a9_6_scorecard.csv"))))
    rows = list(csv.DictReader(open(os.path.join(OUT, "a9_6_pnl_vs_process.csv"))))
    pnl = {r["operator"]: float(r["month_return_pct"]) for r in rows if r["path"].startswith("B")}
    by_rule, by_pnl = table(card, pnl)
    print("ranked by rules followed:", by_rule)
    print("ranked by P&L:           ", by_pnl)
    assert by_rule != by_pnl
    print("test passed: the two rankings differ, which is why the scorecard has two columns.")


if __name__ == "__main__":
    main()
