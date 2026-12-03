"""I4.6 demo: (1) the five-line retirement memo, written from the bake-off's own files, and (2) what the deflated Sharpe says at the WRONG N.

Run (numpy + pandas; after `python3 course_lab/experiments/i4_bakeoff.py`):
    python3 course_lab/demos/i4_6_retirement_memo.py

Part 1  Reads course_lab/outputs/L2/i4/bakeoff_memos.json and bakeoff_n_ledger.json and prints one memo per contender: idea, test, N, verdict, what would change my mind.
        The memo is generated from the numbers, so it cannot say 'promising' about a book the gates killed.
Part 2  The deflated Sharpe of two contenders at N = 7 (the rows in the final table: the number a hurried assistant would use) and at the true N from the ledger.
Part 3  The league table with the PRE-REGISTERED variant of each family against the table with the BEST variant of each family (what an unconstrained assistant reports).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))      # course_lab/
from evalkit import deflated_sharpe_report  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L2", "i4")
memos = json.load(open(os.path.join(OUT, "bakeoff_memos.json")))
ledger = json.load(open(os.path.join(OUT, "bakeoff_n_ledger.json")))
print(f"true N = {ledger['n_true']}  ({' + '.join(str(v) for v in ledger['parts'].values())})\n")
for name in ("short variance sleeve", "residual reversal (large-cap)", "event drift (timestamp join)"):
    m = memos[name]
    print(f"--- {name}")
    print(f"  idea     {m['idea']}")
    print(f"  test     {m['test']}")
    print(f"  N        {m['N']}")
    print(f"  verdict  {m['verdict']}")
    print(f"  mind     {m['what_would_change_my_mind']}\n")

print("Part 2: the deflated Sharpe ratio (the bar is 0.95) at the wrong N and at the true N")
fam = {"momentum 120/5": ("fam_momentum.csv", "momentum_120_5", None), "event drift (timestamp join)": ("fam_events.csv", "event_timestamp_hold20_thr1.28", "^event_timestamp")}
print(f"  {'contender':32s} {'net Sharpe':>10s} {'DSR at N=7':>11s} {'DSR at true N':>14s}")
for name, (f, col, rx) in fam.items():
    df = pd.read_csv(os.path.join(OUT, f))
    trials = (df.filter(regex=rx) if rx else df).apply(lambda c: c.mean() / c.std(ddof=1) * np.sqrt(252)).to_numpy()
    x = df[col].to_numpy()
    wrong = deflated_sharpe_report(x, trials, n_trials=7)
    right = deflated_sharpe_report(x, trials, n_trials=ledger["n_true"])
    print(f"  {name:32s} {wrong['sr_annual']:10.2f} {wrong['dsr']:11.3f} {right['dsr']:14.3f}")

print("\nPart 3: the same five families ranked two ways, net Sharpe at 1x costs")
spec = {"momentum 120/5": ("fam_momentum.csv", "momentum_120_5", None), "residual reversal (large-cap)": ("fam_statarb.csv", "rev_beta_sector_5d_every2_largecap", "^(rev_beta_sector|pairs)"),
        "value (B/P, filing lag)": ("fam_value.csv", "value_bp", "^value_(bp|fresh_price|price_only)$"), "event drift (timestamp join)": ("fam_events.csv", "event_timestamp_hold20_thr1.28", "^event_timestamp"),
        "short variance sleeve": ("fam_vol.csv", "short_var_m1.15_lam0.94", None)}
rows = []
for name, (f, col, rx) in spec.items():
    df = pd.read_csv(os.path.join(OUT, f))
    df = df.filter(regex=rx) if rx else df
    sh = df.apply(lambda c: c.mean() / c.std(ddof=1) * np.sqrt(252))
    rows.append((name, float(sh[col]), float(sh.max()), str(sh.idxmax()), len(sh)))
print(f"  {'family':32s} {'pre-registered':>14s} {'best variant':>13s}  (which, of how many)")
for name, pre, best, which, n in sorted(rows, key=lambda r: -r[1]):
    print(f"  {name:32s} {pre:14.2f} {best:13.2f}  {which}, of {n}")
print("  rank by pre-registered:", " > ".join(r[0].split(" (")[0] for r in sorted(rows, key=lambda r: -r[1])))
print("  rank by best variant  :", " > ".join(r[0].split(" (")[0] for r in sorted(rows, key=lambda r: -r[2])))
