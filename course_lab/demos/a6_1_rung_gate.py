"""A6.1 desk trick: the escalation ladder with a written reason for each rung, and the gate that decides whether you may climb.

Run (numpy + pandas; Python 3.12), after course_lab/experiments/a6_1_representations.py has written its outputs:
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 python course_lab/demos/a6_1_rung_gate.py
Reads outputs/L3/a6/rep_ladder.csv and rep_blocks.csv (SIMULATED, Ground-Truth Market seed 3). The gate is the rule written BEFORE the run: a rung is kept only if it beats the
best rung below it (the nothing-fitted momentum rule is rung 0) on out-of-sample IC in >= 7 of 10 annual blocks AND on net Sharpe at 1x costs by >= 0.15.
"""
import os
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a6")
REASON = {"momentum_rule_nothing_fitted": "rung 0: nothing fitted; the bar every other rung must clear",
          "raw36_ridge": "rung 1: linear on every column; why climb: you have more columns than ideas",
          "pca6_ridge": "rung 2: compress with PCA, fitted on training rows only; why: the columns are collinear",
          "group_pca6_ridge": "rung 3: PCA inside named groups; why: a reviewer can read the blocks",
          "kernel_pca6_ridge": "rung 4: nonlinear map, fitted on a subsample; why: only if linear compression leaves structure behind",
          "autoencoder6_ridge": "rung 5: learned embedding; why: only if rung 4 shows a gain that survives costs",
          "deep_mlp_end_to_end": "rung 6: deep net on the label; why: only with a nonlinear effect AND many rows"}
L = pd.read_csv(os.path.join(OUT, "rep_ladder.csv")).set_index("rung")
B = pd.read_csv(os.path.join(OUT, "rep_blocks.csv")).pivot(index="block", columns="rung", values="oos_ic")
order = list(REASON)
print(f"{'rung':<30}{'in-sample IC':>13}{'OOS IC':>8}{'net Sharpe':>11}{'blocks won':>11}{'gain':>7}  verdict")
for k, r in enumerate(order):
    if k == 0:
        print(f"{r:<30}{'-':>13}{L.loc[r,'oos_ic']:>8.4f}{L.loc[r,'net_sharpe_1x']:>11.2f}{'-':>11}{'-':>7}  baseline")
        continue
    best = max(order[:k], key=lambda n: L.loc[n, "net_sharpe_1x"])
    wins = int((B[r] > B[best]).sum())
    gain = L.loc[r, "net_sharpe_1x"] - L.loc[best, "net_sharpe_1x"]
    ok = wins >= 7 and gain >= 0.15
    print(f"{r:<30}{L.loc[r,'in_sample_ic']:>13.4f}{L.loc[r,'oos_ic']:>8.4f}{L.loc[r,'net_sharpe_1x']:>11.2f}{wins:>8}/10{gain:>7.2f}  {'CLIMB' if ok else 'stay at ' + best}")
print("\nwritten reasons (the file a committee reads):")
for r in order:
    print(" ", r, "->", REASON[r])
