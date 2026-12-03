"""A4.4 demo: the gap budget as a test. Reads course_lab/outputs/L3/a4/gap_categories.csv (made by a4_4_gap_report.py) and fails loudly over budget.
Run: python3 course_lab/demos/a4_4_gap_budget_check.py   (pandas; deterministic). Budgets were agreed BEFORE the runs.
"""
import os, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
cat = pd.read_csv(os.path.join(here, "..", "outputs", "L3", "a4", "gap_categories.csv"))
bad = 0
for _, r in cat.sort_values("d_sharpe").iterrows():
    over = abs(r.d_sharpe) > r.budget_sharpe
    bad += over
    print(f"{'OVER BUDGET' if over else 'ok':12s} {r.category:8s} d_sharpe {r.d_sharpe:+.3f}  budget {r.budget_sharpe:.2f}")
print(f"{bad} of {len(cat)} categories over budget")
