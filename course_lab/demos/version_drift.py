"""E1.5 demo: the same code, two pandas versions, two different risk outcomes.

Run it under both versions (no install into your project needed):
    uv run --no-project --python 3.12 --with pandas==2.2.3 python course_lab/demos/version_drift.py
    uv run --no-project --python 3.12 --with pandas==3.0.5 python course_lab/demos/version_drift.py

pandas 2.2.3 applies the 10% cap (with a FutureWarning saying behaviour will change in 3.0).
pandas 3.0.5 uses Copy-on-Write: the chained assignment updates a temporary copy, the cap is
silently NOT applied (a ChainedAssignmentError warning is printed, execution continues).
The fix: one-step .loc assignment, a lockfile (uv.lock), and pytest filterwarnings = ["error"].
"""
import pandas as pd

w = pd.DataFrame({"stock": ["A", "B", "C"], "weight": [0.05, 0.25, 0.70]})

# Risk rule: no position above 10% of the book
w["weight"][w["weight"] > 0.10] = 0.10          # chained assignment (version-dependent!)
# w.loc[w["weight"] > 0.10, "weight"] = 0.10    # the safe, one-step version

print(f"pandas {pd.__version__}: largest position = {w['weight'].max():.0%}  weights = {w['weight'].tolist()}")
