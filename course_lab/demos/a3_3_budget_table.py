"""A3.3 demo: the budget table as data, with a test, and the numbers behind it.   (numpy + pandas; about 1 s)

    python3 course_lab/demos/a3_3_budget_table.py

Part A  the budget table (sleeve, family, vol budget, variance share, drawdown trigger, action) and the checks a table must pass; then four deliberate breakages
Part B  [SIM] equal capital vs the budget, drift by rebalance cadence, the triggers, and '5% of what?', read from course_lab/outputs/L3/a3/ (experiments/a3_3_budgets.py)
Simulated data. Not investment advice.
"""
import json
import os

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a3")

TABLE = [  # the table written BEFORE the run; trigger in points of NAV below the sleeve's own high-water mark = k x vol budget with k = 1.5
    {"sleeve": "mom",   "family": "alpha", "vol_budget": 0.06, "trigger_nav": -0.09,  "action": "halve the sleeve for 63 days, then back to full and reset its high-water mark"},
    {"sleeve": "trend", "family": "beta",  "vol_budget": 0.03, "trigger_nav": -0.045, "action": "halve the sleeve for 63 days, then back to full and reset its high-water mark"},
    {"sleeve": "mkt",   "family": "beta",  "vol_budget": 0.03, "trigger_nav": -0.045, "action": "halve the sleeve for 63 days, then back to full and reset its high-water mark"},
]
FAMILY_SHARE = {"alpha": 0.5, "beta": 0.5}


def check(table, fam_share=FAMILY_SHARE, k=1.5):
    """Return the list of problems. Empty = the table can go in the risk policy."""
    p = []
    names = [r["sleeve"] for r in table]
    if len(set(names)) != len(names):
        p.append("duplicate sleeve")
    fam_var = {}
    for r in table:
        if not r.get("action"):
            p.append(f"{r['sleeve']}: no action written for the trigger")
        if r["trigger_nav"] >= 0:
            p.append(f"{r['sleeve']}: trigger must be negative, in NAV units")
        if abs(r["trigger_nav"] + k * r["vol_budget"]) > 1e-9:
            p.append(f"{r['sleeve']}: trigger {r['trigger_nav']:+.3f} is not -{k} x vol budget {r['vol_budget']}")
        fam_var.setdefault(r["family"], 0.0)
        fam_var[r["family"]] += r["vol_budget"]            # the beta pair is one bet (correlation 0.99), so its vols ADD
    tot = sum(v ** 2 for v in fam_var.values())
    for f, v in fam_var.items():
        share = v ** 2 / tot
        if abs(share - fam_share[f]) > 0.02:
            p.append(f"family {f}: variance share {share:.2f}, budget says {fam_share[f]:.2f}")
    return p


print("PART A  the table")
print(pd.DataFrame(TABLE)[["sleeve", "family", "vol_budget", "trigger_nav"]].to_string(index=False))
print("  problems:", check(TABLE) or "none")
import copy
cases = {
    "action deleted": lambda t: t[1].update(action=""),
    "trigger sign flipped": lambda t: t[0].update(trigger_nav=+0.09),
    "mom vol budget raised to 9% (trigger not updated)": lambda t: t[0].update(vol_budget=0.09),
    "beta pair treated as two independent bets (each 4.2%)": lambda t: (t[1].update(vol_budget=0.0424, trigger_nav=-0.0636), t[2].update(vol_budget=0.0424, trigger_nav=-0.0636)),
}
for name, f in cases.items():
    t = copy.deepcopy(TABLE)
    f(t)
    pr = check(t)
    print(f"  {'CAUGHT' if pr else 'MISSED':6s} {name:56s} -> {pr[0] if pr else ''}")

print("\nPART B  [SIM]")
s = json.load(open(os.path.join(OUT, "bud_summary.json")))
print(pd.read_csv(os.path.join(OUT, "bud_equal_vs_budget.csv")).round(3).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "bud_cadence.csv"))[["rebalance_every_days", "mean_abs_dev_alpha_share_pts", "p05_alpha_share", "p95_alpha_share", "days_alpha_share_outside_40_60_pct", "realised_over_design_vol_mean", "realised_over_design_vol_worst", "realloc_cost_bps_per_year", "net_sharpe"]].round(2).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "bud_triggers.csv")).round(3).to_string(index=False))
print(pd.read_csv(os.path.join(OUT, "bud_denominators.csv")).round(2).to_string(index=False))
print("  book peak-to-trough contribution by sleeve (points of NAV):", {k: round(v, 1) for k, v in s["book_contrib_pts_peak_to_trough"].items()}, "| book max drawdown", round(s["book_max_dd_pct"], 1))
