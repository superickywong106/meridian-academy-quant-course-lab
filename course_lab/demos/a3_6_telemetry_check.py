"""A3.6 demo: the daily risk-contribution line and the telemetry checks.   (numpy + pandas; about 1 s)

    python3 course_lab/demos/a3_6_telemetry_check.py

Reads course_lab/outputs/L3/a3/book_telemetry_daily.csv and book_summary.json (made by experiments/a3_6_ensemble_book.py, the ensemble book run through the desk simulator).
Part A  the checks every telemetry file must pass (the log is evidence only if it is complete and consistent)
Part B  the daily risk-contribution line for chosen days, as a text bar
Part C  the concentration report and the desk-versus-vectorised line
Simulated data. Not investment advice.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L3", "a3")
tel = pd.read_csv(os.path.join(OUT, "book_telemetry_daily.csv"))
sm = json.load(open(os.path.join(OUT, "book_summary.json")))

print("PART A  checks")
problems = []
if not (tel.day.diff().dropna() == 1).all():
    problems.append("days are not consecutive")
rs = tel[["risk_share_mom", "risk_share_trend", "risk_share_mkt"]]
if not np.allclose(rs.sum(axis=1), 1.0, atol=1e-3):
    problems.append("risk shares do not add to 1")
if (tel[["mult_mom", "mult_trend", "mult_mkt"]] < -1e-12).any().any():
    problems.append("negative multiplier")
if not np.allclose(tel.alpha_family_share, tel.risk_share_mom) or not np.allclose(tel.alpha_family_share + tel.beta_family_share, 1.0, atol=1e-3):
    problems.append("family shares inconsistent")
if tel.isna().any().any():
    problems.append("missing values: " + ",".join(tel.columns[tel.isna().any()]))
reb = tel[tel.rebalance_day == 1]
if not ((reb.day % 21) == 0).all():
    problems.append("a rebalance flag off the 21-day clock")
print(f"  {len(tel)} rows, days {tel.day.min()} to {tel.day.max()}; problems: {problems or 'none'}")

print("\nPART B  the daily risk-contribution line (each # is 2.5% of the book's variance; M = momentum, T = trend, K = market hold)")
for d in (300, 760, 1300, 1334, 1360, 1380, 1500, 2500, 3000):
    r = tel[tel.day == d]
    if r.empty:
        continue
    r = r.iloc[0]
    m, t, k = max(r.risk_share_mom, 0), max(r.risk_share_trend, 0), max(r.risk_share_mkt, 0)
    bar = "M" * int(round(m / 0.025)) + "T" * int(round(t / 0.025)) + "K" * int(round(k / 0.025))
    print(f"  day {d:4d}  alpha {r.alpha_family_share * 100:5.1f}%  drift {r.alpha_share_drift_pts:+5.1f} pts  {bar}")

print("\nPART C  [SIM]")
c, ds, p = sm["concentration"], sm["desk"], sm["process"]
print(f"  alpha family share: 5th-95th percentile {c['alpha_share_p05'] * 100:.1f}% to {c['alpha_share_p95'] * 100:.1f}%, min {c['alpha_share_min'] * 100:.1f}%, max {c['alpha_share_max'] * 100:.1f}%; "
      f"outside 40-60% on {c['days_alpha_family_outside_40_60']} days ({c['pct_days_outside']:.1f}%)")
print(f"  desk net Sharpe {ds['desk_net_sharpe']:.2f} vs vectorised twin {ds['vectorised_net_sharpe']:.2f}; daily-return correlation {ds['daily_return_correlation_desk_vs_vectorised']:.3f}; "
      f"max drawdown {ds['desk_max_dd_pct']:.1f}% vs {ds['vectorised_max_dd_pct']:.1f}%")
print(f"  realised cost {p['realised_cost_bps']:.1f} bps vs model {p['model_cost_bps']:.1f}; reconciliation break days {p['break_days']}; rejects {p['rejects']:,} of {p['children']:,} child orders")
