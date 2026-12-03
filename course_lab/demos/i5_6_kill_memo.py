"""I5.6 demo: print the kill-or-keep memo from the lab's files. Criteria first, then the numbers, then what would change my mind.

Run (after `python course_lab/experiments/i5_lab.py`; numpy not needed; Python 3.12):
    python3 course_lab/demos/i5_6_kill_memo.py
The memo has five lines (idea, test, N, verdict, what would change my mind), as in I4.6, plus the gates behind the verdict.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs" / "L2" / "i5"
v = json.load(open(OUT / "lab_verdict.json"))
gates = [dict(zip(h := open(OUT / "lab_gates.csv").readline().strip().split(","), line.strip().split(","))) for line in list(open(OUT / "lab_gates.csv"))[1:]]
c, h = v["cpcv"], v["headline"]
print("RETIREMENT MEMO  LightGBM against ridge, after costs, policy-v1 (frozen 2026-10-26)")
print(f"  idea      LightGBM on mom, rev, vol, size + 2 noise columns, demeaned 20-day label, 10%/25% band book; baseline = ridge on the same columns")
print(f"  test      36 CPCV paths (10 groups, 3 test, purge 21 days, embargo 5) + annual walk-forward + 10 fresh markets; kill criteria written before training")
print(f"  N         {v['N']['true_N']}  (the I4.6 ledger {v['N']['i4_6_ledger']} + {v['N']['i5_distinct']} I5 variants + 3 here)")
print(f"  verdict   LightGBM {v['verdict']['lgbm']}   |   ridge {v['verdict']['ridge']}   |   momentum rule {v['verdict']['rule']}")
print(f"  mind      LightGBM would need to beat ridge by {v['verdict']['what_would_change_my_mind']['margin_needed_net_sharpe']} net Sharpe; "
      f"the walk-forward standard error of that gap is {v['verdict']['what_would_change_my_mind']['walk_forward_se_of_a_difference']}: about "
      f"{v['verdict']['what_would_change_my_mind']['years_needed_for_the_margin_to_be_two_se']:.0f} years of data to see it")
print(f"\n  CPCV median path net Sharpe: ridge {c['ridge']['median']:.2f}  LightGBM {c['lgbm']['median']:.2f}  (LightGBM ahead in {100 * c['lgbm_beats_ridge_share_of_paths']:.0f}% of 36 paths)")
print(f"  headline walk-forward net Sharpe: rule {h['rule_mom_120_5']['net']}  ridge {h['ridge']['net']}  LightGBM {h['lgbm']['net']}   (market over the same years {v['market_net_sharpe_same_years']})")
print("\n  LightGBM gates:")
for g in gates:
    if g["candidate"] == "lgbm":
        print(f"    {'pass' if g['passed'] == 'True' else 'FAIL'}  {g['kind']:8s}{g['gate']:44s}{g['value']:>9}   (threshold {g['threshold']})")
