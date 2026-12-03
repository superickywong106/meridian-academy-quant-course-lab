"""A8.2: a rules-based promotion committee, its dissent log, and what a solo founder can copy.   [SIM, simulated process; see a8_common.py]

Run:  python3 course_lab/experiments/a8_2_committee.py        (numpy only, about 5 s, deterministic)

2,000 candidates reach the committee. Each has already passed the researcher's own screen (in-sample t >= 2 on 12 years, annual Sharpe >= 0.577).
Truth (hidden from the vote, used to score it afterwards), all ILLUSTRATIVE, of everything TRIED before the screen:  2% real (true Sharpe uniform 0.6-1.4);  5% null with a planted bug
that inflates the in-sample Sharpe by +0.6 (a leak: the fresh sample does not see it);  93% null and clean. After the screen, the mix that reaches the committee is printed.
Four rule-members, each reads ONE evidence source and answers PROMOTE / HOLD. They are written down before the candidates arrive:
  Evidence      in-sample annual Sharpe >= 0.866 (t >= 3.0 over 12 years, the course policy line)
  Confirmation  fresh 4-year sample (std error 0.5) annual Sharpe >= 0.25
  Skeptic       the fresh-session reviewer raises a BLOCKER: catches a planted bug with probability 7/9 (the I10.4 seeded-bug catch rate, outputs/L2/i10/redteam_summary.json),
                and raises a false alarm on a clean candidate with probability 0.10 (ILLUSTRATIVE)
  Operations    kill path drilled, reconciliation clean, runbook current: passes with probability 0.85, independent of the strategy (ILLUSTRATIVE)
Arms:
  founder_alone_bar_after_looking   the promoter is the judge and picks the bar after seeing the number: every screened candidate is promoted (the lowest bar that fits)
  rules_committee                   promote only if all four say PROMOTE; every NO goes in the dissent log
  solo_memo_override_10/30          the same four rules written in a pre-dated memo and run the next day by the founder, who overrides a HOLD with probability 10% / 30% ('just this once')
Scoring: a promotion is FALSE if the candidate is not real. 'Dissent right' = a member said NO and the candidate was not real.
Outputs (course_lab/outputs/L3/a8/): a8_2_arms.csv, a8_2_dissent.csv, a8_2_summary.json.   Simulated data. Not investment advice.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a8_common import NAIVE_BAR, SD, save_csv, save_json  # noqa: E402

N_CAND = 2000
P_REAL, P_BUG = 0.02, 0.05          # PRE-screen mix of everything researchers try (ILLUSTRATIVE): most ideas are clean nulls
BUG_BOOST = 0.6
EVIDENCE_BAR = 3.0 * SD                 # t >= 3.0 over 12 years -> 0.866
FRESH_SD, FRESH_BAR = 0.5, 0.25         # 4-year confirmation sample
CATCH, FALSE_ALARM, OPS_PASS = 7 / 9, 0.10, 0.85
MEMBERS = ("Evidence", "Confirmation", "Skeptic", "Operations")


def candidates(rng):
    out = []
    while len(out) < N_CAND:
        u = rng.random()
        kind = "real" if u < P_REAL else ("bug" if u < P_REAL + P_BUG else "clean")
        true = rng.uniform(0.6, 1.4) if kind == "real" else 0.0
        insample = true + (BUG_BOOST if kind == "bug" else 0.0) + rng.normal(0, SD)
        if insample < NAIVE_BAR:
            continue                                        # never reaches the committee
        fresh = true + rng.normal(0, FRESH_SD)
        votes = {"Evidence": insample >= EVIDENCE_BAR, "Confirmation": fresh >= FRESH_BAR,
                 "Skeptic": not (rng.random() < (CATCH if kind == "bug" else FALSE_ALARM)), "Operations": bool(rng.random() < OPS_PASS)}
        out.append({"kind": kind, "insample": insample, "fresh": fresh, "votes": {k: bool(v) for k, v in votes.items()}})
    return out


def score(promoted):
    prom = [c for c, p in zip(CANDS, promoted) if p]
    real_total = sum(c["kind"] == "real" for c in CANDS)
    false = sum(c["kind"] != "real" for c in prom)
    real_p = sum(c["kind"] == "real" for c in prom)
    return {"promoted": len(prom), "false_promotions": false, "false_share_of_promoted": false / len(prom) if prom else 0.0,
            "real_promoted": real_p, "real_found_share": real_p / real_total, "bug_promoted": sum(c["kind"] == "bug" for c in prom)}


rng0 = np.random.default_rng([8, 3, 0])
CANDS = candidates(rng0)
all_yes = [all(c["votes"].values()) for c in CANDS]
rows = [{"arm": "founder_alone_bar_after_looking", "override_prob": "n/a", **score([True] * N_CAND)},
        {"arm": "rules_committee", "override_prob": 0.0, **score(all_yes)}]
for p in (0.10, 0.30):
    r2 = np.random.default_rng([8, 3, int(p * 100)])
    prom = [y or (r2.random() < p) for y in all_yes]
    rows.append({"arm": f"solo_memo_override_{int(p * 100)}", "override_prob": p, **score(prom)})

# the dissent log: every NO is a record; later it is scored against what the candidate really was
dissent = []
for m in MEMBERS:
    nos = [c for c in CANDS if not c["votes"][m]]
    sole = [c for c in CANDS if not c["votes"][m] and all(c["votes"][o] for o in MEMBERS if o != m)]
    dissent.append({"member": m, "n_no": len(nos), "no_right_share": sum(c["kind"] != "real" for c in nos) / len(nos),
                    "n_sole_dissents": len(sole), "sole_dissent_right_share": (sum(c["kind"] != "real" for c in sole) / len(sole)) if sole else float("nan"),
                    "real_ideas_stopped_by_this_member_alone": sum(c["kind"] == "real" for c in sole)})
unanimous_no_dissent = sum(all_yes)
base_rate_false = sum(c["kind"] != "real" for c in CANDS) / N_CAND
save_csv("a8_2_arms", rows)
save_csv("a8_2_dissent", dissent)
save_json("a8_2_summary", {"n_candidates": N_CAND, "base_rate_not_real": round(base_rate_false, 4), "unanimous_promotions": unanimous_no_dissent,
                           "mix_reaching_committee": {k: sum(c["kind"] == k for c in CANDS) for k in ("real", "bug", "clean")},
                           "assumptions": {"p_real_prescreen": P_REAL, "p_bug_prescreen": P_BUG, "bug_boost": BUG_BOOST, "evidence_bar": round(EVIDENCE_BAR, 3), "fresh_bar": FRESH_BAR,
                                           "skeptic_catch_rate_7_of_9": round(CATCH, 4), "skeptic_false_alarm": FALSE_ALARM, "ops_pass": OPS_PASS,
                                           "label": "SIMULATED process, ILLUSTRATIVE parameters except the 7/9 catch rate (outputs/L2/i10/redteam_summary.json)"},
                           "arms": rows, "dissent": dissent})
if __name__ == "__main__":
    print(f"{N_CAND} candidates reach the committee; {100 * base_rate_false:.1f}% are not real (clean nulls plus planted bugs); mix {({k: sum(c['kind'] == k for c in CANDS) for k in ('real', 'bug', 'clean')})}")
    for r in rows:
        print(f"{r['arm']:<34} promoted {r['promoted']:>5}  false {r['false_promotions']:>5} ({100 * r['false_share_of_promoted']:5.1f}% of promoted; {r['bug_promoted']} planted bugs)  real edges promoted {r['real_promoted']:>4} ({100 * r['real_found_share']:.1f}% of real)")
    for d in dissent:
        print(f"dissent {d['member']:<13} NOs {d['n_no']:>5}  right {100 * d['no_right_share']:5.1f}%   sole dissents {d['n_sole_dissents']:>4}  sole dissent right {100 * d['sole_dissent_right_share']:5.1f}%   real ideas it alone stopped {d['real_ideas_stopped_by_this_member_alone']}")
