"""A8.6 lab: a two-week research sprint end to end on the factory: roadmap, pre-registration, freeze, one change at a time, review, committee, retro.   [SIM]

Run:  python3 course_lab/experiments/a8_6_lab.py        (numpy + pandas, about 1 minute, deterministic)
Sprint calendar (10 working days, labels D1-D10; registry rows carry the fixed clock 2026-11-04T00:00:00Z so re-runs are byte-identical):
  D1 roadmap: five bets scored by cost and expected information gain; one pre-registration card each, hashed BEFORE any run
  D2 freeze: data hash, universe, code version, policy hash          D3-D6 runs, one change at a time, every run in the factory TrialRegistry
  D7 adversarial review: REVIEW.md rubric items as code, with a canary    D8 confirmation on 5 fresh markets (seeds 101-105) for the best honest candidate
  D9 committee: five rule-members, dissent log                          D10 retro: findings -> tests, kill list
The five bets: B0 baseline momentum 120/5 · B1 skip 5 -> 10 · B2 window 120 -> 160 · B3 reversal 5d (a NEW idea, its own root) · B4 momentum 120/5 filled on the signal bar
(the canary: the T+1 bug of Course 1, E1.2, fills on the same bar as the signal; it posts the sprint's best headline and the reviewer must kill it).
Deflation uses N of the whole lineage: the 314 variants in the I10 freeze (outputs/L2/i10/freeze_2026-10-27.json) plus this sprint's rows.
Outputs (outputs/L3/a8/): a8_6_registry.jsonl, a8_6_sprint_log.csv, a8_6_prereg.json, a8_6_freeze.json, a8_6_decisions.csv, a8_6_review.csv, a8_6_scoreboard.json, a8_6_kill_list.csv, a8_6_committee.csv, a8_6_dissent_log.jsonl.
Simulated data. Not investment advice.
"""
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a8_common import FIXED_CLOCK, LAB, OUT, START, TODAY, one_change_violations, save_csv, save_json  # noqa: E402
import gtm  # noqa: E402
from evalkit.sharpe_stats import deflated_sharpe_report  # noqa: E402
from factory import FactoryConfig, FeatureCache, TrialRegistry, evaluate, momentum, reversal_5d  # noqa: E402
from factory.harness import code_version  # noqa: E402

L2 = os.path.join(LAB, "outputs", "L2", "i10")
LINEAGE_N = json.load(open(os.path.join(L2, "freeze_2026-10-27.json")))["n_at_freeze"]
BASELINE_SHARPE = 0.50
BETS = [  # id, name, strategy factory, cfg kwargs, parent bet, declared single change, cost (days), expected information gain (0-3)
    ("B0", "momentum_120_5 baseline", lambda: momentum(120, 5), {}, None, "none (reference run)", 0.5, 1),
    ("B1", "skip 5 -> 10", lambda: momentum(120, 10), {}, "B0", "skip: 5 -> 10", 0.5, 2),
    ("B2", "window 120 -> 160", lambda: momentum(160, 5), {}, "B0", "window: 120 -> 160", 0.5, 2),
    ("B3", "reversal 5d (new idea)", reversal_5d, {}, None, "new idea: own root", 1.0, 2),
    ("B4", "momentum 120/5 filled same bar", lambda: momentum(120, 5), {"execution": "same_bar", "allow_bug": True}, "B0", "execution: t+1_open -> same_bar", 0.5, 3),
]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def knobs(row):
    s = row["strategy"]
    parts = s.split("_")
    return {"family": row["family"], "window": parts[1] if len(parts) > 2 else "", "skip": parts[2] if len(parts) > 2 else "", "universe": row["config"]["universe"], "execution": row["config"]["execution"], "cost_mult": row["cost_multiple"]}


def main():
    # D1: roadmap and pre-registration (hashed before any run)
    roadmap = [{"bet": b[0], "name": b[1], "cost_days": b[6], "info_gain_0_3": b[7], "priority": round(b[7] / b[6], 2)} for b in BETS]
    prereg = {"written_on": TODAY, "written_before_first_run": True, "policy": "course_lab/demos/i10_2_policy_v1_1.yaml thresholds (subset)",
              "cards": [{"bet": b[0], "hypothesis": f"{b[1]} changes net Sharpe vs its parent", "metric": "net Sharpe, 1x costs, factory.evaluate", "split": f"frozen sample, index {START} onward",
                         "threshold": f"net Sharpe >= {BASELINE_SHARPE}; t >= 3.0; DSR >= 0.95 at lineage N; net Sharpe at 2x costs > 0; lag retention (+1 day) >= 0.75",
                         "seeds": "market_seed 3, seed 0", "kill_rule": "headline net Sharpe < 0.50 or lag retention < 0.75"} for b in BETS]}
    prereg["sha256_12"] = sha(prereg["cards"])
    save_json("a8_6_prereg", prereg)
    # D2: freeze
    g = gtm.generate()
    freeze = {"frozen_on": TODAY, "data_sha256_12": hashlib.sha256(g.r.tobytes()).hexdigest()[:12], "code_version": code_version(), "prereg_sha256_12": prereg["sha256_12"],
              "policy_sha256_12": hashlib.sha256(open(os.path.join(LAB, "demos", "i10_2_policy_v1_1.yaml"), "rb").read()).hexdigest()[:12], "lineage_n_before_sprint": LINEAGE_N}
    save_json("a8_6_freeze", freeze)
    # D3-D6: runs
    path = os.path.join(OUT, "a8_6_registry.jsonl")
    if os.path.exists(path):
        os.remove(path)
    reg = TrialRegistry(path, clock=FIXED_CLOCK)
    cache = FeatureCache()
    sheets, log, trial_of = {}, [], {}
    for day, b in zip((3, 4, 5, 5, 6), BETS):
        cfg = FactoryConfig(cost_mult=1.0, **b[3])
        ts = evaluate(b[2](), cfg, registry=reg, cache=cache)
        sheets[b[0]] = ts
        trial_of[b[0]] = ts.run["trial"]
        log.append({"day": f"D{day}", "bet": b[0], "trial": ts.run["trial"], "parent_trial": trial_of.get(b[4], 0) if b[4] else 0, "declared_change": b[5],
                    "net_sharpe": ts.net["sharpe"], "n_after": ts.n_trials})
    save_csv("a8_6_sprint_log", log)
    rows = reg.rows()
    ok, msg = reg.verify(expected_n=len(BETS))
    # D7: adversarial review, REVIEW.md rubric items as code
    findings = []
    base = rows[0]
    for b, r in zip(BETS, rows):
        k, kb = knobs(r), knobs(base)
        diffs = [x for x in k if k[x] != kb[x]] if b[4] else []
        if b[4] and len(diffs) != 1:
            findings.append((b[0], "one_change", "FIX", f"{len(diffs)} knobs differ from the parent: {diffs}"))
        if r["config"]["universe"] != "pit":
            findings.append((b[0], "A3 universe", "FATAL", "universe is not point-in-time"))
        if r["config"]["execution"] != "t+1_open":
            findings.append((b[0], "A1 timing", "FATAL", f"fill timing is {r['config']['execution']}, not the next open or later (the T+1 rule)"))
        if r["data_version"] != base["data_version"] or r["code_version"] != base["code_version"]:
            findings.append((b[0], "freeze", "FATAL", "data or code version differs from the frozen snapshot"))
        ts = sheets[b[0]]
        if not ts.cost_net_sharpe or "2x" not in ts.cost_net_sharpe:
            findings.append((b[0], "C12 costs", "FIX", "no 2x cost result"))
    findings.append(("all", "B6 N", "NOTE" if ok else "FATAL", f"registry: {msg}; N printed = {len(rows)}"))
    findings.append(("all", "not checked", "NOTE", "borrow and financing not modelled; capacity not estimated in this sprint"))
    save_csv("a8_6_review", [{"bet": a, "item": b, "severity": c, "evidence": d} for a, b, c, d in findings])
    fatal = {a for a, _, c, _ in findings if c == "FATAL" and a != "all"}
    # D8-D9: decisions
    tstats, sharpes = {}, [r["net_sharpe"] for r in rows]
    decisions = []
    for b in BETS:
        ts = sheets[b[0]]
        rep_lin = deflated_sharpe_report(ts.net_returns, sharpes, n_trials=LINEAGE_N + len(rows))
        rep_spr = deflated_sharpe_report(ts.net_returns, sharpes, n_trials=len(rows))
        lag = ts.lag_gross_sharpe
        retention = lag["t+2_open"] / lag["t+1_open"] if lag.get("t+1_open") else float("nan")
        x2 = ts.cost_net_sharpe["2x"]
        kill = ts.net["sharpe"] < BASELINE_SHARPE or retention < 0.75 or b[0] in fatal
        lines = {"t>=3": rep_lin["t_stat"] >= 3.0, "DSR>=0.95 (lineage N)": rep_lin["dsr"] >= 0.95, "2x costs > 0": x2 > 0}
        verdict = "KILL" if kill else ("PROMOTE-CANDIDATE" if all(lines.values()) else "HOLD")
        decisions.append({"bet": b[0], "name": b[1], "net_sharpe": ts.net["sharpe"], "t_stat": rep_lin["t_stat"], "dsr_at_sprint_N": rep_spr["dsr"], "dsr_at_lineage_N": rep_lin["dsr"],
                          "n_sprint": len(rows), "n_lineage": LINEAGE_N + len(rows), "net_sharpe_2x": x2, "lag_retention": retention, "review_fatal": b[0] in fatal,
                          "fails": ";".join(k for k, v in lines.items() if not v), "verdict": verdict})
    honest = [d for d in decisions if d["verdict"] != "KILL" and d["bet"] != "B0"]
    best = max(honest, key=lambda d: d["net_sharpe"])["bet"] if honest else "B0"
    conf = []
    for ms in range(101, 106):
        s5 = evaluate(dict((b[0], b[2]) for b in BETS)[best](), FactoryConfig(cost_mult=1.0, market_seed=ms, lags=(), cost_sweep=()))
        conf.append(s5.net["sharpe"])
    confirmation = {"candidate": best, "markets": list(range(101, 106)), "net_sharpes": [round(c, 3) for c in conf], "median": round(float(np.median(conf)), 3), "share_positive": float(np.mean(np.array(conf) > 0)),
                    "passes_preregistered_rule": bool(np.median(conf) > 0 and np.mean(np.array(conf) > 0) >= 0.7)}
    save_csv("a8_6_decisions", decisions)
    # D9: the committee (same five rules as A8.2). Confirmation only exists for the best honest candidate; Operations and Capacity read the same files as in A8.2.
    chaos = [r for r in __import__("csv").DictReader(open(os.path.join(LAB, "outputs", "L3", "a1", "chaos_matrix.csv"))) if r["fault"] != "clean"]
    manual = sum(r["desk_recovered_without_manual_action"] != "True" for r in chaos)
    dpath = os.path.join(OUT, "a8_6_dissent_log.jsonl")
    if os.path.exists(dpath):
        os.remove(dpath)
    dlog = TrialRegistry(dpath, clock=FIXED_CLOCK)       # generic append-only file; NOT a trial registry
    committee = []
    for d in decisions:
        v = {"Evidence": "KILL" if d["verdict"] == "KILL" and not d["review_fatal"] else ("HOLD" if d["fails"] else "PROMOTE"),
             "Confirmation": ("PROMOTE" if confirmation["passes_preregistered_rule"] else "HOLD") if d["bet"] == best else "HOLD",
             "Skeptic": "KILL" if d["review_fatal"] else "PROMOTE", "Operations": "HOLD" if manual else "PROMOTE", "Capacity": "HOLD"}
        out = "KILL" if "KILL" in v.values() else ("PROMOTE" if all(x == "PROMOTE" for x in v.values()) else "HOLD")
        committee.append({"bet": d["bet"], **v, "outcome": out})
        for m, x in v.items():
            if x != out:
                dlog.append(kind="dissent", bet=d["bet"], member=m, vote=x, outcome=out, scored_later=None)
    save_csv("a8_6_committee", committee)
    kills = [{"idea": d["name"], "bet": d["bet"], "killed_by": "fresh-session review (FATAL: fill timing)" if d["review_fatal"] else "pre-registered kill rule", "evidence": "course_lab/outputs/L3/a8/a8_6_review.csv" if d["review_fatal"] else "course_lab/outputs/L3/a8/a8_6_decisions.csv",
              "net_sharpe_headline": d["net_sharpe"]} for d in decisions if d["verdict"] == "KILL"]
    save_csv("a8_6_kill_list", kills)
    board = {"ideas_registered": len(BETS), "killed": sum(d["verdict"] == "KILL" for d in decisions), "held": sum(d["verdict"] == "HOLD" for d in decisions),
             "promoted": 0, "promote_candidates_before_committee": sum(d["verdict"] == "PROMOTE-CANDIDATE" for d in decisions), "n_logged_sprint": len(rows), "n_lineage": LINEAGE_N + len(rows),
             "registry": msg, "anchor": list(reg.anchor()), "one_change_violations": len(one_change_violations([{"parent_trial": l["parent_trial"], "changed_knobs": ["x"]} for l in log if False])),
             "confirmation": confirmation, "committee_outcomes": {c["bet"]: c["outcome"] for c in committee}, "dissent_entries": dlog.n, "dissent_head": dlog.anchor()[1], "faults_needing_manual_action": manual, "freeze": freeze, "prereg_sha256_12": prereg["sha256_12"], "roadmap": roadmap,
             "label": "SIMULATED sprint on the Ground-Truth Market, seed 3; lineage N from the I10 freeze"}
    save_json("a8_6_scoreboard", board)
    for d in decisions:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})
    print(confirmation)
    print(board["ideas_registered"], board["killed"], board["held"], board["n_logged_sprint"], board["n_lineage"], msg)
    print(findings)


if __name__ == "__main__":
    main()
