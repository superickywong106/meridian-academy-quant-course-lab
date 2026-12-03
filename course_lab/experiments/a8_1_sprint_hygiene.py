"""A8.1: does the one-change rule shrink false discoveries in a research sprint?  [SIM, simulated research sprint; see a8_common.py for the world]

Run:  python3 course_lab/experiments/a8_1_sprint_hygiene.py        (numpy only, about 10 s, deterministic)

4,000 sprints, each 50 backtests on one 12-year sample (10 nights x 5 runs). 30% of worlds hide a real edge (ILLUSTRATIVE); 70% are null.
Four arms, SAME 50-backtest budget:
  five_knobs_as_practised   every run re-draws all five knobs; the notebook remembers one experiment per night (N = 10); judged against the N-aware bar for N = 10
  five_knobs_all_logged     same runs, but every run is in a registry (N = 50)
  one_change_registry       each run changes exactly one knob of the accepted config; every run is in the registry (N = 50)
  one_change_no_count       one-change habit, but the claim is judged naively (t >= 2, no N)
plus a naive (t >= 2) column for each. A 'claim' is the best run clearing the bar. A claim is FALSE if the world is null or the config lacks the real (knob, value).
Outputs (course_lab/outputs/L3/a8/):
  a8_1_summary.json       headline rates and the world definition
  a8_1_arms.csv           one row per arm: claim rate in null worlds, false-discovery share of all claims, power, N judged
  a8_1_exemplar_*.jsonl   one null-world sprint run through the REAL factory TrialRegistry (fixed clock): five-knob style and one-change style
  a8_1_freeze.json        the freeze: hash of the data snapshot, universe size, code version, policy hash (the 'freeze' step)
  a8_1_prereg_card.json   the eight-field pre-registration card for the exemplar sprint's one bet
Simulated data. Not investment advice.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a8_common import (BASE, FIXED_CLOCK, KNOBS, NAIVE_BAR, NIGHTS, OUT, P_REAL, EDGE, RUNS, SD, START, TODAY, YEARS, bar, best_of, is_true_config,  # noqa: E402
                       make_world, one_change_violations, run_five_knobs, run_one_change, save_csv, save_json)
from factory import TrialRegistry  # noqa: E402  (read-only)

N_SPRINTS = 4000


def arms_table():
    acc = {}
    for s in range(N_SPRINTS):
        w = make_world(s)
        fk = run_five_knobs(dict(w, rng=make_world(s)["rng"]))
        oc = run_one_change(dict(w, rng=make_world(s)["rng"]))
        for name, runs, style, n_judged, naive in (
                ("five_knobs_as_practised", fk, "best", NIGHTS, False), ("five_knobs_all_logged", fk, "best", RUNS, False),
                ("one_change_registry", oc, "one_change", RUNS, False), ("one_change_no_count", oc, "one_change", 1, True),
                ("five_knobs_naive_t2", fk, "best", 1, True)):
            b = best_of(runs, style)
            threshold = NAIVE_BAR if naive else bar(n_judged)
            claim = b["sr_hat"] >= threshold
            a = acc.setdefault(name, {"null_sprints": 0, "null_claims": 0, "real_sprints": 0, "real_claims": 0, "real_correct": 0, "n_judged": n_judged, "threshold": threshold})
            if w["real"]:
                a["real_sprints"] += 1
                a["real_claims"] += claim
                a["real_correct"] += claim and is_true_config(w, b["config"])
            else:
                a["null_sprints"] += 1
                a["null_claims"] += claim
    rows = []
    for name, a in acc.items():
        false_claims = a["null_claims"] + (a["real_claims"] - a["real_correct"])
        all_claims = a["null_claims"] + a["real_claims"]
        rows.append({"arm": name, "n_judged": a["n_judged"], "bar_annual_sharpe": a["threshold"],
                     "null_sprints": a["null_sprints"], "claim_rate_in_null_worlds": a["null_claims"] / a["null_sprints"],
                     "claim_rate_se": (a["null_claims"] / a["null_sprints"] * (1 - a["null_claims"] / a["null_sprints"]) / a["null_sprints"]) ** 0.5,
                     "all_claims": all_claims, "false_share_of_claims": false_claims / all_claims if all_claims else 0.0,
                     "power_real_and_correct": a["real_correct"] / a["real_sprints"], "real_sprints": a["real_sprints"]})
    return rows


def exemplar():
    """First null world where the overnight style would announce a discovery (N = 10 bar) and the one-change style does not."""
    for s in range(N_SPRINTS):
        w = make_world(s)
        if w["real"]:
            continue
        fk, oc = run_five_knobs(dict(w, rng=make_world(s)["rng"])), run_one_change(dict(w, rng=make_world(s)["rng"]))
        if best_of(fk, "best")["sr_hat"] >= bar(NIGHTS) and best_of(oc, "one_change")["sr_hat"] < bar(RUNS):
            return s, fk, oc
    raise RuntimeError("no exemplar")


def write_registry(path, runs, family):
    if os.path.exists(path):
        os.remove(path)
    reg = TrialRegistry(path, clock=FIXED_CLOCK)
    for r in runs:
        night = (r["run"] - 1) // 5 + 1 if r["run"] > 1 else 0
        reg.append(strategy="knobs_" + "".join(map(str, r["config"])), family=family, status="ok", sprint_night=night, config_knobs=list(r["config"]),
                   knob_names=list(KNOBS), parent_trial=r["parent"], changed_knobs=[KNOBS[k] for k in r["changed"]],
                   net_sharpe=round(r["sr_hat"], 4), cost_multiple=1.0, seed=0)
    return reg


def main():
    rows = arms_table()
    save_csv("a8_1_arms", rows)
    s, fk, oc = exemplar()
    reg_fk = write_registry(os.path.join(OUT, "a8_1_exemplar_five_knobs.jsonl"), fk, "a8_1_five_knobs")
    reg_oc = write_registry(os.path.join(OUT, "a8_1_exemplar_one_change.jsonl"), oc, "a8_1_one_change")
    bfk, boc = best_of(fk, "best"), best_of(oc, "one_change")
    ex = {"world_seed": s, "world_is_null": True,
          "five_knobs": {"n_registry_rows": reg_fk.n, "verify": reg_fk.verify(RUNS)[1], "best_run": bfk["run"], "best_sr_hat": round(bfk["sr_hat"], 3),
                         "n_remembered_by_notebook": NIGHTS, "bar_at_n10": round(bar(NIGHTS), 3), "bar_at_n50": round(bar(RUNS), 3),
                         "claim_with_n10": bfk["sr_hat"] >= bar(NIGHTS), "claim_with_n50": bfk["sr_hat"] >= bar(RUNS),
                         "runs_that_changed_more_than_one_knob": len(one_change_violations(reg_fk.rows())), "anchor": list(reg_fk.anchor())},
          "one_change": {"n_registry_rows": reg_oc.n, "verify": reg_oc.verify(RUNS)[1], "accepted_run": boc["run"], "accepted_sr_hat": round(boc["sr_hat"], 3),
                         "claim_with_n50": boc["sr_hat"] >= bar(RUNS), "runs_that_changed_more_than_one_knob": len(one_change_violations(reg_oc.rows())),
                         "accepted_steps": sum(1 for r in oc if r.get("accepted")) - 1, "anchor": list(reg_oc.anchor())}}
    # the freeze: what is pinned before the first run (data snapshot hash, universe, code, policy)
    import gtm
    from factory.harness import code_version
    g = gtm.generate()
    data_hash = hashlib.sha256(g.r.tobytes()).hexdigest()[:12]
    pol = os.path.join(os.path.dirname(OUT), "..", "..", "demos", "i10_2_policy_v1_1.yaml")
    pol_hash = hashlib.sha256(open(pol, "rb").read()).hexdigest()[:12]
    freeze = {"frozen_on": TODAY, "market_seed": 3, "data_sha256_12": data_hash, "days": int(g.r.shape[0]), "names_ever_listed": int(g.r.shape[1]),
              "evaluation_start_index": START, "code_version": code_version(), "policy_sha256_12": pol_hash, "policy_file": "course_lab/demos/i10_2_policy_v1_1.yaml"}
    save_json("a8_1_freeze", freeze)
    card = {"bet": "B1: does skipping 10 days instead of 5 improve momentum 120/5?", "hypothesis": "Skipping the last 10 days (not 5) removes short-term reversal contamination and raises net Sharpe.",
            "metric": "net Sharpe at 1x costs (factory.evaluate, t+1_open)", "split": f"single frozen sample, index {START} onward; no re-cut after the first look",
            "threshold": "DSR >= 0.95 at the registry's N at decision time; t >= 3.0", "seeds": "market_seed 3, seed 0",
            "commit": freeze["code_version"], "data_hash": data_hash, "kill_rule": "net Sharpe at 2x costs <= 0, or lag retention < 0.75, or DSR < 0.95 at decision time",
            "written_on": TODAY, "written_before_first_run": True}
    save_json("a8_1_prereg_card", card)
    summary = {"world": {"knobs": 5, "values": 5, "runs_per_sprint": RUNS, "nights": NIGHTS, "years": YEARS, "sr_se": round(SD, 4), "p_real": P_REAL, "edge_annual_sharpe": EDGE,
                         "label": "SIMULATED research process, ILLUSTRATIVE parameters"},
               "n_sprints": N_SPRINTS, "naive_bar_annual_sharpe": round(NAIVE_BAR, 3), "bars": {f"N={n}": round(bar(n), 3) for n in (1, 10, 50)},
               "arms": {r["arm"]: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "arm"} for r in rows},
               "exemplar": ex, "freeze": freeze}
    save_json("a8_1_summary", summary)
    for r in rows:
        print(f"{r['arm']:<26} N judged {r['n_judged']:>3}  bar {r['bar_annual_sharpe']:.3f}  claims in null worlds {100 * r['claim_rate_in_null_worlds']:5.1f}% (se {100 * r['claim_rate_se']:.1f})  "
              f"false share of claims {100 * r['false_share_of_claims']:5.1f}%  power {100 * r['power_real_and_correct']:5.1f}%")
    print(ex)
    print(freeze)


if __name__ == "__main__":
    main()
