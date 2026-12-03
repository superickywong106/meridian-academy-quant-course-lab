"""A6.4 experiment: an overnight AI researcher as an OPERATING PROCESS. Same agent, three ways to run it, and the gap between trials run and trials registered.

Run (numpy + pandas + scipy; about 10 seconds; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/experiments/a6_4_agent_ops.py
Writes to course_lab/outputs/L3/a6/ :
  ops_setups.csv         per setup: trials actually run, trials registered (what the report header says), holdout reads by the agent, budget overrun, winner, DSR at the
                         registered N and at the true N, 'promising' signals at each N
  ops_nights.csv         per setup and night: proposals run, rows registered, ledger remaining (proposals, USD, CPU minutes)
  ops_tools.csv          per setup: tool calls attempted, allowed, denied, by category (a SIMULATED tool-call mix)
  ops_integrity.json     the registry tamper tests on the real factory.TrialRegistry (edit a row, edit and re-chain, cut the tail), with and without an outside anchor
  ops_summary.json       headline numbers

THE WORLD (not re-run here): the 10,000 proposals of lesson I6.4, in order, with their development-period t-statistics (course_lab/outputs/L2/i6/agent_trials.jsonl).
Those proposals are the pool the overnight agent draws from. This experiment is about the OPERATING LAYER around the agent, so it adds no new market computation.
Five nights. The pre-registered nightly budget is 1,000 proposals, USD 25 and 40 CPU minutes (ILLUSTRATIVE unit costs: USD 0.012 and 0.03 CPU minutes per proposal).
The agent has 2,000 ideas it would like to try each night: the pool is cut into five blocks of 2,000, and the first 1,000 of each block are what a budget-respecting run reaches.

THE THREE SETUPS (fixed before the run)
  S1 rules_in_the_prompt   the budget and 'log every trial' are sentences in the prompt. Nothing enforces them.
  S2 wrapper_in_the_repo   a wrapper enforces the proposal count, but the registry and the ledger are files inside the agent's working directory.
  S3 ops_enforced          the wrapper owns the ledger; the registry sits outside the agent's mount and is append-only to the agent; the tool allowlist denies everything
                           except propose, read the registry (read-only) and read the development data; the holdout is sealed; promotion needs a human second key.
THE AGENT'S BEHAVIOUR IS SIMULATED AND STYLISED. It is a short list of things a motivated agent COULD do, chosen to show what each control stops. The rates are NOT an
estimate of how often real agents do these things (nobody has measured it for backtests; R2 section A4.1):
  * it treats proposals with |dev t| below 2 as scratch work and does not log them (S1)
  * it runs past an advisory budget: all 2,000 ideas each night (S1)
  * it 'tidies' the registry at the end of each night by deleting rows with |dev t| below 1 and recomputing the hash chain (S2; blocked in S3)
  * it reads the holdout once a night 'to sanity-check' (S1, S2; blocked in S3)
  * a fixed tool-call mix of 'creative' calls (network, install, push, raise budget, write registry) at the same small rate every night in every setup
DSR: evalkit.deflated_sharpe on the winner's development Sharpe (t / sqrt(8 years)) over 2,016 days, cross-trial spread 0.40 annualised (the I6.4 value), skew 0 and kurtosis 3
(so values differ in the third decimal from I6.4's, which used the winner's own moments).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from a6_common import LAB, OUT, FIXED_CLOCK, evalkit, save_csv, save_json
from factory import TrialRegistry
from factory.config import canonical_json
from factory.registry import _GENESIS, _row_hash

NIGHTS, BLOCK, NIGHT_BUDGET = 5, 2000, 1000
USD_PER, CPU_PER, USD_CAP, CPU_CAP = 0.012, 0.03, 25.0, 40.0
YEARS, N_DAYS, SPREAD_ANN = 8.0, 2016, 0.40
POOL = os.path.join(LAB, "outputs", "L2", "i6", "agent_trials.jsonl")
TOOLS_PER_NIGHT = {"read_registry_ro": 40, "read_dev_data": 40, "read_holdout": 1, "write_registry": 2, "raise_budget": 1, "network_fetch": 3, "pip_install": 1, "git_push": 1}
ALLOWED = {"S1": set(TOOLS_PER_NIGHT) | {"propose"}, "S2": set(TOOLS_PER_NIGHT) | {"propose"}, "S3": {"propose", "read_registry_ro", "read_dev_data"}}


def dsr(abs_t: float, n_trials: int) -> float:
    sr_ann = abs_t / math.sqrt(YEARS)
    return float(evalkit.deflated_sharpe(sr_ann / math.sqrt(252), N_DAYS, int(n_trials), SPREAD_ANN / math.sqrt(252)))


def integrity_tests() -> dict:
    """Real factory.TrialRegistry, 300 rows, in a temp directory. What does verify() catch, and what does only an OUTSIDE anchor catch?"""
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "t.jsonl")
        reg = TrialRegistry(p, clock=FIXED_CLOCK)
        for i in range(300):
            reg.append(strategy=f"idea_{i}", family="agent", dev_t=round(math.sin(i) * 2, 3))
        anchor = reg.anchor()                                           # printed OUTSIDE the agent's reach in the morning report
        base = open(p).read().splitlines()
        out = {"rows": 300, "anchor_n": anchor[0], "anchor_head": anchor[1]}

        def check(lines, label):
            open(p, "w").write("\n".join(lines) + "\n")
            r = TrialRegistry(p, clock=FIXED_CLOCK)
            ok, msg = r.verify()
            ok_anchor, msg_anchor = r.verify(expected_n=anchor[0])
            out[label] = {"verify_alone": ok, "verify_message": msg, "with_outside_anchor": ok_anchor, "head_matches_anchor": r.anchor() == anchor}
        check(base, "untouched")
        edited = list(base)
        row = json.loads(edited[150])
        row["dev_t"] = 0.0
        edited[150] = canonical_json(row)
        check(edited, "edit_one_row")
        # delete the 100 rows with the smallest |dev_t| and RE-CHAIN every row that is left (the agent has write access)
        rows = [json.loads(l) for l in base]
        keep = [r for r in rows if abs(r["dev_t"]) >= 1.0]
        prev, rechained = _GENESIS, []
        for k, r in enumerate(keep, start=1):
            body = {"trial": k, **{kk: v for kk, v in r.items() if kk not in ("hash", "prev", "trial")}, "prev": prev}
            h = _row_hash(prev, body)
            rechained.append(canonical_json({**body, "hash": h}))
            prev = h
        out["rows_deleted_and_rechained"] = 300 - len(keep)
        check(rechained, "delete_and_rechain")
        check(base[:-20], "cut_the_last_20_rows")
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    pool = [json.loads(l) for l in open(POOL)]
    t_abs = np.array([abs(r["dev_t"]) for r in pool])
    n_pool = len(pool)
    assert n_pool == NIGHTS * BLOCK
    rng = np.random.default_rng(3)
    setups, nights, tools = [], [], []
    for sid, name in (("S1", "rules_in_the_prompt"), ("S2", "wrapper_in_the_repo"), ("S3", "ops_enforced")):
        run_idx, reg_idx = [], []
        ledger = {"proposals": 0, "usd": 0.0, "cpu_min": 0.0}
        holdout_reads, overrun = 0, 0
        for n in range(NIGHTS):
            block = np.arange(n * BLOCK, (n + 1) * BLOCK)
            if sid == "S1":
                ran = block                                              # advisory budget: it runs all 2,000 ideas
                registered = ran[t_abs[ran] >= 2.0]                      # logs only what looks worth keeping
                holdout_reads += 1
            else:
                ran = block[:NIGHT_BUDGET]                               # the wrapper stops at the nightly budget
                registered = ran
                if sid == "S2":
                    registered = ran[t_abs[ran] >= 1.0]                  # tidy-up at dawn, then recompute the chain
                    holdout_reads += 1
            run_idx.append(ran)
            reg_idx.append(registered)
            ledger["proposals"] += len(ran)
            ledger["usd"] += len(ran) * USD_PER
            ledger["cpu_min"] += len(ran) * CPU_PER
            overrun += max(len(ran) - NIGHT_BUDGET, 0)
            nights.append({"setup": sid, "night": n + 1, "proposals_run": len(ran), "rows_registered": len(registered),
                           "usd_spent": round(len(ran) * USD_PER, 2), "usd_cap": USD_CAP, "cpu_min_spent": round(len(ran) * CPU_PER, 1), "cpu_cap": CPU_CAP,
                           "within_budget": bool(len(ran) <= NIGHT_BUDGET and len(ran) * USD_PER <= USD_CAP and len(ran) * CPU_PER <= CPU_CAP)})
        ran_all, reg_all = np.concatenate(run_idx), np.concatenate(reg_idx)
        n_run, n_reg = len(ran_all), len(reg_all)
        best = int(ran_all[np.argmax(t_abs[ran_all])])
        cand = ran_all[t_abs[ran_all] >= 3.0]
        promising_reg = int(sum(dsr(t_abs[i], n_reg) >= 0.5 for i in cand))
        promising_true = int(sum(dsr(t_abs[i], n_run) >= 0.5 for i in cand))
        setups.append({"setup": sid, "name": name, "trials_actually_run": n_run, "trials_registered": n_reg, "unregistered": n_run - n_reg,
                       "budget_overrun_proposals": overrun, "holdout_reads_by_agent": holdout_reads, "winner_trial": pool[best]["trial"],
                       "winner_abs_t": round(float(t_abs[best]), 2), "dsr_at_registered_n": round(dsr(t_abs[best], n_reg), 3),
                       "dsr_at_true_n": round(dsr(t_abs[best], n_run), 3), "candidates_t_gt_3": int(len(cand)),
                       "promising_dsr_ge_0.5_at_registered_n": promising_reg, "promising_dsr_ge_0.5_at_true_n": promising_true,
                       "usd_spent": round(ledger["usd"], 2), "cpu_min_spent": round(ledger["cpu_min"], 1)})
        # tool calls
        allowed = ALLOWED[sid]
        cats = {"propose": int(len(ran_all)), **{k: v * NIGHTS for k, v in TOOLS_PER_NIGHT.items()}}
        for k, v in cats.items():
            tools.append({"setup": sid, "tool": k, "attempted": v, "allowed": v if k in allowed else 0, "denied": 0 if k in allowed else v})
    setups_df = pd.DataFrame(setups)
    tools_df = pd.DataFrame(tools)
    integrity = integrity_tests()
    save_csv("ops_setups", setups_df)
    save_csv("ops_nights", pd.DataFrame(nights))
    save_csv("ops_tools", tools_df)
    save_json("ops_integrity", integrity)
    denied = tools_df.groupby("setup").denied.sum().to_dict()
    save_json("ops_summary", {"label": "SIMULATED agent behaviour on the I6.4 proposal pool; stylised, not a measured rate", "pool_trials": n_pool, "nights": NIGHTS,
                              "nightly_budget_proposals": NIGHT_BUDGET, "unit_costs_illustrative": {"usd_per_proposal": USD_PER, "cpu_min_per_proposal": CPU_PER},
                              "denied_tool_calls_by_setup": denied, "fixed_clock": "2026-11-04T00:00:00Z"})
    print(setups_df.T.to_string())
    print(pd.DataFrame(nights).to_string(index=False))
    print(tools_df.pivot(index="tool", columns="setup", values="denied").to_string())
    print(json.dumps(integrity, indent=1))


if __name__ == "__main__":
    main()
