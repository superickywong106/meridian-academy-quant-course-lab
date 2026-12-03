"""I2.6 lab: re-score the Course 1 capstone under the Factory's evaluation policy (policy-v1).

Run (numpy + pandas only, about 2 minutes, deterministic):
    python3 course_lab/experiments/i2_rescore.py

Reads the FROZEN policy file course_lab/demos/i2_6_policy_v1.yaml (every threshold below comes from it, none is typed here), the
Ground-Truth Market (seed 3, evaluation from index 252) and E10's trial registry (course_lab/outputs/L1/e10/capstone_trials.csv, N = 89).
Two candidates from the Course 1 capstone:
  Momentum 120/5   the HELD book: net Sharpe 0.54 (family = E10's 28 momentum cells)
  Strategy Zero    the KILLED book: 20-day breakout, hold 10, point-in-time, net 0.01 (family = the 60 breakout settings)
Evidence for each: headline net Sharpe and its stationary-bootstrap 95% CI; t-statistic; DSR with N from the REGISTRY and the spread of
Sharpe ratios from the candidate's own family; PBO of the family (CSCV, 16 blocks); CPCV (10 groups, 3 test, 36 paths) of the search
procedure "pick the family's best cell on the training days, trade it on the test days", median and 5th-percentile path Sharpe;
net Sharpe at 2x costs and with one more day of lag (asserted against Course 1); and the pre-registered confirmation: the same fixed
setting run on 10 NEW markets (seeds 101-110, never used in this course).
Verdict rule (from the policy): KILL if any kill line trips; PROMOTE only if every promote line passes; otherwise HOLD.

Outputs (course_lab/outputs/L2/i2/):
  rescore_verdict.json          evidence, gate results, verdict, claim sentence for each candidate
  rescore_table.csv             one row per candidate x gate: kind, threshold, value, passed
  rescore_cpcv_paths.csv        the 36 path Sharpes for each family
  rescore_confirmation.csv      the 10 fresh markets: net Sharpe of Momentum 120/5
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import CPCV, deflated_sharpe_report, pbo_cscv, sharpe_ci, sharpe_ratio  # noqa: E402

POLICY_PATH = os.path.join(C.LAB, "demos", "i2_6_policy_v1.yaml")
MARKET_SHARPE = 0.50


def sr(x):
    return sharpe_ratio(x, 252)


def sr_all(M):
    return M.mean(0) / M.std(0, ddof=1) * np.sqrt(252)


def cpcv_family(M: np.ndarray, P: dict) -> np.ndarray:
    """36-path CPCV of 'pick the family's best cell on the training days, trade it on the test days'."""
    n = len(M)
    t0, t1 = np.arange(n), np.arange(n) + P["evaluation"]["label_window_days"]
    cv = CPCV(t0, t1, n_groups=P["cpcv"]["n_groups"], k_test=P["cpcv"]["k_test"], embargo=P["evaluation"]["embargo_days"])
    oos = []
    for s in cv.splits:
        x = M[s.train]
        j = int(np.argmax(x.mean(0) / x.std(0, ddof=1)))
        oos.append(M[s.test, j])
    paths = cv.assemble(oos)
    return np.array([sr(p) for p in paths])


def evaluate(name: str, headline: np.ndarray, family: np.ndarray, p2x: np.ndarray, plag: np.ndarray, fresh: np.ndarray, n_reg: int, P: dict) -> dict:
    ci = sharpe_ci(headline, n_boot=P["bootstrap"]["n_boot"], seed=P["bootstrap"]["seed"])
    d = deflated_sharpe_report(headline, sr_all(family), n_trials=n_reg)
    pbo = pbo_cscv(family, n_blocks=P["pbo"]["n_blocks"]).pbo
    paths = cpcv_family(family, P)
    head = sr(headline)
    ev = {"headline_net_sharpe": head, "ci_lo": ci["lo"], "ci_hi": ci["hi"], "t_stat": d["t_stat"], "n_trials_registry": n_reg, "sr0": d["sr0_annual"], "dsr": d["dsr"],
          "pbo": pbo, "cpcv_paths": len(paths), "cpcv_median": float(np.median(paths)), "cpcv_p5": float(np.percentile(paths, 5)), "cpcv_p95": float(np.percentile(paths, 95)),
          "net_sharpe_2x_costs": sr(p2x), "net_sharpe_lag_plus_1": sr(plag), "lag_retention": sr(plag) / head if head > 0 else float("nan"),
          "confirmation_median": float(np.median(fresh)), "confirmation_share_positive": float((fresh > 0).mean())}
    base = P["evaluation"]["baseline_sharpe"]
    k, pr, cf = P["kill_if_any"], P["promote_only_if_all"], P["confirmation"]
    conf_ok = ev["confirmation_median"] > cf["pass_if_median_net_sharpe_above"] and ev["confirmation_share_positive"] >= cf["pass_if_share_positive_at_least"]
    ev["confirmation_passed"] = bool(conf_ok)
    gates = [
        ("kill", "headline net Sharpe >= baseline", base, head, head >= base),
        ("kill", "CPCV 5th-percentile path Sharpe > 0", k["cpcv_p5_path_sharpe_at_or_below"], ev["cpcv_p5"], ev["cpcv_p5"] > k["cpcv_p5_path_sharpe_at_or_below"]),
        ("kill", "lag retention (+1 day) >= 0.75", k["lag_retention_below"], ev["lag_retention"], ev["lag_retention"] >= k["lag_retention_below"]),
        ("promote", "CPCV median path Sharpe >= baseline", base, ev["cpcv_median"], ev["cpcv_median"] >= base),
        ("promote", "DSR >= 0.95 (N from registry)", pr["dsr_at_least"], ev["dsr"], ev["dsr"] >= pr["dsr_at_least"]),
        ("promote", "PBO <= 0.20", pr["pbo_at_most"], pbo, pbo <= pr["pbo_at_most"]),
        ("promote", "95% CI lower bound > 0", pr["ci_lower_bound_above"], ev["ci_lo"], ev["ci_lo"] > pr["ci_lower_bound_above"]),
        ("promote", "net Sharpe at 2x costs > 0", pr["net_sharpe_at_2x_costs_above"], ev["net_sharpe_2x_costs"], ev["net_sharpe_2x_costs"] > pr["net_sharpe_at_2x_costs_above"]),
        ("promote", "t-statistic >= 3.0", pr["t_stat_at_least"], ev["t_stat"], ev["t_stat"] >= pr["t_stat_at_least"]),
        ("promote", "pre-registered confirmation passed", 1, float(conf_ok), conf_ok),
    ]
    killed = any(not ok for kind, _, _, _, ok in gates if kind == "kill")
    promoted = all(ok for kind, _, _, _, ok in gates if kind == "promote") and not killed
    verdict = "KILL" if killed else ("PROMOTE" if promoted else "HOLD")
    failed = [g[1] for g in gates if not g[4]]
    return {"name": name, "evidence": ev, "gates": [dict(kind=a, gate=b, threshold=c, value=d_, passed=bool(e)) for a, b, c, d_, e in gates],
            "verdict": verdict, "failed_gates": failed, "paths": paths}


def main() -> None:
    t_start = time.time()
    P = C.parse_flat_yaml(POLICY_PATH)
    assert P["policy"] == "policy-v1" and P["frozen_on"] == "2026-10-26"
    g, pit = C.load_gtm()
    grids = C.build_grids(g, pit)
    C.verify_grids(grids)
    reg = pd.read_csv(os.path.join(C.L1, "e10", "capstone_trials.csv"))
    n_reg = len(reg)
    assert n_reg == 89
    bo, mo = grids["breakout"], grids["momentum"]

    # stresses from Course 1 (asserted): 2x costs and one more day of lag
    def stress(w):
        return (C.gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=2.0)["net"][C.START:], C.gtm.pnl_from_weights(g, w, "t+2_open", cost_mult=1.0)["net"][C.START:])
    w_mom = C.momentum_weights(g, pit, 120, 5)
    m2x, mlag = stress(w_mom)
    w_sz = C.S.breakout(g, 20, 10, pit)
    z2x, zlag = stress(w_sz)
    assert (round(sr(m2x), 2), round(sr(mlag), 2)) == (-0.23, 0.61) and round(sr(z2x), 2) == -0.43, (sr(m2x), sr(mlag), sr(z2x))

    # pre-registered confirmation: fixed settings on NEW markets
    cf = P["confirmation"]
    fresh_m, fresh_z, rows = [], [], []
    for s in range(cf["first_seed"], cf["first_seed"] + cf["n_markets"]):
        gs = C.gtm.generate(C.gtm.GTMConfig(seed=s))
        pits = (gs.sid >= 0) & (gs.age >= 1)
        xm = C.gtm.pnl_from_weights(gs, C.momentum_weights(gs, pits, 120, 5), "t+1_open")["net"][C.START:]
        xz = C.gtm.pnl_from_weights(gs, C.S.breakout(gs, 20, 10, pits), "t+1_open")["net"][C.START:]
        fresh_m.append(sr(xm))
        fresh_z.append(sr(xz))
        rows.append({"seed": s, "momentum_120_5_net_sharpe": sr(xm), "strategy_zero_net_sharpe": sr(xz), "market_sharpe": sr(gs.mkt[C.START:])})
    conf = pd.DataFrame(rows)

    res = [evaluate("Momentum 120/5", mo["mom120_skip5"].to_numpy(), mo.to_numpy(), m2x, mlag, np.array(fresh_m), n_reg, P),
           evaluate("Strategy Zero 20/10", bo["high20_hold10"].to_numpy(), bo.to_numpy(), z2x, zlag, np.array(fresh_z), n_reg, P)]

    out, trows, prow = {"policy": P, "n_registry": n_reg, "candidates": []}, [], {}
    for r in res:
        e = r["evidence"]
        claim = (f"{r['name']}: net Sharpe {e['headline_net_sharpe']:.2f} (95% CI {e['ci_lo']:.2f} to {e['ci_hi']:.2f}; N = {e['n_trials_registry']}; DSR {e['dsr']:.2f}; "
                 f"PBO {e['pbo']:.2f}; CPCV median {e['cpcv_median']:.2f}, 5th percentile {e['cpcv_p5']:.2f}). Verdict {r['verdict']}.")
        out["candidates"].append({"name": r["name"], "verdict": r["verdict"], "claim": claim, "failed_gates": r["failed_gates"],
                                  "evidence": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()},
                                  "gates": [{**gt, "threshold": round(gt["threshold"], 4), "value": round(gt["value"], 4)} for gt in r["gates"]]})
        for gt in r["gates"]:
            trows.append({"candidate": r["name"], **gt})
        prow[r["name"]] = r["paths"]
    mom_e = res[0]["evidence"]
    out["momentum_what_would_promote_it"] = {
        "years_for_t3_at_sharpe_0_54": round((3.0 / 0.54) ** 2, 1), "years_for_t2_at_sharpe_0_54": round((2.0 / 0.54) ** 2, 1),
        "sr0_expected_best_of_89": round(mom_e["sr0"], 2), "note": "[MATH] years = (t / Sharpe)^2; DSR cannot pass while the observed Sharpe is below SR0"}
    out["confirmation_seeds"] = f"{cf['first_seed']}-{cf['first_seed'] + cf['n_markets'] - 1}"
    out["confirmation_market_sharpe_median"] = round(float(conf.market_sharpe.median()), 2)
    C.save_csv("rescore_table.csv", pd.DataFrame(trows))
    C.save_csv("rescore_cpcv_paths.csv", pd.DataFrame({"path": np.arange(1, 37), "momentum_family": prow["Momentum 120/5"], "breakout_family": prow["Strategy Zero 20/10"]}))
    C.save_csv("rescore_confirmation.csv", conf)
    C.save_json("rescore_verdict.json", out)
    pd.set_option("display.width", 220)
    for c in out["candidates"]:
        print("\n==", c["name"], "->", c["verdict"])
        print(c["claim"])
        for gt in c["gates"]:
            print(f"  [{'pass' if gt['passed'] else 'FAIL'}] {gt['kind']:7s} {gt['gate']:42s} value {gt['value']:>8}  threshold {gt['threshold']}")
    print(conf.round(2).to_string(index=False))
    print(out["momentum_what_would_promote_it"])
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
