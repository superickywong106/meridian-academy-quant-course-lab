"""I5.6 lab: LightGBM against a ridge baseline after costs, under policy-v1, with a kill-or-keep memo. Written and frozen BEFORE the first run.

Run (Python 3.12; about 20 minutes on 4 vCPUs, after the other i5_*.py experiments have written their registries):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy python course_lab/experiments/i5_lab.py
Writes to course_lab/outputs/L2/i5/ :
  lab_trials.jsonl         registry of the lab: headline walk-forward runs and every CPCV path run (one evaluate() call each; fixed clock)
  lab_confirm_trials.jsonl registry of the confirmation: the same three candidates on 10 other markets
  lab_cpcv_paths.csv       36 CPCV paths: ridge and LightGBM net Sharpe at 1x and 2x costs and their difference
  lab_confirmation.csv     10 other markets (seeds 101-110): net Sharpe of the rule, ridge and LightGBM
  lab_gates.csv            every gate: kind, value, threshold, pass/fail, per candidate
  lab_curves_monthly.csv   growth of $1 after costs (walk-forward, from Y03): rule, ridge, LightGBM, market
  lab_verdict.json         the memo's numbers: verdicts, N, DSR, intervals, what would change my mind

CANDIDATES (fixed):
  rule_mom_120_5   the score is E9's momentum column, nothing fitted                                   (the 'boring' reference)
  ridge            sklearn Ridge(alpha=100) on mom, rev, vol, size, noise1, noise2 (z-scored by date), label dm20          (THE BASELINE the ML must beat)
  lgbm             LightGBM regression, 7 leaves, 150 trees, learning_rate 0.03, min_child_samples 5000, lambda_l2 10, subsample 0.7, colsample 0.8 (no tuning, no search)
  Same label (demeaned 20-day return, next open to open), same BandBook(enter 10%, keep until outside 25%), weekly decisions, same costs (half-spread at 1x; 2x in the sweep).
KILL CRITERIA (written before training; 'linear or die'):
  K1  LightGBM must beat ridge by at least 0.15 net Sharpe in the MEDIAN CPCV path, and in at least 75% of the 36 paths.
  K2  and at 2x costs its median path must still be above zero.
  policy-v1 (course_lab/demos/i2_6_policy_v1.yaml, frozen 2026-10-26; thresholds read from that file, never retyped):
  kill if any:       headline net Sharpe below baseline 0.50 | CPCV 5th-percentile path Sharpe <= 0 | lag retention (t+2 open over t+1 open, gross) below 0.75
  promote if all:   CPCV median path >= 0.50 | DSR >= 0.95 at the true N | bootstrap 95% lower bound > 0 | net Sharpe at 2x costs > 0 | t >= 3.0 |
                    confirmation on 10 other markets (median net Sharpe > 0 and at least 70% positive)  | (PBO <= 0.20 is not defined for 3 candidates: reported for the I5.3 grid instead)
  Verdict KEEP = K1, K2 and every promote gate pass; KILL = a kill gate or K1/K2 fails for the ML candidate; otherwise HOLD.
CPCV: evalkit.CPCV(n_groups=10, k_test=3) = 120 splits, 36 paths (policy-v1); purge by label end (t + 21 days, the label's own window, not the 5 days of the I2 labels); embargo 5 days.
N: the I4.6 ledger (236 variants of Course 1, I3 and I4; outputs/L2/i4/bakeoff_n_ledger.json) + the DISTINCT variants across the I5 registries (labels, selection, search, retrain, trades;
   stamp re-runs count once; the answer-key registry does not count) + this lab's three. An upper bound, as in I4.6.
Headline = annual walk-forward from day 756 (Y03-Y12), because a fitted model needs training years; the market's Sharpe over the same years is printed beside it.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from i5_common import (BandBook, MLSpec, OOS0, OUT, SEED, START, cfg_for, evalkit, fresh_registry, load_world, paired_ci, run, save_csv, save_json)
from i2_common import parse_flat_yaml

FEATS = ("mom", "rev", "vol", "size", "noise1", "noise2")
H = 20
BOOK = BandBook(0.10, 0.25)
LGB_HOUSE = (("colsample_bytree", 0.8), ("learning_rate", 0.03), ("min_child_samples", 5000), ("num_leaves", 7), ("reg_lambda", 10.0), ("rounds", 150), ("subsample", 0.7))
MARGIN, WIN_SHARE = 0.15, 0.75
POLICY = parse_flat_yaml(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demos", "i2_6_policy_v1.yaml"))
SPEC = {"ridge": MLSpec("ridge", FEATS, f"dm{H}", "ridge", (("alpha", 100.0),)), "lgbm": MLSpec("lgbm", FEATS, f"dm{H}", "lgbm_reg", LGB_HOUSE)}


def count_true_n() -> dict:
    """Distinct variants across the I5 registries (excluding the diagnostic answer-key registry, stamp what-ifs and this lab)."""
    names = {}
    for f in ("labels_trials", "selection_trials", "search_trials", "retrain_trials", "trades_trials"):
        path = os.path.join(OUT, f + ".jsonl")
        rows = [json.loads(x) for x in open(path) if x.strip()]
        keep = [r for r in rows if not r["strategy"].endswith("_stamp")]
        names[f] = {r["strategy"]: r.get("net_sharpe") for r in keep}
    allv = {k: v for d in names.values() for k, v in d.items()}
    ledger = json.load(open(os.path.join(OUT, "..", "i4", "bakeoff_n_ledger.json")))["n_true"]                      # I4.6: 236 variants of Course 1, I3 and I4
    return {"per_registry": {k: len(v) for k, v in names.items()}, "distinct": len(allv), "prior_n_i4_6_ledger": int(ledger),
            "net_sharpes": [v for v in allv.values() if v is not None and np.isfinite(v)]}


def fit_pair(X, y, tr, te):
    import lightgbm as lgb
    from i5_common import LGB_BASE
    from sklearn.linear_model import Ridge
    r = Ridge(alpha=100.0).fit(X[tr], y[tr]).predict(X[te])
    prm = dict(LGB_BASE) | {k: v for k, v in dict(LGB_HOUSE).items() if k != "rounds"}
    g = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), num_boost_round=150).predict(X[te])
    return r, g


def gates(name, ts, ci, dsr, cp_med, cp_p5, confirm, pol):
    lag = ts.lag_gross_sharpe
    ret = lag["t+2_open"] / lag["t+1_open"] if lag["t+1_open"] > 0 else float("nan")
    years = len(ts.net_returns) / 252
    t_stat = ts.net["sharpe"] * np.sqrt(years)
    G = [("kill", "headline net Sharpe >= baseline", ts.net["sharpe"], pol["evaluation"]["baseline_sharpe"], ts.net["sharpe"] >= pol["evaluation"]["baseline_sharpe"]),
         ("kill", "CPCV 5th-percentile path Sharpe > 0", cp_p5, 0.0, cp_p5 > 0),
         ("kill", "lag retention (+1 day) >= 0.75", ret, pol["kill_if_any"]["lag_retention_below"], bool(ret >= pol["kill_if_any"]["lag_retention_below"]))]
    P = [("promote", "CPCV median path Sharpe >= baseline", cp_med, pol["evaluation"]["baseline_sharpe"], cp_med >= pol["evaluation"]["baseline_sharpe"]),
         ("promote", "DSR >= 0.95 (true N)", dsr, pol["promote_only_if_all"]["dsr_at_least"], dsr >= pol["promote_only_if_all"]["dsr_at_least"]),
         ("promote", "95% CI lower bound > 0", ci["lo"], 0.0, ci["lo"] > 0),
         ("promote", "net Sharpe at 2x costs > 0", ts.cost_net_sharpe["2x"], 0.0, ts.cost_net_sharpe["2x"] > 0),
         ("promote", "t-statistic >= 3.0", t_stat, pol["promote_only_if_all"]["t_stat_at_least"], t_stat >= pol["promote_only_if_all"]["t_stat_at_least"]),
         ("promote", "confirmation on 10 other markets", confirm["median"], 0.0, bool(confirm["median"] > 0 and confirm["share_positive"] >= pol["confirmation"]["pass_if_share_positive_at_least"]))]
    return [{"candidate": name, "kind": k, "gate": g, "value": round(float(v), 3) if np.isfinite(v) else None, "threshold": t, "passed": bool(p)} for k, g, v, t, p in G + P]


def main():
    t0 = time.time()
    W, panel = load_world()
    X, y, rt = W.X(FEATS), W.label(f"dm{H}"), W.rt
    reg = fresh_registry("lab_trials")
    cfg_head = cfg_for(start=OOS0, lags=("t+1_close", "t+1_open", "t+2_open"), cost_sweep=(2.0,))
    cfg_path = cfg_for(start=START)
    out = {"policy": POLICY["policy"], "frozen_on": POLICY["frozen_on"]}

    # ---- headline: annual walk-forward
    head, rets = {}, {}
    pred_rule = np.where(rt >= OOS0, W.col["mom"], np.nan)
    scores_head = {"rule_mom_120_5": W.to_scores(pred_rule, np.isfinite(pred_rule))}
    for nm in ("ridge", "lgbm"):
        pred, _ = W.scores(SPEC[nm])
        scores_head[nm] = W.to_scores(pred, np.isfinite(pred))
        ok = np.isfinite(pred) & np.isfinite(y)
        out.setdefault("grade", {})[nm] = W.grade(pred, ok, y_ref=y, h=H)
    out["grade"]["rule_mom_120_5"] = W.grade(pred_rule, np.isfinite(pred_rule) & np.isfinite(y), y_ref=y, h=H)
    for nm, sc in scores_head.items():
        ts = run(f"i56_{nm}", "ml_lab", sc, BOOK, panel, reg, cfg_head)
        head[nm], rets[nm] = ts, ts.net_returns
        print(ts.headline(), ts.cost_net_sharpe, ts.lag_gross_sharpe, ts.turnover_x, flush=True)
    out["market_net_sharpe_same_years"] = head["ridge"].market["sharpe"]

    # ---- CPCV, 10 groups, 3 test: 120 splits, 36 paths
    cp = evalkit.CPCV(rt.astype(float), (rt + H + 1).astype(float), n_groups=10, k_test=3, embargo=5)
    print("CPCV splits", cp.n_splits, "paths", cp.n_paths, flush=True)
    oos_r, oos_g = [], []
    for i, s in enumerate(cp.splits):
        tr_idx = s.train[np.isfinite(y[s.train])]
        r, g = fit_pair(X, y, tr_idx, s.test)
        oos_r.append(r)
        oos_g.append(g)
        if i % 20 == 0:
            print(f"  split {i}/{cp.n_splits}  ({time.time() - t0:.0f}s)", flush=True)
    paths = {"ridge": cp.assemble(oos_r), "lgbm": cp.assemble(oos_g)}
    prow = []
    for p in range(cp.n_paths):
        r = {"path": p + 1}
        for nm in ("ridge", "lgbm"):
            ts = run(f"i56_{nm}_cpcv", "ml_lab_cpcv", W.to_scores(paths[nm][p]), BOOK, panel, reg, cfg_path)
            r[f"{nm}_net"], r[f"{nm}_net_2x"] = ts.net["sharpe"], ts.cost_net_sharpe["2x"]
        r["lgbm_minus_ridge"] = round(r["lgbm_net"] - r["ridge_net"], 2)
        prow.append(r)
    PD = pd.DataFrame(prow)
    save_csv("lab_cpcv_paths", PD)
    cps = {nm: {"median": float(PD[f"{nm}_net"].median()), "p5": float(PD[f"{nm}_net"].quantile(0.05)), "p95": float(PD[f"{nm}_net"].quantile(0.95)), "min": float(PD[f"{nm}_net"].min()),
                "max": float(PD[f"{nm}_net"].max()), "median_2x": float(PD[f"{nm}_net_2x"].median())} for nm in ("ridge", "lgbm")}
    wins = float((PD.lgbm_net - PD.ridge_net > 0).mean())
    out["cpcv"] = cps | {"paths": cp.n_paths, "splits": cp.n_splits, "lgbm_beats_ridge_share_of_paths": round(wins, 3),
                         "median_difference": round(float(PD.lgbm_minus_ridge.median()), 2), "purged_rows_per_split_mean": round(float(np.mean([s.purged for s in cp.splits])), 0)}
    ok_d, msg_d = reg.verify(expected_n=reg.n)
    assert ok_d, msg_d

    # ---- confirmation on 10 other markets
    creg = fresh_registry("lab_confirm_trials")
    crow = []
    for seed in range(POLICY["confirmation"]["first_seed"], POLICY["confirmation"]["first_seed"] + POLICY["confirmation"]["n_markets"]):
        W2, panel2 = load_world(seed)
        X2, y2 = W2.X(FEATS), W2.label(f"dm{H}")
        row = {"market_seed": seed}
        rule2 = np.where(W2.rt >= OOS0, W2.col["mom"], np.nan)
        ts = run(f"i56_confirm_rule_s{seed}", "ml_lab_confirm", W2.to_scores(rule2, np.isfinite(rule2)), BOOK, panel2, creg, cfg_for(start=OOS0))
        row["rule"] = ts.net["sharpe"]
        for nm in ("ridge", "lgbm"):
            pred, _ = W2.scores(SPEC[nm])
            ts = run(f"i56_confirm_{nm}_s{seed}", "ml_lab_confirm", W2.to_scores(pred, np.isfinite(pred)), BOOK, panel2, creg, cfg_for(start=OOS0))
            row[nm] = ts.net["sharpe"]
        row["market"] = ts.market["sharpe"]
        crow.append(row)
        print(row, f"({time.time() - t0:.0f}s)", flush=True)
    CD = pd.DataFrame(crow)
    CD["lgbm_minus_ridge"] = (CD.lgbm - CD.ridge).round(2)
    save_csv("lab_confirmation", CD)
    conf = {nm: {"median": float(CD[nm].median()), "share_positive": float((CD[nm] > 0).mean())} for nm in ("rule", "ridge", "lgbm")}
    out["confirmation"] = conf | {"lgbm_beats_ridge_markets": int((CD.lgbm_minus_ridge >= MARGIN).sum()), "markets": len(CD), "median_lgbm_minus_ridge": round(float(CD.lgbm_minus_ridge.median()), 2),
                                  "lgbm_better_than_ridge_at_all_markets": int((CD.lgbm_minus_ridge > 0).sum())}

    # ---- N, DSR, intervals, gates
    nn = count_true_n()
    n_true = nn["prior_n_i4_6_ledger"] + nn["distinct"] + 3
    ts_sharpes = np.array(nn["net_sharpes"] + [head[k].net["sharpe"] for k in head])
    out["N"] = {"i4_6_ledger": nn["prior_n_i4_6_ledger"], "per_registry": nn["per_registry"], "i5_distinct": nn["distinct"], "lab": 3, "true_N": n_true}
    G = []
    for nm in ("rule_mom_120_5", "ridge", "lgbm"):
        ts = head[nm]
        rep = evalkit.deflated_sharpe_report(ts.net_returns, ts_sharpes, n_trials=n_true)
        ci = evalkit.sharpe_ci(ts.net_returns, n_boot=POLICY["bootstrap"]["n_boot"], seed=POLICY["bootstrap"]["seed"])
        key = nm if nm in cps else "ridge"
        cm, c5 = (cps[nm]["median"], cps[nm]["p5"]) if nm in cps else (ts.net["sharpe"], ts.net["sharpe"])      # a rule has nothing fitted: every CPCV path is the same series
        G += gates(nm, ts, ci, rep["dsr"], cm, c5, conf[nm if nm != "rule_mom_120_5" else "rule"], POLICY)
        out.setdefault("headline", {})[nm] = {"net": ts.net["sharpe"], "gross": ts.gross["sharpe"], "net_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x, "ci95": [round(ci["lo"], 2), round(ci["hi"], 2)],
                                              "se": round(ci["se"], 2), "dsr": round(rep["dsr"], 3), "expected_best_of_N_skill_free": round(rep["sr0_annual"], 2), "t_stat": round(rep["t_stat"], 2),
                                              "lag": ts.lag_gross_sharpe, "cite": ts.cite(), "edge_bps_per_unit": round(float(np.mean(ts.gross_returns) * 252) / ts.turnover_x * 1e4, 1),
                                              "cost_bps_per_unit": round(ts.cost_drag_pct / 100 / ts.turnover_x * 1e4, 1)}
    GD = pd.DataFrame(G)
    save_csv("lab_gates", GD)
    k1 = bool(cps["lgbm"]["median"] - cps["ridge"]["median"] >= MARGIN and wins >= WIN_SHARE)
    k2 = bool(cps["lgbm"]["median_2x"] > 0)
    fails = GD[(GD.candidate == "lgbm") & ~GD.passed]
    kill_gate_failed = bool(((GD.candidate == "lgbm") & (GD.kind == "kill") & ~GD.passed).any())
    verdict = "KEEP" if (k1 and k2 and fails.empty) else ("KILL" if (kill_gate_failed or not k1 or not k2) else "HOLD")
    ridge_verdict = "KILL" if ((GD.candidate == "ridge") & (GD.kind == "kill") & ~GD.passed).any() else ("KEEP" if GD[GD.candidate == "ridge"].passed.all() else "HOLD")
    rule_verdict = "KILL" if ((GD.candidate == "rule_mom_120_5") & (GD.kind == "kill") & ~GD.passed).any() else ("KEEP" if GD[GD.candidate == "rule_mom_120_5"].passed.all() else "HOLD")
    d = paired_ci(rets["lgbm"], rets["ridge"])
    out["verdict"] = {"lgbm": verdict, "ridge": ridge_verdict, "rule": rule_verdict, "K1_margin_and_win_share": k1, "K2_median_2x_positive": k2,
                      "lgbm_gates_failed": list(fails.gate), "paired_lgbm_vs_ridge_walk_forward": d,
                      "what_would_change_my_mind": {"margin_needed_net_sharpe": MARGIN, "walk_forward_se_of_a_difference": round((d["hi"] - d["lo"]) / 3.92, 2),
                                                    "years_observed": round(len(rets["ridge"]) / 252, 1),
                                                    "years_needed_for_the_margin_to_be_two_se": round(len(rets["ridge"]) / 252 * (((d["hi"] - d["lo"]) / 3.92) / (MARGIN / 2)) ** 2, 0)}}
    # curves
    mk = np.cumprod(1 + W.g.mkt[OOS0:])
    curves = pd.DataFrame({"rule_mom_120_5": np.cumprod(1 + rets["rule_mom_120_5"]), "ridge": np.cumprod(1 + rets["ridge"]), "lgbm": np.cumprod(1 + rets["lgbm"]), "market": mk[: len(rets["ridge"])]})
    curves = curves.iloc[np.arange(20, len(curves), 21)].reset_index(drop=True)
    curves.index = [f"Y{(i // 12) + 3:02d}-M{(i % 12) + 1:02d}" for i in range(len(curves))]
    curves.index.name = "month"
    save_csv("lab_curves_monthly", curves, index=True)
    ok, msg = creg.verify(expected_n=creg.n)
    assert ok, msg
    out.update({"n_trials_lab_registry": reg.n, "lab_distinct_variants": 3, "registry_verify": msg_d, "confirm_registry_verify": msg, "anchor": list(reg.anchor()), "data_version": panel.version,
                "runtime_seconds": round(time.time() - t0)})
    save_json("lab_verdict", out)
    print(json.dumps(out["verdict"], indent=1))
    print(GD.to_string(index=False))


if __name__ == "__main__":
    main()
