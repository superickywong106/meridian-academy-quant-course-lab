"""I5.3 experiment: 200 Optuna trials on a LightGBM model, and what the search budget does to the evidence.

Run (Python 3.12; about 25 minutes on 4 vCPUs):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy --with optuna python course_lab/experiments/i5_search.py
Writes to course_lab/outputs/L2/i5/ :
  search_trials.jsonl        the registry of the SEARCH: 200 rows, one per trial, hash-chained, fixed clock (the Trial Counter)
  search_diag_trials.jsonl   the ANSWER-KEY registry: each trial re-scored on the holdout, plus the house default and four early-stopping variants.
                             A real researcher does not get this file: the holdout is used once, for the winner.
  search_trials.csv          trial, hyper-parameters, trees kept by early stopping, validation net Sharpe (1x, 2x), turnover, holdout net Sharpe
  search_best_so_far.csv     n = 1..200: best validation Sharpe among the first n trials, the holdout Sharpe of that trial, expected best of n skill-free trials
  search_complexity.csv      validation and holdout Sharpe by model size (leaves, minimum samples per leaf)
  search_es.csv              early stopping four ways on the same house parameters
  search_summary.json        headline numbers, deflated Sharpe at N = 200, PBO of the 200, rank correlation validation vs holdout, knob importances

THE DESIGN (fixed before the first trial):
  model     LightGBM regression on E9's four columns plus two pure-noise columns (mom, rev, vol, size, noise1, noise2), label dm20 (demeaned 20-day return)
  book      BandBook(enter top/bottom 10%, keep until outside 25%), weekly decisions, next open, half-spread costs at 1x          (i5_common.BandBook)
  windows   fit: rows whose label finished by day 1512 (early stopping on the last 252 of those days, after a gap)
            VALIDATION: decisions on days 1537 to 2268 (Y06-Y08, about 2.9 years), scored by the factory on the market truncated at day 2268
            HOLDOUT:    refit on rows finished by day 2268; decisions from day 2293 to the end (Y09-Y12, about 3.9 years); never seen by the search
  search    Optuna 5.0 TPESampler(seed=3), 200 trials, 7 knobs: learning_rate, num_leaves, min_child_samples, reg_lambda, reg_alpha, colsample_bytree,
            subsample. The number of trees is NOT a knob: early stopping on a chronological block chooses it (patience 30, at most 400).
  objective validation net Sharpe at 1x costs. Every trial is one evaluate() call, so every trial is one registry row, N = 200.
Deterministic: seeded sampler, deterministic LightGBM, fixed clock.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from i5_common import (BandBook, LGB_BASE, MLSpec, SEED, cfg_for, evalkit, fit_predict, fresh_registry, load_world, run, save_csv, save_json)
from factory.testing import truncate_panel

FEATS = ("mom", "rev", "vol", "size", "noise1", "noise2")
H = 20
TR_END, VAL0, DEV_END, HOLD0 = 1512, 1537, 2268, 2293
N_TRIALS = 200
BOOK = BandBook(0.10, 0.25)
HOUSE = {"learning_rate": 0.03, "num_leaves": 7, "min_child_samples": 5000, "reg_lambda": 10.0, "reg_alpha": 0.0, "colsample_bytree": 0.8, "subsample": 0.7}


def sample(trial) -> dict:
    return {"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True), "num_leaves": trial.suggest_int("num_leaves", 2, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 20000, log=True), "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True), "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0)}


def spec_of(params: dict, name: str) -> MLSpec:
    return MLSpec(name, FEATS, f"dm{H}", "lgbm_reg", tuple(sorted(params.items())), es_days=252, max_rounds=400, patience=30)


def main():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    W, panel = load_world()
    X, y, rt = W.X(FEATS), W.label(f"dm{H}"), W.rt
    pan_dev = truncate_panel(panel, DEV_END)
    tr_v = (rt + H + 5 <= TR_END) & np.isfinite(y)
    te_v = (rt >= VAL0) & (rt <= DEV_END)
    tr_h = (rt + H + 5 <= DEV_END) & np.isfinite(y)
    te_h = rt >= HOLD0
    cfg_v, cfg_h = cfg_for(start=VAL0), cfg_for(start=HOLD0)
    reg = fresh_registry("search_trials")
    diag = fresh_registry("search_diag_trials")
    store = {}

    def val_scores(params, name):
        pred = np.full(W.n_rows, np.nan)
        p, info = fit_predict(spec_of(params, name), X, y, tr_v, te_v, rt, H)
        pred[te_v] = p
        return pred, info

    def objective_with_iter(trial):
        params = sample(trial)
        name = f"i53_trial{trial.number + 1:03d}"
        pred = np.full(W.n_rows, np.nan)
        p, extra = fit_predict(spec_of(params, name), X, y, tr_v, te_v, rt, H)
        pred[te_v] = p
        sc = W.to_scores(pred, te_v)[: DEV_END + 1]
        ts = run(name, "ml_search", sc, BOOK, pan_dev, reg, cfg_v)
        store[trial.number + 1] = {"params": params, "best_iter": extra.get("best_iter"), "ts": ts}
        if (trial.number + 1) % 20 == 0:
            print(f"  trial {trial.number + 1:>3}  validation net {ts.net['sharpe']:>5.2f}  best so far {max(v['ts'].net['sharpe'] for v in store.values()):>5.2f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        return ts.net["sharpe"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=30))
    study.optimize(objective_with_iter, n_trials=N_TRIALS, n_jobs=1)
    ok, msg = reg.verify(expected_n=N_TRIALS)
    assert ok, msg
    print("search done:", msg, f"({time.time() - t0:.0f}s)", flush=True)

    # ---- answer key: every trial on the holdout (fit on the same parameters, rows finished by day 2268)
    rows = []
    for n in range(1, N_TRIALS + 1):
        s = store[n]
        pred = np.full(W.n_rows, np.nan)
        p, extra = fit_predict(spec_of(s["params"], f"i53_trial{n:03d}"), X, y, tr_h, te_h, rt, H)
        pred[te_h] = p
        th = run(f"i53_trial{n:03d}_holdout", "ml_search_diag", W.to_scores(pred, te_h), BOOK, panel, diag, cfg_h)
        s["hold"] = th
        s["best_iter_hold"] = extra.get("best_iter")
        tv = s["ts"]
        rows.append({"trial": n, **s["params"], "trees_kept": s["best_iter"], "val_net": tv.net["sharpe"], "val_net_2x": tv.cost_net_sharpe["2x"], "val_turnover_x": tv.turnover_x,
                     "hold_net": th.net["sharpe"], "hold_net_2x": th.cost_net_sharpe["2x"], "hold_turnover_x": th.turnover_x})
        if n % 25 == 0:
            print(f"  holdout re-score {n}/{N_TRIALS} ({time.time() - t0:.0f}s)", flush=True)
    T = pd.DataFrame(rows)
    save_csv("search_trials", T, fmt="%.5f")

    # ---- the headline numbers
    best = int(T.val_net.idxmax()) + 1
    sb = store[best]
    val_sharpes = np.array([evalkit.sharpe_ratio(store[n]["ts"].net_returns, 252) for n in range(1, N_TRIALS + 1)])
    rep = evalkit.deflated_sharpe_report(sb["ts"].net_returns, val_sharpes, n_trials=N_TRIALS)
    rep1 = evalkit.deflated_sharpe_report(sb["ts"].net_returns, val_sharpes, n_trials=1)
    from scipy.stats import spearmanr
    rho = spearmanr(T.val_net, T.hold_net)
    mat = np.column_stack([store[n]["ts"].net_returns for n in range(1, N_TRIALS + 1)])
    pbo = evalkit.pbo_cscv(mat, n_blocks=16, max_combos=3000, seed=SEED)
    eff_n = evalkit.effective_n(mat)                                   # participation ratio of the 200 return series: a diagnostic, it reads LOW when N is not much below T
    rep_eff = evalkit.deflated_sharpe_report(sb["ts"].net_returns, val_sharpes, n_trials=max(2, int(round(eff_n))))
    ci_val = evalkit.sharpe_ci(sb["ts"].net_returns)
    ci_hold = evalkit.sharpe_ci(sb["hold"].net_returns)
    # best-so-far curve
    curve = []
    for n in range(1, N_TRIALS + 1):
        sub = T.iloc[:n]
        i = int(sub.val_net.idxmax())
        sd = float(np.std(val_sharpes[:n], ddof=1)) if n > 1 else 0.0
        curve.append({"n": n, "best_val_net": float(sub.val_net.max()), "hold_net_of_that_trial": float(T.hold_net.iloc[i]),
                      "expected_best_of_n_skill_free": round(evalkit.expected_max_sharpe(n, sd), 3) if n > 1 else 0.0, "median_val_so_far": float(sub.val_net.median())})
    save_csv("search_best_so_far", pd.DataFrame(curve))
    # model size vs outcome
    T["leaves_bucket"] = pd.cut(T.num_leaves, [0, 7, 23, 63], labels=["2-7 leaves", "8-23 leaves", "24-63 leaves"])
    T["min_child_bucket"] = pd.cut(T.min_child_samples, [0, 999, 4999, 20001], labels=["<1,000 rows/leaf", "1,000-4,999", "5,000+"])
    cx = []
    for col in ("leaves_bucket", "min_child_bucket"):
        for k, d in T.groupby(col, observed=True):
            cx.append({"knob": col, "bucket": str(k), "trials": len(d), "mean_val_net": round(d.val_net.mean(), 2), "mean_hold_net": round(d.hold_net.mean(), 2),
                       "mean_trees_kept": round(float(d.trees_kept.mean()), 1), "share_hold_positive_pct": round(100 * float((d.hold_net > 0).mean()), 1)})
    save_csv("search_complexity", pd.DataFrame(cx))
    try:
        imp = optuna.importance.get_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=SEED))
    except Exception as e:                                              # pragma: no cover
        imp = {"error": str(e)}

    # ---- the house default (fixed before the search), and early stopping four ways
    pred_h, _ = val_scores(HOUSE, "house")
    t_house_v = run("i53_house_default_validation", "ml_search_diag", W.to_scores(pred_h, te_v)[: DEV_END + 1], BOOK, pan_dev, diag, cfg_v)
    ph = np.full(W.n_rows, np.nan)
    p, extra = fit_predict(spec_of(HOUSE, "house"), X, y, tr_h, te_h, rt, H)
    ph[te_h] = p
    t_house_h = run("i53_house_default_holdout", "ml_search_diag", W.to_scores(ph, te_h), BOOK, panel, diag, cfg_h)
    es_rows = []
    import lightgbm as lgb
    prm = dict(LGB_BASE) | {k: v for k, v in HOUSE.items()}

    def es_variant(name, fit_idx, es_idx, rounds_fixed=None):
        if rounds_fixed:
            mdl = lgb.train(prm, lgb.Dataset(X[fit_idx], y[fit_idx]), num_boost_round=rounds_fixed)
            best_it, pr = rounds_fixed, mdl.predict(X[te_h])
        else:
            mdl = lgb.train(prm, lgb.Dataset(X[fit_idx], y[fit_idx]), num_boost_round=400, valid_sets=[lgb.Dataset(X[es_idx], y[es_idx])],
                            callbacks=[lgb.early_stopping(30, verbose=False)])
            best_it, pr = int(mdl.best_iteration), mdl.predict(X[te_h], num_iteration=mdl.best_iteration)
        pred = np.full(W.n_rows, np.nan)
        pred[te_h] = pr
        ts = run(f"i53_es_{name}", "ml_search_diag", W.to_scores(pred, te_h), BOOK, panel, diag, cfg_h)
        gr = W.grade(pred, te_h & np.isfinite(y), y_ref=y, h=H)
        es_rows.append({"early_stopping_on": name, "trees_kept": best_it, "holdout_ic": gr["ic_ic"], "holdout_ic_t": gr["ic_ic_t"], "align_truth20": gr[f"align_truth{H}"],
                        "holdout_net": ts.net["sharpe"], "holdout_net_2x": ts.cost_net_sharpe["2x"]})
        print("  ES", es_rows[-1], flush=True)

    last = rt[tr_h].max()
    chrono_es = tr_h & (rt > last - 252)
    chrono_fit = tr_h & (rt <= last - 252 - (H + 5))
    rng = np.random.default_rng(SEED)
    pick = rng.random(W.n_rows) < 0.2
    es_variant("a_chronological_block_after_a_gap", chrono_fit, chrono_es)
    es_variant("b_random_20pct_of_training_rows", tr_h & ~pick, tr_h & pick)
    es_variant("c_none_150_fixed_trees", tr_h, None, rounds_fixed=150)
    es_variant("d_the_holdout_itself_peeking", tr_h, te_h & np.isfinite(y))
    save_csv("search_es", pd.DataFrame(es_rows))

    ok_d, msg_d = diag.verify(expected_n=diag.n)
    assert ok_d, msg_d
    summary = {
        "n_trials": reg.n, "registry_verify": msg, "anchor": list(reg.anchor()), "diag_rows": diag.n, "diag_verify": msg_d,
        "windows": {"fit_through_day": TR_END, "validation_days": [VAL0, DEV_END], "holdout_days": [HOLD0, W.T - 1]},
        "best_trial": {"trial": best, "params": sb["params"], "trees_kept": sb["best_iter"], "validation_net": sb["ts"].net["sharpe"], "validation_net_2x": sb["ts"].cost_net_sharpe["2x"],
                       "validation_ci95": [round(ci_val["lo"], 2), round(ci_val["hi"], 2)], "holdout_net": sb["hold"].net["sharpe"], "holdout_net_2x": sb["hold"].cost_net_sharpe["2x"],
                       "holdout_ci95": [round(ci_hold["lo"], 2), round(ci_hold["hi"], 2)], "cite_validation": sb["ts"].cite()},
        "deflated_sharpe": {"N": N_TRIALS, "dsr": round(rep["dsr"], 3), "sr_annual": round(rep["sr_annual"], 2), "expected_best_of_N_skill_free": round(rep["sr0_annual"], 2),
                            "cross_trial_sd": round(rep["sr_std_annual"], 3), "t_stat": round(rep["t_stat"], 2), "psr_vs_zero": round(rep["psr_vs_zero"], 3), "years": round(rep["years"], 2),
                            "dsr_if_N_were_1": round(rep1["dsr"], 3),
                            "effective_n_of_the_200": round(float(eff_n), 1), "dsr_at_effective_n": round(rep_eff["dsr"], 3), "expected_best_at_effective_n": round(rep_eff["sr0_annual"], 2)},
        "pbo_of_the_200": {"pbo": round(pbo.pbo, 3), "combos": pbo.n_combos, "mean_is_sharpe_pp": round(pbo.mean_is_sharpe, 4), "mean_oos_sharpe_pp": round(pbo.mean_oos_sharpe, 4),
                           "prob_oos_loss": round(pbo.prob_oos_loss, 3)},
        "validation_vs_holdout": {"spearman_rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 3), "median_val_net": round(float(T.val_net.median()), 2),
                                  "median_hold_net": round(float(T.hold_net.median()), 2), "p5_val": round(float(T.val_net.quantile(0.05)), 2), "p95_val": round(float(T.val_net.quantile(0.95)), 2),
                                  "p5_hold": round(float(T.hold_net.quantile(0.05)), 2), "p95_hold": round(float(T.hold_net.quantile(0.95)), 2),
                                  "share_hold_net_positive_pct": round(100 * float((T.hold_net > 0).mean()), 1), "share_hold_net_2x_positive_pct": round(100 * float((T.hold_net_2x > 0).mean()), 1),
                                  "best_hold_net": round(float(T.hold_net.max()), 2), "best_hold_trial": int(T.hold_net.idxmax()) + 1},
        "house_default": {"params": HOUSE, "validation_net": t_house_v.net["sharpe"], "holdout_net": t_house_h.net["sharpe"], "holdout_net_2x": t_house_h.cost_net_sharpe["2x"],
                          "rank_of_house_validation_among_201": int((T.val_net > t_house_v.net["sharpe"]).sum()) + 1},
        "knob_importance_fanova": imp, "n_trials_to_beat_house_on_validation": int(next((r["n"] for r in curve if r["best_val_net"] > t_house_v.net["sharpe"]), -1)),
        "runtime_seconds": round(time.time() - t0)}
    save_json("search_summary", summary)
    print(summary["best_trial"], summary["deflated_sharpe"], summary["pbo_of_the_200"], summary["validation_vs_holdout"], summary["house_default"], sep="\n")


if __name__ == "__main__":
    main()
