"""I5.4 experiment: retraining governance. The same LightGBM model, retrained never / yearly / quarterly / monthly / before every decision / when drift fires.

Run (Python 3.12; about 25 minutes on 4 vCPUs, most of it the two 'before every decision' schedules):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy python course_lab/experiments/i5_retrain.py
Writes to course_lab/outputs/L2/i5/ :
  retrain_trials.jsonl        registry: one row per schedule (7), fixed clock
  retrain_schedules.csv       per schedule: refits, net Sharpe at 1x and 2x, turnover, out-of-sample IC, truth alignment, model churn (rank correlation of
                              consecutive models on the same stocks), seconds of compute
  retrain_ic_by_year.csv      out-of-sample IC by year for the frozen model and the retrained-before-every-decision model (did the model break in the crash year?)
  retrain_drift_series.csv    Kolmogorov-Smirnov distance D between the live window and the training window, per raw feature, every decision day; flags
  retrain_confirmation.csv    the frozen, yearly-rolling and yearly-expanding schedules on 10 OTHER markets (seeds 101-110): is the main result one market's luck?
  retrain_confirm_trials.jsonl registry of the confirmation (30 rows)
  retrain_summary.json        thresholds, alarm rates (p-value rule vs effect-size rule), the crash year, model cards of the yearly schedule, N

THE MODEL (fixed before any run): LightGBM regression, 7 leaves, 100 trees, learning_rate 0.03, min_child_samples 5000, lambda_l2 10, subsample 0.7, colsample 0.8;
  features mom, rev, vol, size, noise1, noise2 (z-scored by date); label dm20; trained on a ROLLING 756-day window (about 3 years) of rows whose label
  finished before the refit day; scored from day 756; BandBook(10% in, 25% out), weekly decisions, next open, half-spread costs at 1x.
THE SCHEDULES: never (one fit at day 756, frozen) | yearly (252 days) | quarterly (63) | monthly (21) | before every weekly decision (5; 'continuous')
  | continuous but on an EXPANDING window (contrast: is it the frequency or the window?) | drift-triggered.
DRIFT RULE (pre-registered, from the null, not from performance): on each decision day compare the raw values (not the date-z-scored ones: z-scoring by date deletes
  level shifts by construction) of vol, mom, rev and size over the last 40 days with the training window of the current model, by the KS distance D.
  Threshold per feature = 1.5 x the largest D seen between 40-day windows INSIDE the first training window (the market's own normal variation).
  Fire when at least 2 of 4 features exceed their threshold; at most one retrain per 63 days.
Planted truth: the Ground-Truth Market's alpha is STATIONARY by construction (k_mom and k_rev never change); only the covariates shift (the Y05 crash). So any
retraining that helps here is not 'adapting to a changed relationship': there is none. Real markets give no such guarantee, and that is the governance problem.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from i5_common import (BandBook, LGB_BASE, OOS0, SEED, cfg_for, fresh_registry, load_world, run, save_csv, save_json)
from factory import code_version

FEATS = ("mom", "rev", "vol", "size", "noise1", "noise2")
H, WINDOW, ROUNDS = 20, 756, 100
PARAMS = dict(LGB_BASE) | {"num_leaves": 7, "min_child_samples": 5000, "learning_rate": 0.03, "reg_lambda": 10.0, "subsample": 0.7, "colsample_bytree": 0.8}
BOOK = BandBook(0.10, 0.25)
DRIFT_FEATS = ("vol", "mom", "rev", "size")


def run_schedule(W, X, y, refit_days, window):
    import lightgbm as lgb
    rt, T = W.rt, W.T
    pred = np.full(W.n_rows, np.nan)
    prev, churn, cards = None, [], []
    t0 = time.time()
    for j, r in enumerate(refit_days):
        r_next = refit_days[j + 1] if j + 1 < len(refit_days) else T
        tr = (rt + H + 5 <= r) & np.isfinite(y)
        if window:
            tr &= rt > r - window
        te = (rt >= r) & (rt < r_next)
        if tr.sum() < 3000 or not te.any():
            continue
        mdl = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), num_boost_round=ROUNDS)
        pred[te] = mdl.predict(X[te])
        if prev is not None:
            first = te & (rt == rt[te].min())
            churn.append(float(spearmanr(mdl.predict(X[first]), prev.predict(X[first])).statistic))
        prev = mdl
        cards.append({"refit_day": int(r), "train_days": [int(rt[tr].min()), int(rt[tr].max())], "train_rows": int(tr.sum()),
                      "train_rows_hash": hashlib.sha256(np.flatnonzero(tr).tobytes() + y[tr].tobytes()).hexdigest()[:12],
                      "model_hash": hashlib.sha256(mdl.model_to_string().encode()).hexdigest()[:12]})
    return pred, {"n_refits": len(cards), "churn": churn, "cards": cards, "seconds": round(time.time() - t0)}


def drift_series(W):
    """KS distance D (live 40 days vs the current model's training window) on raw features, every decision day from OOS0; threshold from the null."""
    rt = W.rt
    raw = {k: (W.raw[k][W.rt, W.i_idx]) for k in DRIFT_FEATS}
    # null: 40-day windows inside the first training window (days 130..755) against the rest of that window
    first = (rt > OOS0 - WINDOW) & (rt <= OOS0 - 25)
    rng = np.random.default_rng(SEED)
    null_max = {k: 0.0 for k in DRIFT_FEATS}
    starts = np.sort(rng.choice(np.arange(OOS0 - WINDOW, OOS0 - 25 - 40), size=30, replace=False))
    for s in starts:
        win = first & (rt > s) & (rt <= s + 40)
        rest = first & ~win
        for k in DRIFT_FEATS:
            null_max[k] = max(null_max[k], ks_2samp(raw[k][win], raw[k][rest]).statistic)
    thr = {k: round(1.5 * v, 3) for k, v in null_max.items()}
    return raw, null_max, thr


def triggered_days(W, raw, thr, y):
    """Sequential simulation of the pre-registered rule. Returns (refit days, per-day table)."""
    rt = W.rt
    decision_days = [d for d in W.dec if d >= OOS0]
    r0, refits, table = OOS0, [OOS0], []
    train_idx = lambda r: np.flatnonzero((rt + H + 5 <= r) & (rt > r - WINDOW))               # noqa: E731
    tr = train_idx(r0)
    for d in decision_days:
        live = np.flatnonzero((rt > d - 40) & (rt <= d))
        D = {k: ks_2samp(raw[k][live], raw[k][tr]).statistic for k in DRIFT_FEATS}
        p_any = min(ks_2samp(raw[k][live], raw[k][tr]).pvalue for k in DRIFT_FEATS)
        n_over = sum(D[k] > thr[k] for k in DRIFT_FEATS)
        fire = n_over >= 2 and (d - r0) >= 63
        table.append({"day": int(d), **{f"D_{k}": round(float(D[k]), 3) for k in DRIFT_FEATS}, "n_over_threshold": n_over, "min_ks_p": float(p_any), "fired": bool(fire)})
        if fire:
            r0 = d
            refits.append(int(d))
            tr = train_idx(r0)
    return refits, pd.DataFrame(table)


def confirmation():
    """Three schedules on 10 other markets. Same model, same window rules, never tuned."""
    creg = fresh_registry("retrain_confirm_trials")
    rows = []
    for seed in range(101, 111):
        W2, panel2 = load_world(seed)
        X2, y2 = W2.X(FEATS), W2.label(f"dm{H}")
        row = {"market_seed": seed}
        for nm, (days, win) in {"never": ([OOS0], WINDOW), "yearly_rolling": (list(range(OOS0, W2.T, 252)), WINDOW), "yearly_expanding": (list(range(OOS0, W2.T, 252)), None)}.items():
            pred, _ = run_schedule(W2, X2, y2, days, win)
            ts = run(f"i54_confirm_{nm}_s{seed}", "ml_retrain_confirm", W2.to_scores(pred, np.isfinite(pred)), BOOK, panel2, creg, cfg_for())
            row[nm] = ts.net["sharpe"]
        rows.append(row)
        print("  confirm", row, flush=True)
    C = pd.DataFrame(rows)
    save_csv("retrain_confirmation", C)
    ok, msg = creg.verify(expected_n=creg.n)
    assert ok, msg
    return {"markets": len(C), "median_net": {k: round(float(C[k].median()), 2) for k in ("never", "yearly_rolling", "yearly_expanding")},
            "share_positive": {k: round(float((C[k] > 0).mean()), 2) for k in ("never", "yearly_rolling", "yearly_expanding")},
            "never_beats_yearly_rolling_markets": int((C.never > C.yearly_rolling).sum()), "expanding_beats_rolling_markets": int((C.yearly_expanding > C.yearly_rolling).sum()),
            "expanding_beats_never_markets": int((C.yearly_expanding > C.never).sum()), "registry_verify": msg}


def main():
    if "--confirm-only" in __import__("sys").argv:
        import json
        import os
        from i5_common import OUT
        path = os.path.join(OUT, "retrain_summary.json")
        summ = json.load(open(path))
        summ["confirmation"] = confirmation()
        save_json("retrain_summary", summ)
        print(summ["confirmation"])
        return
    t0 = time.time()
    W, panel = load_world()
    X, y = W.X(FEATS), W.label(f"dm{H}")
    reg = fresh_registry("retrain_trials")
    cfg = cfg_for()
    raw, null_max, thr = drift_series(W)
    print("drift thresholds", thr, "null max", {k: round(v, 3) for k, v in null_max.items()}, flush=True)
    trig_days, dtab = triggered_days(W, raw, thr, y)
    save_csv("retrain_drift_series", dtab, fmt="%.4g")
    print("triggered refits:", trig_days, flush=True)
    last_decision = int(W.dec[-1])
    schedules = {
        "never": ([OOS0], WINDOW), "yearly": (list(range(OOS0, W.T, 252)), WINDOW), "quarterly": (list(range(OOS0, W.T, 63)), WINDOW),
        "monthly": (list(range(OOS0, W.T, 21)), WINDOW), "drift_triggered": (trig_days, WINDOW),
        "before_every_decision": (list(range(OOS0, W.T, 5)), WINDOW), "before_every_decision_expanding": (list(range(OOS0, W.T, 5)), None)}
    rows, preds, rets = [], {}, {}
    for nm, (days, win) in schedules.items():
        pred, info = run_schedule(W, X, y, days, win)
        rows_ok = np.isfinite(pred) & np.isfinite(y)
        gr = W.grade(pred, rows_ok, y_ref=y, h=H)
        ts = run(f"i54_{nm}", "ml_retrain", W.to_scores(pred, np.isfinite(pred)), BOOK, panel, reg, cfg)
        preds[nm], rets[nm] = pred, ts.net_returns
        row = {"schedule": nm, "n_refits": info["n_refits"], "net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "gross_sharpe": ts.gross["sharpe"],
               "turnover_x": ts.turnover_x, "oos_ic": gr["ic_ic"], "oos_ic_t": gr["ic_ic_t"], "align_truth20": gr[f"align_truth{H}"],
               "model_churn_rank_corr": round(float(np.mean(info["churn"])), 3) if info["churn"] else None,
               "min_churn_rank_corr": round(float(np.min(info["churn"])), 3) if info["churn"] else None, "seconds": info["seconds"], "trial": ts.n_trials}
        rows.append(row)
        if nm == "yearly":
            cards_yearly = info["cards"]
        print(row, flush=True)
    S = pd.DataFrame(rows)
    save_csv("retrain_schedules", S)
    # IC by year, frozen vs retrained before every decision
    yr = []
    for nm in ("never", "yearly", "before_every_decision"):
        rows_ok = np.isfinite(preds[nm]) & np.isfinite(y)
        ic = W.ic(preds[nm], y, rows_ok)
        days = W.dec
        for yy in range(3, 13):
            m = (days >= 252 * yy) & (days < 252 * (yy + 1))
            v = ic[m]
            yr.append({"schedule": nm, "year": f"Y{yy:02d}", "ic": round(float(np.nanmean(v)), 4)})
    save_csv("retrain_ic_by_year", pd.DataFrame(yr))
    crash0 = int(W.g.cfg.crash_start_year * W.g.cfg.days_per_year)
    flagged_days = [d for d in dtab.day[dtab.n_over_threshold >= 2]]
    first_flag_after_crash = next((int(d) for d in flagged_days if d >= crash0), None)
    ok, msg = reg.verify(expected_n=reg.n)
    assert ok, msg
    summary = {"n_trials": reg.n, "registry_verify": msg, "anchor": list(reg.anchor()), "data_version": panel.version, "code_version": code_version(),
               "drift": {"threshold_D": thr, "null_max_D": {k: round(v, 3) for k, v in null_max.items()}, "decision_days": int(len(dtab)),
                         "share_days_ks_p_below_0.01_any_feature_pct": round(100 * float((dtab.min_ks_p < 0.01).mean()), 1),
                         "share_days_two_or_more_features_over_D_threshold_pct": round(100 * float((dtab.n_over_threshold >= 2).mean()), 1),
                         "triggered_refit_days": trig_days, "n_triggered_refits": len(trig_days), "crash_start_day": crash0, "crash_days": int(W.g.cfg.crash_days),
                         "first_two_feature_flag_on_or_after_crash_day": first_flag_after_crash, "max_D": {k: round(float(dtab[f"D_{k}"].max()), 3) for k in DRIFT_FEATS}},
               "paired_vs_never": {nm: __import__("i5_common").paired_ci(rets[nm], rets["never"]) for nm in rets if nm != "never"},
               "model_cards_yearly": cards_yearly, "confirmation": confirmation(), "runtime_seconds": round(time.time() - t0)}
    save_json("retrain_summary", summary)
    print(S.to_string(index=False))
    print("N =", reg.n, "|", msg)


if __name__ == "__main__":
    main()
