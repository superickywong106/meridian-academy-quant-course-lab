"""I2.1 purged k-fold and embargo: how much does an overlapping 10-day label leak, and what does purging buy back?

Run (numpy + pandas only, about 9 minutes, deterministic):
    python3 course_lab/experiments/i2_purged_cv.py

THE EXPERIMENT (a controlled null world, so the true answer is known)
  Series   the Ground-Truth Market's market-factor return with its drift removed (we subtract the evaluation-period mean).
           Nothing in it predicts its own future direction: the true Sharpe of any rule is 0.
           [SYNTHETIC EXTENSION: "drift-free market". The planted momentum and reversal effects are cross-sectional and
           do not live in this series, so this is a null world for a time-series rule.]
  Row t    features known at the close of day t. Primary spec, "momentum features": trailing 63-, 126- and 252-day
           returns and 63-day volatility. Secondary spec, "fast+slow": trailing 5-, 10-, 21-, 63-day returns and 21-day vol.
  Label    y_t = compounded return of days t+1 .. t+10. Information window [t0, t1] = [t, t+10].
  Model    k-nearest-neighbours regression (k = 5), features standardised on the TRAINING rows only. A model that can
           memorise is the realistic worst case for leakage; a linear model leaks less.
  Rule     position_t = sign(prediction_t), earning the NEXT day's return (T+1 rule). Sharpe = daily, x sqrt(252).
  CV       10 folds, out-of-fold predictions glued back in time order. Four schemes:
             shuffled         random 10-fold (the Kaggle default)
             contiguous       10 time-ordered blocks, no purge, no embargo
             purged           contiguous; drop training rows whose [t0, t1] overlaps the test block's window
             purged+embargo   purged, plus drop training rows that start within 10 days after the test window ends
  Truth    fit on ALL rows of one market, then trade the other 39 markets (seeds 1-40). No training row is ever shared.
  Seam     test rows are bucketed by distance to the nearest edge of their fold; for each bucket we report corr(prediction,
           label). A leak through the information window shows up as correlation that decays with distance from the seam.

Outputs (course_lab/outputs/L2/i2/):
  purged_cv_summary.json        headline numbers
  purged_cv_by_market.csv       per market (seed): CV Sharpe under each scheme (primary spec), plus the cross-market truth
  purged_cv_seam_profile.csv    corr(prediction, label) by distance to the nearest fold edge: contiguous vs purged (pooled, 40 markets)
  purged_cv_leak_vs_folds.csv   contiguous vs purged+embargo CV Sharpe for 3..50 folds (mean of 40 markets; each mean has s.e. about 0.05)
  purged_cv_embargo_sweep.csv   purged 10-fold with embargo 0..63 days (mean of 40 markets)
  purged_cv_fold_map.csv        seed 3, fold 5 of 10: status of every row (train / purged / embargo / test), for the timeline picture
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i2_common as C  # noqa: E402
from evalkit import naive_kfold, purged_kfold, sharpe_ratio  # noqa: E402

H = 10                                   # label horizon, days
K_NEIGH = 5
SEEDS = list(range(1, 41))                # the same 40 universes as Course 1 (parallel_universes.json)
START = C.START
SPECS = {"momentum": ((63, 126, 252), 63), "fast_slow": ((5, 10, 21, 63), 21)}
SEAM_BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 60), (61, 10 ** 6)]


def build_rows(mkt: np.ndarray, spec: str = "momentum"):
    """Features, 10-day labels, next-day returns and information windows for one market."""
    wins, volw = SPECS[spec]
    x = mkt - mkt[START:].mean()                                   # drift-free market (synthetic extension)
    T = len(x)
    cum = np.concatenate([[0.0], np.cumsum(np.log1p(x))])         # log-wealth
    t = np.arange(START, T - H)                                    # rows with a full 10-day label
    feats = [np.expm1(cum[t + 1] - cum[t + 1 - w]) for w in wins]
    vol = pd.Series(x).rolling(volw).std().to_numpy()[t]
    X = np.column_stack(feats + [vol])
    y = np.expm1(cum[t + 1 + H] - cum[t + 1])                      # days t+1 .. t+H
    return X, y, x[t + 1], t, t + H


def knn_predict(Xtr, ytr, Xte, k=K_NEIGH):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    a, b = (Xtr - mu) / sd, (Xte - mu) / sd
    d2 = (b ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None, :] - 2 * b @ a.T
    nn = np.argpartition(d2, k, axis=1)[:, :k]
    return ytr[nn].mean(1)


def oof_predictions(X, y, splits) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for sp in splits:
        pred[sp.test] = knn_predict(X[sp.train], y[sp.train], X[sp.test])
    assert not np.isnan(pred).any()
    return pred


def strat_sharpe(pred, nxt) -> float:
    return sharpe_ratio(np.sign(pred) * nxt, 252)


def main() -> None:
    t_start = time.time()
    mk = {s: C.gtm.generate(C.gtm.GTMConfig(seed=s)).mkt for s in SEEDS}
    rows = {sp: {s: build_rows(mk[s], sp) for s in SEEDS} for sp in SPECS}
    n = len(rows["momentum"][3][1])
    print(f"{len(SEEDS)} markets, {n} rows each ({time.time() - t_start:.0f}s)")

    schemes = {
        "shuffled": lambda r, s: list(naive_kfold(n, 10, shuffle=True, seed=s)),
        "contiguous": lambda r, s: list(naive_kfold(n, 10)),
        "purged": lambda r, s: list(purged_kfold(r[3], r[4], 10, 0)),
        "purged_embargo": lambda r, s: list(purged_kfold(r[3], r[4], 10, H)),
    }
    by_market, preds = [], {}
    for s in SEEDS:
        row = {"seed": s}
        r = rows["momentum"][s]
        for name, fn in schemes.items():
            p = oof_predictions(r[0], r[1], fn(r, s))
            preds[(s, name)] = p
            row[name] = strat_sharpe(p, r[2])
        by_market.append(row)
    df = pd.DataFrame(by_market)
    # the fast+slow spec, same four schemes (means only)
    fs = {name: float(np.mean([strat_sharpe(oof_predictions(rows["fast_slow"][s][0], rows["fast_slow"][s][1], fn(rows["fast_slow"][s], s)),
                                            rows["fast_slow"][s][2]) for s in SEEDS])) for name, fn in schemes.items()}

    # truth: model fit on ALL rows of market s, traded on every OTHER market
    cross = {}
    for s in SEEDS:
        Xs, ys = rows["momentum"][s][0], rows["momentum"][s][1]
        cross[s] = [strat_sharpe(knn_predict(Xs, ys, rows["momentum"][o][0]), rows["momentum"][o][2]) for o in SEEDS if o != s]
    df["fresh_markets_mean"] = [float(np.mean(cross[s])) for s in SEEDS]
    allx = np.concatenate([cross[s] for s in SEEDS])

    # seam profile: corr(prediction, label) by distance to the nearest edge of the row's test fold
    folds_of = list(naive_kfold(n, 10))
    dist = np.zeros(n, int)
    for sp in folds_of:
        i = np.arange(len(sp.test))
        dist[sp.test] = np.minimum(i, len(sp.test) - 1 - i) + 1
    prof = []
    for lo, hi in SEAM_BUCKETS:
        m = (dist >= lo) & (dist <= hi)
        row = {"distance_from_seam_rows": f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+", "rows_per_market": int(m.sum())}
        for name in ("contiguous", "purged_embargo"):
            p = np.concatenate([preds[(s, name)][m] for s in SEEDS])
            y = np.concatenate([rows["momentum"][s][1][m] for s in SEEDS])
            row[f"corr_{name}"] = float(np.corrcoef(p, y)[0, 1])
        prof.append(row)
    prof = pd.DataFrame(prof)
    pooled_n = len(SEEDS) * n

    # leak vs number of folds (noisy: each mean has s.e. about 0.06)
    fl = []
    for k in (5, 10, 20, 50):
        row = {"n_folds": k}
        row["contiguous"] = float(np.mean([strat_sharpe(oof_predictions(rows["momentum"][s][0], rows["momentum"][s][1], naive_kfold(n, k)), rows["momentum"][s][2]) for s in SEEDS]))
        row["purged_embargo"] = float(np.mean([strat_sharpe(oof_predictions(rows["momentum"][s][0], rows["momentum"][s][1],
                                                                              purged_kfold(rows["momentum"][s][3], rows["momentum"][s][4], k, H)), rows["momentum"][s][2]) for s in SEEDS]))
        fl.append(row)
    fl = pd.DataFrame(fl)
    # embargo sweep
    es = []
    for e in (0, 10, 21, 63):
        v = [strat_sharpe(oof_predictions(rows["momentum"][s][0], rows["momentum"][s][1], purged_kfold(rows["momentum"][s][3], rows["momentum"][s][4], 10, e)), rows["momentum"][s][2]) for s in SEEDS]
        es.append({"embargo_days": e, "mean_cv_sharpe": float(np.mean(v)), "sd_across_markets": float(np.std(v, ddof=1))})
    es = pd.DataFrame(es)

    # fold map (seed 3, fold 5 of 10, purge + embargo 10)
    _, _, _, t0, t1 = rows["momentum"][3]
    sp = list(purged_kfold(t0, t1, 10, H))[4]
    status = np.full(n, "purged", dtype=object)
    status[sp.train] = "train"
    status[sp.test] = "test"
    after = (t0 > t1[sp.test].max()) & (t0 <= t1[sp.test].max() + H)
    status[after & (status == "purged")] = "embargo"
    fmap = pd.DataFrame({"row": np.arange(n), "day_index": t0, "status": status})
    dropped = [int(n - len(s.test) - len(s.train)) for s in purged_kfold(t0, t1, 10, H)]

    def stat(col):
        return {"mean": round(float(df[col].mean()), 2), "sd": round(float(df[col].std(ddof=1)), 2),
                "min": round(float(df[col].min()), 2), "max": round(float(df[col].max()), 2), "markets_above_1": int((df[col] > 1).sum())}

    s3 = df[df.seed == 3].iloc[0]
    summary = {
        "setup": {"label_horizon_days": H, "rows_per_market": n, "n_folds": 10, "knn_k": K_NEIGH, "spec": "momentum features: ret63, ret126, ret252, vol63",
                  "markets": f"seeds {SEEDS[0]}-{SEEDS[-1]}", "world": "drift-free market factor: the true Sharpe of any rule is 0"},
        "seed3_cv_sharpe": {k: round(float(s3[k]), 2) for k in schemes},
        "across_40_markets_cv_sharpe": {k: stat(k) for k in schemes},
        "fast_slow_spec_mean_cv_sharpe": {k: round(v, 2) for k, v in fs.items()},
        "truth_fresh_markets": {"mean": round(float(allx.mean()), 2), "sd_single_test": round(float(allx.std(ddof=1)), 2), "n_tests": int(len(allx)),
                                "standard_error_of_mean": round(float(allx.std(ddof=1) / np.sqrt(len(allx))), 3)},
        "seed3_fold5": {"train": int(len(sp.train)), "test": int(len(sp.test)), "purged": int(sp.purged), "embargoed": int(sp.embargoed),
                        "dropped_total": int(sp.purged + sp.embargoed), "share_of_rows_dropped_pct": round(100 * (sp.purged + sp.embargoed) / n, 2)},
        "rows_dropped_per_fold_purged_embargo": dropped,
        "seam_profile": prof.round(3).to_dict("records"),
        "seam_profile_pooled_rows": pooled_n,
        "leak_vs_folds": fl.round(3).to_dict("records"),
        "embargo_sweep": es.round(3).to_dict("records"),
        "standard_error_of_a_40_market_mean_cv_sharpe": round(float(df["contiguous"].std(ddof=1) / np.sqrt(len(df))), 3),
    }
    C.save_csv("purged_cv_by_market.csv", df)
    C.save_csv("purged_cv_seam_profile.csv", prof)
    C.save_csv("purged_cv_leak_vs_folds.csv", fl)
    C.save_csv("purged_cv_embargo_sweep.csv", es)
    C.save_csv("purged_cv_fold_map.csv", fmap)
    C.save_json("purged_cv_summary.json", summary)
    print(df.round(2).to_string(index=False))
    print(prof.round(3).to_string(index=False))
    print(fl.round(2).to_string(index=False))
    print(es.round(2).to_string(index=False))
    print(__import__("json").dumps({k: v for k, v in summary.items() if k not in ("seam_profile", "leak_vs_folds", "embargo_sweep", "rows_dropped_per_fold_purged_embargo")}, indent=1))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
