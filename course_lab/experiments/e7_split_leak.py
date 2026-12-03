"""E7.4 experiment: why shuffled cross-validation manufactures skill on a market with NO skill to find.

Run:  python3 course_lab/experiments/e7_split_leak.py        (numpy + pandas only; about 20 seconds)
Writes (under course_lab/outputs/L1/e7/):
  split_leak.json   correlation and R-squared of the same model under six ways of splitting the same data, plus two
                    a diagnostic that shows WHY the shuffled score is fake (how many of a test row's 10 nearest training rows sit within 20 days of it)

The data and the model are exactly those of outputs/L1/ml_shuffle_leak.json (see exp_ml_shuffle in l1_experiments.py):
  * the Ground-Truth Market index, whose true predictability of 20-day returns from these features is ZERO by construction;
  * features known at close t: 20-day volatility, 60-day momentum, 5-day return;
  * label: the sum of the NEXT 20 days' returns (t+1 ... t+20), so neighbouring labels overlap by up to 19 days;
  * model: k-nearest-neighbours (k = 10) on standardized features.
The first and last schemes below are rechecked against that published file (0.369 / 12.5% and -0.015 / -16.5%).

Schemes (all use the same model and the same 3,000-odd rows):
  1 shuffled 5-fold                 random rows go to the test fold                         (the lie)
  2 blocked 5-fold, no gap          contiguous test blocks, train on everything else
  3 blocked 5-fold, purged          as 2, but drop training rows whose LABEL window overlaps the block (20 rows before it)
                                    and rows whose FEATURE windows overlap it (60 rows after it: the longest feature window)
  4 expanding window, no gap        five forward-only splits (same arithmetic as sklearn's TimeSeriesSplit(n_splits=5))
  5 expanding window, gap = 20      as 4, with a 20-row gap = the label horizon (TimeSeriesSplit(n_splits=5, gap=20))
  6 chronological 60/40 holdout     train on the first 60%, test on the last 40%            (the honest baseline)
Deterministic: the only randomness is the seeded permutation used by scheme 1 (default_rng(3), as in l1_experiments).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import gtm  # noqa: E402

OUT = LAB / "outputs" / "L1" / "e7"
OUT.mkdir(parents=True, exist_ok=True)
HORIZON, LONGEST_FEATURE = 20, 60


def knn(Xtr, ytr, Xte, k=10, want_neighbours=False):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    preds = np.empty(len(B))
    neigh = np.empty((len(B), k), dtype=int)
    for i in range(0, len(B), 256):
        dist = ((B[i:i + 256, None, :] - A[None, :, :]) ** 2).sum(-1)
        nn = np.argpartition(dist, k, axis=1)[:, :k]
        preds[i:i + 256] = ytr[nn].mean(1)
        neigh[i:i + 256] = nn
    return (preds, neigh) if want_neighbours else preds


def score(pred, y):
    corr = float(np.corrcoef(pred, y)[0, 1])
    r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return round(corr, 3), round(100 * float(r2), 1)


def main():
    g = gtm.generate()
    m = pd.Series(g.mkt)
    feat = pd.DataFrame({"vol20": m.rolling(20).std(), "mom60": m.rolling(60).sum(), "ret5": m.rolling(5).sum()})
    label = m[::-1].rolling(20).sum()[::-1].shift(-1)
    d = pd.concat([feat, label.rename("y")], axis=1).dropna()
    X, y, day = d[["vol20", "mom60", "ret5"]].to_numpy(), d["y"].to_numpy(), d.index.to_numpy()
    n = len(y)
    all_rows = np.arange(n)
    schemes = {}

    def run_folds(name, folds, note):
        """folds: list of (train_idx, test_idx). Pools the out-of-fold predictions and scores them once."""
        pred = np.full(n, np.nan)
        for tr, te in folds:
            pred[te] = knn(X[tr], y[tr], X[te])
        ok = ~np.isnan(pred)
        c, r2 = score(pred[ok], y[ok])
        schemes[name] = {"correlation": c, "r2_pct": r2, "rows_scored": int(ok.sum()), "note": note}

    # 1 shuffled
    perm = np.random.default_rng(3).permutation(n)
    f1 = [(np.setdiff1d(all_rows, f), f) for f in np.array_split(perm, 5)]
    run_folds("1_shuffled_5fold", f1, "random rows to the test fold")
    # 2 and 3 blocked
    blocks = np.array_split(all_rows, 5)
    run_folds("2_blocked_5fold_no_gap", [(np.setdiff1d(all_rows, b), b) for b in blocks], "contiguous test blocks, nothing removed")
    f3 = []
    for b in blocks:
        drop = np.arange(max(b[0] - HORIZON, 0), min(b[-1] + LONGEST_FEATURE + 1, n))
        f3.append((np.setdiff1d(all_rows, drop), b))
    run_folds("3_blocked_5fold_purged", f3, "20 rows purged before each block (label overlap), 60 rows embargoed after (feature overlap)")
    # 4 and 5 expanding window (the arithmetic of sklearn's TimeSeriesSplit)
    def expanding(gap, n_splits=5):
        size = n // (n_splits + 1)
        return [(all_rows[: s - gap], all_rows[s: s + size]) for s in range(n - n_splits * size, n, size)]
    run_folds("4_expanding_window_gap0", expanding(0), "forward-only, five test blocks, no gap")
    run_folds("5_expanding_window_gap20", expanding(HORIZON), "forward-only, five test blocks, 20-row gap = label horizon")
    # 6 chronological holdout
    cut = int(n * 0.6)
    run_folds("6_chronological_60_40", [(all_rows[:cut], all_rows[cut:])], "first 60% train, last 40% test")

    # reproduce the published numbers exactly
    pub = json.loads((LAB / "outputs" / "L1" / "ml_shuffle_leak.json").read_text())
    assert schemes["1_shuffled_5fold"]["correlation"] == pub["shuffled_5fold_corr"] and schemes["1_shuffled_5fold"]["r2_pct"] == pub["shuffled_r2_pct"]
    assert schemes["6_chronological_60_40"]["correlation"] == pub["chronological_holdout_corr"] and schemes["6_chronological_60_40"]["r2_pct"] == pub["chronological_r2_pct"]

    # ---- diagnostics: are the 10 nearest TRAINING rows (in feature space) close in TIME to the test row? ------------------
    def neighbour_report(folds):
        close_count, preds, ys, nearest_gap = [], [], [], []
        for tr, te in folds:
            p, nb = knn(X[tr], y[tr], X[te], want_neighbours=True)
            gap = np.abs(day[te][:, None] - day[tr][nb])                # days between the test row and each of its 10 neighbours
            close_count.append((gap < HORIZON).sum(1))                  # neighbours whose 20-day label window overlaps ours
            nearest_gap.append(gap.min(1))
            preds.append(p)
            ys.append(y[te])
        cc, p, yy, ng = map(np.concatenate, (close_count, preds, ys, nearest_gap))
        has = cc > 0
        rep = {"mean_neighbours_of_10_within_20_days": round(float(cc.mean()), 2),
               "share_of_rows_with_at_least_one_such_neighbour_pct": round(100 * float(has.mean()), 1),
               "median_days_to_closest_of_the_10_neighbours": float(np.median(ng))}
        if has.sum() > 30:
            rep["correlation_on_rows_with_such_a_neighbour"] = round(float(np.corrcoef(p[has], yy[has])[0, 1]), 3)
        if (~has).sum() > 30:
            rep["correlation_on_rows_without"] = round(float(np.corrcoef(p[~has], yy[~has])[0, 1]), 3)
        return rep

    diag = {"shuffled_5fold": neighbour_report(f1),
            "blocked_5fold_no_gap": neighbour_report([(np.setdiff1d(all_rows, b), b) for b in blocks]),
            "chronological_60_40": neighbour_report([(all_rows[:cut], all_rows[cut:])])}

    out = {"data": pub["data"], "model": pub["model"], "rows": int(n), "label_horizon_days": HORIZON,
           "longest_feature_window_days": LONGEST_FEATURE, "schemes": schemes, "neighbours_in_time": diag,
           "reading": "On a market with zero predictability the honest score is about zero (and R-squared is below zero: the model is worse than "
                      "predicting the average). Shuffling puts training rows from the same few weeks next to most test rows; their 20-day labels share "
                      "most of the test row's days, so the model 'predicts' by copying. All of the shuffled skill sits on the rows that have such a neighbour."}
    (OUT / "split_leak.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
