"""I5.2 experiment: feature importance and the selection toolbox, graded against the planted truth.

Run (Python 3.12; about 5 minutes):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm \
        --with scipy --with shap python course_lab/experiments/i5_selection.py
Writes to course_lab/outputs/L2/i5/ :
  selection_ranks_week.csv, selection_ranks_month.csv   one row per column: group, univariate IC, gain, permutation, SHAP, Lasso-path stability, and ranks
  selection_recovery.json     per target and method: how many of the top 10 are real (signal family) vs pure noise, rank of the best noise column,
                              rank of the two planted columns
  selection_group_ranks.csv   mean rank of each family of columns (copies, noise, sticky, honest) under each method
  selection_structure.json    cluster count and effective number of bets, VIF pruning, PCA, t-SNE neighbour agreement, the leakage probe, N
  selection_downstream.csv    ridge on the selected columns (selection window) scored on years it never saw: IC, truth alignment, and net Sharpe (monthly target)
  selection_trials.jsonl      the registry for the downstream books

THE 100 COLUMNS (the Ground-Truth Market has no fundamentals, so the answer key is built from its planted truth; seeded; nothing here is a real-world number):
   2  planted_mom, planted_rev        g.true_mom and g.true_rev themselves, z-scored by date: the ANSWER KEY (a researcher never gets these)
   4  mom, rev, vol, size              E9's honest columns (mom and rev are noisy proxies of the planted pair; vol and size carry no planted signal)
  24  copies of the planted pair      12 of each: planted + s*noise with s from 0.3 to 8 (correlation with the original from 0.96 down to 0.12)
  60  noise_*                         iid N(0,1) per stock-week
  10  sticky_*                        a random number per stock that never changes: a stock-ID in disguise (what trees memorise)
THE TWO TARGETS: week = E9's demeaned 5-day label (planted reversal visible); month = a demeaned 20-day label (reversal and momentum of similar size).
THE WINDOWS: columns are chosen on decision days up to day 2016 (Y00-Y07, label finished); scored on days from 2040 (Y08-Y12). Importance is computed on a
validation block that the importance model did not train on (fit: labels finished by day 1512; validation: day 1512 to 2016).
THE METHODS (each pre-registered, one setting each, no tuning):
  gain         LightGBM total gain (15 leaves, 200 rounds, colsample 0.5)        permutation  sklearn permutation_importance on the validation block, scorer = corr
  SHAP         shap.TreeExplainer mean |SHAP| on 20,000 validation rows           lasso path   first 10 columns to enter the Lasso path, in each of 9 rolling 3-year windows
  univariate   pooled correlation with the label (the baseline every fancy method must beat)
"Signal family" = the two planted columns, their 24 copies and E9's mom / rev; "noise" = the 60 noise and 10 sticky columns (known to carry nothing).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from i5_common import (BandBook, LGB_BASE, SEED, cfg_for, evalkit, fresh_registry, load_world, run, save_csv, save_json)

SEL_END, TEST0 = 2016, 2040
FIT_END, VAL_END = 1512, SEL_END
M_ENTER = 10
TOP = 10


def build_columns(W) -> tuple[np.ndarray, list[str], dict[str, str]]:
    n = W.n_rows
    cols, names, group = [], [], {}

    def add(nm, v, gp):
        cols.append(np.asarray(v, dtype=float))
        names.append(nm)
        group[nm] = gp

    mask = W.M
    pm = cs_rows(W, W.g.true_mom, mask)
    pr = cs_rows(W, W.g.true_rev, mask)
    add("planted_mom", pm, "planted")
    add("planted_rev", pr, "planted")
    for k in ("mom", "rev", "vol", "size"):
        add(k, W.col[k], "honest")
    s_levels = [0.3, 0.5, 0.7, 1.0, 1.3, 1.7, 2.2, 2.8, 3.5, 4.5, 6.0, 8.0]
    for fam, base in (("rev", pr), ("mom", pm)):
        for j, s in enumerate(s_levels):
            eps = np.random.default_rng([SEED, 100 + j + (50 if fam == "mom" else 0)]).standard_normal(n)
            v = base + s * eps
            add(f"copy_{fam}_{j + 1:02d}", (v - v.mean()) / v.std(), f"copy_{fam}")
    for j in range(60):
        add(f"noise_{j + 1:02d}", np.random.default_rng([SEED, 1000 + j]).standard_normal(n), "noise")
    sid_rows = W.g.sid[W.rt, W.i_idx]
    for j in range(10):
        by_stock = np.random.default_rng([SEED, 2000 + j]).standard_normal(int(W.g.sid.max()) + 2)
        v = by_stock[sid_rows]
        add(f"sticky_{j + 1:02d}", (v - v.mean()) / v.std(), "sticky")
    X = np.column_stack(cols)
    assert X.shape[1] == 100, X.shape
    return X, names, group


def cs_rows(W, dense: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score of a dense T x N array on the decision days, as a row vector."""
    from i5_common import cs_z
    return np.nan_to_num(cs_z(dense[W.dec], mask)[W.d_idx, W.i_idx])             # the last day's planted signal is all zeros (no day after it): z = 0


def ranks(v: np.ndarray, ascending: bool = False) -> np.ndarray:
    return pd.Series(v).rank(ascending=ascending, method="min").to_numpy().astype(int)


def lasso_entry_frequency(X, y, rt, h, names) -> np.ndarray:
    from sklearn.linear_model import lars_path
    freq = np.zeros(X.shape[1])
    ends = list(range(886, SEL_END + 1, 126))
    for e in ends:
        m = (rt > e - 756) & (rt + h + 5 <= e) & np.isfinite(y)
        Xw = X[m]
        Xs = (Xw - Xw.mean(0)) / Xw.std(0)
        _, active, _ = lars_path(Xs, y[m] - y[m].mean(), method="lasso", max_iter=M_ENTER + 5)
        for j in list(active)[:M_ENTER]:
            freq[j] += 1
    return freq / len(ends)


def importances(W, X, names, target: str) -> tuple[pd.DataFrame, dict]:
    import lightgbm as lgb
    import shap
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import make_scorer

    h = 5 if target == "week" else 20
    y = W.label(f"dm{h}")
    sel = (W.rt + h + 5 <= SEL_END) & np.isfinite(y)
    fit = (W.rt + h + 5 <= FIT_END) & np.isfinite(y)
    val = sel & (W.rt >= FIT_END)
    prm = dict(LGB_BASE) | {"num_leaves": 15, "min_child_samples": 1000, "learning_rate": 0.05, "colsample_bytree": 0.5}
    mdl = lgb.train(prm, lgb.Dataset(X[fit], y[fit]), num_boost_round=200)
    gain = mdl.feature_importance("gain")
    gain = gain / gain.sum()
    sk = lgb.LGBMRegressor(n_estimators=200, **{k: v for k, v in prm.items() if k not in ("objective",)}).fit(X[fit], y[fit])
    corr = make_scorer(lambda a, b: float(np.corrcoef(a, b)[0, 1]))
    pi = permutation_importance(sk, X[val], y[val], scoring=corr, n_repeats=3, random_state=SEED, n_jobs=1)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(np.flatnonzero(val), size=min(20000, int(val.sum())), replace=False)
    sv = shap.TreeExplainer(mdl).shap_values(X[sub])
    shap_abs = np.abs(sv).mean(0)
    shap_abs = shap_abs / shap_abs.sum()
    uni = np.array([np.corrcoef(X[sel][:, j], y[sel])[0, 1] for j in range(X.shape[1])])
    uni_t = uni * math.sqrt(int(sel.sum()))
    stab = lasso_entry_frequency(X, y, W.rt, h, names)
    df = pd.DataFrame({"feature": names, "uni_corr": uni, "uni_t": uni_t, "gain_share": gain, "perm_drop": pi.importances_mean, "shap_share": shap_abs,
                       "lasso_entry_freq": stab})
    df["rank_uni"] = ranks(np.abs(df.uni_corr))
    df["rank_gain"] = ranks(df.gain_share)
    df["rank_perm"] = ranks(df.perm_drop)
    df["rank_shap"] = ranks(df.shap_share)
    df["rank_lasso"] = ranks(df.lasso_entry_freq + 1e-9 * np.abs(df.uni_corr))           # ties broken by |correlation|
    return df, {"n_sel": int(sel.sum()), "n_fit": int(fit.sum()), "n_val": int(val.sum()), "val_corr_of_importance_model": float(np.corrcoef(mdl.predict(X[val]), y[val])[0, 1])}


def recovery(df: pd.DataFrame, group: dict) -> dict:
    sig = {"planted", "copy_rev", "copy_mom"}
    out = {}
    for m, col in (("univariate", "rank_uni"), ("gain", "rank_gain"), ("permutation", "rank_perm"), ("shap", "rank_shap"), ("lasso_path", "rank_lasso")):
        d = df.sort_values(col).reset_index(drop=True)
        top = d.head(TOP)
        grp = [group[f] for f in top.feature]
        is_noise = [g in ("noise", "sticky") for g in grp]
        noise_rows = df[[group[f] in ("noise", "sticky") for f in df.feature]]
        out[m] = {"top10_signal_family": int(sum(g in sig or f in ("mom", "rev") for g, f in zip(grp, top.feature))),
                  "top10_pure_noise": int(sum(is_noise)), "best_noise_rank": int(noise_rows[col].min()),
                  "planted_rev_rank": int(df.loc[df.feature == "planted_rev", col].iloc[0]), "planted_mom_rank": int(df.loc[df.feature == "planted_mom", col].iloc[0]),
                  "top5": list(top.feature.head(5))}
    return out


def structure(W, X, names, group) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    sel = (W.rt + 25 <= SEL_END)
    Xs = X[sel]
    C = np.corrcoef(Xs, rowvar=False)
    out = {}
    for thr in (0.9, 0.5, 0.3):
        Z = linkage(squareform(1 - np.abs(C), checks=False), "average")
        lab = fcluster(Z, t=1 - thr, criterion="distance")
        sig_cols = [i for i, f in enumerate(names) if group[f] in ("planted", "copy_rev", "copy_mom") or f in ("mom", "rev")]
        out[f"clusters_at_abscorr_{thr}"] = {"all_100": int(len(set(lab))), "signal_family_28": int(len(set(lab[sig_cols]))),
                                             "cluster_of_planted_rev_size": int((lab == lab[names.index("planted_rev")]).sum()),
                                             "cluster_of_planted_mom_size": int((lab == lab[names.index("planted_mom")]).sum())}
    sig_idx = [i for i, f in enumerate(names) if group[f] in ("planted", "copy_rev", "copy_mom") or f in ("mom", "rev")]
    out["effective_n_all_100"] = round(evalkit.effective_n(Xs), 1)
    out["effective_n_signal_family_28"] = round(evalkit.effective_n(Xs[:, sig_idx]), 1)
    # VIF pruning of the signal family: drop the column with the largest VIF until every VIF <= 10
    keep = list(sig_idx)
    while True:
        vif = np.diag(np.linalg.inv(np.corrcoef(Xs[:, keep], rowvar=False)))
        j = int(np.argmax(vif))
        if vif[j] <= 10:
            break
        keep.pop(j)
    out["vif_pruning"] = {"start": len(sig_idx), "kept": [names[i] for i in keep], "n_kept": len(keep), "max_vif_kept": round(float(vif.max()), 1)}
    # PCA of all 100 columns
    from sklearn.decomposition import PCA
    Xz = (Xs - Xs.mean(0)) / Xs.std(0)
    pca = PCA(n_components=10, random_state=SEED).fit(Xz)
    pcs = pca.transform(Xz)
    out["pca"] = {"explained_variance_pct_top10": [round(100 * float(v), 2) for v in pca.explained_variance_ratio_],
                  "pc1_corr_with_planted_rev": round(float(np.corrcoef(pcs[:, 0], Xs[:, names.index("planted_rev")])[0, 1]), 3),
                  "pc1_corr_with_planted_mom": round(float(np.corrcoef(pcs[:, 0], Xs[:, names.index("planted_mom")])[0, 1]), 3),
                  "pc2_corr_with_planted_rev": round(float(np.corrcoef(pcs[:, 1], Xs[:, names.index("planted_rev")])[0, 1]), 3),
                  "pc2_corr_with_planted_mom": round(float(np.corrcoef(pcs[:, 1], Xs[:, names.index("planted_mom")])[0, 1]), 3)}
    # t-SNE: do two seeds agree on who a stock-week's neighbours are?
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(SEED)
    Z2k = Xz[rng.choice(len(Xz), size=2000, replace=False)]
    emb = [TSNE(n_components=2, perplexity=30, random_state=s, init="random").fit_transform(Z2k) for s in (1, 2)]
    knn = lambda A: NearestNeighbors(n_neighbors=11).fit(A).kneighbors(A, return_distance=False)[:, 1:]          # noqa: E731
    nn = [knn(e) for e in emb]
    nn_hi = knn(Z2k)
    agree = lambda A, B: 100 * float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(A, B)]))               # noqa: E731
    out["tsne"] = {"points": 2000, "perplexity": 30, "neighbour_overlap_between_two_seeds_pct": round(agree(nn[0], nn[1]), 1),
                   "neighbour_overlap_with_true_100d_neighbours_pct": round(agree(nn[0], nn_hi), 1)}
    return out


def leak_probe(W, X, names) -> dict:
    """Add one column that secretly contains the label (the label plus noise, corr about 0.3) and see what each importance method says."""
    import lightgbm as lgb
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import make_scorer
    h = 5
    y = W.label("dm5")
    ok = np.isfinite(y)
    leak = 0.3 * (y - np.nanmean(y)) / np.nanstd(y) + math.sqrt(1 - 0.09) * np.random.default_rng(SEED).standard_normal(len(y))
    X2 = np.column_stack([X, leak])
    fit = (W.rt + h + 5 <= FIT_END) & ok
    val = (W.rt + h + 5 <= SEL_END) & (W.rt >= FIT_END) & ok
    prm = dict(LGB_BASE) | {"num_leaves": 15, "min_child_samples": 1000, "learning_rate": 0.05, "colsample_bytree": 0.5}
    mdl = lgb.train(prm, lgb.Dataset(X2[fit], y[fit]), num_boost_round=200)
    gain = mdl.feature_importance("gain")
    gain = gain / gain.sum()
    sk = lgb.LGBMRegressor(n_estimators=200, **{k: v for k, v in prm.items() if k != "objective"}).fit(X2[fit], y[fit])
    pi = permutation_importance(sk, X2[val], y[val], scoring=make_scorer(lambda a, b: float(np.corrcoef(a, b)[0, 1])), n_repeats=2, random_state=SEED, n_jobs=1)
    return {"leak_column_corr_with_label": round(float(np.corrcoef(leak[ok], y[ok])[0, 1]), 3), "gain_share_pct": round(100 * float(gain[-1]), 1), "gain_rank": int(ranks(gain)[-1]),
            "perm_rank": int(ranks(pi.importances_mean)[-1]),
            "out_of_sample_corr_with_leak_in_model": round(float(np.corrcoef(mdl.predict(X2[val]), y[val])[0, 1]), 3),
            "next_most_important_gain_share_pct": round(100 * float(np.sort(gain)[-2]), 1)}


def downstream(W, panel, X, names, group, ranks_by_target, reg) -> pd.DataFrame:
    """Ridge on each chosen set of columns: fit on the selection window, score on days >= 2040 (never seen by any selection step)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    rows = []
    cfg = cfg_for(start=TEST0)
    for target, h in (("week", 5), ("month", 20)):
        y = W.label(f"dm{h}")
        tr = (W.rt + h + 5 <= SEL_END) & np.isfinite(y)
        te = (W.rt >= TEST0) & np.isfinite(y)
        df = ranks_by_target[target]
        sets = {"all_100": list(range(100)), "planted_pair_only": [names.index("planted_mom"), names.index("planted_rev")],
                "E9_four": [names.index(k) for k in ("mom", "rev", "vol", "size")]}
        for m, col in (("univariate", "rank_uni"), ("gain", "rank_gain"), ("permutation", "rank_perm"), ("shap", "rank_shap"), ("lasso_path", "rank_lasso")):
            sets[f"top10_{m}"] = [names.index(f) for f in df.sort_values(col).feature.head(TOP)]
        for nm, idx in sets.items():
            mdl = Ridge(alpha=100.0).fit(X[tr][:, idx], y[tr])
            pred = np.full(W.n_rows, np.nan)
            late = W.rt >= TEST0
            pred[late] = mdl.predict(X[late][:, idx])
            r = {"target": target, "columns": nm, "n_columns": len(idx), "n_noise_columns": int(sum(group[names[i]] in ("noise", "sticky") for i in idx))}
            gr = W.grade(pred, te, y_ref=W.label(f"dm{h}"), h=h)
            r.update({"test_ic": gr["ic_ic"], "test_ic_t": gr["ic_ic_t"], "align_truth": gr["align_truth"], f"align_truth{h}": gr[f"align_truth{h}"]})
            if target == "month":
                sc = W.to_scores(pred, np.isfinite(pred) & (W.rt >= TEST0))
                ts = run(f"i52_ridge_{nm}", "ml_selection", sc, BandBook(0.10, 0.25), panel, reg, cfg)
                r.update({"net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x, "trial": ts.n_trials})
            rows.append(r)
            print(f"  downstream {target:<5} {nm:<22} n_cols {len(idx):>3} noise {r['n_noise_columns']:>3}  IC {r['test_ic']} (t {r['test_ic_t']})  align_truth {r['align_truth']}"
                  + (f"  net {r['net_sharpe']} 2x {r['net_sharpe_2x']}" if target == 'month' else ""), flush=True)
    # PCA branch: top 5 components of all 100 columns (fit on the selection window only)
    for target, h in (("week", 5), ("month", 20)):
        y = W.label(f"dm{h}")
        tr = (W.rt + h + 5 <= SEL_END) & np.isfinite(y)
        te = (W.rt >= TEST0) & np.isfinite(y)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        pca = PCA(n_components=5, random_state=SEED).fit((X[tr] - mu) / sd)
        Ztr, Zall = pca.transform((X[tr] - mu) / sd), pca.transform((X - mu) / sd)
        mdl = Ridge(alpha=100.0).fit(Ztr, y[tr])
        pred = np.full(W.n_rows, np.nan)
        pred[W.rt >= TEST0] = mdl.predict(Zall[W.rt >= TEST0])
        gr = W.grade(pred, te, y_ref=W.label(f"dm{h}"), h=h)
        r = {"target": target, "columns": "pca_top5_of_100", "n_columns": 5, "n_noise_columns": None, "test_ic": gr["ic_ic"], "test_ic_t": gr["ic_ic_t"],
             "align_truth": gr["align_truth"], f"align_truth{h}": gr[f"align_truth{h}"]}
        if target == "month":
            sc = W.to_scores(pred, np.isfinite(pred) & (W.rt >= TEST0))
            ts = run("i52_ridge_pca_top5", "ml_selection", sc, BandBook(0.10, 0.25), panel, reg, cfg)
            r.update({"net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x, "trial": ts.n_trials})
        rows.append(r)
        print(f"  downstream {target:<5} pca_top5_of_100 IC {r['test_ic']} (t {r['test_ic_t']}) align_truth {r['align_truth']}" + (f" net {r['net_sharpe']}" if target == "month" else ""), flush=True)
    return pd.DataFrame(rows)


def group_ranks(ranks_by_target: dict) -> pd.DataFrame:
    """Mean rank (1 = most important of 100) of each family of columns under each method: do copies split the credit, do the sticky columns win?"""
    rows = []
    for target, df in ranks_by_target.items():
        for gp, d in df.groupby("group"):
            r = {"target": target, "group": gp, "columns": len(d)}
            for m, col in (("correlation", "rank_uni"), ("gain", "rank_gain"), ("permutation", "rank_perm"), ("shap", "rank_shap"), ("lasso_path", "rank_lasso")):
                r[f"mean_rank_{m}"] = round(float(d[col].mean()), 1)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    if "--groups-only" in __import__("sys").argv:
        import os
        from i5_common import OUT
        save_csv("selection_group_ranks", group_ranks({t: pd.read_csv(os.path.join(OUT, f"selection_ranks_{t}.csv")) for t in ("week", "month")}), fmt="%.1f")
        return
    W, panel = load_world()
    X, names, group = build_columns(W)
    summary = {"columns": {g: sum(1 for f in names if group[f] == g) for g in dict.fromkeys(group.values())}, "rows": W.n_rows}
    ranks_by_target, rec = {}, {}
    for target in ("week", "month"):
        df, meta = importances(W, X, names, target)
        df["group"] = [group[f] for f in df.feature]
        save_csv(f"selection_ranks_{target}", df.sort_values("rank_gain"), fmt="%.6f")
        ranks_by_target[target] = df
        rec[target] = recovery(df, group)
        rec[target]["meta"] = meta
        print(target, json_short(rec[target]), flush=True)
    save_json("selection_recovery", rec)
    save_csv("selection_group_ranks", group_ranks(ranks_by_target), fmt="%.1f")
    st = structure(W, X, names, group)
    st["leak_probe"] = leak_probe(W, X, names)
    print("structure", json_short(st), flush=True)
    reg = fresh_registry("selection_trials")
    D = downstream(W, panel, X, names, group, ranks_by_target, reg)
    save_csv("selection_downstream", D)
    ok, msg = reg.verify(expected_n=reg.n)
    assert ok, msg
    st.update({"n_trials": reg.n, "registry_verify": msg, "anchor": list(reg.anchor()), "columns": summary["columns"], "rows": summary["rows"],
               "windows": {"select_through_day": SEL_END, "test_from_day": TEST0, "importance_model_fit_through": FIT_END}})
    save_json("selection_structure", st)
    print("N =", reg.n, "|", msg)


def json_short(d) -> str:
    import json
    return json.dumps(d, default=str)[:900]


if __name__ == "__main__":
    main()
