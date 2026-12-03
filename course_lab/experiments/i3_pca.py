"""I3.3 experiment: PCA hygiene. Train-only versus full-sample PCA, group-wise PCA, and the leak that really matters (supervised selection).

Run (Python 3.12 with scikit-learn; about 4 minutes):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn \
        python course_lab/experiments/i3_pca.py

Ground-Truth Market, seed 3. Imports gtm / strategies / quantkit through i3_common.py, read-only. Outputs: course_lab/outputs/L2/i3/ :

  pca_results.csv         out-of-sample rank IC (weekly dates, Y07-Y12) of eight pipelines on the same 40-feature panel, with the paired
                          t-statistic against the honest pipeline (train-only PCA). The pipelines:
                            raw40            ridge on the 40 features, fitted on the training years
                            pca_train_only   PCA(8) fitted on training rows only, frozen, then applied to the test rows
                            pca_full_sample  PCA(8) fitted on ALL rows (train + test, no labels used) 'just for dimensionality reduction'
                            pca_expanding    PCA(8) refitted each year on the past only (rule 4 for time series)
                            groupwise_train  PCA(2) inside each of the four feature families, train-only, then ridge on the 8 scores
                            select_train     keep the 8 features with the largest |IC| on the TRAINING rows, then ridge
                            select_full      keep the 8 features with the largest |IC| over ALL rows (labels of the test years included)
  pca_noise_control.csv   the same two selection pipelines on 40 columns of pure noise, repeated over 40 seeds: honest selection finds nothing,
                          full-sample selection 'finds' skill in the test years. PCA on noise cannot do that, because it never sees a label.
  pca_loadings.csv        how different the two PCAs are: |cosine| between the train-only and full-sample loading of each of the 8 components,
                          explained-variance share of each, and the 'family purity' of every global component (share of squared loading that
                          sits in its dominant family; group-wise PCA is 1.00 by construction).
  pca.json                headline numbers, the four leakage rules, the Trial Counter (N = number of pipelines scored).

Features (all point-in-time, cross-sectionally z-scored on each date and clipped at +-3): four families x ten windows.
  momentum    return from t-5-k to t-5, k in 10,20,30,40,60,80,100,120,160,200
  reversal    minus the last j days' return, j in 1,2,3,4,5,6,7,8,10,15
  volatility  std of daily returns over w days, w in 5,10,15,20,30,40,60,90,120,250
  distance    price / highest price of the last k days - 1, k in 10,20,30,40,60,80,100,120,160,200
Rows: every 5th day from day 260, stocks with age >= 260. Label: the sector-neutral return from the OPEN of t+1 to the CLOSE of t+5
(T+1 rule), centred on its date. Train = decision days up to 10 days before Y07; test = Y07-Y12 (days 1764 onward).
Ridge penalty (alpha = 1000) and k = 8 components are fixed in advance and never tuned. Nothing here is a real-world number.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from i3_common import START, cs_z, forward_returns, lag, sector_demean, save_csv, save_json, setup

warnings.filterwarnings("ignore")
SPLIT = 1764                 # first day of Y07
GAP = 10                     # label window (5 days) + margin
DEC0, STEP = 260, 5
K, ALPHA = 8, 1000.0
FAMILIES = ["momentum", "reversal", "volatility", "distance"]
N_PIPELINES = 0


def build_panel(g, pit):
    P = g.adjusted_index()
    elig = pit & (g.age >= 260)
    feats, names, fam = [], [], []
    for k in (10, 20, 30, 40, 60, 80, 100, 120, 160, 200):
        feats.append(lag(P, 5) / lag(P, 5 + k) - 1); names.append(f"mom_{k}"); fam.append("momentum")
    for j in (1, 2, 3, 4, 5, 6, 7, 8, 10, 15):
        feats.append(-(P / lag(P, j) - 1)); names.append(f"rev_{j}"); fam.append("reversal")
    for w in (5, 10, 15, 20, 30, 40, 60, 90, 120, 250):
        feats.append(pd.DataFrame(g.r).rolling(w).std().to_numpy()); names.append(f"vol_{w}"); fam.append("volatility")
    for k in (10, 20, 30, 40, 60, 80, 100, 120, 160, 200):
        feats.append(P / pd.DataFrame(P).rolling(k).max().to_numpy() - 1); names.append(f"dist_{k}"); fam.append("distance")
    dec = np.arange(DEC0, g.r.shape[0] - 7, STEP)
    X3 = np.stack([cs_z(np.where(elig, f, np.nan), elig)[dec] for f in feats], axis=2)          # D x N x 40
    y = forward_returns(g, [5])[5]
    y = sector_demean(np.where(elig, y, np.nan), g.sector, elig)
    y = y[dec]
    y = y - np.nanmean(y, axis=1, keepdims=True)
    ok = np.isfinite(X3).all(axis=2) & np.isfinite(y)
    d_idx, i_idx = np.nonzero(ok)
    X = X3[d_idx, i_idx]
    return X, y[d_idx, i_idx], dec[d_idx], d_idx, names, np.array(fam)


def weekly_ic(pred: np.ndarray, y: np.ndarray, d_idx: np.ndarray) -> np.ndarray:
    """Spearman rank correlation per decision date (needs >= 50 names)."""
    df = pd.DataFrame({"d": d_idx, "p": pred, "y": y})
    df["rp"], df["ry"] = df.groupby("d").p.rank(), df.groupby("d").y.rank()
    out = []
    for _, s in df.groupby("d"):
        if len(s) >= 50:
            out.append(np.corrcoef(s.rp.to_numpy(), s.ry.to_numpy())[0, 1])
    return np.array(out)


def ic_stats(ic: np.ndarray) -> dict:
    return {"ic": float(ic.mean()), "t": float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))), "n_weeks": int(len(ic))}


def paired_t(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(d.mean() / d.std(ddof=1) * np.sqrt(len(d)))


def ridge_on(Ztr, ytr, Zte):
    m = Ridge(alpha=ALPHA).fit(Ztr, ytr)
    return m.predict(Zte)


def top_k_by_ic(X, y, k=K):
    """The k features with the largest |correlation| with the label over the rows given (a cheap stand-in for 'feature selection')."""
    Xc, yc = X - X.mean(0), y - y.mean()
    corr = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.abs(corr))[:k]


def score(label, pred, y, d_idx, te, results, ref=None):
    global N_PIPELINES
    N_PIPELINES += 1
    ic = weekly_ic(pred[te], y[te], d_idx[te])
    row = {"pipeline": label, **ic_stats(ic)}
    results.append(row)
    return ic


def main():
    g, pit = setup()
    X, y, day, d_idx, names, fam = build_panel(g, pit)
    tr = day <= SPLIT - GAP
    te = day >= SPLIT
    Xtr, Xte, ytr = X[tr], X[te], y[tr]
    print(f"{len(y):,} rows, {len(names)} features; train rows {tr.sum():,}; test rows {te.sum():,}")
    results, ics = [], {}

    # honest benchmark: ridge on the raw 40 features
    pred = np.zeros(len(y))
    pred[te] = ridge_on(Xtr, ytr, Xte)
    ics["raw40"] = score("raw40: ridge on all 40 features", pred, y, d_idx, te, results)

    # PCA fitted on train rows only, frozen, applied to test rows
    pca_tr = PCA(n_components=K, svd_solver="full").fit(Xtr)
    pred = np.zeros(len(y))
    pred[te] = ridge_on(pca_tr.transform(Xtr), ytr, pca_tr.transform(Xte))
    ics["pca_train_only"] = score("pca_train_only: PCA(8) fit on training rows, then frozen", pred, y, d_idx, te, results)

    # PCA fitted on everything (no label used) 'just for dimensionality reduction'
    pca_all = PCA(n_components=K, svd_solver="full").fit(X)
    pred = np.zeros(len(y))
    pred[te] = ridge_on(pca_all.transform(Xtr), ytr, pca_all.transform(Xte))
    ics["pca_full_sample"] = score("pca_full_sample: PCA(8) fit on train + test rows", pred, y, d_idx, te, results)

    # expanding PCA: refit at the start of every test year on the past only (minus the label gap)
    pred = np.zeros(len(y))
    for y0 in range(SPLIT, int(day.max()) + 1, 252):
        past = day <= y0 - GAP
        now = (day >= y0) & (day < y0 + 252)
        p = PCA(n_components=K, svd_solver="full").fit(X[past])
        pred[now] = ridge_on(p.transform(X[past]), y[past], p.transform(X[now]))
    ics["pca_expanding"] = score("pca_expanding: PCA(8) refit each year on the past only", pred, y, d_idx, te, results)

    # group-wise PCA: 2 components inside each family, train only
    Ztr, Zte, group_loadings = [], [], {}
    for f in FAMILIES:
        cols = np.where(fam == f)[0]
        p = PCA(n_components=2, svd_solver="full").fit(Xtr[:, cols])
        Ztr.append(p.transform(Xtr[:, cols])); Zte.append(p.transform(Xte[:, cols]))
        group_loadings[f] = {"explained_variance_share_pc1": float(p.explained_variance_ratio_[0]), "explained_variance_share_pc2": float(p.explained_variance_ratio_[1])}
    Ztr, Zte = np.hstack(Ztr), np.hstack(Zte)
    pred = np.zeros(len(y))
    pred[te] = ridge_on(Ztr, ytr, Zte)
    ics["groupwise_train"] = score("groupwise_train: PCA(2) inside each family, train only", pred, y, d_idx, te, results)

    # selection: honest (training rows) versus leaky (all rows, test labels included)
    sel_tr = top_k_by_ic(Xtr, ytr)
    pred = np.zeros(len(y))
    pred[te] = ridge_on(Xtr[:, sel_tr], ytr, Xte[:, sel_tr])
    ics["select_train"] = score("select_train: top 8 features by |IC| on training rows", pred, y, d_idx, te, results)
    sel_all = top_k_by_ic(X, y)
    pred = np.zeros(len(y))
    pred[te] = ridge_on(Xtr[:, sel_all], ytr, Xte[:, sel_all])
    ics["select_full"] = score("select_full: top 8 features by |IC| on ALL rows (test labels seen)", pred, y, d_idx, te, results)

    res = pd.DataFrame(results)
    res["paired_t_vs_pca_train_only"] = [round(paired_t(ics[k], ics["pca_train_only"][: len(ics[k])]), 2) if len(ics[k]) == len(ics["pca_train_only"]) else np.nan
                                          for k in ics]
    res["ic"] = res["ic"].round(5)
    res["t"] = res["t"].round(2)
    save_csv("pca_results", res, index=False)

    # ---------- loadings: how different are the two PCAs? ----------
    cos = [abs(float(np.dot(pca_tr.components_[k], pca_all.components_[k]))) for k in range(K)]
    famset = {f: np.where(fam == f)[0] for f in FAMILIES}
    purity, dominant = [], []
    for k in range(K):
        shares = {f: float((pca_tr.components_[k][c] ** 2).sum()) for f, c in famset.items()}
        d = max(shares, key=shares.get)
        purity.append(shares[d]); dominant.append(d)
    load = pd.DataFrame({"component": range(1, K + 1), "explained_variance_share_train_only": pca_tr.explained_variance_ratio_.round(4),
                         "explained_variance_share_full_sample": pca_all.explained_variance_ratio_.round(4),
                         "abs_cosine_train_vs_full": np.round(cos, 4), "dominant_family_global_pc": dominant, "family_purity_global_pc": np.round(purity, 3)})
    save_csv("pca_loadings", load, index=False)

    # ---------- the noise control ----------
    rng = np.random.default_rng(3)
    rows = []
    n_seeds = 40
    for s in range(n_seeds):
        Xn = rng.standard_normal(X.shape)
        a, b = Xn[tr], Xn[te]
        p_tr = PCA(n_components=K, svd_solver="full").fit(a)
        p_all = PCA(n_components=K, svd_solver="full").fit(Xn)
        out = {"seed": s}
        for label, (pa, pb) in {"pca_train_only": (p_tr.transform(a), p_tr.transform(b)), "pca_full_sample": (p_all.transform(a), p_all.transform(b))}.items():
            pr = np.zeros(len(y)); pr[te] = ridge_on(pa, ytr, pb)
            out[label] = ic_stats(weekly_ic(pr[te], y[te], d_idx[te]))["ic"]
        st = top_k_by_ic(a, ytr)
        pr = np.zeros(len(y)); pr[te] = ridge_on(a[:, st], ytr, b[:, st])
        out["select_train"] = ic_stats(weekly_ic(pr[te], y[te], d_idx[te]))["ic"]
        st = top_k_by_ic(Xn, y)
        pr = np.zeros(len(y)); pr[te] = ridge_on(a[:, st], ytr, b[:, st])
        out["select_full"] = ic_stats(weekly_ic(pr[te], y[te], d_idx[te]))["ic"]
        rows.append(out)
    noise = pd.DataFrame(rows)
    save_csv("pca_noise_control", noise, index=False)
    N = N_PIPELINES + 4 * n_seeds

    head = {
        "panel": {"rows": int(len(y)), "features": len(names), "train_rows": int(tr.sum()), "test_rows": int(te.sum()), "test_weeks": int(len(ics["raw40"])),
                  "train_years": "Y01-Y06 (decision days to 10 days before Y07)", "test_years": "Y07-Y12"},
        "pipelines": res.to_dict("records"),
        "loadings": {"abs_cosine_train_vs_full": [round(c, 4) for c in cos], "min_abs_cosine": round(min(cos), 4),
                     "family_purity_global_pc": [round(p, 3) for p in purity], "dominant_family": dominant,
                     "explained_variance_share_8_pcs_train_only": round(float(pca_tr.explained_variance_ratio_.sum()), 4),
                     "group_explained_variance": group_loadings},
        "noise_control": {"n_seeds": n_seeds, **{c: {"mean_ic": round(float(noise[c].mean()), 5), "sd_ic": round(float(noise[c].std(ddof=1)), 5),
                                                     "share_of_seeds_with_positive_ic": round(float((noise[c] > 0).mean()), 2)}
                                                 for c in ("pca_train_only", "pca_full_sample", "select_train", "select_full")}},
        "paired_t_pca_full_minus_train_only": float(paired_t(ics["pca_full_sample"], ics["pca_train_only"])),
        "paired_t_select_full_minus_train": float(paired_t(ics["select_full"], ics["select_train"])),
        "trial_counter": {"n_pipelines_scored": int(N), "note": f"8 pipelines on the real panel (7 distinct + the raw benchmark) + 4 x {n_seeds} noise runs; a diagnostic comparison"},
        "four_leakage_rules": ["fit on train only", "transform with frozen parameters", "never fit on all data together", "for time series use an expanding or rolling fit"],
    }
    save_json("pca", head)

    pd.set_option("display.width", 220)
    print(res.to_string())
    print(load.to_string())
    print(noise.mean(numeric_only=True).round(5).to_string(), "\nsd:\n", noise.std(numeric_only=True).round(5).to_string())
    print("paired t full-vs-train PCA:", head["paired_t_pca_full_minus_train_only"], "| select full-vs-train:", head["paired_t_select_full_minus_train"])


if __name__ == "__main__":
    main()
