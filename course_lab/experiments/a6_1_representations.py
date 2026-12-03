"""A6.1 experiment: the escalation ladder (raw features -> PCA -> group-wise PCA -> kernel PCA -> autoencoder -> deep net) on the Ground-Truth Market.

Run (Python 3.12; torch installs with uv in about a minute; this script takes several minutes on a laptop CPU; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy \
        --with torch python course_lab/experiments/a6_1_representations.py
Writes to course_lab/outputs/L3/a6/ :
  rep_ladder.csv         one row per rung: in-sample IC, out-of-sample IC (+ t), net Sharpe at 1x and 2x costs, turnover, trial number, truth alignment,
                         share of the score explained by four named features, parameters, compute proxy
  rep_blocks.csv         out-of-sample IC by annual test block (Y03..Y12) for every rung (the rung gate counts wins from here)
  rep_gate.csv           the pre-registered rung gate applied: does each rung beat the one below it?
  rep_interpret.csv      the interpretability review: per embedding component, its strongest named feature and its correlation with the answer key
  rep_synth.csv          SIMULATED EXTENSION: where does a deep model earn its place? interaction panel, ridge vs PCA vs kernel PCA vs AE vs MLP by sample size
  rep_trials.jsonl       the registry: one row per book evaluated on the market (the Trial Counter). Fixed clock.
  rep_summary.json       headline numbers and the versions that produced them

THE DESIGN (fixed before the first run; nothing is tuned: every hyper-parameter below is a constant)
  panel     36 backward-looking features per stock on every 5th trading day (decision rows of i5_common.World): 10 momentum-family, 2 reversal,
            9 risk, 8 flow/position, 7 pure-noise columns (called extra_1..7 so a reviewer cannot tell). Each z-scored across stocks ON THAT DATE.
  label     dm21: the 21-day return from the next open, demeaned by date (finished labels only: t + 21 + 5 <= refit day)
  refits    annual from day 756 (Y03), expanding window; every transform (PCA, kernel PCA, autoencoder) is fitted on a seeded subsample of TRAIN rows only
  head      Ridge(alpha=100) on the representation (6 components), or on the 36 raw columns for the first rung. The deep net is trained end to end.
  book      BandBook(enter 10%, keep until 20%), a rebalance every 4th decision day (about monthly), next open, half-spread costs at 1x, from day 756
  gate      a rung is kept only if it beats the BEST rung below it (the nothing-fitted momentum rule is rung 0) on OUT-OF-SAMPLE IC in >= 7 of 10 annual blocks
            AND on net Sharpe at 1x costs by >= 0.15
  extension the interaction panel at the end is SIMULATED (not the Ground-Truth Market): a seeded factor model in which one planted effect is a product
            of two latent factors. It exists to show when a nonlinear rung CAN earn its place. It says nothing about real markets.
"""
from __future__ import annotations

import math
import time  # noqa: F401  (progress only; never written to an output)

import numpy as np
import pandas as pd

from a6_common import (BandBook, OUT, OOS0, cfg_for, cs_z, fresh_registry, lag, load_world, rank_ic_by_date, run, save_csv, save_json, sharpe,
                       spearman_cols, torch_setup, torch_versions)

H = 21
K = 6
N_REP, N_HEAD, N_KPCA = 30_000, 60_000, 3_000
SEED = 3
GROUPS = {"momentum": 2, "reversal": 1, "risk": 1, "flow_position": 1, "extras": 1}   # components per named group (total 6)


# ------------------------------------------------------------------------------------------------ the wide panel
def wide_features(W) -> tuple[np.ndarray, list, dict]:
    g, idx = W.g, W.panel.adj_index
    r = pd.DataFrame(g.r)
    feats, grp = {}, {}

    def add(name, arr, group):
        feats[name] = arr
        grp[name] = group

    for k in (21, 42, 63, 126):
        add(f"ret{k}", idx / lag(idx, k) - 1, "momentum")
    for k in (21, 42, 63, 120):
        add(f"skip5_ret{k}", lag(idx, 5) / lag(idx, k + 5) - 1, "momentum")
    v = {k: r.rolling(k).std().to_numpy() for k in (10, 20, 60, 120)}
    add("ret63_over_vol60", (idx / lag(idx, 63) - 1) / v[60], "momentum")
    add("ret126_over_vol120", (idx / lag(idx, 126) - 1) / v[120], "momentum")
    add("ret5", idx / lag(idx, 5) - 1, "reversal")
    add("ret10", idx / lag(idx, 10) - 1, "reversal")
    for k in (10, 20, 60, 120):
        add(f"vol{k}", v[k], "risk")
    add("downvol60", r.clip(upper=0).rolling(60).std().to_numpy(), "risk")
    add("maxabs20", r.abs().rolling(20).max().to_numpy(), "risk")
    add("skew60", r.rolling(60).skew().to_numpy(), "risk")
    add("volratio20_120", v[20] / v[120], "risk")
    add("volratio60_120", v[60] / v[120], "risk")
    on, idr = pd.DataFrame(g.r_on), pd.DataFrame(g.r_id)
    for k in (20, 60):
        add(f"overnight{k}", on.rolling(k).mean().to_numpy(), "flow_position")
        add(f"intraday{k}", idr.rolling(k).mean().to_numpy(), "flow_position")
    ix = pd.DataFrame(idx)
    add("dist_high60", idx / ix.rolling(60).max().to_numpy() - 1, "flow_position")
    add("dist_low60", idx / ix.rolling(60).min().to_numpy() - 1, "flow_position")
    add("size", np.log(g.cap_bn), "flow_position")
    add("size_chg20", np.log(g.cap_bn) - lag(np.log(g.cap_bn), 20), "flow_position")
    cols, names, groups = [], [], {}
    ok = W.M
    for nm, a in feats.items():
        a = np.where(np.isfinite(a), a, np.nan)
        z = cs_z(a[W.dec], ok)[W.d_idx, W.i_idx]
        cols.append(np.nan_to_num(z))
        names.append(nm)
        groups[nm] = grp[nm]
    for j in range(7):
        noise = np.random.default_rng([SEED, 100 + j]).standard_normal(g.r.shape)
        cols.append(cs_z(noise[W.dec], ok)[W.d_idx, W.i_idx])
        names.append(f"extra_{j + 1}")
        groups[f"extra_{j + 1}"] = "extras"
    # the "extras" group also carries the two size-free nuisance columns a reviewer would not know are redundant: none added on purpose
    return np.column_stack(cols).astype(np.float64), names, groups


# ------------------------------------------------------------------------------------------------ representations
class Raw:
    name, comps = "raw", None

    def fit(self, X, rng):
        return self

    def transform(self, X):
        return X


class PCAr:
    name = "pca"

    def fit(self, X, rng):
        from sklearn.decomposition import PCA
        self.m = PCA(K, random_state=SEED).fit(X)
        return self

    def transform(self, X):
        return self.m.transform(X)


class GroupPCA:
    name = "group_pca"

    def __init__(self, cols_by_group):
        self.cbg = cols_by_group

    def fit(self, X, rng):
        from sklearn.decomposition import PCA
        self.ms = {g: PCA(n, random_state=SEED).fit(X[:, self.cbg[g]]) for g, n in GROUPS.items()}
        return self

    def transform(self, X):
        return np.column_stack([self.ms[g].transform(X[:, self.cbg[g]]) for g in GROUPS])


class KPCA:
    name = "kernel_pca"

    def fit(self, X, rng):
        from sklearn.decomposition import KernelPCA
        sub = X[rng.choice(len(X), min(N_KPCA, len(X)), replace=False)]
        self.m = KernelPCA(K, kernel="rbf", gamma=1.0 / X.shape[1], random_state=SEED).fit(sub)
        return self

    def transform(self, X):
        return np.vstack([self.m.transform(X[i:i + 15_000]) for i in range(0, len(X), 15_000)])


class AE:
    name = "autoencoder"

    def __init__(self, seed=SEED, epochs=20):
        self.seed, self.epochs = seed, epochs

    def fit(self, X, rng):
        torch = torch_setup(self.seed)
        nn = torch.nn
        d = X.shape[1]
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, K))
        dec = nn.Sequential(nn.Linear(K, 32), nn.Tanh(), nn.Linear(32, d))
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(dec.parameters()), lr=1e-3)
        Xt = torch.tensor(X, dtype=torch.float32)
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=gen)
            for i in range(0, len(Xt), 512):
                b = Xt[perm[i:i + 512]]
                loss = ((dec(self.enc(b)) - b) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.torch = torch
        return self

    def transform(self, X):
        with self.torch.no_grad():
            return self.enc(self.torch.tensor(X, dtype=self.torch.float32)).numpy().astype(np.float64)


def deep_fit_predict(Xtr, ytr, Xte_list, seed=SEED, epochs=10):
    """End-to-end MLP 36-32-16-1 on the label (the 'deep model'); returns predictions for each array in Xte_list."""
    torch = torch_setup(seed)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32).reshape(-1, 1)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 512):
            sel = perm[i:i + 512]
            loss = ((net(Xt[sel]) - yt[sel]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return [net(torch.tensor(x, dtype=torch.float32)).numpy().ravel().astype(np.float64) for x in Xte_list]


def ridge_head(Ztr, ytr, alpha=100.0):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha).fit(Ztr, ytr)


# ------------------------------------------------------------------------------------------------ main experiment
def main():
    W, panel = load_world()
    X, names, groups = wide_features(W)
    d = X.shape[1]
    cbg = {g: [i for i, n in enumerate(names) if groups[n] == g] for g in GROUPS}
    y = W.label(f"dm{H}")
    rt = W.rt
    refits = list(range(OOS0, W.T, 252))
    variants = ["raw36_ridge", "pca6_ridge", "group_pca6_ridge", "kernel_pca6_ridge", "autoencoder6_ridge", "deep_mlp_end_to_end"]
    pred = {v: np.full(W.n_rows, np.nan) for v in variants + ["autoencoder6_seed4"]}
    ins_ic = {v: [] for v in variants}
    last_models = {}
    for j, r in enumerate(refits):
        r_next = refits[j + 1] if j + 1 < len(refits) else W.T
        tr = (rt + H + 5 <= r) & np.isfinite(y)
        te = (rt >= r) & (rt < r_next)
        if tr.sum() < 3000 or not te.any():
            continue
        rng = np.random.default_rng([SEED, r])
        itr = np.flatnonzero(tr)
        i_rep = rng.choice(itr, min(N_REP, len(itr)), replace=False)
        i_head = rng.choice(itr, min(N_HEAD, len(itr)), replace=False)
        Xrep, Xh, yh, Xte = X[i_rep], X[i_head], y[i_head], X[te]
        for v, rep in (("raw36_ridge", Raw()), ("pca6_ridge", PCAr()), ("group_pca6_ridge", GroupPCA(cbg)), ("kernel_pca6_ridge", KPCA()),
                       ("autoencoder6_ridge", AE(SEED))):
            rep.fit(Xrep, np.random.default_rng([SEED, r, 1]))
            Zh, Zte = rep.transform(Xh), rep.transform(Xte)
            m = ridge_head(Zh, yh)
            pred[v][te] = m.predict(Zte)
            tmp = np.full(W.n_rows, np.nan)
            tmp[i_head] = m.predict(Zh)
            sel = np.zeros(W.n_rows, bool)
            sel[i_head] = True
            ins_ic[v].append(float(np.nanmean(W.ic(tmp, y, sel))))
            if j == len(refits) - 1:
                last_models[v] = (rep, m)
        ph, pte = deep_fit_predict(Xh, yh, [Xh, Xte])
        pred["deep_mlp_end_to_end"][te] = pte
        tmp = np.full(W.n_rows, np.nan)
        tmp[i_head] = ph
        sel = np.zeros(W.n_rows, bool)
        sel[i_head] = True
        ins_ic["deep_mlp_end_to_end"].append(float(np.nanmean(W.ic(tmp, y, sel))))
        ae2 = AE(seed=4).fit(Xrep, None)
        pred["autoencoder6_seed4"][te] = ridge_head(ae2.transform(Xh), yh).predict(ae2.transform(Xte))
        print(f"refit {r}: done", flush=True)

    oos = rt >= OOS0
    reg = fresh_registry("rep_trials")
    cfg = cfg_for(cost_mult=1.0, start=OOS0, cost_sweep=(2.0,))
    book = BandBook(frac_in=0.10, frac_out=0.20, every=4)
    T, N = W.T, W.N

    def book_run(label, score_row, family):
        sc = W.to_scores(score_row, rows=oos & np.isfinite(score_row))
        return run(label, family, sc, book, panel, reg, cfg)

    params = {"raw36_ridge": 37, "pca6_ridge": 36 * 6 + 7, "group_pca6_ridge": 36 * 6 + 7, "kernel_pca6_ridge": N_KPCA * 6 + 7,
              "autoencoder6_ridge": (36 * 32 + 32) + (32 * 6 + 6) + 7, "deep_mlp_end_to_end": (36 * 32 + 32) + (32 * 16 + 16) + 17}
    # compute proxy: multiply-adds per refit, in millions (fit + transform of head rows + test rows); deterministic, not seconds
    rows_head, rows_rep = N_HEAD, N_REP
    macs = {"raw36_ridge": rows_head * 36 * 36 / 1e6, "pca6_ridge": (rows_rep * 36 * 36 + rows_head * 36 * 6) / 1e6,
            "group_pca6_ridge": (rows_rep * 36 * 36 / 2 + rows_head * 36 * 6) / 1e6,
            "kernel_pca6_ridge": (N_KPCA ** 2 * 36 + N_KPCA ** 3 + (rows_head + 30_000) * N_KPCA * (36 + 6)) / 1e6,
            "autoencoder6_ridge": 20 * rows_rep * 3 * (2 * (36 * 32 + 32 * 6)) / 1e6,
            "deep_mlp_end_to_end": 10 * rows_head * 3 * (36 * 32 + 32 * 16 + 16) / 1e6}
    rows, blocks = [], []
    named = np.column_stack([X[:, names.index(n)] for n in ("ret126", "ret5", "vol60", "size")])
    ts_by = {}
    for v in variants:
        ts = book_run(v, pred[v], "representation_ladder")
        ts_by[v] = ts
        ic_oos = W.ic(pred[v], y, oos & np.isfinite(pred[v]))
        v_ic = ic_oos[np.isfinite(ic_oos)]
        gr = W.grade(pred[v], oos & np.isfinite(pred[v]), y_ref=y, h=H)
        m_ok = oos & np.isfinite(pred[v])
        beta = np.linalg.lstsq(np.column_stack([named[m_ok], np.ones(m_ok.sum())]), pred[v][m_ok], rcond=None)[0]
        resid = pred[v][m_ok] - np.column_stack([named[m_ok], np.ones(m_ok.sum())]) @ beta
        r2 = 1 - resid.var() / pred[v][m_ok].var()
        rows.append({"rung": v, "in_sample_ic": round(float(np.mean(ins_ic[v])), 4), "oos_ic": round(float(v_ic.mean()), 4),
                     "oos_ic_t": round(float(v_ic.mean() / v_ic.std(ddof=1) * math.sqrt(len(v_ic))), 2), "oos_weeks": int(len(v_ic)),
                     "net_sharpe_1x": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe.get("2x"), "turnover_x": round(float(ts.turnover_x), 2),
                     "trial": ts.n_trials, "truth_alignment_21d": gr["align_truth21"], "r2_named_4_features": round(float(r2), 3),
                     "parameters": params[v], "compute_Mmacs_per_refit": round(macs[v], 1)})
        for j, r in enumerate(refits):
            r_next = refits[j + 1] if j + 1 < len(refits) else W.T
            blk = (W.dec >= r) & (W.dec < r_next)
            vals = ic_oos[blk]
            if np.isfinite(vals).any():
                blocks.append({"rung": v, "block": f"Y{(r - 252) // 252 + 1:02d}", "oos_ic": round(float(np.nanmean(vals)), 4)})
    # the reference: the momentum rule itself, nothing fitted
    ts_rule = book_run("momentum_rule_nothing_fitted", W.col["mom"], "reference")
    ic_rule_full = W.ic(W.col["mom"], y, oos)
    for j, r in enumerate(refits):
        r_next = refits[j + 1] if j + 1 < len(refits) else W.T
        vals = ic_rule_full[(W.dec >= r) & (W.dec < r_next)]
        if np.isfinite(vals).any():
            blocks.append({"rung": "momentum_rule_nothing_fitted", "block": f"Y{(r - 252) // 252 + 1:02d}", "oos_ic": round(float(np.nanmean(vals)), 4)})
    ic_rule = ic_rule_full[np.isfinite(ic_rule_full)]
    rows.append({"rung": "momentum_rule_nothing_fitted", "in_sample_ic": None, "oos_ic": round(float(ic_rule.mean()), 4),
                 "oos_ic_t": round(float(ic_rule.mean() / ic_rule.std(ddof=1) * math.sqrt(len(ic_rule))), 2), "oos_weeks": int(len(ic_rule)),
                 "net_sharpe_1x": ts_rule.net["sharpe"], "net_sharpe_2x": ts_rule.cost_net_sharpe.get("2x"), "turnover_x": round(float(ts_rule.turnover_x), 2),
                 "trial": ts_rule.n_trials, "truth_alignment_21d": W.grade(W.col["mom"], oos, h=H)["align_truth21"], "r2_named_4_features": None,
                 "parameters": 0, "compute_Mmacs_per_refit": 0.0})
    # AE seed agreement: same recipe, seed 3 vs seed 4, rank correlation of the OOS scores by date
    both = oos & np.isfinite(pred["autoencoder6_ridge"]) & np.isfinite(pred["autoencoder6_seed4"])
    agree = rank_ic_by_date(W.to_dense(pred["autoencoder6_ridge"], both), W.to_dense(pred["autoencoder6_seed4"], both))
    agree = float(np.nanmean(agree))
    ts4 = book_run("autoencoder6_seed4", pred["autoencoder6_seed4"], "representation_ladder")
    ic4 = W.ic(pred["autoencoder6_seed4"], y, oos & np.isfinite(pred["autoencoder6_seed4"]))
    ic4 = ic4[np.isfinite(ic4)]
    df = pd.DataFrame(rows)
    save_csv("rep_ladder", df)
    bl = pd.DataFrame(blocks)
    save_csv("rep_blocks", bl)

    # ---- the rung gate
    order = ["raw36_ridge", "pca6_ridge", "group_pca6_ridge", "kernel_pca6_ridge", "autoencoder6_ridge", "deep_mlp_end_to_end"]
    gate = []
    piv = bl.pivot(index="block", columns="rung", values="oos_ic")
    byname = df.set_index("rung")
    for k in range(len(order)):
        a_ = order[k]
        lower = ["momentum_rule_nothing_fitted"] + order[:k]
        best = max(lower, key=lambda n: byname.loc[n, "net_sharpe_1x"])          # the best rung below, by net Sharpe at 1x (the rule included)
        wins = int((piv[a_] > piv[best]).sum())
        dS = round(float(byname.loc[a_, "net_sharpe_1x"] - byname.loc[best, "net_sharpe_1x"]), 2)
        gate.append({"rung": a_, "versus_best_below": best, "blocks_won": wins, "blocks": int(len(piv)), "net_sharpe_gain_1x": dS,
                     "passes_gate": bool(wins >= 7 and dS >= 0.15)})
    save_csv("rep_gate", pd.DataFrame(gate))

    # ---- interpretability review on the last refit (the model that would be live today)
    interp = []
    last = [m for m in refits][-1]
    sel_te = (rt >= last)
    ans_m, ans_r = W.truth_mom, W.truth_rev
    for v in ("pca6_ridge", "group_pca6_ridge", "kernel_pca6_ridge", "autoencoder6_ridge"):
        rep, m = last_models[v]
        Z = rep.transform(X[sel_te][:20000])
        cm, cr = spearman_cols(Z, ans_m[sel_te][:20000]), spearman_cols(Z, ans_r[sel_te][:20000])
        for c in range(Z.shape[1]):
            cn = spearman_cols(X[sel_te][:20000], Z[:, c])
            top = int(np.argmax(np.abs(cn)))
            interp.append({"rung": v, "component": c + 1, "head_weight": round(float(m.coef_[c]), 5), "strongest_named_feature": names[top],
                           "abs_corr_with_it": round(float(abs(cn[top])), 2), "corr_with_planted_momentum": round(float(cm[c]), 2),
                           "corr_with_planted_reversal": round(float(cr[c]), 2)})
    save_csv("rep_interpret", pd.DataFrame(interp))

    synth = synthetic_extension()
    save_csv("rep_synth", synth)
    summary = {"label": "Ground-Truth Market seed 3, SIMULATED; rep_synth.csv is a SIMULATED EXTENSION (an interaction panel), not the market",
               "decision_rows": int(W.n_rows), "features": d, "components": K, "refits": len(refits),
               "oos_weeks": int(df.set_index('rung').loc['raw36_ridge', 'oos_weeks']),
               "ae_seed_agreement_rank_corr": round(agree, 3), "ae_seed4_oos_ic": round(float(ic4.mean()), 4), "ae_seed4_net_sharpe_1x": ts4.net["sharpe"],
               "trials_registered": reg.n, "registry_anchor": list(reg.anchor()), "registry_verify": reg.verify(expected_n=reg.n)[1],
               "versions": torch_versions(), "fixed_clock": "2026-11-04T00:00:00Z",
               "in_sample_to_out_of_sample_ic": {r["rung"]: [r["in_sample_ic"], r["oos_ic"]] for r in rows}}
    save_json("rep_summary", summary)
    print(df.to_string(index=False))
    print(pd.DataFrame(gate).to_string(index=False))
    print(pd.DataFrame(interp).to_string(index=False))
    print(synth.to_string(index=False))
    print(json_short(summary))


def json_short(s):
    return {k: s[k] for k in ("ae_seed_agreement_rank_corr", "ae_seed4_oos_ic", "ae_seed4_net_sharpe_1x", "trials_registered", "registry_anchor")}


# ------------------------------------------------------------------------------------------------ SIMULATED extension
def synthetic_extension() -> pd.DataFrame:
    """A seeded factor panel: 40 columns = 4 latent factors x loadings + noise. y = 0.3 f1 + 0.5 f2*f3 + noise  (interaction)  or  0.3 f1 + 0.5 f2 + noise (linear control).
    Out-of-sample Spearman IC on 50,000 fresh rows, averaged over 3 data seeds, as a function of training rows."""
    from scipy.stats import spearmanr
    out = []
    n_test = 50_000
    for kind in ("interaction", "linear_control"):
        for n_train in (2_000, 10_000, 50_000, 200_000):
            acc = {m: [] for m in ("ridge_raw40", "pca6_ridge", "kernel_pca6_ridge", "autoencoder6_ridge", "deep_mlp_end_to_end")}
            for ds in range(3):
                rng = np.random.default_rng([SEED, 900, ds])
                L = rng.standard_normal((40, 4)) / 2

                def make(n, rng=rng, L=L):
                    F = rng.standard_normal((n, 4))
                    Xs = F @ L.T + rng.standard_normal((n, 40))
                    ys = 0.3 * F[:, 0] + (0.5 * F[:, 1] * F[:, 2] if kind == "interaction" else 0.5 * F[:, 1]) + 1.0 * rng.standard_normal(n)
                    return Xs, ys

                Xa, ya = make(n_train)
                Xb, yb = make(n_test)
                rr = np.random.default_rng([SEED, ds])
                acc["ridge_raw40"].append(spearmanr(ridge_head(Xa, ya).predict(Xb), yb)[0])
                p = PCAr6().fit(Xa)
                acc["pca6_ridge"].append(spearmanr(ridge_head(p.transform(Xa), ya).predict(p.transform(Xb)), yb)[0])
                kp = KPCA().fit(Xa, rr)
                sub = min(n_train, 20_000)
                acc["kernel_pca6_ridge"].append(spearmanr(ridge_head(kp.transform(Xa[:sub]), ya[:sub]).predict(kp.transform(Xb[:20_000])), yb[:20_000])[0])
                ae = AE(seed=SEED, epochs=10).fit(Xa[:min(n_train, 30_000)], None)
                acc["autoencoder6_ridge"].append(spearmanr(ridge_head(ae.transform(Xa), ya).predict(ae.transform(Xb)), yb)[0])
                acc["deep_mlp_end_to_end"].append(spearmanr(deep_fit_predict(Xa, ya, [Xb], epochs=10 if n_train >= 50_000 else 30)[0], yb)[0])
            for m, v in acc.items():
                out.append({"panel": kind, "train_rows": n_train, "method": m, "oos_ic": round(float(np.mean(v)), 3)})
        print("synthetic", kind, "done", flush=True)
    return pd.DataFrame(out)


class PCAr6(PCAr):
    def fit(self, X, rng=None):
        return super().fit(X, rng)


if __name__ == "__main__":
    main()
