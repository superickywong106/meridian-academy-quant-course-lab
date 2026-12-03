"""A6.2 experiment: sequence models without leakage. A GRU, a tree and a ridge read the same 60-day return window; five ways to split and scale.

Run (Python 3.12; torch installs with uv in about a minute; this takes about 15-25 minutes on a laptop CPU; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy \
        --with torch --with lightgbm python course_lab/experiments/a6_2_sequences.py
Writes to course_lab/outputs/L3/a6/ :
  seq_schemes.csv      one row per (scheme, model): out-of-sample rank IC (+ t), net Sharpe at 1x and 2x costs, turnover, trial number
  seq_audit.csv        the window audit per scheme: share of test rows with at least one training row whose information interval touches the test
                       row's label period, and the mean number of such rows
  seq_truncation.json  the whole-pipeline truncation test on the per-stock scaler (the only thing that catches it; the IC cannot)
  seq_trials.jsonl     the registry: one row per book evaluated (the Trial Counter). Fixed clock.
  seq_summary.json     headline numbers and versions

THE DESIGN (fixed before the first run)
  sample    one row per (stock, decision day), every 5th trading day, point-in-time universe, from the same World as I5 (306,905 rows with a 5-day label).
            Here: label dm21 (21-day return from the next open, demeaned by date); rows from day 756 (Y03) with a finished label are the scored set.
  window    the stock's last 60 daily close-to-close returns up to and including the decision close, divided by that window's own standard deviation.
            That is causal: it uses only the window. Missing days (before listing, after delisting) are zero.
  models    ridge on the 60 numbers; LightGBM on the 60 numbers (house parameters of I5); a GRU (1 -> 16 hidden -> 1, torch CPU, 5 epochs on a seeded
            30,000-row subsample); and the TREE BASELINE: LightGBM on the four named features (mom, rev, vol, size), which a sequence model must beat after costs.
  schemes   A  walk-forward, annual refits from day 756, a training row's 21-day label (+5 days) must be finished before the refit day   (the honest scheme)
            B  5-fold, rows SHUFFLED across folds                                  (planted bug: the window-overlap leak)
            C  5 contiguous blocks, training on both sides, NO purge, NO embargo   (planted bug: boundary overlap)
            D  5 contiguous blocks with purge on the information window [t-59, t+22] and a 21-day embargo   (evalkit.purged_kfold)
            E  scheme A, but each window is standardised with the stock's FULL-HISTORY mean and standard deviation   (planted bug: the scaler fit on everything)
  book      BandBook(enter 10%, keep until 20%), a rebalance every 4th decision day (about monthly), next open, half-spread costs at 1x, from day 756
  audit     for each test row, count training rows of the SAME stock with t_train in [t_test - 21, t_test + 81]: those rows' windows or labels touch the
            test row's label period. The rule: this count must be zero. (A row's information interval is [t-59, t+22]; the test label period is [t+1, t+22].)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from a6_common import (BandBook, OOS0, cfg_for, evalkit, fresh_registry, load_world, run, save_csv, save_json, torch_setup, torch_versions)
from i5_common import LGB_BASE

H, WIN, SEED = 21, 60, 3
N_TR_GRU, N_TR_TREE = 30_000, 60_000


# ------------------------------------------------------------------------------------------------ windows and scalers
def window_matrix(W, scaler: str = "window", rows=None, returns=None) -> np.ndarray:
    """rows x 60 float32. scaler='window': divide by the window's own std (causal). scaler='full_history': (r - stock mean) / stock std over ALL
    days of `returns` (the bug). `returns` defaults to the market's own T x N matrix; the truncation test passes a copy with the future deleted."""
    g = W.g
    r_all = g.r if returns is None else returns
    sel = np.arange(W.n_rows) if rows is None else rows
    R = np.nan_to_num(r_all).astype(np.float32)
    ix = W.rt[sel][:, None] + np.arange(-WIN + 1, 1)[None, :]
    Wn = R[ix, W.i_idx[sel][:, None]]
    if scaler == "window":
        return Wn / (Wn.std(axis=1, keepdims=True) + 1e-6)
    mu = np.nan_to_num(np.nanmean(r_all, axis=0)).astype(np.float32)
    sd = (np.nan_to_num(np.nanstd(r_all, axis=0)) + 1e-6).astype(np.float32)
    return (Wn - mu[W.i_idx[sel]][:, None]) / sd[W.i_idx[sel]][:, None]


def scaler_truncation_test(W, scaler: str, day: int = 1500, n_check: int = 400) -> dict:
    """Whole-pipeline truncation test: rebuild the features of rows on or before `day` after deleting every return after `day` (and refitting the scaler
    on what is left). Any cell that changes was computed from the future."""
    rows = np.flatnonzero(W.rt <= day)[::50][:n_check]
    full = window_matrix(W, scaler, rows)
    future_gone = np.where(np.arange(W.g.r.shape[0])[:, None] <= day, W.g.r, np.nan)
    cut = window_matrix(W, scaler, rows, returns=future_gone)
    diff = np.abs(full - cut)
    return {"scaler": scaler, "rows_checked": int(len(rows)), "cells_changed": int((diff > 1e-4).sum()), "cells": int(diff.size),
            "max_abs_change": round(float(diff.max()), 3)}


# ------------------------------------------------------------------------------------------------ models
def gru_fit_predict(Xtr, ytr, Xte_list, seed=SEED, epochs=5):
    torch = torch_setup(seed)
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, 16, batch_first=True)
            self.out = nn.Linear(16, 1)

        def forward(self, x):
            _, h = self.gru(x.unsqueeze(-1))
            return self.out(h[-1]).squeeze(-1)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr * 10, dtype=torch.float32)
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
        return [np.concatenate([net(torch.tensor(x[i:i + 20_000], dtype=torch.float32)).numpy() for i in range(0, len(x), 20_000)]).astype(np.float64)
                for x in Xte_list]


def tree_fit_predict(Xtr, ytr, Xte_list):
    import lightgbm as lgb
    m = lgb.train(dict(LGB_BASE), lgb.Dataset(Xtr, ytr), num_boost_round=150)
    return [m.predict(x) for x in Xte_list]


def ridge_fit_predict(Xtr, ytr, Xte_list):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=1000.0).fit(Xtr, ytr)
    return [m.predict(x) for x in Xte_list]


FITTERS = {"ridge_window": (ridge_fit_predict, "win", N_TR_TREE), "lightgbm_window": (tree_fit_predict, "win", N_TR_TREE),
           "gru_window": (gru_fit_predict, "win", N_TR_GRU), "lightgbm_4_named_features": (tree_fit_predict, "named", N_TR_TREE)}


def fit_on(model, Xwin, Xnamed, y, tr_idx, te_idx, seed_key):
    fn, kind, cap = FITTERS[model]
    X = Xwin if kind == "win" else Xnamed
    rng = np.random.default_rng([SEED, seed_key])
    sub = rng.choice(tr_idx, min(cap, len(tr_idx)), replace=False)
    return fn(X[sub], y[sub], [X[te_idx]])[0]


# ------------------------------------------------------------------------------------------------ the audit
def window_audit(rt, stock, train_idx, test_idx, max_test: int = 3000, seed: int = 0) -> dict:
    """For a sample of test rows, count training rows of the SAME stock with t_train in [t_test - 21, t_test + 81]."""
    rng = np.random.default_rng([SEED, seed])
    te = rng.choice(test_idx, min(max_test, len(test_idx)), replace=False)
    order = np.argsort(stock[train_idx], kind="stable")
    ts, tt = stock[train_idx][order], rt[train_idx][order]
    cnt = np.zeros(len(te))
    for k, j in enumerate(te):
        lo, hi = np.searchsorted(ts, stock[j], "left"), np.searchsorted(ts, stock[j], "right")
        seg = tt[lo:hi]
        cnt[k] = ((seg >= rt[j] - 21) & (seg <= rt[j] + 81)).sum()
    return {"test_rows_sampled": int(len(te)), "share_with_overlap": round(float((cnt > 0).mean()), 3), "mean_overlapping_train_rows": round(float(cnt.mean()), 2)}


# ------------------------------------------------------------------------------------------------ main
def main():
    W, panel = load_world()
    y = W.label(f"dm{H}")
    rt, st = W.rt, W.i_idx
    Xwin = window_matrix(W, "window")
    Xbug = window_matrix(W, "full_history")
    Xnamed = np.column_stack([W.col[c] for c in ("mom", "rev", "vol", "size")]).astype(np.float64)
    scored = (rt >= OOS0) & np.isfinite(y)
    pos = np.flatnonzero(scored)                                   # sorted by decision day because W's rows are
    refits = list(range(OOS0, W.T, 252))
    models = list(FITTERS)
    preds = {(s, m): np.full(W.n_rows, np.nan) for s in "ABCDE" for m in models}
    audits = []

    # A and E: walk-forward
    for scheme, XW in (("A", Xwin), ("E", Xbug)):
        for j, r in enumerate(refits):
            r_next = refits[j + 1] if j + 1 < len(refits) else W.T
            tr = np.flatnonzero((rt + H + 5 <= r) & np.isfinite(y))
            te = np.flatnonzero((rt >= r) & (rt < r_next) & np.isfinite(y))
            if len(te) == 0:
                continue
            for m in models:
                if scheme == "E" and m == "lightgbm_4_named_features":
                    continue
                preds[(scheme, m)][te] = fit_on(m, XW, Xnamed, y, tr, te, r)
            if scheme == "A" and j == len(refits) // 2:
                audits.append({"scheme": "A", **window_audit(rt, st, tr, te)})
        print("scheme", scheme, "done", flush=True)

    # B, C, D: 5-fold on the scored rows
    t0, t1 = rt[pos] - (WIN - 1), rt[pos] + H + 1
    folds = {"B": list(evalkit.naive_kfold(len(pos), 5, shuffle=True, seed=SEED)), "C": list(evalkit.naive_kfold(len(pos), 5, shuffle=False)),
             "D": list(evalkit.purged_kfold(t0, t1, 5, embargo=21))}
    for scheme, fl in folds.items():
        for k, sp in enumerate(fl):
            tr, te = pos[sp.train], pos[sp.test]
            for m in models:
                preds[(scheme, m)][te] = fit_on(m, Xwin, Xnamed, y, tr, te, 1000 + k)
            if k == 2:
                audits.append({"scheme": scheme, **window_audit(rt, st, tr, te), "purged": int(sp.purged), "embargoed": int(sp.embargoed)})
        print("scheme", scheme, "done", flush=True)

    reg = fresh_registry("seq_trials")
    cfg = cfg_for(cost_mult=1.0, start=OOS0, cost_sweep=(2.0,))
    book = BandBook(frac_in=0.10, frac_out=0.20, every=4)
    rows = []
    for (scheme, m), p in preds.items():
        ok = scored & np.isfinite(p)
        if not ok.any():
            continue
        ic = W.ic(p, y, ok)
        ic = ic[np.isfinite(ic)]
        ts = run(f"{scheme}:{m}", "sequence_models", W.to_scores(p, rows=ok), book, panel, reg, cfg)
        rows.append({"scheme": scheme, "model": m, "oos_ic": round(float(ic.mean()), 4), "oos_ic_t": round(float(ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic))), 1),
                     "weeks": int(len(ic)), "net_sharpe_1x": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe.get("2x"),
                     "turnover_x": round(float(ts.turnover_x), 1), "trial": ts.n_trials})
    df = pd.DataFrame(rows)
    save_csv("seq_schemes", df)
    save_csv("seq_audit", pd.DataFrame(audits))
    trunc = [scaler_truncation_test(W, "window"), scaler_truncation_test(W, "full_history")]
    save_json("seq_truncation", trunc)
    ref = df[(df.scheme == "A")].set_index("model")
    summary = {"label": "Ground-Truth Market seed 3, SIMULATED", "scored_rows": int(scored.sum()), "window_days": WIN, "label_days": H,
               "trials_registered": reg.n, "registry_anchor": list(reg.anchor()), "registry_verify": reg.verify(expected_n=reg.n)[1],
               "versions": torch_versions(), "fixed_clock": "2026-11-04T00:00:00Z",
               "honest_net_sharpe_1x": {m: float(ref.loc[m, "net_sharpe_1x"]) for m in ref.index}}
    save_json("seq_summary", summary)
    print(df.to_string(index=False))
    print(pd.DataFrame(audits).to_string(index=False))
    print(trunc)


if __name__ == "__main__":
    main()
