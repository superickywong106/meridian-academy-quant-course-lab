"""A3.2 - Signal combining under uncertainty: equal weights, IC weights, shrunk IC weights, and weights that chase trailing Sharpe.

Run (numpy + pandas; about 1 minute, deterministic):
    python3 course_lab/experiments/a3_2_combine.py

Six cross-sectional signals, each z-scored over the point-in-time universe and oriented so a positive score should earn a positive return:
  mom       return from t-125 to t-5 (planted, slow, real)
  rev       minus the 5-day return (planted, fast, real, but costly to trade)
  hi52      price relative to its 252-day high (a natural feature an assistant adds; it leans on momentum)
  lowvol    minus the 60-day volatility (natural feature, no planted edge)
  small     minus log market cap (natural feature, no planted edge)
  noise     persistent random score (AR(1) phi 0.98, seed 21; SIMULATED, no edge by construction)
Combined score = sum_k a_k(t) z_k(t); portfolio = decile long-short, rebalanced every 5 days, exit buffer 1.0, gross 2.0 (desk BufferedDecile), next-open, net of 1x costs.
Weight schemes (pre-registered, N = 6 + 5 shrink values):
  equal            a_k = 1/K
  ic               a_k proportional to max(trailing mean rank IC, 0); the IC window is 252 days of IC that are already COMPLETE (a 5-day forward return is known 5 days late)
  shrunk_ic        0.5 equal + 0.5 ic
  sharpe_chase     a_k proportional to max(trailing 126-day Sharpe of signal k's own gross decile long-short book, 0)
  ic_smooth        shrunk_ic with each weight smoothed by an exponential average (half-life 21 days) - the turnover penalty
  mom_only         the single real slow signal
The shrink factor lambda in {0, .25, .5, .75, 1} (a_k = (1-lambda) equal + lambda ic) is then chosen inside purged CPCV (evalkit.CPCV, 6 groups, 2 test groups, embargo 10 days)
and compared with the fixed default lambda = 0.5.
Outputs (course_lab/outputs/L3/a3/)
  comb_ic.csv            per-signal mean daily rank IC (5-day forward return), IC-IR, correlation with the momentum score
  comb_schemes.csv       net Sharpe at 1x and 2x costs, turnover, cost drag, max drawdown, average weight on the planted signals vs the 4 others
  comb_weights_monthly.csv   the weights each scheme gives each signal, month by month
  comb_shrink_cpcv.csv   lambda grid: full-sample net Sharpe and the CPCV-split Sharpe distribution; selected lambda per split
  comb_summary.json      headline numbers; trials_a3_2.jsonl the registry (fixed clock)
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402

import gtm  # noqa: E402
from evalkit import CPCV  # noqa: E402

EVERY, BUF, SEED_NOISE = 5, 1.0, 21
FWD = 5


def zscore(sc, uni):
    s = np.where(uni & np.isfinite(sc), sc, np.nan)
    with np.errstate(all="ignore"):
        m, sd = np.nanmean(s, axis=1, keepdims=True), np.nanstd(s, axis=1, keepdims=True)
    z = (s - m) / np.where(sd > 0, sd, np.nan)
    return np.where(np.isfinite(z), z, 0.0)


def daily_ic(z, fwd, uni):
    T = z.shape[0]
    ic = np.full(T, np.nan)
    for t in range(T - FWD):
        ok = uni[t] & np.isfinite(fwd[t]) & (z[t] != 0)
        if ok.sum() < 50:
            continue
        a = pd.Series(z[t][ok]).rank().to_numpy()
        b = pd.Series(fwd[t][ok]).rank().to_numpy()
        ic[t] = np.corrcoef(a, b)[0, 1]
    return ic


def trailing_mean(x, window, lag):
    """Mean of x over [t-lag-window+1, t-lag], using only finite entries (value known at the close of t)."""
    s = pd.Series(x).shift(lag).rolling(window, min_periods=window // 2).mean()
    return s.to_numpy()


def main() -> None:
    w = C.world()
    g, panel = w.g, w.panel
    T, N = g.r.shape
    reg = C.fresh_registry("a3_2")
    uni = panel.pit & (g.age >= 260)
    px = panel.adj_index
    r = np.nan_to_num(g.r)
    cs = np.cumsum(r, axis=0)
    fwd = np.full((T, N), np.nan)
    fwd[:-FWD] = cs[FWD:] - cs[:-FWD]
    fwd[~uni] = np.nan
    ret5 = np.full((T, N), np.nan)
    ret5[FWD:] = px[FWD:] / px[:-FWD] - 1
    hi = pd.DataFrame(px).rolling(252, min_periods=252).max().to_numpy()
    vol60 = pd.DataFrame(np.where(np.isfinite(g.r), g.r, np.nan)).rolling(60, min_periods=60).std().to_numpy()
    rng = np.random.default_rng(SEED_NOISE)
    nz = np.zeros((T, N))
    x = rng.standard_normal(N)
    for t in range(T):
        x = 0.98 * x + np.sqrt(1 - 0.98 ** 2) * rng.standard_normal(N)
        nz[t] = x
    raw = {"mom": C.Momentum(120, 5).compute(panel), "rev": -ret5, "hi52": px / hi, "lowvol": -vol60, "small": -np.log(np.where(g.cap_bn > 0, g.cap_bn, np.nan)), "noise": nz}
    names = list(raw)
    Z = {k: zscore(v, uni) for k, v in raw.items()}
    IC = {k: daily_ic(Z[k], fwd, uni) for k in names}
    ic_rows = []
    for k in names:
        v = IC[k][START:T - FWD]
        v = v[np.isfinite(v)]
        ic_rows.append({"signal": k, "mean_ic_5d": v.mean(), "ic_ir_daily": v.mean() / v.std(ddof=1), "se_of_mean": v.std(ddof=1) / np.sqrt(len(v)), "t_stat_naive": v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))})
    cm = [{"signal": k, "avg_cross_corr_with_mom": float(np.nanmean([np.corrcoef(Z[k][t][uni[t]], Z["mom"][t][uni[t]])[0, 1] for t in range(START, T, 63) if uni[t].sum() > 50]))} for k in names]
    icdf = pd.DataFrame(ic_rows).merge(pd.DataFrame(cm), on="signal")
    C.save_csv("comb_ic", icdf.round(5))

    K = len(names)
    # own gross decile long-short book of each signal (for the Sharpe-chasing scheme and the planted-signal share)
    own_gross, own_net = {}, {}
    for k in names:
        wk = w.score_weights(np.where(uni, Z[k], np.nan), every=EVERY, buffer=BUF)
        o_k = gtm.pnl_from_weights(g, wk, "t+1_open")
        own_gross[k], own_net[k] = o_k["gross"], o_k["net"]
    OG = np.column_stack([own_gross[k] for k in names])
    ON = np.column_stack([own_net[k] for k in names])
    own_rows = [{"signal": k, "own_book_gross_sharpe": C.sharpe(own_gross[k][START:]), "own_book_net_sharpe": C.sharpe(own_net[k][START:]),
                 "own_book_turnover_x_year": float(gtm.pnl_from_weights(g, w.score_weights(np.where(uni, Z[k], np.nan), every=EVERY, buffer=BUF), "t+1_open")["turnover"][START:].mean() * 252)} for k in names]
    C.save_csv("comb_own_books", pd.DataFrame(own_rows).round(4))

    ic_avail = np.column_stack([trailing_mean(IC[k], 252, FWD + 1) for k in names])        # known at the close of t
    sh_chase = np.column_stack([(pd.Series(OG[:, j]).rolling(126, min_periods=63).mean() / pd.Series(OG[:, j]).rolling(126, min_periods=63).std() * np.sqrt(252)).to_numpy() for j in range(K)])
    sh_chase = np.vstack([np.full((1, K), np.nan), sh_chase[:-1]])                           # yesterday's value: the T+1 rule on the weights themselves

    sh_net = np.column_stack([(pd.Series(ON[:, j]).rolling(252, min_periods=126).mean() / pd.Series(ON[:, j]).rolling(252, min_periods=126).std() * np.sqrt(252)).to_numpy() for j in range(K)])
    sh_net = np.vstack([np.full((1, K), np.nan), sh_net[:-1]])

    def norm(a):
        a = np.where(np.isfinite(a), np.clip(a, 0, None), 0.0)
        s = a.sum(axis=1, keepdims=True)
        return np.where(s > 0, a / np.where(s > 0, s, 1), 1.0 / K)

    eq = np.full((T, K), 1.0 / K)
    ic_w = norm(ic_avail)
    schemes = {"equal": eq, "ic": ic_w, "shrunk_ic": 0.5 * eq + 0.5 * ic_w, "sharpe_chase": norm(sh_chase)}
    nw = norm(sh_net)
    schemes["net_pnl_w"] = nw
    schemes["shrunk_net_pnl_w"] = 0.5 * eq + 0.5 * nw
    schemes["ic_smooth"] = pd.DataFrame(schemes["shrunk_ic"]).ewm(halflife=21).mean().to_numpy()
    onehot = np.zeros((T, K))
    onehot[:, names.index("mom")] = 1.0
    schemes["mom_only"] = onehot
    Zs = np.stack([Z[k] for k in names], axis=0)                                           # K x T x N

    def run(a, cost=1.0):
        score = np.einsum("tk,ktn->tn", a, Zs)
        wt = w.score_weights(np.where(uni, score, np.nan), every=EVERY, buffer=BUF)
        o1 = gtm.pnl_from_weights(g, wt, "t+1_open", cost)
        return o1

    rows, wm, res = [], [], {}
    for nm, a in schemes.items():
        o = run(a)
        o2 = gtm.pnl_from_weights(g, w.score_weights(np.where(uni, np.einsum("tk,ktn->tn", a, Zs), np.nan), every=EVERY, buffer=BUF), "t+1_open", 2.0)
        net, net2 = o["net"][START:], o2["net"][START:]
        res[nm] = net
        planted = a[:, [names.index("mom"), names.index("rev")]].sum(axis=1)[START:].mean()
        tw = np.abs(np.diff(a[START:], axis=0)).sum(axis=1).mean() * 252
        rows.append({"scheme": nm, "net_sharpe": C.sharpe(net), "net_sharpe_2x_costs": C.sharpe(net2), "gross_sharpe": C.sharpe(o["gross"][START:]), "turnover_x_per_year": o["turnover"][START:].mean() * 252,
                     "cost_drag_pct_per_year": o["cost"][START:].mean() * 252 * 100, "max_dd_pct": C.qk.max_drawdown(net) * 100, "avg_weight_on_mom_plus_rev": planted, "weight_turnover_per_year": tw,
                     "avg_weight_mom": a[START:, 0].mean(), "avg_weight_rev": a[START:, 1].mean()})
        C.log_trial(reg, "A3.2", "combine_" + nm, C.sharpe(net), role="scheme")
        mm = pd.DataFrame(a[START:], columns=names).iloc[20::21].reset_index(drop=True)
        mm.insert(0, "scheme", nm)
        wm.append(mm)
    sc = pd.DataFrame(rows)
    C.save_csv("comb_schemes", sc.round(4))
    C.save_csv("comb_weights_monthly", pd.concat(wm).round(4))

    # shrink factor in CPCV
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    ptab = []
    for basis, target in (("ic", ic_w), ("net_pnl", nw)):
      lam_net = {}
      for lam in lams:
        a = (1 - lam) * eq + lam * target
        lam_net[lam] = run(a)["net"][START:]
        C.log_trial(reg, "A3.2", f"shrink_{basis}_lambda_{lam}", C.sharpe(lam_net[lam]), role="shrink grid")
      n = len(lam_net[0.0])
      t0 = np.arange(n)
      cv = CPCV(t0, t0 + 21, n_groups=6, k_test=2, embargo=10)
      sel = Counter()
      test_chosen, test_fixed = [], {lam: [] for lam in lams}
      for s in cv.splits:
        tr_sh = {lam: C.sharpe(lam_net[lam][s.train]) for lam in lams}
        best = max(lams, key=lambda l: tr_sh[l])
        sel[best] += 1
        test_chosen.append(C.sharpe(lam_net[best][s.test]))
        for lam in lams:
            test_fixed[lam].append(C.sharpe(lam_net[lam][s.test]))
      for lam in lams:
        v = np.array(test_fixed[lam])
        ptab.append({"basis": basis, "lambda": lam, "full_sample_net_sharpe": C.sharpe(lam_net[lam]), "cpcv_test_sharpe_mean": v.mean(), "cpcv_test_sharpe_p05": np.percentile(v, 5), "cpcv_test_sharpe_min": v.min(), "times_selected_in_train": sel.get(lam, 0)})
      v = np.array(test_chosen)
      ptab.append({"basis": basis, "lambda": "chosen_in_train", "full_sample_net_sharpe": np.nan, "cpcv_test_sharpe_mean": v.mean(), "cpcv_test_sharpe_p05": np.percentile(v, 5), "cpcv_test_sharpe_min": v.min(), "times_selected_in_train": cv.n_splits})
    pt = pd.DataFrame(ptab)
    C.save_csv("comb_shrink_cpcv", pt.round(4))
    ok, msg = reg.verify()
    summ = {"signals": names, "ic": icdf.round(5).to_dict("records"), "schemes": sc.round(4).to_dict("records"), "shrink_cpcv": pt.round(4).to_dict("records"), "cpcv": {"splits": cv.n_splits, "paths": cv.n_paths},
            "registry": {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}}
    C.save_json("comb_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(icdf.round(4).to_string()); print(sc.round(3).to_string()); print(pt.round(3).to_string()); print(msg, cv.n_splits, cv.n_paths)


if __name__ == "__main__":
    main()
