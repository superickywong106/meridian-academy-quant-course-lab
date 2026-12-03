"""A3.1 - Why ensembles help, and when they are correlated cosplay.

Run (numpy + pandas; about 40 s, deterministic):
    python3 course_lab/experiments/a3_1_ensemble_bets.py

A zoo of 13 members, each a daily NET return stream (1x costs, next open, Y01-Y12), the kind of list an AI assistant or a bake-off hands you:
  5 momentum variants (60/5, 90/5, 120/5 = the desk's live book, 180/5, 250/20), decile long-short, every 21 days, exit buffer 1.0
  5 long-only trend/breakout books (trend 200, trend 60, MA 50/200, breakout 20/10, equal-weight market)
  3 NOISE members: persistent random scores (AR(1), phi 0.98, seeds 11-13) through the same decile rule. SIMULATED, no edge by construction.
Pre-registered rules (written before the run):
  * effective bets = (sum lambda)^2 / sum lambda^2 on the eigenvalues of the correlation matrix, on raw and on market-residual streams
  * prune: repeatedly drop the member with the highest mean |raw correlation| to the others (ties: lower net Sharpe)
  * 'alpha filter': keep a member only if its market-residual net Sharpe is above 0.30
Outputs (course_lab/outputs/L3/a3/)
  ens_members.csv      net Sharpe, vol, beta to the market, residual Sharpe of each member
  ens_corr_raw.csv / ens_corr_resid.csv   the two correlation matrices
  ens_prune.csv        the pruning path: members left, effective bets raw and residual, equal-risk ensemble net Sharpe and max drawdown
  ens_ic.csv           5 momentum variants: single IC, combined IC, the 1/sqrt formula's prediction
  ens_rolling.csv      rolling 126-day effective bets (raw / residual) for the zoo and for the 3 sleeves
  ens_summary.json     headline numbers; trials_a3_1.jsonl the registry (fixed clock)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402

import strategies as S  # noqa: E402


def noise_score(shape, seed, phi=0.98):
    rng = np.random.default_rng(seed)
    z = np.zeros(shape)
    x = rng.standard_normal(shape[1])
    for t in range(shape[0]):
        x = phi * x + np.sqrt(1 - phi ** 2) * rng.standard_normal(shape[1])
        z[t] = x
    return z


def rank_ic(score, fwd, uni):
    """Mean daily cross-sectional Spearman correlation of score(t) with the forward return."""
    out = []
    for t in range(START, score.shape[0] - 6):
        ok = uni[t] & np.isfinite(score[t]) & np.isfinite(fwd[t])
        if ok.sum() < 50:
            continue
        a = pd.Series(score[t][ok]).rank().to_numpy()
        b = pd.Series(fwd[t][ok]).rank().to_numpy()
        out.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(out)), float(np.std(out, ddof=1) / np.sqrt(len(out)))


def zscore(sc, uni):
    s = np.where(uni & np.isfinite(sc), sc, np.nan)
    m, sd = np.nanmean(s, axis=1, keepdims=True), np.nanstd(s, axis=1, keepdims=True)
    return np.where(np.isfinite(s), (s - m) / np.where(sd > 0, sd, 1), 0.0)


def main() -> None:
    w = C.world()
    g, panel = w.g, w.panel
    reg = C.fresh_registry("a3_1")
    mkt = w.mkt_eval
    pit = w.pit
    W = {}
    scores = {}
    for win, sk in ((60, 5), (90, 5), (120, 5), (180, 5), (250, 20)):
        sc = C.Momentum(win, sk).compute(panel)
        scores[f"mom_{win}_{sk}"] = sc
        W[f"mom_{win}_{sk}"] = w.mom_weights(win, sk)
    W["trend_200"] = S.ts_momentum(g, 200, pit)
    W["trend_60"] = S.ts_momentum(g, 60, pit)
    W["ma_50_200"] = S.ma_cross(g, 50, 200, pit)
    W["breakout_20_10"] = S.breakout(g, 20, 10, pit)
    W["market_ew"] = S.equal_weight_hold(g, pit)
    for i, seed in enumerate((11, 12, 13), start=1):
        sc = noise_score(g.r.shape, seed)
        W[f"noise_{i}"] = w.score_weights(np.where(panel.pit, sc, np.nan))
    R = pd.DataFrame({k: w.net(v) for k, v in W.items()})
    assert len(R) == 3024 and np.isfinite(R.to_numpy()).all()

    rows = []
    for k in R:
        res = C.residual(R[k].to_numpy(), mkt)
        beta = float(np.cov(R[k], mkt)[0, 1] / mkt.var(ddof=1))
        rows.append({"member": k, "net_sharpe": C.sharpe(R[k]), "vol_pct": R[k].std() * np.sqrt(252) * 100, "beta": beta, "resid_sharpe": C.sharpe(res)})
        C.log_trial(reg, "A3.1", k, C.sharpe(R[k]), role="zoo member")
    mem = pd.DataFrame(rows)
    C.save_csv("ens_members", mem.round(4))

    Rres = pd.DataFrame({k: C.residual(R[k].to_numpy(), mkt) for k in R})
    C.save_csv("ens_corr_raw", R.corr().round(3), index=True)
    C.save_csv("ens_corr_resid", Rres.corr().round(3), index=True)
    off = lambda M: float(M.to_numpy()[np.triu_indices(len(M), 1)].mean())
    groups = {"momentum": [c for c in R if c.startswith("mom_")], "long_only": ["trend_200", "trend_60", "ma_50_200", "breakout_20_10", "market_ew"], "noise": [c for c in R if c.startswith("noise")]}
    summ = {"zoo_size": R.shape[1], "enb_raw_all": C.enb_part(R.to_numpy()), "enb_resid_all": C.enb_part(Rres.to_numpy())}
    for gname, cols in groups.items():
        summ[f"avg_corr_raw_{gname}"] = off(R[cols].corr())
        summ[f"avg_corr_resid_{gname}"] = off(Rres[cols].corr())
        summ[f"enb_raw_{gname}"] = C.enb_part(R[cols].to_numpy())
        summ[f"enb_resid_{gname}"] = C.enb_part(Rres[cols].to_numpy())
    summ["corr_mom120_vs_longonly_raw_mean"] = float(R[["trend_200", "trend_60", "ma_50_200", "breakout_20_10", "market_ew"]].corrwith(R["mom_120_5"]).mean())

    # equal-risk ensemble (weights 1/vol, full sample: descriptive) of a member list
    def ens(cols):
        vol = R[cols].std().to_numpy()
        wt = (1 / vol) / (1 / vol).sum()
        x = R[cols].to_numpy() @ wt
        return x, wt

    # pruning path
    left = list(R.columns)
    path = []
    while len(left) >= 2:
        x, wt = ens(left)
        cov = np.cov(R[left].to_numpy(), rowvar=False)
        path.append({"members_left": len(left), "dropped_next": "", "enb_raw": C.enb_part(R[left].to_numpy()), "enb_resid": C.enb_part(Rres[left].to_numpy()),
                     "ensemble_net_sharpe": C.sharpe(x), "ensemble_max_dd_pct": C.qk.max_drawdown(x) * 100, "members": " ".join(left)})
        cm = R[left].corr().abs().to_numpy()
        mean_abs = (cm.sum(axis=1) - 1) / (len(left) - 1)
        sh = {r["member"]: r["net_sharpe"] for r in rows}
        order = sorted(range(len(left)), key=lambda i: (-round(mean_abs[i], 6), sh[left[i]]))
        drop = left[order[0]]
        path[-1]["dropped_next"] = drop
        left.remove(drop)
    pr = pd.DataFrame(path)
    C.save_csv("ens_prune", pr.round(4))
    for _, r in pr.iterrows():
        C.log_trial(reg, "A3.1", f"prune_{int(r.members_left)}_members", r.ensemble_net_sharpe, role="prune step")

    # alpha filter
    stages = [("0 all 13 members", list(R.columns)),
              ("1 momentum cluster -> the live incumbent mom_120_5", [c for c in R if not (c.startswith("mom_") and c != "mom_120_5")]),
              ("2 long-only cluster -> market_ew (cheapest)", ["mom_120_5", "market_ew", "noise_1", "noise_2", "noise_3"]),
              ("3 drop members with net Sharpe <= 0 (the 3 noise members)", ["mom_120_5", "market_ew"]),
              ("ref: add trend_200 back (Alex's three sleeves)", ["mom_120_5", "trend_200", "market_ew"])]
    sr = []
    for nm, cols in stages:
        x, wt = ens(cols)
        sr.append({"stage": nm, "members": len(cols), "enb_raw": C.enb_part(R[cols].to_numpy()), "enb_resid": C.enb_part(Rres[cols].to_numpy()), "ensemble_net_sharpe": C.sharpe(x),
                   "ensemble_vol_pct": x.std(ddof=1) * np.sqrt(252) * 100, "ensemble_max_dd_pct": C.qk.max_drawdown(x) * 100, "list": " ".join(cols)})
        C.log_trial(reg, "A3.1", "stage " + nm[:1], C.sharpe(x), role="prune stage")
    C.save_csv("ens_stages", pd.DataFrame(sr).round(4))
    summ["stages"] = sr
    greedy5 = pr[pr.members_left == 5].iloc[0]
    summ["greedy_5_left"] = {"members": greedy5.members, "enb_raw": float(greedy5.enb_raw), "net_sharpe": float(greedy5.ensemble_net_sharpe)}
    alpha = [r["member"] for r in rows if r["resid_sharpe"] > 0.30]
    xa, _ = ens(alpha)
    xall, _ = ens(list(R.columns))
    summ.update({"alpha_filter_members": alpha, "alpha_filter_ensemble_sharpe": C.sharpe(xa), "all13_ensemble_sharpe": C.sharpe(xall), "all13_ensemble_maxdd_pct": C.qk.max_drawdown(xall) * 100,
                 "mom120_alone_sharpe": C.sharpe(R["mom_120_5"]), "mean_member_sharpe": float(mem.net_sharpe.mean()), "n_members_sharpe_above_0": int((mem.net_sharpe > 0).sum())})
    three = ["mom_120_5", "trend_200", "market_ew"]
    x3, wt3 = ens(three)
    summ.update({"three_sleeves_enb_raw": C.enb_part(R[three].to_numpy()), "three_sleeves_enb_resid": C.enb_part(Rres[three].to_numpy()),
                 "three_sleeves_weighted_enb": C.enb_weighted(wt3, np.cov(R[three].to_numpy(), rowvar=False)), "three_sleeves_ensemble_sharpe": C.sharpe(x3)})
    noise_added = ["mom_120_5", "trend_200", "market_ew", "noise_1", "noise_2", "noise_3"]
    xn, _ = ens(noise_added)
    summ.update({"plus_noise_enb_raw": C.enb_part(R[noise_added].to_numpy()), "plus_noise_ensemble_sharpe": C.sharpe(xn)})

    # IC: 5 momentum variants, 5-day forward return (days t+1 to t+5)
    fwd = np.full(g.r.shape, np.nan)
    cs = np.nancumsum(np.nan_to_num(g.r), axis=0)
    fwd[:-5] = cs[5:] - cs[:-5]
    uni = panel.pit
    mnames = groups["momentum"]
    ics = {}
    for k in mnames:
        ics[k] = rank_ic(scores[k], fwd, uni)[0]
    Z = {k: zscore(scores[k], uni) for k in mnames}
    comb = sum(Z.values()) / len(Z)
    ic_c = rank_ic(comb, fwd, uni)[0]
    # mean pairwise cross-sectional correlation of scores
    pc = []
    for t in range(START, g.r.shape[0], 21):
        ok = uni[t] & np.isfinite(scores[mnames[0]][t])
        if ok.sum() < 50:
            continue
        if not all(np.std(Z[k][t][ok]) > 0 for k in mnames):
            continue
        M = np.corrcoef(np.vstack([Z[k][t][ok] for k in mnames]))
        pc.append(M[np.triu_indices(len(mnames), 1)].mean())
    rho = float(np.nanmean(pc))
    n = len(mnames)
    mean_ic = float(np.mean(list(ics.values())))
    summ.update({"ic_single_mean": mean_ic, "ic_combined": ic_c, "score_corr_mean": rho, "ic_formula_pred": mean_ic * np.sqrt(n / (1 + (n - 1) * rho)), "ic_naive_sqrt_n": mean_ic * np.sqrt(n),
                 "ic_gain_actual": ic_c / mean_ic, "ic_gain_formula": float(np.sqrt(n / (1 + (n - 1) * rho))), "math_ten_signals_rho05_gain": float(np.sqrt(10 / (1 + 9 * 0.5))), "math_sqrt10": float(np.sqrt(10))})
    C.save_csv("ens_ic", pd.DataFrame([{"member": k, "rank_ic_5d": v} for k, v in ics.items()] + [{"member": "combined_equal_z", "rank_ic_5d": ic_c}]).round(5))

    # live vs backtest and rolling
    cut = 4 * 252
    summ.update({"enb_raw_zoo_first4y": C.enb_part(R.iloc[:cut].to_numpy()), "enb_raw_zoo_after4y": C.enb_part(R.iloc[cut:].to_numpy()),
                 "enb_resid_zoo_first4y": C.enb_part(Rres.iloc[:cut].to_numpy()), "enb_resid_zoo_after4y": C.enb_part(Rres.iloc[cut:].to_numpy()),
                 "momentum5_enb_resid_first4y": C.enb_part(Rres[mnames].iloc[:cut].to_numpy()), "momentum5_enb_resid_after4y": C.enb_part(Rres[mnames].iloc[cut:].to_numpy())})
    roll = []
    S3 = ["mom_120_5", "trend_200", "market_ew"]
    for t in range(126, len(R), 21):
        a = slice(t - 126, t)
        roll.append({"eval_day": t, "enb_zoo_raw": C.enb_part(R.iloc[a].to_numpy()), "enb_zoo_resid": C.enb_part(Rres.iloc[a].to_numpy()), "enb_3sleeves_raw": C.enb_part(R[S3].iloc[a].to_numpy()),
                     "avg_corr_3sleeves": off(R[S3].iloc[a].corr()), "in_crash_window": int(C.CRASH_EVAL[0] <= t - 1 < C.CRASH_EVAL[1] + 63)})
    rl = pd.DataFrame(roll)
    C.save_csv("ens_rolling", rl.round(4))
    cw = slice(C.CRASH_EVAL[0], C.CRASH_EVAL[1])
    summ.update({"crash_window_enb_zoo_raw": C.enb_part(R.iloc[cw].to_numpy()), "crash_window_enb_zoo_resid": C.enb_part(Rres.iloc[cw].to_numpy()),
                 "crash_window_corr_mom120_vs_market": float(np.corrcoef(R["mom_120_5"].iloc[cw], mkt[cw])[0, 1]),
                 "crash_window_mom120_return_pct": float(np.prod(1 + R["mom_120_5"].iloc[cw]) * 100 - 100), "crash_window_market_return_pct": float(np.prod(1 + mkt[cw]) * 100 - 100),
                 "rolling_enb_3sleeves_min": float(rl.enb_3sleeves_raw.min()), "rolling_enb_3sleeves_max": float(rl.enb_3sleeves_raw.max()),
                 "rolling_enb_zoo_resid_min": float(rl.enb_zoo_resid.min()), "rolling_enb_zoo_resid_max": float(rl.enb_zoo_resid.max())})
    import json
    with open(os.path.join(C.LAB, "outputs", "L1", "correlation_illusion.json")) as f:
        ci = json.load(f)
    summ["course1_correlation_illusion"] = ci
    ok, msg = reg.verify()
    summ["registry"] = {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}
    C.save_json("ens_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(mem.round(2).to_string())
    print(pr.drop(columns="members").round(2).to_string())
    for k, v in summ.items():
        if k != "course1_correlation_illusion":
            print(k, v if not isinstance(v, float) else round(v, 4))
    print(ci)


if __name__ == "__main__":
    main()
