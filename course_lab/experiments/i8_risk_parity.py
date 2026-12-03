"""I8.2 experiment: risk parity, equal risk contribution (ERC) and hierarchical risk parity (HRP), against 1/N and mean-variance, out of sample and after costs.

Run (numpy + pandas + scipy + scikit-learn; about 60 seconds, deterministic; run i8_streams.py first):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn \
        python course_lab/experiments/i8_risk_parity.py

THE TEST BENCH (five Ground-Truth Market streams, chosen for their STRUCTURE before any allocation was run; it is a bench for allocators, not a book):
  momentum         the 120/5 momentum long-short (bake-off verdict HOLD)            net Sharpe 0.54, volatility 9.4%
  event_drift      the I4.5 event book (HOLD; SIMULATED extension)                    1.53, 6.5%
  short_variance   the I4.4 variance-swap seller (KILL; SIMULATED, assumed costs)     0.63, 5.0%, a calm stream with a -14 sigma day
  ma_cross_50_200  the Course 1 trend sleeve                                          0.43, 18.1%
  market           the index proxy, zero cost                                         0.50, 17.4%   (correlation with the trend sleeve 0.97: a clone pair)
Recipes (weights sum to 1, no leverage unless stated): 1/N; inverse volatility; ERC (the E8.5 solver); HRP (single linkage on sqrt(0.5 (1 - rho)), recursive
bisection by inverse-variance cluster variance, no matrix inversion); long-only minimum variance; minimum variance with shorts allowed (w ~ inverse(S) @ 1);
long-only maximum Sharpe on trailing means. Each re-estimated every 21 days on the trailing 252 days and applied from the NEXT day; between rebalances the holdings
drift. A rebalance pays, for every unit of capital moved into a stream, the stream's gross exposure x the market's average half-spread (momentum 37.8 bps,
event drift 17.8, trend 18.9, market and variance sleeve 0: see streams_summary.json). The first 252 days are the estimation window, so every score covers
Y02-Y12 (2,772 days). The same recipes are rerun with 126- and 504-day windows (scored on the common days Y03-Y12).

Outputs (course_lab/outputs/L2/i8/)
  rp_full_sample.csv         weights, risk shares and effective bets of each recipe on the full 12 years (in-sample: a picture of the recipes, not a score)
  rp_hrp_tree.json           the HRP leaf order and merge heights on the full sample, and the two top-level clusters
  rp_oos.csv                 out-of-sample (window 252): net Sharpe, volatility, max drawdown, worst day, turnover of weights, share of risk in the clone pair, weight in the variance sleeve
  rp_weights_monthly.csv     monthly target weights of min-variance (shorts allowed), long-only min-variance, ERC and HRP (the cold-open picture)
  rp_stability.csv           per recipe: average weight change per rebalance, range of each stream's weight, condition number of the sample covariance
  rp_rank_probs.csv          2,000 paired stationary-bootstrap resamples (block 14, seed 20261026): chance each recipe is best, Sharpe gap to 1/N with a 90% range
  rp_window_ranks.csv        net Sharpe of each recipe under 126-, 252- and 504-day windows on the common days, with ranks, and the number of years each recipe is best
  rp_leverage.csv            leverage needed to run each recipe at 10% volatility (10% / its out-of-sample volatility)
  rp_spiral.csv              the R3 section 3.3 toy ported: equity loss from a 2% shock at leverage 2-8 with a crowd selling the same book
  rp_curves_monthly.csv      growth of $1 per recipe at month ends (net)
  rp_sector_stability.csv    the same stability numbers on ten near-collinear sector baskets (the I8.1 tape), where the noisy inverse bites hardest
  rp_sector_weights_monthly.csv   monthly weights of min-variance (shorts allowed), ERC and HRP on those ten baskets
  trials_i8_2.jsonl          every (recipe, window) tried here, fixed-clock registry
Simulated data. Nothing here is a real-world number.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i8_common as C  # noqa: E402
from evalkit import stationary_bootstrap_indices  # noqa: E402

BENCH = ["momentum", "event_drift", "short_variance", "ma_cross_50_200", "market"]
SHORT = {"momentum": "momentum", "event_drift": "event drift", "short_variance": "short variance", "ma_cross_50_200": "trend", "market": "market"}
REBAL = 21
RECIPES = ["1/N", "inverse volatility", "ERC", "HRP", "min-variance long-only", "min-variance shorts allowed", "max-Sharpe long-only"]
CLONE = [BENCH.index("ma_cross_50_200"), BENCH.index("market")]


def weights_for(recipe: str, R: np.ndarray) -> np.ndarray:
    S = C.cov_sample(R)
    n = R.shape[1]
    if recipe == "1/N":
        return C.w_equal(n)
    if recipe == "inverse volatility":
        return C.w_invvol(S)
    if recipe == "ERC":
        return C.w_erc(S)
    if recipe == "HRP":
        return C.w_hrp(S)
    if recipe == "min-variance long-only":
        return C.w_minvar_longonly(S)
    if recipe == "min-variance shorts allowed":
        w = np.linalg.solve(S, np.ones(n))
        return w / w.sum()
    if recipe == "max-Sharpe long-only":
        return C.w_maxsharpe_longonly(R.mean(0), S)
    raise ValueError(recipe)


def run(X: np.ndarray, costs_bps: np.ndarray, recipe: str, window: int):
    """Walk forward. Returns net daily returns (length T, zero before the first rebalance), target-weight history and covariance condition numbers."""
    T, n = X.shape
    net = np.zeros(T)
    hold = np.ones(n) / n
    targets, conds, days = [], [], []
    for t in range(T):
        if t >= window and (t - window) % REBAL == 0:
            R = X[t - window:t]                      # information through the close of day t-1; the new weights act from day t
            tgt = weights_for(recipe, R)
            conds.append(float(np.linalg.cond(C.cov_sample(R))))
            net[t] -= (np.abs(tgt - hold) * costs_bps).sum() / 1e4
            hold = tgt
            targets.append(tgt)
            days.append(t)
        r = float(hold @ X[t])
        net[t] += r
        hold = hold * (1 + X[t]) / (1 + r)           # holdings drift between rebalances
    return net, np.array(targets), np.array(conds), days


def spiral(L=6.0, shock=0.02, phi=0.0, rounds=200):
    """R3 section 3.3: a constant-leverage fund (and identical funds) sells just enough to restore leverage L after a shock; the crowd's selling moves the remaining
    book against it by phi x the fraction of gross sold. Deterministic. Returns final equity and the number of rounds."""
    E, G = 1.0, L
    E -= G * shock
    G *= 1 - shock
    n = 0
    for r in range(1, rounds + 1):
        sell = max(G - L * E, 0.0)
        if sell < 1e-12 or E <= 0:
            break
        adverse = phi * sell / G
        G -= sell
        E -= G * adverse
        G *= 1 - adverse
        n = r
        if E <= 0:
            break
    return E, n


def main():
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_2")
    df = C.streams(BENCH)
    X = df.to_numpy()
    T, n = X.shape
    summ = json.load(open(os.path.join(C.OUT, "streams_summary.json")))
    costs = np.array([summ["realloc_cost_bps_per_unit_of_capital_moved"][b] for b in BENCH])

    # ---- A: full-sample picture
    S = C.cov_sample(X)
    rows = []
    for rec in RECIPES:
        w = weights_for(rec, X)
        rs = C.risk_shares(w, S) if rec != "1/N" or True else None
        rows.append({"recipe": rec, **{f"w_{SHORT[b]}": w[i] for i, b in enumerate(BENCH)}, **{f"risk_{SHORT[b]}": rs[i] for i, b in enumerate(BENCH)},
                     "gross_exposure": float(np.abs(w).sum()),
                     "risk_share_clone_pair_pct": 100 * float(rs[CLONE].sum())})
    full = pd.DataFrame(rows)
    C.save_csv("rp_full_sample", full, float_format="%.4f")
    corr = np.corrcoef(X, rowvar=False)
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    sd = np.sqrt(np.diag(S))
    dist = np.sqrt(0.5 * (1 - np.clip(S / np.outer(sd, sd), -1, 1)))
    np.fill_diagonal(dist, 0)
    link = linkage(squareform(dist, checks=False), "single")
    order = C.hrp_order(S)
    tree = {"leaf_order": [SHORT[BENCH[i]] for i in order], "merges": [{"a": int(a), "b": int(b), "height": round(float(h), 3), "size": int(s)} for a, b, h, s in link],
            "leaf_names": [SHORT[b] for b in BENCH], "set_level_effective_bets": C.enb_set(X), "correlation": {SHORT[a]: {SHORT[b]: round(float(corr[i, j]), 2) for j, b in enumerate(BENCH)} for i, a in enumerate(BENCH)}}
    json.dump(tree, open(os.path.join(C.OUT, "rp_hrp_tree.json"), "w"), indent=2)

    # ---- B: out of sample, window 252 (the headline), plus 126 and 504
    res, nets, tg = {}, {}, {}
    for window in (126, 252, 504):
        for rec in RECIPES:
            net, targets, conds, days = run(X, costs, rec, window)
            res[(rec, window)] = (net, targets, conds, days)
    base = 252
    eval_slice = slice(base, T)
    rows, stab = [], []
    for rec in RECIPES:
        net, targets, conds, days = res[(rec, 252)]
        x = net[eval_slice]
        nets[rec] = x
        tg[rec] = targets
        rs_pair = float(np.mean([C.risk_shares(w, C.cov_sample(X[d - 252:d]))[CLONE].sum() for w, d in zip(targets, days)]))
        t = C.tear(x)
        rows.append({"recipe": rec, "net_sharpe": C.sharpe(x), "vol_pct": t["vol_pct"], "cagr_pct": t["cagr_pct"], "max_dd_pct": t["max_dd_pct"], "worst_day_pct": 100 * float(x.min()),
                     "avg_weight_in_short_variance_pct": 100 * float(targets[:, BENCH.index("short_variance")].mean()), "avg_risk_share_clone_pair_pct": 100 * rs_pair,
                     "weight_change_per_rebalance": C.turnover_of_weights(targets), "cost_drag_pct_per_year": 0.0})
        stab.append({"recipe": rec, "avg_weight_change_per_rebalance": C.turnover_of_weights(targets), **{f"min_{SHORT[b]}_pct": 100 * float(targets[:, i].min()) for i, b in enumerate(BENCH)},
                     **{f"max_{SHORT[b]}_pct": 100 * float(targets[:, i].max()) for i, b in enumerate(BENCH)}, "cond_number_mean": float(conds.mean()), "cond_number_max": float(conds.max())})
        C.log_trial(reg, "I8.2", f"bench5__{rec}__w252", C.sharpe(x), tape="GTM seed 3, five streams", window=252, rebalance_days=REBAL)
    oos = pd.DataFrame(rows)
    # the cost drag: rerun with zero costs and compare the mean
    for k, rec in enumerate(RECIPES):
        gross, *_ = run(X, np.zeros(n), rec, 252)
        oos.loc[k, "cost_drag_pct_per_year"] = 100 * (gross[eval_slice].mean() - nets[rec].mean()) * 252
        oos.loc[k, "gross_sharpe"] = C.sharpe(gross[eval_slice])
    C.save_csv("rp_oos", oos, float_format="%.4f")
    C.save_csv("rp_stability", pd.DataFrame(stab), float_format="%.4f")
    wm = []
    for rec in ("min-variance shorts allowed", "min-variance long-only", "ERC", "HRP"):
        for w, d in zip(tg[rec], res[(rec, 252)][3]):
            wm.append({"recipe": rec, "day": d, **{SHORT[b]: w[i] for i, b in enumerate(BENCH)}})
    C.save_csv("rp_weights_monthly", pd.DataFrame(wm), float_format="%.4f")
    C.save_csv("rp_curves_monthly", C.monthly_growth({r: nets[r] for r in RECIPES}), index=True, float_format="%.4f")

    # ---- C: ranking with uncertainty (paired stationary bootstrap, all recipes together)
    M = np.column_stack([nets[r] for r in RECIPES])
    idx = stationary_bootstrap_indices(len(M), 14, 2000, seed=20261026)
    shp = np.stack([M[i].mean(axis=0) / M[i].std(axis=0, ddof=1) * np.sqrt(252) for i in idx])
    rank = (-shp).argsort(axis=1).argsort(axis=1) + 1
    gap = shp - shp[:, [0]]
    rp = pd.DataFrame({"recipe": RECIPES, "net_sharpe": [C.sharpe(nets[r]) for r in RECIPES], "p_best_pct": 100 * (rank == 1).mean(axis=0), "p_top_3_pct": 100 * (rank <= 3).mean(axis=0),
                       "median_rank": np.median(rank, axis=0), "gap_vs_1N_median": np.median(gap, axis=0), "gap_vs_1N_p05": np.percentile(gap, 5, axis=0),
                       "gap_vs_1N_p95": np.percentile(gap, 95, axis=0), "share_of_resamples_better_than_1N_pct": 100 * (gap > 0).mean(axis=0)})
    C.save_csv("rp_rank_probs", rp, float_format="%.3f")

    # ---- D: do the rankings agree across window lengths and across years?
    common = slice(504, T)
    wr = []
    for rec in RECIPES:
        wr.append({"recipe": rec, **{f"sharpe_w{w}": C.sharpe(res[(rec, w)][0][common]) for w in (126, 252, 504)}})
    wr = pd.DataFrame(wr)
    for w in (126, 252, 504):
        wr[f"rank_w{w}"] = wr[f"sharpe_w{w}"].rank(ascending=False).astype(int)
    years = {}
    for rec in RECIPES:
        x = res[(rec, 252)][0]
        years[rec] = [C.sharpe(x[252 + 252 * (y - 1):252 + 252 * y]) for y in range(1, 11)] if False else [C.sharpe(x[252 * y:252 * (y + 1)]) for y in range(1, 12)]
    Y = pd.DataFrame(years)
    wr["years_best_of_11"] = [int((Y.idxmax(axis=1) == r).sum()) for r in RECIPES]
    C.save_csv("rp_window_ranks", wr, float_format="%.3f")
    for window in (126, 504):
        for rec in RECIPES:
            C.log_trial(reg, "I8.2", f"bench5__{rec}__w{window}", C.sharpe(res[(rec, window)][0][common]), tape="GTM seed 3, five streams", window=window, rebalance_days=REBAL)

    # ---- E: leverage and the spiral
    lev = pd.DataFrame({"recipe": RECIPES, "oos_vol_pct": oos.vol_pct, "leverage_to_reach_10pct_vol": 10.0 / oos.vol_pct, "net_sharpe": oos.net_sharpe})
    C.save_csv("rp_leverage", lev, float_format="%.3f")
    sp = []
    for L in (2.0, 4.0, 6.0, 8.0):
        for phi in (0.0, 0.05, 0.10, 0.15):
            E, rounds = spiral(L=L, phi=phi)
            sp.append({"leverage": L, "crowd_phi": phi, "equity_change_pct": 100 * (E - 1) if E > 0 else -100.0, "rounds": rounds, "wiped_out": E <= 0})
    C.save_csv("rp_spiral", pd.DataFrame(sp), float_format="%.2f")

    # ---- F: where the noisy inverse really bites: ten near-collinear sector baskets (the I8.1 tape), weights month to month
    import gtm
    from i8_mean_variance import sector_baskets
    g = gtm.generate()
    on, idr, _ = sector_baskets(g)
    close = (1 + on) * (1 + idr) - 1
    srows, smon = [], []
    for rec in ("min-variance shorts allowed", "inverse volatility", "ERC", "HRP"):
        W, conds = [], []
        for t in range(C.START - 1, close.shape[0], REBAL):
            R = close[t - 252 + 1:t + 1]
            W.append(weights_for(rec, R))
            conds.append(float(np.linalg.cond(C.cov_sample(R))))
            if rec in ("min-variance shorts allowed", "ERC", "HRP"):
                smon.append({"recipe": rec, "day": t, **{f"sector_{k + 1}": W[-1][k] for k in range(10)}})
        W = np.array(W)
        srows.append({"recipe": rec, "avg_weight_change_per_rebalance": C.turnover_of_weights(W), "avg_range_of_a_weight_pct": 100 * float((W.max(0) - W.min(0)).mean()),
                      "largest_weight_pct_ever": 100 * float(W.max()), "smallest_weight_pct_ever": 100 * float(W.min()), "share_of_weights_negative_pct": 100 * float((W < 0).mean()),
                      "cond_number_median": float(np.median(conds)), "cond_number_max": float(np.max(conds)), "rebalances": len(W)})
        C.log_trial(reg, "I8.2", f"sector10_stability__{rec}", None, tape="GTM seed 3, ten sector baskets", note="weight-stability run, no return score")
    sst = pd.DataFrame(srows)
    C.save_csv("rp_sector_stability", sst, float_format="%.3f")
    C.save_csv("rp_sector_weights_monthly", pd.DataFrame(smon), float_format="%.4f")

    ok, msg = reg.verify()
    assert ok, msg
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print("SECTOR10 STABILITY\n", sst.round(2).to_string(index=False))
    print("FULL SAMPLE\n", full.round(3).to_string(index=False))
    print("tree", tree["leaf_order"], [m["height"] for m in tree["merges"]], "set ENB", round(tree["set_level_effective_bets"], 2))
    print("OOS\n", oos.round(3).to_string(index=False))
    print("STABILITY\n", pd.DataFrame(stab).round(2).to_string(index=False))
    print("RANKS\n", rp.round(3).to_string(index=False))
    print("WINDOWS\n", wr.round(2).to_string(index=False))
    print("LEVERAGE\n", lev.round(2).to_string(index=False))
    print("SPIRAL\n", pd.DataFrame(sp).round(1).to_string(index=False))
    print("registry:", msg, reg.anchor())


if __name__ == "__main__":
    main()
