"""I8.4 experiment: multi-strategy allocation. Budgets, hierarchies, effective bets, rebalance bands, and a status-gated budget.

Run (numpy + pandas + scipy + scikit-learn; about 60 seconds, deterministic; run i8_streams.py first):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn \
        python course_lab/experiments/i8_allocation.py

THE FIVE STRATEGIES ('equal capital to five strategies can be one bet on trend, five times'), daily net returns, 1x costs, Y01-Y12:
  breakout 20/10        Strategy Zero, bake-off KILL (net 0.01)            \\
  ma_cross_50_200       the Course 1 trend sleeve (0.43, untested by policy)  > the TREND FAMILY: long-only, correlation 0.97-0.99 with each other and the market
  ts_momentum_60        the Course 1 60-day trend book (-0.02, untested)   /
  momentum 120/5        the cross-sectional momentum book (HOLD, 0.54)     the STOCK-SELECTION family
  event_drift           the I4.5 event book (HOLD, 1.53, SIMULATED)        the EVENT family
The hierarchy (fixed before the run, from what each strategy IS): book -> {trend, stock selection, event} -> strategies.

Allocations, all long-only, weights sum to 1, re-estimated every 21 days on the trailing 252 days, applied from the next day, holdings drift between rebalances, a rebalance
pays the stream's gross exposure x the average half-spread for every unit of capital moved (streams_summary.json):
  equal capital        1/5 each
  equal risk (ERC)     the E8.5 solver across the five strategies
  HRP                  the data-driven tree (lesson I8.2)
  hierarchical budget  equal risk across the three FAMILIES; inside the trend family equal risk across its three books
  status-gated         the hierarchical budget applied only to strategies that passed policy-v1 with HOLD or better; KILL and UNTESTED get zero (default deny). That leaves momentum + event.
Scored on Y02-Y12 (the first 252 days are the estimation window). Also: effective number of bets of every allocation (two definitions), the Y05 crash window,
a paired stationary bootstrap of each allocation's Sharpe gap to equal capital, and a rebalance-policy table (calendar vs risk-band triggers).

Outputs (course_lab/outputs/L2/i8/)
  alloc_full_sample.csv   weights, risk shares (by strategy and by family) and effective bets of each allocation on all 12 years (a picture of the recipes, not a score)
  alloc_oos.csv           out-of-sample net Sharpe, volatility, max drawdown, crash-window return, effective bets (average), weight change per rebalance, risk share of the trend family
  alloc_gaps.csv          paired bootstrap (2,000 resamples, block 14, seed 20261026): Sharpe gap to equal capital with a 90% range and the share of resamples that are better
  alloc_cadence.csv       calendar (21, 63, 252 days) and risk-band (25%, 50%) rebalance policies for the hierarchical budget: rebalances, weight traded, net Sharpe, cost drag
  alloc_weights_monthly.csv   the monthly weights of the five allocations
  alloc_curves_monthly.csv    growth of $1 per allocation at month ends (net)
  trials_i8_4.jsonl       every allocation and policy tried here, fixed-clock registry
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

BENCH = ["breakout", "ma_cross_50_200", "ts_momentum_60", "momentum", "event_drift"]
LABEL = {"breakout": "breakout 20/10", "ma_cross_50_200": "trend 50/200", "ts_momentum_60": "trend 60d", "momentum": "momentum 120/5", "event_drift": "event drift"}
FAMILIES = [[0, 1, 2], [3], [4]]
FAMNAME = ["trend family", "stock selection", "event"]
VERDICT = {"breakout": "KILL", "ma_cross_50_200": "UNTESTED", "ts_momentum_60": "UNTESTED", "momentum": "HOLD", "event_drift": "HOLD"}
GATED = [i for i, b in enumerate(BENCH) if VERDICT[b] in ("HOLD", "PROMOTE")]
REBAL, WINDOW = 21, 252
METHODS = ["equal capital", "equal risk (ERC)", "HRP", "hierarchical budget", "status-gated"]


def target(method: str, R: np.ndarray) -> np.ndarray:
    S = C.cov_sample(R)
    n = R.shape[1]
    if method == "equal capital":
        return C.w_equal(n)
    if method == "equal risk (ERC)":
        return C.w_erc(S)
    if method == "HRP":
        return C.w_hrp(S)
    if method == "hierarchical budget":
        return C.w_hier(S, FAMILIES)
    if method == "status-gated":
        w = np.zeros(n)
        sub = np.ix_(GATED, GATED)
        fam = [[0], [1]]                                   # momentum and event are one stream per family: equal risk across the two
        w[GATED] = C.w_erc(S[sub])
        return w
    raise ValueError(method)


def walk(X, costs, tgt_fn, window=WINDOW, calendar=REBAL, band=None, family_risk_fn=None):
    """Walk forward. calendar = rebalance every k days; band = check every 5 days and rebalance when any family's risk share is off its equal budget by more than `band` (relative)."""
    T, n = X.shape
    net, hold = np.zeros(T), np.ones(n) / n
    targets, days, traded = [], [], 0.0
    for t in range(T):
        go = False
        if t >= window:
            if band is None:
                go = (t - window) % calendar == 0
            else:
                if t == window:
                    go = True
                elif (t - window) % 5 == 0:
                    S = C.cov_sample(X[t - window:t])
                    rs = family_risk_fn(hold, S)
                    go = bool(np.max(np.abs(rs * len(rs) - 1.0)) > band)
        if go:
            tg = tgt_fn(X[t - window:t])
            moved = np.abs(tg - hold)
            net[t] -= (moved * costs).sum() / 1e4
            traded += moved.sum()
            hold = tg
            targets.append(tg)
            days.append(t)
        r = float(hold @ X[t])
        net[t] += r
        hold = hold * (1 + X[t]) / (1 + r)
    return net, np.array(targets), days, traded


def family_risk(w, S):
    M = np.zeros((len(w), len(FAMILIES)))
    for j, f in enumerate(FAMILIES):
        M[f, j] = w[f]
    contrib = np.array([M[:, j] @ S @ w for j in range(len(FAMILIES))])
    return contrib / (w @ S @ w)


def main():
    os.makedirs(C.OUT, exist_ok=True)
    reg = C.fresh_registry("i8_4")
    X = C.streams(BENCH).to_numpy()
    T, n = X.shape
    summ = json.load(open(os.path.join(C.OUT, "streams_summary.json")))
    costs = np.array([summ["realloc_cost_bps_per_unit_of_capital_moved"][b] for b in BENCH])
    S_all = C.cov_sample(X)

    # ---- A: the picture on all 12 years
    rows = []
    for m in METHODS:
        w = target(m, X)
        rs = C.risk_shares(w, S_all)
        fr = family_risk(w, S_all)
        rows.append({"allocation": m, **{f"w_{LABEL[b]}": w[i] for i, b in enumerate(BENCH)}, **{f"risk_{LABEL[b]}": rs[i] for i, b in enumerate(BENCH)},
                     **{f"family_risk_{FAMNAME[j]}": fr[j] for j in range(3)}, "capital_in_trend_family": float(w[[0, 1, 2]].sum()), "effective_bets_weighted": C.enb_weighted(w, S_all)})
    full = pd.DataFrame(rows)
    full.attrs["set_enb"] = C.enb_set(X)
    C.save_csv("alloc_full_sample", full, float_format="%.4f")
    enb_set = C.enb_set(X)

    # ---- B: out of sample
    nets, tg, dd = {}, {}, {}
    orows = []
    ce = (C.CRASH_START - C.START, C.CRASH_END - C.START)
    for m in METHODS:
        net, targets, days, traded = walk(X, costs, lambda R, m=m: target(m, R))
        x = net[WINDOW:]
        nets[m], tg[m], dd[m] = x, targets, days
        enbs = [C.enb_weighted(w, C.cov_sample(X[d - WINDOW:d])) for w, d in zip(targets, days)]
        frs = [family_risk(w, C.cov_sample(X[d - WINDOW:d]))[0] for w, d in zip(targets, days)]
        t = C.tear(x)
        crash = float(np.prod(1 + net[ce[0]:ce[1]]) - 1)
        orows.append({"allocation": m, "net_sharpe": C.sharpe(x), "vol_pct": t["vol_pct"], "cagr_pct": t["cagr_pct"], "max_dd_pct": t["max_dd_pct"], "longest_underwater_days": t["longest_underwater_days"],
                      "crash_window_return_pct": 100 * crash, "effective_bets_avg": float(np.mean(enbs)), "trend_family_risk_share_pct": 100 * float(np.mean(frs)),
                      "trend_family_capital_pct": 100 * float(targets[:, :3].sum(axis=1).mean()), "weight_change_per_rebalance": C.turnover_of_weights(targets), "traded_x_per_year": traded * 252 / (T - WINDOW)})
        C.log_trial(reg, "I8.4", f"bench5__{m}", C.sharpe(x), tape="GTM seed 3, five strategies", window=WINDOW, rebalance_days=REBAL)
    oos = pd.DataFrame(orows)
    C.save_csv("alloc_oos", oos, float_format="%.4f")
    # market over the same window for reference
    mk = C.streams(["market"]).to_numpy().ravel()
    ref = {"market_net_sharpe_same_days": C.sharpe(mk[WINDOW:]), "market_crash_window_pct": 100 * float(np.prod(1 + mk[ce[0]:ce[1]]) - 1)}

    # ---- C: paired bootstrap of the gap to equal capital
    M = np.column_stack([nets[m] for m in METHODS])
    idx = stationary_bootstrap_indices(len(M), 14, 2000, seed=20261026)
    shp = np.stack([M[i].mean(axis=0) / M[i].std(axis=0, ddof=1) * np.sqrt(252) for i in idx])
    gap = shp - shp[:, [0]]
    gaps = pd.DataFrame({"allocation": METHODS, "net_sharpe": [C.sharpe(nets[m]) for m in METHODS], "gap_vs_equal_capital_median": np.median(gap, axis=0), "gap_p05": np.percentile(gap, 5, axis=0),
                         "gap_p95": np.percentile(gap, 95, axis=0), "share_of_resamples_better_pct": 100 * (gap > 0).mean(axis=0)})
    C.save_csv("alloc_gaps", gaps, float_format="%.3f")

    # ---- D: rebalance policy for the hierarchical budget
    prow = []
    pols = [("calendar 21 days", dict(calendar=21)), ("calendar 63 days", dict(calendar=63)), ("calendar 252 days", dict(calendar=252)),
            ("risk band 25%", dict(band=0.25, family_risk_fn=family_risk)), ("risk band 50%", dict(band=0.50, family_risk_fn=family_risk))]
    for label, kw in pols:
        net, targets, days, traded = walk(X, costs, lambda R: target("hierarchical budget", R), **kw)
        x = net[WINDOW:]
        gross, *_ = walk(X, np.zeros(n), lambda R: target("hierarchical budget", R), **kw)
        frs = []
        hold = np.ones(n) / n
        prow.append({"policy": label, "rebalances": len(days), "weight_traded_x_per_year": traded * 252 / (T - WINDOW), "net_sharpe": C.sharpe(x), "max_dd_pct": C.tear(x)["max_dd_pct"],
                     "cost_drag_pct_per_year": 100 * (gross[WINDOW:].mean() - x.mean()) * 252})
        C.log_trial(reg, "I8.4", f"hierarchical_budget__{label.replace(' ', '_')}", C.sharpe(x), tape="GTM seed 3, five strategies", policy=label)
    cad = pd.DataFrame(prow)
    C.save_csv("alloc_cadence", cad, float_format="%.4f")

    wm = []
    for m in METHODS:
        for w, d in zip(tg[m], dd[m]):
            wm.append({"allocation": m, "day": d, **{LABEL[b]: w[i] for i, b in enumerate(BENCH)}})
    C.save_csv("alloc_weights_monthly", pd.DataFrame(wm), float_format="%.4f")
    C.save_csv("alloc_curves_monthly", C.monthly_growth({m: nets[m] for m in METHODS}), index=True, float_format="%.4f")
    C.save_json("alloc_extra", {"set_level_effective_bets_of_the_five": enb_set, **ref, "correlation_trend_family_min": float(min(np.corrcoef(X[:, 0], X[:, 1])[0, 1], np.corrcoef(X[:, 0], X[:, 2])[0, 1], np.corrcoef(X[:, 1], X[:, 2])[0, 1])),
                                "gated_strategies": [BENCH[i] for i in GATED], "verdicts": VERDICT})
    ok, msg = reg.verify()
    assert ok, msg
    pd.set_option("display.width", 260, "display.max_columns", 40)
    print("set-level effective bets of the five:", round(enb_set, 2), ref)
    print("FULL\n", full.round(3).to_string(index=False))
    print("OOS\n", oos.round(3).to_string(index=False))
    print("GAPS\n", gaps.round(3).to_string(index=False))
    print("CADENCE\n", cad.round(3).to_string(index=False))
    print("registry:", msg, reg.anchor())


if __name__ == "__main__":
    main()
