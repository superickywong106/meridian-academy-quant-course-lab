"""I3.4 experiment: from scores to portfolios. One neutral momentum score mapped to weights seven ways; what each constraint costs.

Run (Python 3.12 with cvxpy; about 90 seconds):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with cvxpy \
        python course_lab/experiments/i3_construction.py

Ground-Truth Market, seed 3, evaluation from index 252. Imports gtm / strategies / quantkit through i3_common.py, read-only. Outputs: course_lab/outputs/L2/i3/ :

  construct_maps.csv        the seven mappings, one weekly book each, traded at the next open: gross and net Sharpe, net at 2x costs, turnover,
                            names held, largest net sector bet, largest single weight, and the TRANSFER-COEFFICIENT PROXY = gross Sharpe of the
                            book divided by gross Sharpe of the unconstrained z-score book (and the same for net). Also 'alpha kept' = the average
                            of score x weight relative to the unconstrained book.
                              M1 decile long-short (top/bottom 10%, equal weight)        M2 rank weights (linear in rank, every name)
                              M3 z-score weights of the raw (sector-demeaned) score, clipped at +-3, every name
                              O1 optimiser: dollar + sector neutral        O2 O1 + name cap 4% of capital
                              O3 O2 + turnover cap (sum |change| <= 0.5 per weekly rebalance)     O4 O3 + liquidity cap (position <= 5% of ADV at AUM US$25m)
  construct_liquidity.csv   the plain decile book at four illustrative AUMs: how much of its gross sits in positions above 5% and 10% of ADV.
  construct.json            headline numbers, solver and versions, the Trial Counter (N).

The optimiser (cvxpy, solver CLARABEL set explicitly so the numbers reproduce) maximises  score'w - (gamma/2) w'w  with gamma chosen so the unconstrained
solution has gross 2; with no constraints that is exactly the z-score book. The score is the within-sector percentile rank of the 120/5 momentum, converted to
a z-score. ADV here is the simulator's average daily dollar volume (g.adv_musd). AUM is an illustrative input, not a recommendation.
Nothing here is a real-world number.
"""
from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

from i3_common import (START, cs_z, decile_book, momentum_signal, rebalance_rows, run, save_csv, save_json, sector_demean, sector_net, setup,
                       within_sector_rank)

warnings.filterwarnings("ignore")
EVERY = 5
NAME_CAP = 0.04
TURNOVER_CAP = 0.5
LIQ_PARTICIPATION = 0.05
AUM_MUSD = 25.0
SOLVER = cp.CLARABEL
FIRST = START - 60                 # start solving early so the turnover-capped books are fully built when the evaluation window opens


def zscore_from_rank(rank_pct: np.ndarray) -> np.ndarray:
    """Percentile rank (0, 1] -> centred score with unit variance (uniform: sqrt(12) x (rank - 0.5))."""
    return np.sqrt(12.0) * (rank_pct - 0.5)


def rank_weights(score_rank: np.ndarray, elig: np.ndarray) -> np.ndarray:
    W = np.zeros(score_rank.shape)
    for t in range(0, len(W), EVERY):
        m = elig[t] & np.isfinite(score_rank[t])
        if m.sum() < 20:
            continue
        w = np.where(m, score_rank[t] - np.nanmean(np.where(m, score_rank[t], np.nan)), 0.0)
        W[t] = w * 2.0 / np.abs(w).sum()
    return hold(W, elig)


def z_weights(score: np.ndarray, elig: np.ndarray) -> np.ndarray:
    W = np.zeros(score.shape)
    for t in range(0, len(W), EVERY):
        m = elig[t] & np.isfinite(score[t])
        if m.sum() < 20:
            continue
        z = np.clip(np.where(m, score[t], 0.0), -3, 3)
        z = np.where(m, z - z[m].mean(), 0.0)
        W[t] = z * 2.0 / np.abs(z).sum()
    return hold(W, elig)


def hold(W: np.ndarray, elig: np.ndarray, every: int = EVERY) -> np.ndarray:
    """Between rebalances keep the weights, but a name that left the universe is dropped (same rule as strategies.decile_long_short)."""
    out, last = np.zeros_like(W), np.zeros(W.shape[1])
    for t in range(len(W)):
        last = W[t] if t % every == 0 else np.where(elig[t], last, 0.0)
        out[t] = last
    return out


def optimise(g, score: np.ndarray, elig: np.ndarray, sector_neutral=True, name_cap=None, turnover_cap=None, liquidity=False):
    """Weekly QP. Returns (weights, count of failed solves)."""
    T, N = score.shape
    W, last, fails = np.zeros((T, N)), np.zeros(N), 0
    liq_cap = LIQ_PARTICIPATION * g.adv_musd / AUM_MUSD                                 # largest weight per name, as a share of capital
    for t in range(T):
        if t % EVERY != 0 or t < FIRST:
            last = np.where(elig[t], last, 0.0) if t else last
            W[t] = last
            continue
        m = elig[t] & np.isfinite(score[t])
        if m.sum() < 50:
            W[t] = last = np.zeros(N)
            continue
        idx = np.flatnonzero(m)
        a = score[t, idx]
        a = a - a.mean()
        gamma = np.abs(a).sum() / 2.0
        wp = np.where(elig[t], last, 0.0)[idx]
        w = cp.Variable(len(idx))
        cons = [cp.sum(w) == 0, cp.norm1(w) <= 2.0]
        if sector_neutral:
            sec = g.sector[t, idx]
            for s in np.unique(sec):
                cons.append(cp.sum(w[sec == s]) == 0)
        if name_cap is not None:
            cons.append(cp.abs(w) <= name_cap)
        if liquidity:
            cons.append(cp.abs(w) <= liq_cap[t, idx])
        if turnover_cap is not None:
            cons.append(cp.norm1(w - wp) <= turnover_cap)
        prob = cp.Problem(cp.Maximize(a @ w - (gamma / 2.0) * cp.sum_squares(w)), cons)
        try:
            prob.solve(solver=SOLVER)
            ok = prob.status in ("optimal", "optimal_inaccurate") and w.value is not None
        except cp.error.SolverError:
            ok = False
        if ok:
            full = np.zeros(N)
            full[idx] = w.value
            last = full
        else:
            fails += 1
            last = np.where(elig[t], last, 0.0)
        W[t] = last
    return W, fails


def tc_corr(W: np.ndarray, score: np.ndarray, rows) -> float:
    """Transfer coefficient with identity risk: the average cross-sectional correlation between the weights and the score (1.0 = fully transferred)."""
    vals = []
    for t in rows:
        m = np.isfinite(score[t]) & (np.abs(score[t]) > 0)
        if m.sum() > 50 and W[t][m].std() > 0:
            vals.append(np.corrcoef(W[t][m], score[t][m])[0, 1])
    return float(np.mean(vals))


def alpha_kept(W: np.ndarray, score: np.ndarray, ref: np.ndarray, rows) -> float:
    s = np.nan_to_num(score)
    a = np.mean([(s[t] * W[t]).sum() for t in rows])
    b = np.mean([(s[t] * ref[t]).sum() for t in rows])
    return float(a / b)


def main():
    g, pit = setup()
    mom, elig = momentum_signal(g, pit)
    rk = within_sector_rank(mom, g.sector, elig)                # neutral score: percentile rank inside the sector
    score = np.where(elig, zscore_from_rank(rk), np.nan)
    sec = g.sector
    books, fails = {}, {}

    books["M1 decile long-short (10% / 10%, equal weight)"] = decile_book(rk, elig, EVERY)
    books["M2 rank weights (linear in rank, every name)"] = rank_weights(rk, elig)
    raw_z = cs_z(sector_demean(mom, sec, elig), elig, clip=3.0)                                # fat-tailed raw score, clipped at +-3
    books["M3 z-score weights (raw score, clipped at +-3, every name)"] = z_weights(np.where(elig, raw_z, np.nan), elig)
    for label, kw in (("O1 optimiser: dollar + sector neutral", dict()),
                      ("O2 + name cap 4% of capital", dict(name_cap=NAME_CAP)),
                      ("O3 + turnover cap 0.5 per week", dict(name_cap=NAME_CAP, turnover_cap=TURNOVER_CAP)),
                      (f"O4 + liquidity cap (5% of ADV at AUM ${AUM_MUSD:.0f}m)", dict(name_cap=NAME_CAP, turnover_cap=TURNOVER_CAP, liquidity=True))):
        W, nf = optimise(g, score, elig, **kw)
        books[label] = W
        fails[label] = nf
        print(label, "failed solves:", nf, flush=True)

    ref_label = "O1 optimiser: dollar + sector neutral"                                         # the unconstrained solution: weights proportional to the score
    ref = run(g, books[ref_label])
    rows_idx = rebalance_rows(books[ref_label], EVERY)
    assert ref["gross"]["sharpe"] == run(g, books["M2 rank weights (linear in rank, every name)"])["gross"]["sharpe"]       # O1 = rank weights: the neutral score makes the constraint free
    out = []
    for label, W in books.items():
        r, r2 = run(g, W), run(g, W, cost_mult=2.0)
        reb = rebalance_rows(W, EVERY)
        net = sector_net(W, sec, reb)
        out.append({"mapping": label, "gross_sharpe": r["gross"]["sharpe"], "net_sharpe": r["net"]["sharpe"], "net_sharpe_2x_costs": r2["net"]["sharpe"],
                    "turnover_x_per_year": r["turnover_x"], "cost_drag_pct_per_year": r["cost_drag_pct"], "gross_exposure": r["gross_exposure"],
                    "names_held_avg": round(float((np.abs(W[reb]) > 1e-9).sum(axis=1).mean()), 1),
                    "largest_net_sector_bet_pct_avg": round(100 * float(np.abs(net).max(axis=1).mean()), 1),
                    "largest_single_weight_pct": round(100 * float(np.abs(W[START:]).max()), 2),
                    "tc_corr": round(tc_corr(W, score, [t for t in reb if t >= START]), 2),
                    "ir_ratio_gross_vs_O1": round(r["gross"]["sharpe"] / ref["gross"]["sharpe"], 2),
                    "alpha_kept_vs_O1": round(alpha_kept(W, score, books[ref_label], [t for t in rows_idx if t >= START]), 2),
                    "failed_solves": fails.get(label, 0)})
    res = pd.DataFrame(out)
    save_csv("construct_maps", res, index=False)

    # liquidity of the plain decile book at four illustrative AUMs
    Wd = books["M1 decile long-short (10% / 10%, equal weight)"]
    liq = []
    for aum in (25.0, 100.0, 500.0, 3000.0):
        shares5, shares10 = [], []
        for t in rebalance_rows(Wd, EVERY):
            held = np.abs(Wd[t]) > 1e-9
            part = np.abs(Wd[t]) * aum / g.adv_musd[t]                            # position / ADV
            gross = np.abs(Wd[t]).sum()
            shares5.append(np.abs(Wd[t])[held & (part > 0.05)].sum() / gross)
            shares10.append(np.abs(Wd[t])[held & (part > 0.10)].sum() / gross)      # equal weights, so this is also the share of NAMES
        liq.append({"aum_musd": aum, "gross_share_above_5pct_adv_pct": round(100 * float(np.mean(shares5)), 1), "gross_share_above_10pct_adv_pct": round(100 * float(np.mean(shares10)), 1)})
    liqdf = pd.DataFrame(liq)
    save_csv("construct_liquidity", liqdf, index=False)

    head = {"score": "within-sector percentile rank of the 120/5 momentum, as a z-score", "constraints": {"name_cap": NAME_CAP, "turnover_cap_per_week": TURNOVER_CAP, "participation": LIQ_PARTICIPATION, "aum_musd": AUM_MUSD},
            "solver": {"name": "CLARABEL", "cvxpy": cp.__version__}, "maps": res.to_dict("records"), "liquidity": liqdf.to_dict("records"),
            "trial_counter": {"n_mappings_scored": len(res), "note": "seven mappings of one score; the table is the finding, no winner is picked"},
            "reference_unconstrained": {"gross_sharpe": ref["gross"]["sharpe"], "net_sharpe": ref["net"]["sharpe"]}}
    save_json("construct", head)
    pd.set_option("display.width", 250)
    print(res.to_string())
    print(liqdf.to_string())


if __name__ == "__main__":
    main()
