"""I3.3 / I3.5 experiment: neutralization, and the ORDER of operations (raw -> scale -> neutralize -> rank -> cap -> weights).

Run (system Python is enough: numpy + pandas only, about 20 seconds):
    python3 course_lab/experiments/i3_neutralize.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit through i3_common.py, read-only.
Outputs go to course_lab/outputs/L2/i3/ :

  neutral_order_of_ops.csv     one momentum score (return t-125 to t-5), seven pipelines, one weekly decile long-short book each, traded at the
                               next open: gross and net Sharpe, turnover, names held, and the sector exposure of the book (average and worst
                               largest net sector bet, in % of capital where each leg is 100%).
                               V0 naive global rank | V1 neutralise the score, then rank globally | V2 rank WITHIN sector, then pick the
                               extremes | V3 size first, neutralise the weights afterwards | V4 rank first, neutralise the ranks afterwards |
                               V5 neutral book, then drop untradeable names AFTER the weights | V6 the same filter applied BEFORE ranking.
  neutral_sector_share.csv     the sector mix of the long leg on the date with the most concentrated naive book, naive vs within-sector rank.
  neutral_feature_ladder.csv   neutralization as feature engineering: raw -> sector-relative -> sector-relative and volatility-scaled, for the
                               5-day reversal and the 120/5 momentum: next-day IC, truth alignment with the planted signals, gross Sharpe.
  neutral_truncation.csv       the truncation test on the whole neutralised pipeline (weights at t must not move when the data after t is cut).
  neutral.json                 headline numbers and the Trial Counter (N).

'Untradeable' here is an illustrative rule: market cap under US$0.5bn on the decision date (those names carry the widest half-spreads).
Nothing here is a real-world number.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from i3_common import (START, cs_rank, decile_book, ic_summary, lag, momentum_signal, rank_ic, reversal_signal, run, save_csv, save_json,
                       sector_demean, sector_net, setup, truncation_gap, within_sector_rank, rebalance_rows, forward_returns, true_alpha)

warnings.filterwarnings("ignore")
EVERY = 5
CAP_FLOOR_BN = 0.5
N_RUNS = 0


def book(g, score, universe, every=EVERY, post_filter=None, neutralise_weights=False):
    """Decile long-short from a score. post_filter: zero these names AFTER the weights are set. neutralise_weights: demean the weights by sector."""
    global N_RUNS
    N_RUNS += 1
    W = decile_book(np.where(universe, score, np.nan), universe, every)
    if neutralise_weights:
        # sector demean of the WEIGHTS over every eligible name: a name with no position now gets a small one
        Wn = np.zeros_like(W)
        for t in range(len(W)):
            if not universe[t].any():
                continue
            w = np.where(universe[t], W[t], 0.0)
            for s in range(10):
                m = universe[t] & (g.sector[t] == s)
                if m.any():
                    w[m] = w[m] - w[m].mean()
            gross = np.abs(w).sum()
            Wn[t] = w * (2.0 / gross) if gross > 0 else 0.0
        W = Wn
    if post_filter is not None:
        W = np.where(post_filter, W, 0.0)
    return W


def exposure(W, g, every=EVERY):
    rows = rebalance_rows(W, every)
    net = sector_net(W, g.sector, rows)
    worst = np.abs(net).max(axis=1)
    return {"avg_largest_net_sector_bet_pct": round(100 * float(worst.mean()), 1), "max_largest_net_sector_bet_pct": round(100 * float(worst.max()), 1),
            "names_held_avg": round(float((np.abs(W[rows]) > 1e-9).sum(axis=1).mean()), 1)}


def score_row(g, label, W, extra=None):
    r = run(g, W)
    ex = exposure(W, g)
    row = {"pipeline": label, "gross_sharpe": r["gross"]["sharpe"], "net_sharpe": r["net"]["sharpe"], "turnover_x_per_year": r["turnover_x"],
           "cost_drag_pct_per_year": r["cost_drag_pct"], "gross_exposure": r["gross_exposure"], **ex}
    if extra:
        row.update(extra)
    return row, r


def main():
    g, pit = setup()
    mom, elig = momentum_signal(g, pit)
    sec = g.sector
    cap_ok = g.cap_bn >= CAP_FLOOR_BN

    rows = []
    # V0: naive global rank
    W0 = book(g, mom, elig)
    r0, _ = score_row(g, "V0 naive: global decile on the raw score", W0)
    rows.append(r0)
    # V1: neutralise the score (demean by sector), then rank globally
    s1 = sector_demean(mom, sec, elig)
    r1, _ = score_row(g, "V1 neutralise first: demean the score by sector, then global decile", book(g, s1, elig))
    rows.append(r1)
    # V2: rank within sector, then pick the extremes globally
    s2 = within_sector_rank(mom, sec, elig)
    W2 = book(g, s2, elig)
    r2, _ = score_row(g, "V2 group rank: rank within sector, then the extremes", W2)
    rows.append(r2)
    # V3: size first, neutralise the weights afterwards
    r3, _ = score_row(g, "V3 neutralise AFTER sizing: demean the naive weights by sector", book(g, mom, elig, neutralise_weights=True))
    rows.append(r3)
    # V4: rank first, neutralise the ranks afterwards
    s4 = sector_demean(cs_rank(mom, elig), sec, elig)
    r4, _ = score_row(g, "V4 neutralise AFTER ranking: demean the global ranks by sector", book(g, s4, elig))
    rows.append(r4)
    # V5: neutral book, then drop untradeable names after the weights are set
    r5, _ = score_row(g, f"V5 neutral book, then drop names under ${CAP_FLOOR_BN}bn AFTER the weights", book(g, s2, elig, post_filter=cap_ok))
    rows.append(r5)
    # V6: the same filter in the universe step, before ranking
    elig6 = elig & cap_ok
    s6 = within_sector_rank(mom, sec, elig6)
    r6, _ = score_row(g, f"V6 same filter BEFORE ranking: universe = cap >= ${CAP_FLOOR_BN}bn, then group rank", book(g, s6, elig6))
    rows.append(r6)
    order = pd.DataFrame(rows)
    save_csv("neutral_order_of_ops", order, index=False)

    # what the V3 patch does to the signal: how much of the final gross still sits in the names the decile picked
    W3 = book(g, mom, elig, neutralise_weights=True)
    reb3 = rebalance_rows(W0)
    picked = [np.abs(W3[t])[np.abs(W0[t]) > 1e-12].sum() / np.abs(W3[t]).sum() for t in reb3]
    v3_share = float(np.mean(picked))

    # sector mix on the most concentrated naive date
    reb = rebalance_rows(W0)
    net0 = sector_net(W0, sec, reb)
    worst_i = int(np.argmax(np.abs(net0).max(axis=1)))
    t_w = reb[worst_i]
    pos0 = np.where(W0[t_w] > 0, W0[t_w], 0.0)
    pos2 = np.where(W2[t_w] > 0, W2[t_w], 0.0)
    mix = pd.DataFrame({"sector": range(10), "long_leg_share_naive_pct": [100 * pos0[sec[t_w] == s].sum() / pos0.sum() for s in range(10)],
                        "long_leg_share_group_rank_pct": [100 * pos2[sec[t_w] == s].sum() / pos2.sum() for s in range(10)],
                        "universe_share_pct": [100 * (elig[t_w] & (sec[t_w] == s)).sum() / elig[t_w].sum() for s in range(10)],
                        "net_naive_pct_of_capital": [100 * W0[t_w][sec[t_w] == s].sum() for s in range(10)],
                        "net_group_rank_pct_of_capital": [100 * W2[t_w][sec[t_w] == s].sum() for s in range(10)]})
    save_csv("neutral_sector_share", mix, index=False)

    # ---------- neutralization as feature engineering: the feature ladder ----------
    P = g.adjusted_index()
    rev5, _ = reversal_signal(g, pit)
    rev5 = np.where(elig, rev5, np.nan)
    vol60 = pd.DataFrame(g.r).rolling(60).std().to_numpy()
    o_mom, o_rev = np.where(elig, g.true_mom, np.nan), np.where(elig, -g.true_rev, np.nan)
    R1 = forward_returns(g, [1])[1]
    ladder_rows = []

    def ladder(signal_name, feature_name, X, every, oracle):
        global N_RUNS
        N_RUNS += 1
        X = np.where(elig, X, np.nan)
        ic1 = ic_summary(rank_ic(X, R1))
        W = decile_book(X, elig, every)
        r = run(g, W)
        ladder_rows.append({"signal": signal_name, "feature": feature_name, "rebalance_every_days": every, "ic_next_day": round(ic1["ic"], 5), "t_next_day": round(ic1["t"], 2),
                            "align_with_planted_signal": round(float(np.nanmean(rank_ic(X, oracle)[START:])), 3), "gross_sharpe": r["gross"]["sharpe"],
                            "net_sharpe": r["net"]["sharpe"], "turnover_x_per_year": r["turnover_x"]})

    ladder("reversal", "raw 5-day return", rev5, 1, o_rev)
    ladder("reversal", "sector-relative 5-day return", sector_demean(rev5, sec, elig), 1, o_rev)
    ladder("reversal", "sector-relative, divided by 60-day volatility", sector_demean(rev5, sec, elig) / vol60, 1, o_rev)
    ladder("reversal", "the planted signal itself (oracle, not tradeable in real life)", o_rev, 1, o_rev)
    ladder("momentum", "raw return t-125 to t-5", mom, 5, o_mom)
    ladder("momentum", "sector-relative return", sector_demean(mom, sec, elig), 5, o_mom)
    ladder("momentum", "sector-relative, divided by 60-day volatility", sector_demean(mom, sec, elig) / vol60, 5, o_mom)
    ladder("momentum", "group rank (rank within sector)", s2, 5, o_mom)
    ladder("momentum", "the planted signal itself (oracle, not tradeable in real life)", o_mom, 5, o_mom)
    lad = pd.DataFrame(ladder_rows)
    save_csv("neutral_feature_ladder", lad, index=False)

    # ---------- truncation test on the whole neutralised pipeline ----------
    def pipeline(gg):
        pt = (gg.sid >= 0) & (gg.age >= 1)
        m_, e_ = momentum_signal(gg, pt)
        e6 = e_ & (gg.cap_bn >= CAP_FLOOR_BN)
        return decile_book(np.where(e6, within_sector_rank(m_, gg.sector, e6), np.nan), e6, EVERY)

    Wp = pipeline(g)
    gap = truncation_gap(pipeline, g, Wp)
    trunc = pd.DataFrame([{"pipeline": "V6: universe filter -> group rank -> decile weights", "max_abs_weight_difference": float(gap), "passed": bool(gap < 1e-12)}])
    save_csv("neutral_truncation", trunc, index=False)

    # ---------- headline ----------
    by = order.set_index(order.pipeline.str.split(" ").str[0])
    head = {
        "base_score": "return from t-125 to t-5 (the Course 1 momentum), weekly decile long-short, gross exposure 2.0, next open",
        "pipelines": order.to_dict("records"),
        "naive_cross_checks": {"gross_sharpe": 1.32, "net_sharpe": 0.54, "avg_largest_net_sector_bet_pct_course1": 22.8, "max_course1": 54.2},
        "most_concentrated_naive_date": {"day": int(t_w), "year_label": f"Y{(t_w - START) // 252 + 1:02d}", "largest_net_sector_bet_pct": round(100 * float(np.abs(net0[worst_i]).max()), 1),
                                         "sector": int(np.argmax(np.abs(net0[worst_i])))},
        "v3_patch": {"share_of_gross_left_in_the_original_decile_names": round(v3_share, 3), "names_held_avg": float(by.loc["V3", "names_held_avg"])},
        "feature_ladder": lad.to_dict("records"),
        "truncation": trunc.to_dict("records"),
        "trial_counter": {"n_pipelines_scored": int(N_RUNS), "note": "7 order-of-operations pipelines + the V3 re-run + 9 ladder features; a diagnostic comparison, no winner picked from it"},
        "untradeable_rule": f"market cap < ${CAP_FLOOR_BN}bn on the decision date (illustrative)", "share_of_eligible_names_untradeable_avg_pct": round(100 * float(((~cap_ok) & elig)[START:].sum(axis=1).mean() / elig[START:].sum(axis=1).mean()), 1),
    }
    assert (by.loc["V0", "gross_sharpe"], by.loc["V0", "net_sharpe"], by.loc["V0", "turnover_x_per_year"]) == (1.32, 0.54, 38.7)
    assert abs(by.loc["V0", "avg_largest_net_sector_bet_pct"] - 22.8) < 0.15
    save_json("neutral", head)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(order.to_string())
    print(mix.round(1).to_string())
    print(lad.to_string())
    print(trunc.to_string())
    print(head["most_concentrated_naive_date"], head["share_of_eligible_names_untradeable_avg_pct"], head["trial_counter"])


if __name__ == "__main__":
    main()
