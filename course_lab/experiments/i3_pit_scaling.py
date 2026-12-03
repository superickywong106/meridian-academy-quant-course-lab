"""I3.2 experiment: feature families, point-in-time-safe standardization, and which leak inflates results most.

Run (system Python is enough: numpy + pandas only, about 1 minute):
    python3 course_lab/experiments/i3_pit_scaling.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). Imports gtm / strategies / quantkit through i3_common.py, read-only.
Outputs go to course_lab/outputs/L2/i3/ :

  pit_feature_dictionary.csv    14 features in four families (price, volatility, size/liquidity, cross-sectional relative), each with its
                                label ([LIVE] or [DIAGNOSTIC-ONLY]), rank IC against the next-day and the next-5-day return, and its
                                truth alignment: the average cross-sectional rank correlation with the planted signals g.true_mom and
                                -g.true_rev. A seeded noise column is the control.
  pit_leak_matrix.csv           the lesson's table. Four signals x one-at-a-time leaks, each on the same weekly decile long-short book,
                                traded at the next open, gross of costs: a clean reference, a leaky version, and the inflation (leaky - clean).
                                Leaks: a 21-day centred window, a full-sample per-stock z-score (vs an expanding one), a global full-sample
                                scaler (panel-wide mean and std), a back-filled gap (vs a forward-filled one), and a same-bar fill. Signals: slow momentum 120/5, the same momentum without
                                the 5-day skip, the 5-day reversal, and an own-history 'value' signal (minus the z-score of log price).
  pit_truncation.csv            the truncation test (cut the data at day t, recompute the weights, compare day t) for five ways to standardize.
  pit_zscore_decomposition.csv  the full-sample z-score of the 120/5 momentum score split into the part that borrows the mean and the part that borrows the std.
  pit_zscore_toy.json           a few numbers from one stock's life: what the three kinds of z-score 'knew' on a given day.
  pit_scaling.json              headline numbers and the Trial Counter (N).

Definitions. 'Per-stock z-score' = (x - mean of that stock's own x) / std of that stock's own x, over the stock's life. Expanding = data
up to and including day t (at least 60 finite values). Rolling = the last 252 days. Full-sample = the stock's whole life, future included.
Cross-sectional z = across stocks on one date (uses only that date, so it is point-in-time safe by construction).
Nothing here is a real-world number.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from i3_common import (START, cs_rank, cs_z, decile_book, forward_returns, ic_summary, lag, momentum_signal, rank_ic, run, save_csv,
                       save_json, sector_demean, setup, truncation_gap)

warnings.filterwarnings("ignore")
EVERY = 5                  # weekly rebalance, as in the Course 1 momentum book (lesson I3.1: match the rebalance to the signal's horizon)
SIGNAL_EVERY = {"mom_120_5": 5, "mom_125_0": 5, "rev_5": 1, "own_history_value": 5}   # the fast reversal is traded daily, the slow signals weekly
HOLE_RATE = 0.03           # vendor holes: 3% of stock-days missing in the price file
CENTER_WINDOW = 21         # centred smoothing window (10 days of future)
MIN_OBS = 60


# ---------------------------------------------------------------------------
# segment geometry: a slot is reused when a stock delists, so every statistic must stay inside one stock's life
# ---------------------------------------------------------------------------
class Seg:
    def __init__(self, g):
        T, N = g.sid.shape
        rows = np.arange(T)[:, None]
        self.T, self.N = T, N
        self.cols = np.arange(N)[None, :]
        self.rows = np.broadcast_to(rows, (T, N))
        self.start = np.maximum.accumulate(np.where(g.age == 0, rows, -1), axis=0)             # first row of the current stock's life
        nxt = np.where(g.age == 0, rows, 10 ** 9)
        nxt_shift = np.vstack([nxt[1:], np.full((1, N), 10 ** 9)])
        next_start = np.minimum.accumulate(nxt_shift[::-1], axis=0)[::-1]
        self.end = np.minimum(next_start, T) - 1                                                 # last row of the current stock's life IN THIS DATA


def cum(x: np.ndarray) -> np.ndarray:
    """Cumulative sum with a leading zero row, NaN counted as 0: C[hi+1] - C[lo] is the sum of rows lo..hi."""
    return np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.nan_to_num(x), axis=0)])


def window_stats(seg: Seg, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_obs: int = MIN_OBS):
    """Mean and std (ddof=0) of the finite values of x in rows lo..hi (per column), plus the count."""
    fin = np.isfinite(x).astype(float)
    C1, C2, Cn = cum(x), cum(np.where(np.isfinite(x), x * x, 0.0)), cum(fin)
    s1 = C1[hi + 1, seg.cols] - C1[lo, seg.cols]
    s2 = C2[hi + 1, seg.cols] - C2[lo, seg.cols]
    n = Cn[hi + 1, seg.cols] - Cn[lo, seg.cols]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))
    ok = (n >= min_obs) & (sd > 1e-12)
    return np.where(ok, mean, np.nan), np.where(ok, sd, np.nan), n


def ts_z(g, seg: Seg, x: np.ndarray, how: str) -> np.ndarray:
    """Per-stock time-series z-score of x. how: 'expanding' (PIT), 'rolling' (PIT, 252 days), 'full' (LEAK: the stock's whole life)."""
    t = seg.rows
    if how == "expanding":
        lo, hi = seg.start, t
    elif how == "rolling":
        lo, hi = np.maximum(seg.start, t - 251), t
    elif how == "full":
        lo, hi = seg.start, seg.end
    else:
        raise ValueError(how)
    mean, sd, _ = window_stats(seg, x, lo, hi)
    return (x - mean) / sd


def centred_mean(g, seg: Seg, P: np.ndarray, w: int = CENTER_WINDOW) -> np.ndarray:
    """rolling(w, center=True).mean() that stays inside one stock's life: uses (w-1)/2 days of the FUTURE."""
    half = (w - 1) // 2
    lo, hi = np.maximum(seg.start, seg.rows - half), np.minimum(seg.end, seg.rows + half)
    C, Cn = cum(P), cum(np.isfinite(P).astype(float))
    n = Cn[hi + 1, seg.cols] - Cn[lo, seg.cols]
    return (C[hi + 1, seg.cols] - C[lo, seg.cols]) / np.where(n > 0, n, np.nan)


# ---------------------------------------------------------------------------
# signals (functions of a price panel P, the total-return index) and the books that trade them
# ---------------------------------------------------------------------------
def sig_mom(P):          # return from t-125 to t-5: the course's slow momentum, with the skip
    return lag(P, 5) / lag(P, 125) - 1


def sig_hurried(P):      # return from t-125 to t: the same idea without the skip; it contains today's close
    return P / lag(P, 125) - 1


def sig_rev(P):          # minus the last 5 days' return
    return -(P / lag(P, 5) - 1)


SIGNALS = {"mom_120_5": sig_mom, "mom_125_0": sig_hurried, "rev_5": sig_rev}


def universe(g):
    return (g.sid >= 0) & (g.age >= 130)


N_BOOKS = 0                # the Trial Counter for this file: every P&L book scored through book_sharpe


def book_sharpe(g, score: np.ndarray, elig: np.ndarray, execution: str = "t+1_open", every: int = EVERY) -> dict:
    import gtm
    global N_BOOKS
    N_BOOKS += 1
    W = decile_book(np.where(elig, score, np.nan), elig, every)
    p = gtm.pnl_from_weights(g, np.nan_to_num(W), execution)
    from i3_common import tear
    return {"gross": tear(p["gross"])["sharpe"], "net": tear(p["net"])["sharpe"]}


def make_holes(g) -> np.ndarray:
    """Vendor holes: 3% of stock-days with a missing price (seeded). Never on a stock's first or last day (so a fill cannot cross stocks)."""
    rng = np.random.default_rng(3)
    holes = rng.random(g.sid.shape) < HOLE_RATE
    next_same = np.vstack([g.sid[1:] == g.sid[:-1], np.zeros((1, g.sid.shape[1]), bool)])
    return holes & (g.age >= 1) & next_same


def own_history_value(g, seg, P, how: str) -> np.ndarray:
    """Minus the per-stock z-score of log price: 'cheap against its own history'. (The GTM has no such edge, so any Sharpe is a leak.)"""
    return -ts_z(g, seg, np.log(P), how)


# ---------------------------------------------------------------------------
# feature dictionary and grading
# ---------------------------------------------------------------------------
def build_features(g, pit):
    P = g.adjusted_index()
    r = g.r
    f = {}
    f["mom_120_5"] = ("price", sig_mom(P), "LIVE")
    f["mom_60_5"] = ("price", lag(P, 5) / lag(P, 65) - 1, "LIVE")
    f["mom_20_5"] = ("price", lag(P, 5) / lag(P, 25) - 1, "LIVE")
    f["mom_125_0_hurried"] = ("price", sig_hurried(P), "LIVE")
    f["rev_5"] = ("price", sig_rev(P), "LIVE")
    f["rev_1"] = ("price", -(P / lag(P, 1) - 1), "LIVE")
    f["dist_high_120"] = ("price", P / pd.DataFrame(P).rolling(120).max().to_numpy() - 1, "LIVE")
    vol20 = pd.DataFrame(r).rolling(20).std().to_numpy()
    vol60 = pd.DataFrame(r).rolling(60).std().to_numpy()
    f["vol_20"] = ("volatility", vol20, "LIVE")
    f["vol_60"] = ("volatility", vol60, "LIVE")
    f["vol_ratio_20_60"] = ("volatility", vol20 / vol60, "LIVE")
    f["log_cap"] = ("size / liquidity", np.log(g.cap_bn), "LIVE")
    f["log_adv_musd"] = ("size / liquidity", np.log(g.adv_musd), "LIVE")
    f["half_spread_bps"] = ("size / liquidity", g.half_spread_bps.copy(), "LIVE")
    f["rev_5_sector_rel"] = ("cross-sectional relative", sector_demean(sig_rev(P), g.sector, pit & (g.age >= 130)), "LIVE")
    return f


def feature_dictionary(g, pit, elig):
    feats = build_features(g, pit)
    rng = np.random.default_rng(3)
    feats["noise_control"] = ("control", rng.standard_normal(g.r.shape), "LIVE")
    FR = forward_returns(g, [1, 5])
    R1, R5 = FR[1], FR[5]
    R1n, R5n = sector_demean(R1, g.sector), sector_demean(R5, g.sector)
    o_mom, o_rev = np.where(elig, g.true_mom, np.nan), np.where(elig, -g.true_rev, np.nan)
    rows = []
    for name, (fam, X, label) in feats.items():
        X = np.where(elig, X, np.nan)
        a1, a5 = ic_summary(rank_ic(X, R1)), ic_summary(rank_ic(X, R5), overlap=5)
        n1, n5 = ic_summary(rank_ic(X, R1n)), ic_summary(rank_ic(X, R5n), overlap=5)
        rows.append({"feature": name, "family": fam, "label": label, "ic_next_day": round(a1["ic"], 5), "t_next_day": round(a1["t"], 2),
                     "ic_next_5d": round(a5["ic"], 5), "t_next_5d": round(a5["t"], 2), "ic_next_day_neutral_target": round(n1["ic"], 5),
                     "t_next_day_neutral_target": round(n1["t"], 2), "ic_next_5d_neutral_target": round(n5["ic"], 5),
                     "t_next_5d_neutral_target": round(n5["t"], 2),
                     "align_with_planted_momentum": round(float(np.nanmean(rank_ic(X, o_mom)[START:])), 3),
                     "align_with_planted_reversal": round(float(np.nanmean(rank_ic(X, o_rev)[START:])), 3)})
    # the one DIAGNOSTIC-ONLY row: a full-sample transform that is allowed in a plot and never in a model
    seg = Seg(g)
    P = g.adjusted_index()
    X = np.where(elig, ts_z(g, seg, np.log(P), "full"), np.nan)
    a1 = ic_summary(rank_ic(-X, R1))
    rows.append({"feature": "own_history_z_FULL_SAMPLE", "family": "price (diagnostic)", "label": "DIAGNOSTIC-ONLY", "ic_next_day": round(a1["ic"], 5),
                 "t_next_day": round(a1["t"], 2), "ic_next_5d": round(ic_summary(rank_ic(-X, R5), overlap=5)["ic"], 5),
                 "t_next_5d": round(ic_summary(rank_ic(-X, R5), overlap=5)["t"], 2), "ic_next_day_neutral_target": np.nan, "t_next_day_neutral_target": np.nan,
                 "ic_next_5d_neutral_target": np.nan, "t_next_5d_neutral_target": np.nan,
                 "align_with_planted_momentum": round(float(np.nanmean(rank_ic(-X, o_mom)[START:])), 3),
                 "align_with_planted_reversal": round(float(np.nanmean(rank_ic(-X, o_rev)[START:])), 3)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# the leak matrix
# ---------------------------------------------------------------------------
def leak_matrix(g, pit, elig):
    seg = Seg(g)
    P = g.adjusted_index()
    holes = make_holes(g)
    Ph = np.where(holes, np.nan, P)
    P_ff = pd.DataFrame(Ph).ffill().to_numpy()
    P_bf = pd.DataFrame(Ph).bfill().to_numpy()
    P_c = centred_mean(g, seg, P)
    rows = []

    def add(signal, leak, clean_label, leaky_label, clean, leaky):
        rows.append({"signal": signal, "rebalance_every_days": SIGNAL_EVERY[signal], "leak": leak, "clean_version": clean_label, "leaky_version": leaky_label,
                     "gross_sharpe_clean": clean["gross"], "gross_sharpe_leaky": leaky["gross"], "inflation": round(leaky["gross"] - clean["gross"], 2),
                     "abs_distortion": round(abs(leaky["gross"] - clean["gross"]), 2), "net_sharpe_clean": clean["net"], "net_sharpe_leaky": leaky["net"]})

    for name, fn in SIGNALS.items():
        ev = SIGNAL_EVERY[name]

        def bs(score, execution="t+1_open", ev=ev):
            return book_sharpe(g, score, elig, execution, ev)

        clean = bs(fn(P))
        # 1. centred window
        add(name, "centred 21-day window", "trailing price", "centred 21-day mean of price", clean, bs(fn(P_c)))
        # 2. full-sample per-stock z-score vs expanding
        z_exp = bs(ts_z(g, seg, fn(P), "expanding"))
        z_full = bs(ts_z(g, seg, fn(P), "full"))
        add(name, "full-sample z-score", "expanding z-score", "full-sample z-score", z_exp, z_full)
        # 2b. a GLOBAL (panel-wide) full-sample scaler: one mean and one std for everything, future included
        raw = fn(P)
        ok = np.isfinite(raw) & elig
        glob = (raw - np.nanmean(np.where(ok, raw, np.nan))) / np.nanstd(np.where(ok, raw, np.nan))
        add(name, "global full-sample scaler", "no scaler", "panel-wide mean/std, future included", clean, bs(glob))
        # 3. back-fill vs forward-fill, on a price file with holes
        add(name, "back-fill of vendor holes", "forward-fill (3% holes)", "back-fill (3% holes)", bs(fn(P_ff)), bs(fn(P_bf)))
        # 4. same-bar fill
        add(name, "same-bar fill", "trade at next open", "trade at the same close", clean, bs(fn(P), "same_bar"))
    # the own-history signal: only the z-score leak is defined (there is no 'raw' version of a z-score signal)
    exp_ = book_sharpe(g, own_history_value(g, seg, P, "expanding"), elig)
    roll_ = book_sharpe(g, own_history_value(g, seg, P, "rolling"), elig)
    full_ = book_sharpe(g, own_history_value(g, seg, P, "full"), elig)
    add("own_history_value", "full-sample z-score", "expanding z-score", "full-sample z-score", exp_, full_)
    add("own_history_value", "full-sample z-score (vs rolling 252)", "rolling-252 z-score", "full-sample z-score", roll_, full_)
    P_cv = centred_mean(g, seg, P)
    add("own_history_value", "centred 21-day window", "trailing price", "centred 21-day mean of price", exp_,
        book_sharpe(g, -ts_z(g, seg, np.log(P_cv), "expanding"), elig))
    add("own_history_value", "same-bar fill", "trade at next open", "trade at the same close", exp_,
        book_sharpe(g, own_history_value(g, seg, P, "expanding"), elig, "same_bar"))
    return pd.DataFrame(rows), {"hole_rate": HOLE_RATE, "holes": int(holes.sum()), "stock_days": int((g.age >= 1).sum())}


def zscore_decomposition(g, elig):
    """Where does the per-stock full-sample z-score do its damage: the mean it subtracts or the std it divides by? (120/5 momentum, gross.)"""
    seg = Seg(g)
    f = sig_mom(g.adjusted_index())
    t = seg.rows
    rows = []
    stats = {"expanding": window_stats(seg, f, seg.start, t), "full": window_stats(seg, f, seg.start, seg.end)}
    for part in ("mean only", "std only", "mean and std"):
        row = {"part_borrowed_from": part}
        for how, (m, s_, _) in stats.items():
            z = f - m if part == "mean only" else (f / s_ if part == "std only" else (f - m) / s_)
            row[how] = book_sharpe(g, z, elig)["gross"]
        row["change_full_minus_expanding"] = round(row["full"] - row["expanding"], 2)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# truncation test for five ways to standardize (a whole feature -> weights pipeline, a function of g only)
# ---------------------------------------------------------------------------
def pipeline_weights(how: str):
    def fn(g):
        seg = Seg(g)
        P = g.adjusted_index()
        elig = universe(g)
        if how == "none":
            score = sig_mom(P)
        elif how == "cross_sectional_z":
            score = cs_z(np.where(elig, sig_mom(P), np.nan), elig)
        else:
            score = own_history_value(g, seg, P, how)
        return decile_book(np.where(elig, score, np.nan), elig, EVERY)
    return fn


def truncation_table(g):
    rows = []
    for how, label in (("full", "full-sample per-stock z-score (own-history signal)"), ("expanding", "expanding per-stock z-score (own-history signal)"),
                       ("rolling", "rolling-252 per-stock z-score (own-history signal)"), ("cross_sectional_z", "cross-sectional z-score (momentum)"),
                       ("none", "no standardization (momentum)")):
        fn = pipeline_weights(how)
        W = fn(g)
        gap = truncation_gap(fn, g, W)
        rows.append({"standardization": label, "max_abs_weight_difference": float(gap), "passed": bool(gap < 1e-12)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# a toy: what did each z-score know on day 400 of one stock's life?
# ---------------------------------------------------------------------------
def zscore_toy(g):
    seg = Seg(g)
    P = g.adjusted_index()
    lp = np.log(P)
    elig = universe(g)
    # pick the stock-slot with the longest life that rose the most: a vivid trending example
    life = (seg.end - seg.start + 1)[0]
    cand = [i for i in range(g.sid.shape[1]) if life[i] >= 2500]
    i = max(cand, key=lambda j: lp[seg.end[0, j], j] - lp[0, j])
    day = 400
    out = {"slot": int(i), "stock_id": int(g.sid[0, i]), "life_days": int(life[i]), "day": day,
           "log_price_on_day": round(float(lp[day, i]), 4), "log_price_last_day": round(float(lp[seg.end[0, i], i]), 4)}
    for how in ("expanding", "rolling", "full"):
        mean, sd, n = window_stats(seg, lp, *({"expanding": (seg.start, seg.rows), "rolling": (np.maximum(seg.start, seg.rows - 251), seg.rows),
                                               "full": (seg.start, seg.end)}[how]))
        out[how] = {"mean_used": round(float(mean[day, i]), 4), "std_used": round(float(sd[day, i]), 4),
                    "z_on_day": round(float((lp[day, i] - mean[day, i]) / sd[day, i]), 3), "days_of_data_used": int(n[day, i]),
                    "last_day_seen": int({"expanding": day, "rolling": day, "full": seg.end[0, i]}[how])}
    return out


def main():
    g, pit = setup()
    elig = universe(g)

    fd = feature_dictionary(g, pit, elig)
    save_csv("pit_feature_dictionary", fd, index=False)

    lm, meta = leak_matrix(g, pit, elig)
    save_csv("pit_leak_matrix", lm, index=False)

    tt = truncation_table(g)
    save_csv("pit_truncation", tt, index=False)

    zd = zscore_decomposition(g, elig)
    save_csv("pit_zscore_decomposition", zd, index=False)

    toy = zscore_toy(g)
    save_json("pit_zscore_toy", toy)

    head = {
        "universe": "pit & age >= 130; weekly decile long-short (gross exposure 2.0), next open, gross of costs unless stated",
        "leak_matrix_rows": len(lm), "holes": meta,
        "biggest_inflation": lm.sort_values("inflation", ascending=False).head(6)[["signal", "leak", "inflation"]].to_dict("records"),
        "biggest_abs_distortion": lm.sort_values("abs_distortion", ascending=False).head(8)[["signal", "leak", "inflation", "abs_distortion"]].to_dict("records"),
        "zscore_decomposition_mom_120_5": zd.to_dict("records"),
        "largest_abs_distortion_by_leak": lm.groupby("leak").abs_distortion.max().round(2).to_dict(),
        "median_abs_distortion_by_leak": lm.groupby("leak").abs_distortion.median().round(2).to_dict(),
        "truncation": tt.to_dict("records"),
        "trial_counter": {"n_books_scored": int(N_BOOKS), "note": "every P&L book scored in this file (matrix + z-score decomposition); a diagnostic table, no winner is selected from it; N shown for honesty"},
        "feature_dictionary_n": len(fd),
        "course1_cross_check": {"mom_125_5_gross_sharpe": 1.32},
    }
    assert abs(lm[(lm.signal == "mom_120_5") & (lm.leak == "same-bar fill")].gross_sharpe_clean.iloc[0] - 1.32) < 1e-9
    save_json("pit_scaling", head)

    pd.set_option("display.width", 250)
    print(fd[["feature", "family", "label", "ic_next_day", "t_next_day", "ic_next_5d", "t_next_5d", "align_with_planted_momentum", "align_with_planted_reversal"]].to_string())
    print(lm[["signal", "leak", "gross_sharpe_clean", "gross_sharpe_leaky", "inflation", "net_sharpe_clean", "net_sharpe_leaky"]].to_string())
    print(tt.to_string())
    print(zd.to_string())
    print(toy)


if __name__ == "__main__":
    main()
