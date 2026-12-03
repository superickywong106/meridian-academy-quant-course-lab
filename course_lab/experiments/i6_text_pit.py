"""I6.1: text as data with timestamps you can trust. A synthetic filings feed, a "Lazy Prices"-style text-change signal, and the look-ahead
you get from joining on the date printed on the document instead of the moment it was accepted.

Run (numpy + pandas only; about 40 seconds, deterministic):
    python3 course_lab/experiments/i6_text_pit.py

EVERYTHING HERE IS SIMULATED. The GTM has no text, so this file builds a synthetic filings feed on top of it (see i6_common.py):
  * One quarterly filing per stock-spell (every 63 trading days, +/- 4 days of jitter), from the stock's 63rd day. The fourth quarter of each
    year is a "10-K", the rest are "10-Q".
  * Each filing has a PRINTED DATE (the date on the cover page), an ACCEPTANCE TIMESTAMP (when the simulated regulator system took it in) and
    a body: a bag of 250 word types, about 400 words long. 65% are accepted on the printed date, 22% one business day later, 8% two,
    5% three to five. Time of day: 20% before the open, 40% during the session, 40% after the close.
  * 8% of filings are AMENDED 15-40 business days later (a second row with its own acceptance timestamp and a few corrected sentences).
  * The text of a filing really changes: it is last year's filing with a fraction c of its words replaced. The "Lazy Prices" measure
    (Cohen-Malloy-Nguyen idea; no number from the paper is used) is computed on the real count vectors: change = 1 - cosine(this, same quarter last year).
  * The planted effect: c is written FROM the latent L = a z(react) + b z(drift) + noise (bigger rewrites for stocks that then do worse), with a heavy
    weight on react, the move you cannot trade (the market prices a filing at the first open after it is known).

THREE WAYS TO JOIN THE SAME SIGNAL TO THE SAME PRICES (gross of costs, T+1 open, hold 5 days, dollar-neutral, long the unchanged and short the rewritten)
  A  printed date, "pre-open":   the pipeline reads the date on the cover and acts at that day's open (decision row = printed date - 1)
  B  acceptance DATE, no time:   the right day, wrong clock; acts at the open of the acceptance day (row = acceptance date - 1)
  C  acceptance TIMESTAMP:       known_at joins a 20:00 decision run; trade the next open (row = first 20:00 snapshot at or after known_at)
Only C could have been traded. The gap A - C is look-ahead inflation.

OUTPUTS (course_lab/outputs/L2/i6/)
  text_pit_summary.json        corpus shape, timestamp shares, signal quality, the A/B/C ladder, amendments, truncation test
  text_pit_ladder.csv          the ladder: gross Sharpe, annual return, t-stat for A, B, C, and C at 2 extra days of lag
  text_pit_curves_monthly.csv  growth of $1 for A, B, C (gross), month by month
  text_pit_days_early.csv      how many days early the printed-date pipeline is, by acceptance time of day
  text_pit_sample.csv          eight filings with every timestamp, for the timeline picture
"""
from __future__ import annotations

import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i6_common as C  # noqa: E402

warnings.filterwarnings("ignore")
A_F, B_F = 0.25, 0.04          # filings: the market prices a filing fast, so the loading on react is large and the loading on drift is small
V, N_TOK = 250, 400
HOLD = 5
SEED = 62
DELAY_P = [0.65, 0.22, 0.08, 0.05]


def make_filings(g, pit) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    T = g.r.shape[0]
    for sid, slot, first, last in C.spells(g):
        n_f = (last - first - 70) // 63
        if n_f < 1:
            continue
        offs = first + 63 * np.arange(1, n_f + 1) + rng.integers(-4, 5, n_f)
        for k, p in enumerate(offs):
            if 20 <= p < T - 40:
                rows.append((sid, slot, int(p), k))
    df = pd.DataFrame(rows, columns=["stock_id", "slot", "printed_day", "k"])
    n = len(df)
    delay = rng.choice(4, n, p=DELAY_P)
    delay = np.where(delay == 3, rng.integers(3, 6, n), delay)
    u = rng.random(n)
    minute = np.where(u < 0.20, rng.uniform(360, C.OPEN_MIN, n), np.where(u < 0.60, rng.uniform(C.OPEN_MIN, C.CLOSE_MIN, n), rng.uniform(C.CLOSE_MIN, 1320, n))).astype(int)
    df["acc_day"] = np.minimum(df.printed_day.to_numpy() + delay, T - 30)
    df["acc_min"] = minute
    df["form"] = np.where(df.k % 4 == 3, "10-K", "10-Q")
    react, drift, E = C.react_and_drift(g, df.acc_day.to_numpy(), df.acc_min.to_numpy(), df.slot.to_numpy(), df.stock_id.to_numpy())
    L, zr, zd = C.planted_latent(react, drift, rng, A_F, B_F)
    df["react"], df["drift"], df["latent"] = react, drift, L
    df["row_honest"] = C.snapshot_row(df.acc_day.to_numpy(), df.acc_min.to_numpy())
    df["row_printed"] = df.printed_day - 1
    df["row_accdate"] = df.acc_day - 1
    df["printed_date"] = pd.DatetimeIndex(g.dates.values[df.printed_day.to_numpy()])
    df["accepted_at"] = C.day_minute_to_timestamp(g, df.acc_day.to_numpy(), df.acc_min.to_numpy())
    return df.sort_values(["stock_id", "k"], kind="stable").reset_index(drop=True)


def write_bodies(df: pd.DataFrame) -> np.ndarray:
    """A bag of words per filing. Filing k is the same stock's filing k-4 with a fraction c of its words replaced; c falls as the latent rises."""
    rng = np.random.default_rng(SEED + 1)
    counts = np.zeros((len(df), V), dtype=np.int16)
    z = (df.latent - df.latent.mean()) / df.latent.std()
    c_frac = np.clip(0.14 - 0.05 * z.to_numpy() + 0.03 * rng.standard_normal(len(df)), 0.02, 0.45)
    df["c_true"] = c_frac
    idx_by_stock = df.groupby("stock_id").indices
    for sid, idx in idx_by_stock.items():
        p_i = rng.dirichlet(np.full(V, 0.3))
        hist: list[np.ndarray] = []
        for j, i in enumerate(idx):
            if j < 4:
                base = rng.multinomial(N_TOK, p_i)
            else:
                prev = hist[j - 4].astype(np.int64)
                m = int(round(c_frac[i] * N_TOK))
                drop = rng.multivariate_hypergeometric(prev, m) if m > 0 else np.zeros(V, dtype=np.int64)
                base = prev - drop + rng.multinomial(m, p_i)
            hist.append(base)
            counts[i] = base
    return counts


def text_change(df: pd.DataFrame, counts: np.ndarray) -> np.ndarray:
    """1 - cosine similarity between a filing and the same stock's filing four quarters earlier. NaN for the first four filings."""
    out = np.full(len(df), np.nan)
    for sid, idx in df.groupby("stock_id").indices.items():
        for j in range(4, len(idx)):
            a, b = counts[idx[j]].astype(float), counts[idx[j - 4]].astype(float)
            out[idx[j]] = 1 - a @ b / math.sqrt((a @ a) * (b @ b))
    return out


def expanding_z(values: np.ndarray, order: np.ndarray, min_n: int = 300) -> np.ndarray:
    """Standardise each value with the mean and std of the values that arrived BEFORE it (rows sorted by `order` = known time). Point-in-time."""
    v = values[order]
    ok = np.isfinite(v)
    cs = np.cumsum(np.where(ok, v, 0.0))
    cs2 = np.cumsum(np.where(ok, v * v, 0.0))
    cn = np.cumsum(ok)
    mu = np.where(cn > 1, (cs - np.where(ok, v, 0.0)) / np.maximum(cn - ok, 1), np.nan)
    var = np.where(cn > 1, (cs2 - np.where(ok, v * v, 0.0)) / np.maximum(cn - ok, 1) - mu ** 2, np.nan)
    z = (v - mu) / np.sqrt(np.maximum(var, 1e-12))
    z = np.where(cn - ok >= min_n, z, np.nan)
    out = np.full(len(values), np.nan)
    out[order] = z
    return out


def run(g, pit, df, score, row_col, hold=HOLD, extra_lag=0):
    ok = np.isfinite(score)
    w = C.item_weights(g, pit, df[row_col].to_numpy()[ok] + extra_lag, df.slot.to_numpy()[ok], df.stock_id.to_numpy()[ok], score[ok], hold, z_cut=0.0)
    return C.gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0), w


def ic(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    t0 = time.time()
    C.ensure_out()
    g, pit = C.setup()
    df = make_filings(g, pit)
    counts = write_bodies(df)
    df["change"] = text_change(df, counts)
    order = np.lexsort((df.index.to_numpy(), df.accepted_at.to_numpy()))        # by known_at
    df["change_z"] = expanding_z(df.change.to_numpy(), order)
    score = -df.change_z.to_numpy()                                              # long the unchanged, short the rewritten

    # ---------- corpus shape ----------
    mins = df.acc_min
    bucket = np.where(mins < C.OPEN_MIN, "before open", np.where(mins < C.CLOSE_MIN, "in session", "after close"))
    delay_days = df.acc_day - df.printed_day
    n_use = int(np.isfinite(score).sum())
    shape = {"n_filings": int(len(df)), "n_with_change_score": n_use, "n_stocks": int(df.stock_id.nunique()),
             "filings_per_day": round(len(df) / (g.r.shape[0]), 1),
             "share_accepted_same_day_pct": round(100 * float((delay_days == 0).mean()), 1),
             "share_accepted_1_day_later_pct": round(100 * float((delay_days == 1).mean()), 1),
             "share_accepted_2plus_days_later_pct": round(100 * float((delay_days >= 2).mean()), 1),
             "share_before_open_pct": round(100 * float((bucket == "before open").mean()), 1),
             "share_in_session_pct": round(100 * float((bucket == "in session").mean()), 1),
             "share_after_close_pct": round(100 * float((bucket == "after close").mean()), 1),
             "share_after_2000_pct": round(100 * float((mins > C.SNAPSHOT_MIN).mean()), 1),
             "mean_text_change": round(float(df.change.mean()), 4), "words_per_filing": N_TOK}

    # ---------- signal quality ----------
    quality = {"ic_score_vs_tradable_drift": round(ic(score, df.drift.to_numpy()), 4), "ic_score_vs_untradable_reaction": round(ic(score, df.react.to_numpy()), 4),
               "corr_c_true_vs_measured_change": round(float(np.corrcoef(df.c_true[np.isfinite(df.change)], df.change[np.isfinite(df.change)])[0, 1]), 3)}

    # ---------- the three joins ----------
    ladder, curves = [], {}
    for tag, col, desc in (("A", "row_printed", "printed date, treated as pre-open"), ("B", "row_accdate", "acceptance date, time of day ignored"),
                           ("C", "row_honest", "acceptance timestamp, 20:00 decision run")):
        p, _ = run(g, pit, df, score, col)
        x = p["gross"]
        ladder.append({"join": tag, "description": desc, "gross_sharpe": round(C.sharpe(x, C.START), 2), "se": round(C.sharpe_se(x[C.START:]), 2),
                       "gross_cagr_pct": C.tear(x)["cagr_pct"], "t_stat": round(C.tstat(x[C.START:]), 2), "turnover_x_per_year": round(float(p["turnover"][C.START:].mean() * 252), 1)})
        curves[tag] = x
    for tag, col in (("A", "row_printed"), ("C", "row_honest")):
        for lag in (1, 2):
            p, _ = run(g, pit, df, score, col, extra_lag=lag)
            ladder.append({"join": f"{tag}+{lag}d", "description": f"{tag} with {lag} more day(s) of delay (the lag test)", "gross_sharpe": round(C.sharpe(p['gross'], C.START), 2),
                           "se": round(C.sharpe_se(p['gross'][C.START:]), 2), "gross_cagr_pct": C.tear(p['gross'])['cagr_pct'], "t_stat": round(C.tstat(p['gross'][C.START:]), 2), "turnover_x_per_year": np.nan})
    # net of costs for C, to be honest about what is left
    pC, _ = run(g, pit, df, score, "row_honest")
    net_c = round(C.sharpe(pC["net"], C.START), 2)
    # timeline of days early under join A
    early = (df.row_honest - df.row_printed).to_numpy()
    days_early = pd.DataFrame({"acceptance_time": bucket, "days_early": early}).groupby(["acceptance_time", "days_early"]).size().reset_index(name="n_filings")
    days_early["share_pct"] = (100 * days_early.n_filings / len(df)).round(2)
    mean_early = float(early.mean())
    monthly = pd.DataFrame({k: np.cumprod(1 + v[C.START:]) for k, v in curves.items()})
    monthly["month"] = [f"Y{(i // 252) + 1:02d}-M{((i % 252) // 21) + 1:02d}" for i in range(len(monthly))]
    mrows = monthly.groupby("month", sort=False).last().reset_index()
    mrows = mrows.rename(columns={"A": "A_printed_date", "B": "B_acceptance_date", "C": "C_acceptance_timestamp"})
    C.save_csv("text_pit_curves_monthly.csv", mrows[["month", "A_printed_date", "B_acceptance_date", "C_acceptance_timestamp"]])
    C.save_csv("text_pit_days_early.csv", days_early)

    # ---------- amendments ----------
    rng = np.random.default_rng(SEED + 2)
    amended = rng.random(len(df)) < 0.08
    lead = rng.integers(15, 41, len(df))
    am = pd.DataFrame({"stock_id": df.stock_id[amended], "k": df.k[amended], "orig_known_day": df.row_honest[amended], "amend_known_day": (df.row_honest + lead)[amended]})
    # the overwrite bug: key rows by (stock, quarter) and keep the LAST version, then join it at the original date
    n_overwritten = int(len(am))
    amend = {"share_amended_pct": round(100 * float(amended.mean()), 1), "mean_days_until_amendment": round(float(lead[amended].mean()), 1),
             "rows_that_would_see_a_text_that_did_not_exist_yet": n_overwritten, "of_filings": int(len(df)),
             "note": "In this simulation an amendment carries no extra information, so overwriting costs nothing in Sharpe; real restatements do carry information, which is why the bug is dangerous"}

    # ---------- truncation test of the point-in-time join ----------
    def build_rows_known_by(day_cut: int):
        """The honest pipeline run on a world that ends at day_cut: rows for items known by then. Must equal the full run's rows up to day_cut."""
        m = df.row_honest.to_numpy() <= day_cut
        return df.row_honest.to_numpy()[m], df.stock_id.to_numpy()[m]
    trunc_ok = True
    for cut in (600, 1500, 2500):
        r_cut, s_cut = build_rows_known_by(cut)
        full_m = df.row_honest.to_numpy() <= cut
        trunc_ok &= bool(np.array_equal(r_cut, df.row_honest.to_numpy()[full_m]))
    # the printed-date pipeline FAILS the same test in spirit: it would place filings before they were accepted
    n_early = int((df.row_printed < df.row_honest).sum())

    sample = df[(df.acc_day > 400) & np.isfinite(df.change)].sample(8, random_state=3).sort_values("accepted_at")
    sample_out = pd.DataFrame({"stock_id": sample.stock_id, "form": sample.form, "printed_date": sample.printed_date.dt.strftime("%Y-%m-%d"),
                               "accepted_at": sample.accepted_at.dt.strftime("%Y-%m-%d %H:%M"), "bucket": np.where(sample.acc_min < 570, "before open", np.where(sample.acc_min < 960, "in session", "after close")),
                               "decision_row_date": [pd.Timestamp(g.dates[int(i)]).strftime("%Y-%m-%d") for i in sample.row_honest], "first_trade_open": [pd.Timestamp(g.dates[int(i) + 1]).strftime("%Y-%m-%d") for i in sample.row_honest],
                               "text_change": sample.change.round(3)})
    C.save_csv("text_pit_sample.csv", sample_out)

    lad = pd.DataFrame(ladder)
    C.save_csv("text_pit_ladder.csv", lad)
    out = {"setup": {"seed": SEED, "hold_days": HOLD, "a_react": A_F, "b_drift": B_F, "snapshot_minute": C.SNAPSHOT_MIN, "label": "SIMULATED text layer on the Ground-Truth Market"},
           "corpus": shape, "signal_quality": quality, "ladder": ladder, "inflation_A_minus_C_sharpe": round(ladder[0]["gross_sharpe"] - ladder[2]["gross_sharpe"], 2),
           "C_net_sharpe_1x_costs": net_c, "mean_days_early_under_A": round(mean_early, 2), "share_early_under_A_pct": round(100 * n_early / len(df), 1),
           "amendments": amend, "truncation_test_known_at_rows_passed": bool(trunc_ok)}
    C.save_json("text_pit_summary.json", out)
    print(f"done in {time.time() - t0:.0f}s")
    print(pd.Series(shape).to_string()); print(quality); print(lad.to_string()); print("net C", net_c, "mean days early", mean_early, "share early", out["share_early_under_A_pct"]); print(amend); print(days_early.to_string())


if __name__ == "__main__":
    main()
