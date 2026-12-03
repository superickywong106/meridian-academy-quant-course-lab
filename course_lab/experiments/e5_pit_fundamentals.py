"""E5.5 experiment: SYNTHETIC earnings with publication lags and restatements, and four ways to join them to prices.

*** The Ground-Truth Market has no fundamentals. Everything about "earnings" below is a small SYNTHETIC extension built inside this file
*** (seeded, illustrative, NOT real data, NOT calibrated to any real company). The prices underneath are the GTM, seed 3.

Run (system Python is enough: numpy + pandas):
    python3 course_lab/experiments/e5_pit_fundamentals.py

The synthetic world (all parameters are printed into the JSON):
  * every stock has a fiscal quarter end every 63 trading days;
  * it REPORTS that quarter `lag` trading days later (uniform 20-35), after the close at 16:30;
  * the report carries a standardised surprise s ~ N(0,1);
  * the market is efficient about it: it reacts ONCE, in the next overnight return, by +/- 2% per sigma of surprise (no drift afterwards, so there is
    NO tradable earnings edge by construction: anything a backtest finds in this table is a join artefact);
  * 12% of quarters are later RESTATED (40-120 trading days after the first report) to s' = s + N(0,1); the market reacts again, 2% per sigma of the change.
Four signals, each = latest known surprise, cross-sectionally standardised, top decile long / bottom decile short, rebalanced every 21 days, T+1 open, gross:
  honest_first_reported   usable from the first decision close AFTER the report time (known_at), never updated
  honest_latest_vintage   same, but restatements update the number when they are published
  join_on_period_end      the column called `date` holds the quarter end; the number is attached to prices from the quarter end   (LEAK)
  join_latest_value       a "latest value" API: the final restated number attached from the first report                          (LEAK)
Plus the as-of trap: "latest published row" is not "latest quarter" when an old quarter is restated after a newer one is published.

Outputs (course_lab/outputs/L1/e5/):
  pit_fundamentals.json      parameters, lags, the four Sharpe/CAGR results in the canonical world, the 20-world summary, the stale-row count
  pit_sharpe_by_world.csv    gross Sharpe of each signal in each of 20 synthetic worlds (seeds 1-20)
  pit_event_study.csv        mean return (bps) by day relative to the report, high-surprise minus low-surprise: the reaction is ONE overnight jump
  pit_earnings_sample.csv    the first rows of the synthetic earnings table (the on-screen table)
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB)
import gtm  # noqa: E402
import strategies as S  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L1", "e5")
START = 252
SEED_EARN = 55
P = dict(quarter_days=63, lag_lo=20, lag_hi=35, p_restate=0.12, restate_lo=40, restate_hi=120, jump_per_sigma=0.02, report_time="16:30")


def make_earnings(g: gtm.GTM, seed: int = SEED_EARN) -> pd.DataFrame:
    """The synthetic earnings table. One row per (stock, quarter): period end, report day, surprise, optional restatement."""
    rng = np.random.default_rng(seed)
    T = len(g.dates)
    ev = g.events
    first = ev[ev.event == "ipo"].set_index("stock_id")["day"]
    last = ev[ev.event.str.startswith("delist")].set_index("stock_id")["day"]
    rows = []
    for sid in first.index:
        d0, d1 = int(first[sid]), int(last.get(sid, T - 1))
        slot = int(np.where(g.sid[d0] == sid)[0][0])
        quarters = []
        k = 1
        while P["quarter_days"] * k <= d1:
            p = P["quarter_days"] * k
            k += 1
            if p < d0 + 21:
                continue                                              # seasoning: a stock needs a month of history before its first quarter end counts
            lag = int(rng.integers(P["lag_lo"], P["lag_hi"] + 1))
            s = float(rng.standard_normal())
            restated = bool(rng.random() < P["p_restate"])
            rlag = int(rng.integers(P["restate_lo"], P["restate_hi"] + 1))
            s2 = s + float(rng.standard_normal())
            d = p + lag
            if d + 1 > d1:
                continue                                              # delisted before it could report
            quarters.append(dict(p=p, d=d, s=s, restated=restated, rlag=rlag, s2=s2))
        used = {q["d"] for q in quarters}                              # one publication per stock per timestamp: no ties for an as-of join to break
        for q in quarters:
            r = None
            if q["restated"]:
                r = q["d"] + q["rlag"]
                while r in used:
                    r += 1
                if r + 1 <= d1:
                    used.add(r)
                else:
                    r = None
            rows.append(dict(stock_id=int(sid), slot=slot, period_end_day=q["p"], report_day=q["d"], surprise=round(q["s"], 4),
                             restated_day=r, restated_surprise=round(q["s2"], 4) if r is not None else np.nan))
    e = pd.DataFrame(rows).sort_values(["report_day", "stock_id"]).reset_index(drop=True)
    e["period_end"] = g.dates[e.period_end_day.to_numpy()]
    e["known_at"] = g.dates[e.report_day.to_numpy()] + pd.Timedelta(hours=16, minutes=30)
    rd = e.restated_day.fillna(-1).astype(int).to_numpy()
    e["restated_known_at"] = pd.to_datetime(np.where(rd >= 0, g.dates[np.clip(rd, 0, T - 1)] + pd.Timedelta(hours=16, minutes=30), np.datetime64("NaT")))
    return e


def with_reactions(g: gtm.GTM, e: pd.DataFrame) -> gtm.GTM:
    """Copy of the GTM whose overnight returns carry the market's one-off reaction to each report and each restatement."""
    r, ron = g.r.copy(), g.r_on.copy()
    c = P["jump_per_sigma"]

    def bump(day: int, slot: int, jump: float) -> None:
        ron[day, slot] = (1 + ron[day, slot]) * (1 + jump) - 1
        r[day, slot] = (1 + r[day, slot]) * (1 + jump) - 1

    for row in e.itertuples():
        bump(row.report_day + 1, row.slot, float(np.clip(c * row.surprise, -0.25, 0.25)))
        if row.restated_day is not None and not pd.isna(row.restated_day):
            bump(int(row.restated_day) + 1, row.slot, float(np.clip(c * (row.restated_surprise - row.surprise), -0.25, 0.25)))
    return dataclasses.replace(g, r=r, r_on=ron)


def build_signals(g: gtm.GTM, e: pd.DataFrame) -> dict[str, np.ndarray]:
    T, N = g.r.shape
    out = {k: np.full((T, N), np.nan) for k in ("honest_first_reported", "honest_latest_vintage", "join_on_period_end", "join_latest_value", "naive_latest_published_row")}
    last = g.events[g.events.event.str.startswith("delist")].set_index("stock_id")["day"]
    for (sid, slot), grp in e.groupby(["stock_id", "slot"]):
        end = int(last.get(sid, T - 1)) + 1
        grp = grp.sort_values("period_end_day")
        # (1) first reported, usable from the first decision close after the 16:30 report
        _fill(out["honest_first_reported"], slot, [(row.report_day + 1, row.surprise) for row in grp.itertuples()], end)
        # (2) latest vintage of the latest quarter, as published
        kn = []
        for row in grp.itertuples():
            kn.append((row.report_day + 1, row.period_end_day, row.surprise))
            if not pd.isna(row.restated_day):
                kn.append((int(row.restated_day) + 1, row.period_end_day, row.restated_surprise))
        kn.sort()
        cur_p, cur_v, seq = -1, np.nan, []
        for day, pe, v in kn:
            if pe >= cur_p:
                cur_p, cur_v = pe, v
                seq.append((day, v))
        _fill(out["honest_latest_vintage"], slot, seq, end)
        # (2b) the as-of trap: whatever row was PUBLISHED last, even if it restates an old quarter
        _fill(out["naive_latest_published_row"], slot, [(day, v) for day, pe, v in kn], end)
        # (3) the column called `date` holds the period end: the report is attached from the quarter end
        _fill(out["join_on_period_end"], slot, [(row.period_end_day, row.surprise) for row in grp.itertuples()], end)
        # (4) a "latest value" API: the final (restated) number, attached from the first report
        _fill(out["join_latest_value"], slot, [(row.report_day + 1, row.restated_surprise if not pd.isna(row.restated_day) else row.surprise) for row in grp.itertuples()], end)
    return out


def _fill(arr: np.ndarray, slot: int, steps: list[tuple[int, float]], end: int) -> None:
    steps = sorted(steps, key=lambda x: x[0])                       # stable: same-day steps keep the order they were given in
    for j, (day, v) in enumerate(steps):
        nxt = steps[j + 1][0] if j + 1 < len(steps) else end
        arr[day:min(nxt, end), slot] = v


def zscore_rows(x: np.ndarray, universe: np.ndarray) -> np.ndarray:
    z = np.where(universe & np.isfinite(x), x, np.nan)
    mu, sd = np.nanmean(z, axis=1, keepdims=True), np.nanstd(z, axis=1, keepdims=True)
    return np.where(np.isfinite(z), (z - mu) / np.where(sd > 0, sd, np.nan), np.nan)


SIGNALS = ("honest_first_reported", "honest_latest_vintage", "join_on_period_end", "join_latest_value")
SEEDS = list(range(1, 21))


def run_signals(g, gs, pit, e, names=SIGNALS):
    sig = build_signals(g, e)
    res = {}
    for name in names:
        z = zscore_rows(sig[name], pit)
        w = S.decile_long_short(np.nan_to_num(z, nan=0.0), pit & np.isfinite(z), frac=0.1, rebalance_every=21, gross=2.0)
        p = gtm.pnl_from_weights(gs, w, "t+1_open")
        res[name] = gtm.stats(p["gross"], start=START)
        res[name]["annual_turnover_x"] = round(float(p["turnover"][START:].mean() * 252), 1)
    return res, sig


def main() -> None:
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)

    # 1. twenty synthetic worlds: the honest join should scatter around zero, the leaky join should not
    table = {}
    for seed in SEEDS:
        e = make_earnings(g, seed)
        res, _ = run_signals(g, with_reactions(g, e), pit, e)
        table[seed] = {k: v["sharpe"] for k, v in res.items()}
    df = pd.DataFrame(table).T
    summary = {k: {"mean": round(float(df[k].mean()), 2), "sd": round(float(df[k].std()), 2), "min": float(df[k].min()), "max": float(df[k].max())} for k in SIGNALS}
    print("20 SYNTHETIC WORLDS, gross Sharpe by signal\n", df.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
    # canonical seed by rule (not by taste): the world whose HONEST first-reported Sharpe is closest to the 20-world mean
    canon = int((df["honest_first_reported"] - df["honest_first_reported"].mean()).abs().idxmin())
    print(f"canonical earnings seed (honest Sharpe closest to the 20-world mean {df['honest_first_reported'].mean():.2f}): {canon}")

    # 2. the canonical world in detail
    e = make_earnings(g, canon)
    gs = with_reactions(g, e)
    res, sig = run_signals(g, gs, pit, e)
    print(f"\nsynthetic earnings: {len(e):,} stock-quarters for {e.stock_id.nunique()} stocks; restated: {int(e.restated_day.notna().sum())} ({100 * e.restated_day.notna().mean():.1f}%)")
    lags = (e.report_day - e.period_end_day)
    print(f"report lag in trading days: min {lags.min()} / median {int(lags.median())} / max {lags.max()}")
    for name, r_ in res.items():
        print(f"  {name:<28} gross Sharpe {r_['sharpe']:>5.2f}  CAGR {r_['cagr_pct']:>6.1f}%  maxDD {r_['max_dd_pct']:>6.1f}%")

    # the as-of trap: how often does "latest published row" disagree with "latest quarter"?
    a, b = sig["naive_latest_published_row"][START:], sig["honest_latest_vintage"][START:]
    both = np.isfinite(a) & np.isfinite(b)
    wrong = both & ~np.isclose(a, b)
    n_old = 0
    for sid, grp in e.groupby("stock_id"):
        grp = grp.sort_values("period_end_day")
        rep = grp.report_day.to_numpy(); rs = grp.restated_day.to_numpy(dtype=float)
        n_old += int(sum(1 for i in range(len(grp) - 1) if not np.isnan(rs[i]) and rs[i] > rep[i + 1]))
    stale = {"stock_days_with_a_value": int(both.sum()), "stock_days_where_latest_published_row_is_not_latest_quarter": int(wrong.sum()),
             "share_pct": round(100 * float(wrong.sum() / both.sum()), 2), "old_quarters_restated_after_the_next_quarter_was_published": n_old}
    print("as-of trap:", stale)

    # event study around the report: high-surprise minus low-surprise, bps by day relative to the report day (day 0 = published after the close)
    hi, lo = e[e.surprise > e.surprise.quantile(0.8)], e[e.surprise < e.surprise.quantile(0.2)]
    rows = []
    for k in range(-5, 11):
        def mean_ret(df_):
            d = df_.report_day.to_numpy() + k
            ok = (d >= 0) & (d < len(g.dates))
            return float(np.nanmean(gs.r[d[ok], df_.slot.to_numpy()[ok]])) * 1e4
        rows.append({"day_relative_to_report": k, "high_surprise_bps": round(mean_ret(hi), 1), "low_surprise_bps": round(mean_ret(lo), 1),
                     "high_minus_low_bps": round(mean_ret(hi) - mean_ret(lo), 1)})
    es = pd.DataFrame(rows).set_index("day_relative_to_report")
    print("\nEVENT STUDY (bps)"); print(es.to_string())

    os.makedirs(OUT, exist_ok=True)
    es.to_csv(os.path.join(OUT, "pit_event_study.csv"))
    df.index.name = "earnings_seed"
    df.to_csv(os.path.join(OUT, "pit_sharpe_by_world.csv"))
    sample = e[["stock_id", "period_end", "known_at", "surprise", "restated_known_at", "restated_surprise"]].head(8).copy()
    sample.to_csv(os.path.join(OUT, "pit_earnings_sample.csv"), index=False, float_format="%.4f")
    out = {
        "label": "SYNTHETIC earnings extension built inside e5_pit_fundamentals.py; the Ground-Truth Market has no fundamentals",
        "parameters": P, "canonical_earnings_seed": canon, "seed_rule": "the world (of seeds 1-20) whose honest first-reported Sharpe is closest to the 20-world mean",
        "table": {"stock_quarters": len(e), "stocks": int(e.stock_id.nunique()), "restated_quarters": int(e.restated_day.notna().sum()),
                  "restated_share_pct": round(100 * float(e.restated_day.notna().mean()), 1),
                  "report_lag_trading_days": {"min": int(lags.min()), "median": int(lags.median()), "max": int(lags.max())}},
        "canonical_world_gross_results_t1_open_decile_long_short": res,
        "twenty_worlds_gross_sharpe_summary": summary,
        "as_of_trap": stale,
        "event_study_peak": {"day_after_report": int(es.high_minus_low_bps.idxmax()), "bps": float(es.high_minus_low_bps.max()),
                             "high_bps": float(es.loc[int(es.high_minus_low_bps.idxmax()), "high_surprise_bps"]), "low_bps": float(es.loc[int(es.high_minus_low_bps.idxmax()), "low_surprise_bps"])},
    }
    with open(os.path.join(OUT, "pit_fundamentals.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)


if __name__ == "__main__":
    main()
