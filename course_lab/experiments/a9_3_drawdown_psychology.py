"""A9.3 experiment: how long do realistic drawdowns last for the live book, and what does abandoning them cost?

Run (numpy + pandas only; about 20 seconds, deterministic):
    python3 course_lab/experiments/a9_3_drawdown_psychology.py

Part A  Duration. The E4.4 / sharpe_math.json method (normal i.i.d. daily returns, 10 years of 252 days, 2,000 paths, rng seed 5) with the DESK'S own numbers read
        from outputs/L3/a3/book_summary.json: net Sharpe 1.064, volatility 9.50%. Plus a block bootstrap (21-day blocks) of the desk's actual daily returns (telemetry file),
        and the one actual path (max drawdown -14.6%, longest underwater 469 days).
Part B  Behaviour on 1,000 paths (seed 5), 10 years, common random numbers, at true Sharpe 1.064 (the desk), 0.5 and 0.0 (nothing there). Arms:
        hold            no rule
        ladder          PRE-COMMITTED, mechanical, on the account's drawdown from its own peak: >= 5% -> 0.75x risk, >= 8% -> 0.5x, >= 12% -> 0x for a 21-day review,
                        then restart at 0.5x (a re-stop needs 15%). Risk steps back up only when drawdown is 2 points inside the line. The lines are [ILLUSTRATIVE].
        quit_X_return   ad hoc: sell everything when drawdown from own peak reaches X% (X = 5, 10, 15, 20), come back when the strategy makes a new high ("when it is safe")
        quit_X_forever  ad hoc: sell everything at X% and never return
        double_down     ad hoc: 2x risk while the drawdown from own peak is 10% or worse, "to get back to flat"
Everything is SIMULATED; the ladder lines are ILLUSTRATIVE teaching inputs. Not investment advice.

Outputs (course_lab/outputs/L3/a9/):
  a9_3_dd_duration.csv     Part A: median and bad-luck (90th percentile) drawdown depth and underwater days, chance of 10/15/20% drawdowns; normal MC, bootstrap, actual path
  a9_3_arms.csv            Part B: terminal wealth, drawdown and share-below-hold for every arm and true Sharpe
  a9_3_quit_stats.csv      Part B, Sharpe 1.064: for each quit threshold, how many paths quit, the loss locked in, and whether the strategy then made a new high
  a9_3_sample_path.csv     one illustrative path (the 90th-percentile-worst drawdown path) for hold, ladder and quit_10_return
  a9_3_summary.json        headline numbers
"""
import json
import os

import numpy as np
import pandas as pd

import a9_common as C

NPATH_A, NPATH_B, YEARS, SEED = 2000, 1000, 10, 5
N = YEARS * 252
LADDER = {"reduce": (0.05, 0.75), "halve": (0.08, 0.50), "stop": (0.12, 0.0), "review_days": 21, "restart": 0.5, "restop": 0.15, "hysteresis": 0.02}


def dd_stats(r):
    """r: (paths, days) daily returns. Returns per-path max drawdown and longest underwater run."""
    w = np.cumprod(1 + r, axis=1)
    peak = np.maximum.accumulate(np.maximum(w, 1.0), axis=1)
    dd = w / peak - 1
    run = np.zeros(r.shape[0], int)
    longest = np.zeros(r.shape[0], int)
    for t in range(r.shape[1]):
        run = np.where(dd[:, t] < 0, run + 1, 0)
        longest = np.maximum(longest, run)
    return dd.min(axis=1), longest


def ladder_level(dd, stop_line):
    return np.where(dd >= stop_line, 0.0, np.where(dd >= LADDER["halve"][0], LADDER["halve"][1], np.where(dd >= LADDER["reduce"][0], LADDER["reduce"][1], 1.0)))


def run_hold(r):
    w = np.cumprod(1 + r, axis=1)
    return w


def run_ladder(r):
    P, n = r.shape
    W = np.ones(P); peak = np.ones(P); m = np.ones(P); stopped = np.zeros(P, int); resumed = np.zeros(P, bool)
    out = np.empty((P, n)); mult = np.empty((P, n))
    for t in range(n):
        W = W * (1 + m * r[:, t]); out[:, t] = W; mult[:, t] = m
        peak = np.maximum(peak, W)
        dd = 1 - W / peak
        stop_line = np.where(resumed, LADDER["restop"], LADDER["stop"][0])
        down = ladder_level(dd, stop_line)
        up = ladder_level(dd + LADDER["hysteresis"], stop_line)
        in_stop = m == 0
        m_new = np.where(down < m, down, np.maximum(m, up))
        stopped = np.where(in_stop, stopped + 1, 0)
        back = in_stop & (stopped >= LADDER["review_days"])
        m_new = np.where(in_stop, np.where(back, LADDER["restart"], 0.0), m_new)
        resumed = resumed | back
        m = m_new
    return out, mult


def run_quit(r, X, forever):
    P, n = r.shape
    U = np.cumprod(1 + r, axis=1)                           # the strategy itself (what "hold" earns)
    W = np.ones(P); peak = np.ones(P); inn = np.ones(P, bool); target = np.zeros(P)
    out = np.empty((P, n)); quits = np.zeros(P, int); locked = np.full(P, np.nan); first_quit_day = np.full(P, -1)
    Upk = np.ones(P)
    for t in range(n):
        W = np.where(inn, W * (1 + r[:, t]), W); out[:, t] = W
        Upk = np.maximum(Upk, U[:, t])
        peak = np.where(inn, np.maximum(peak, W), peak)
        dd = 1 - W / peak
        q = inn & (dd >= X)
        if q.any():
            first = q & (quits == 0)
            locked[first] = -dd[first]; first_quit_day[first] = t
            quits += q
            target = np.where(q, Upk, target)
            inn = np.where(q, False, inn)
        if not forever:
            re = (~inn) & (U[:, t] >= target) & (quits > 0)
            inn = inn | re
            peak = np.where(re, W, peak)
    return out, quits, locked, first_quit_day, U


def run_double(r):
    P, n = r.shape
    W = np.ones(P); peak = np.ones(P); out = np.empty((P, n)); m = np.ones(P)
    for t in range(n):
        W = np.maximum(W * (1 + m * r[:, t]), 0.0); out[:, t] = W
        peak = np.maximum(peak, W)
        m = np.where(1 - W / peak >= 0.10, 2.0, 1.0)
    return out


def summarize(w, name, sharpe_true, hold_final):
    peak = np.maximum.accumulate(np.maximum(w, 1.0), axis=1)
    dd = (w / peak - 1).min(axis=1)
    fin = w[:, -1]
    return {"true_sharpe": sharpe_true, "arm": name, "median_final_x": float(np.median(fin)), "p10_final_x": float(np.percentile(fin, 10)),
            "p90_worst_dd_pct": float(100 * np.percentile(dd, 10)), "median_max_dd_pct": float(100 * np.median(dd)),
            "prob_dd_20_pct": float(100 * (dd <= -0.20).mean()), "prob_dd_50_pct": float(100 * (dd <= -0.50).mean()),
            "share_below_hold_pct": float(100 * (fin < hold_final - 1e-12).mean())}


def main():
    desk = json.load(open(os.path.join(C.LAB, "outputs", "L3", "a3", "book_summary.json")))["desk"]
    S, VOL = desk["desk_net_sharpe"], desk["desk_vol_pct"] / 100
    # ------------------------------------------------ Part A
    rng = np.random.default_rng(SEED)
    r = S * VOL / 252 + VOL / np.sqrt(252) * rng.standard_normal((NPATH_A, N))
    worst, longest = dd_stats(r)
    A = [{"method": "normal MC (E4.4 method)", "paths": NPATH_A, "median_max_dd_pct": 100 * np.median(worst), "bad_luck_p90_dd_pct": 100 * np.percentile(worst, 10),
          "prob_dd_10": 100 * (worst <= -0.10).mean(), "prob_dd_15": 100 * (worst <= -0.15).mean(), "prob_dd_20": 100 * (worst <= -0.20).mean(),
          "median_longest_underwater_days": float(np.median(longest)), "p90_longest_underwater_days": float(np.percentile(longest, 90))}]
    dr = C.desk_daily_returns()
    rng2 = np.random.default_rng(SEED)
    blocks = 21
    nb = N // blocks
    starts = rng2.integers(0, len(dr) - blocks, size=(NPATH_A, nb))
    rb = np.concatenate([dr[starts + k][:, :, None] for k in range(blocks)], axis=2).reshape(NPATH_A, nb * blocks)
    wb, lb = dd_stats(rb)
    A.append({"method": "block bootstrap of the desk's daily returns (21-day blocks)", "paths": NPATH_A, "median_max_dd_pct": 100 * np.median(wb), "bad_luck_p90_dd_pct": 100 * np.percentile(wb, 10),
              "prob_dd_10": 100 * (wb <= -0.10).mean(), "prob_dd_15": 100 * (wb <= -0.15).mean(), "prob_dd_20": 100 * (wb <= -0.20).mean(),
              "median_longest_underwater_days": float(np.median(lb)), "p90_longest_underwater_days": float(np.percentile(lb, 90))})
    A.append({"method": "the one actual desk path (12 years)", "paths": 1, "median_max_dd_pct": 100 * C.max_dd(dr), "bad_luck_p90_dd_pct": np.nan, "prob_dd_10": np.nan, "prob_dd_15": np.nan,
              "prob_dd_20": np.nan, "median_longest_underwater_days": float(C.longest_underwater(dr)), "p90_longest_underwater_days": np.nan})
    C.save_csv("a9_3_dd_duration", pd.DataFrame(A))

    # ------------------------------------------------ Part B
    rng = np.random.default_rng(SEED)
    Z = rng.standard_normal((NPATH_B, N))
    rows, quitrows, sample = [], [], None
    for s_true in (S, 0.5, 0.0):
        r = s_true * VOL / 252 + VOL / np.sqrt(252) * Z
        hold = run_hold(r)
        hf = hold[:, -1]
        rows.append(summarize(hold, "hold", s_true, hf))
        lad, mult = run_ladder(r)
        rows.append(summarize(lad, "ladder (pre-committed)", s_true, hf))
        for X in (0.05, 0.10, 0.15, 0.20):
            wq, quits, locked, fqd, U = run_quit(r, X, False)
            rows.append(summarize(wq, f"quit at {int(X * 100)}%, return at new high", s_true, hf))
            wf, quits_f, _, _, _ = run_quit(r, X, True)
            rows.append(summarize(wf, f"quit at {int(X * 100)}%, never return", s_true, hf))
            if abs(s_true - S) < 1e-9:
                hit = quits > 0
                made_high = np.array([(U[i, fqd[i]:].max() >= U[i, :fqd[i] + 1].max()) if hit[i] else False for i in range(NPATH_B)])
                days_to_high = []
                for i in np.where(hit)[0]:
                    pk = U[i, :fqd[i] + 1].max()
                    after = np.where(U[i, fqd[i]:] >= pk)[0]
                    if len(after):
                        days_to_high.append(int(after[0]))
                quitrows.append({"quit_at_pct": int(X * 100), "paths_that_quit_pct": 100 * float(hit.mean()), "median_loss_locked_in_pct": 100 * float(np.nanmedian(locked)),
                                 "quitters_whose_strategy_made_a_new_high_pct": 100 * float(made_high[hit].mean()) if hit.any() else np.nan,
                                 "median_days_from_quit_to_new_high": float(np.median(days_to_high)) if days_to_high else np.nan,
                                 "median_final_hold_x": float(np.median(hf[hit])), "median_final_quit_return_x": float(np.median(wq[hit, -1])), "median_final_quit_forever_x": float(np.median(wf[hit, -1]))})
        wd = run_double(r)
        rows.append(summarize(wd, "double down at 10% ('get back to flat')", s_true, hf))
        if abs(s_true - S) < 1e-9:
            peak = np.maximum.accumulate(np.maximum(hold, 1.0), axis=1)
            dd = (hold / peak - 1).min(axis=1)
            idx = int(np.argsort(dd)[int(0.10 * NPATH_B)])             # the 90th-percentile-worst drawdown path
            wq10, _, _, _, _ = run_quit(r, 0.10, False)
            step = 5
            sample = pd.DataFrame({"day": np.arange(0, N, step) + 1, "hold": hold[idx, ::step], "ladder": lad[idx, ::step], "ladder_risk_x": mult[idx, ::step], "quit_10_return": wq10[idx, ::step]})
            sample_dd = float(100 * dd[idx])
    arms = pd.DataFrame(rows)
    C.save_csv("a9_3_arms", arms)
    qs = pd.DataFrame(quitrows)
    C.save_csv("a9_3_quit_stats", qs)
    C.save_csv("a9_3_sample_path", sample)
    sel = arms[np.isclose(arms.true_sharpe, S)].set_index("arm")
    summ = {"desk_net_sharpe": S, "desk_vol_pct": 100 * VOL, "paths_A": NPATH_A, "paths_B": NPATH_B, "years": YEARS, "seed": SEED, "ladder_ILLUSTRATIVE": LADDER,
            "partA": A, "sample_path_max_dd_pct": sample_dd, "arms_at_desk_sharpe": json.loads(sel.to_json(orient="index")), "quit_stats": json.loads(qs.to_json(orient="records")),
            "label": "SIMULATED; ILLUSTRATIVE ladder; not investment advice"}
    C.save_json("a9_3_summary", summ)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(A).round(1).to_string())
    print(arms.round(2).to_string())
    print(qs.round(2).to_string())


if __name__ == "__main__":
    main()
