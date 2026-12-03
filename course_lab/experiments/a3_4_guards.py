"""A3.4 - Adaptive allocation and the guards against whipsaw, with a static allocation as the null.

Run (numpy + pandas; about 15 s, deterministic):
    python3 course_lab/experiments/a3_4_guards.py

Sleeves and mechanics as in a3_3_budgets.py (mom, trend, mkt; volatility budgets; multiplier m_k = vol budget / trailing 60-day vol, decided on a rebalance day, held as share counts).
Total volatility budget 12% (static split 6 / 3 / 3 = shares 50 / 25 / 25). Allocation decisions are made every 21 days.
Adaptive rule (the one an assistant writes): target share a_k proportional to max(trailing 126-day Sharpe of sleeve k, 0); if all are zero, the static split.
Guards, parameters FIXED BEFORE THE RUN (no tuning, N = 6 rules x 2 worlds = 12):
  raw           the adaptive rule as is
  shrink        a = 0.5 static + 0.5 raw target
  cap           each share may move at most 10 points per decision
  dwell         after any change, no further change for 63 days
  hysteresis    act only if the largest gap between target and current share exceeds 15 points; then move to the target
  all_guards    shrink + cap + dwell + hysteresis together
  static        the null: 50 / 25 / 25 forever
Two worlds:
  W_sim      the sleeves as simulated: every edge is constant, so adaptive allocation can only chase noise
  W_decay    SIMULATED decay (stylised, not a measurement): the momentum sleeve's mean return is removed linearly between evaluation days 1,200 and 1,700 (edge gone from 1,700 on),
             r' = r - (1 - d(t)) x mean(r over Y01-Y12), same volatility, same costs. Here a good allocator SHOULD move away from momentum.
Metrics: net Sharpe at 1x and 2x costs (2x doubles the sleeves' trading cost and the cost of moving capital), capital moved per year (sum of |change in share| / 2 x total budget, in units of NAV),
allocation round trips (a sleeve's share raised by more than 5 points and cut back by more than 5 within 3 decisions, or the reverse), and the average return of the sleeve in the 21 days after its share was raised.
Outputs (course_lab/outputs/L3/a3/)
  grd_results.csv       one row per world x rule
  grd_alloc_monthly.csv month-by-month shares of the momentum sleeve for raw, all_guards, static in both worlds
  grd_summary.json      headline numbers;  trials_a3_4.jsonl the registry (fixed clock)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
from a3_common import START  # noqa: E402

TOTAL_VOL = 0.12
STATIC = np.array([0.5, 0.25, 0.25])
EVERY = 21
CAP_PTS, DWELL, BAND, SHRINK = 0.10, 63, 0.15, 0.5
CAP_M = 3.0
RULES = ["static", "raw", "shrink", "cap", "dwell", "hysteresis", "all_guards"]


def tvol(x, win=60):
    return pd.Series(x).rolling(win, min_periods=40).std().to_numpy() * np.sqrt(252)


def trailing_sharpe(R, t, win=126):
    seg = R[max(t - win + 1, 0):t + 1]
    sd = seg.std(axis=0, ddof=1)
    return np.where(sd > 0, seg.mean(axis=0) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)


def raw_target(R, t):
    sr = np.clip(trailing_sharpe(R, t), 0, None)
    return sr / sr.sum() if sr.sum() > 0 else STATIC.copy()


def allocate(R, rule):
    """Daily share a[t, k], decided at the close of a decision day t (t % EVERY == 0) and held."""
    T = len(R)
    a = np.zeros((T, 3))
    cur = STATIC.copy()
    last_change = -10 ** 6
    for t in range(T):
        if t % EVERY == 0 and t >= START - 126:
            if rule != "static":
                tgt = raw_target(R, t)
                if rule in ("shrink", "all_guards"):
                    tgt = SHRINK * STATIC + (1 - SHRINK) * tgt
                new = cur.copy()
                if rule == "hysteresis" or rule == "all_guards":
                    if np.abs(tgt - cur).max() > BAND:
                        new = tgt
                elif rule == "dwell":
                    if t - last_change >= DWELL:
                        new = tgt
                else:
                    new = tgt
                if rule == "all_guards" and t - last_change < DWELL:
                    new = cur.copy()
                if rule in ("cap", "all_guards"):
                    step = new - cur
                    big = np.abs(step).max()
                    new = cur + step * min(1.0, CAP_PTS / big) if big > 0 else cur       # scale the whole move: the shares still add to 1 and none moves more than the cap
                if np.abs(new - cur).max() > 1e-9:
                    last_change = t
                cur = new
        a[t] = cur
    return a


def run_world(R, cost_bps, a, cost_mult=1.0):
    T = len(R)
    names = ["mom", "trend", "mkt"]
    V = np.column_stack([tvol(R[:, j]) for j in range(3)])
    m = np.zeros((T, 3))
    cur = np.zeros(3)
    for t in range(T):
        if t % EVERY == 0:
            tgt = TOTAL_VOL * a[t] / np.where(V[t] > 0.01, V[t], np.nan)
            cur = np.where(np.isfinite(tgt), np.minimum(tgt, CAP_M), 0.0)
        m[t] = cur
    held = np.vstack([np.zeros((1, 3)), m[:-1]])
    gross = (held * R).sum(axis=1)
    dm = np.abs(np.diff(np.vstack([np.zeros((1, 3)), held]), axis=0))
    cb = np.array([cost_bps[k] for k in names]) / 1e4
    extra = (dm * cb * cost_mult).sum(axis=1)
    # sleeve trading cost scales with the multiplier: R already contains its 1x cost at multiplier 1; for 2x add one more copy of the cost, estimated from the 1x/0x gap
    return gross - extra, extra, held


def main() -> None:
    w = C.world()
    reg = C.fresh_registry("a3_4")
    R1 = w.sleeve_returns(1.0, full=True).to_numpy()
    R2 = w.sleeve_returns(2.0, full=True).to_numpy()
    cost_bps = w.realloc_cost_bps()
    mu = R1[START:, 0].mean()
    d = np.clip((np.arange(len(R1)) - START - 1200) / 500.0, 0, 1)         # 0 until eval day 1200, 1 from 1700
    def decay(R):
        out = R.copy()
        out[:, 0] = R[:, 0] - d * mu
        return out
    worlds = {"W_sim": (R1, R2), "W_decay": (decay(R1), decay(R2))}
    rows, alloc_rows, summ = [], [], {}
    for wn, (Ra, Rb) in worlds.items():
        res = {}
        for rule in RULES:
            a = allocate(Ra, rule)
            net1, ex1, held = run_world(Ra, cost_bps, a, 1.0)
            net2, _, _ = run_world(Rb, cost_bps, a, 2.0)
            n1, n2 = net1[START:], net2[START:]
            shares = a[START:][EVERY - 1::EVERY]                      # share in force at the end of each month... after each decision day
            dec = a[np.arange(((START - 126) // EVERY + 1) * EVERY, len(a), EVERY)]
            chg = np.diff(dec, axis=0)
            moved = np.abs(chg).sum(axis=1).sum() / 2 / ((len(Ra) - START) / 252)
            trips = 0
            for j in range(3):
                dj = chg[:, j]
                for i in range(len(dj)):
                    if abs(dj[i]) > 0.05:
                        for k in range(i + 1, min(i + 4, len(dj))):
                            if dj[k] * dj[i] < 0 and abs(dj[k]) > 0.05:
                                trips += 1
                                break
            # what happened to a sleeve after its share was raised: its own unit return over the next 21 days
            after_up, after_dn = [], []
            tdays = np.arange(((START - 126) // EVERY + 1) * EVERY, len(a), EVERY)
            for i in range(1, len(tdays)):
                t = tdays[i]
                if t + 21 >= len(Ra):
                    break
                for j in range(3):
                    dj = a[t, j] - a[t - EVERY, j]
                    fut = Ra[t + 1:t + 22, j].sum() * 100
                    if dj > 0.02:
                        after_up.append(fut)
                    elif dj < -0.02:
                        after_dn.append(fut)
            res[rule] = n1
            rows.append({"world": wn, "rule": rule, "net_sharpe": C.sharpe(n1), "net_sharpe_2x_costs": C.sharpe(n2), "max_dd_pct": C.qk.max_drawdown(n1) * 100,
                         "capital_moved_per_year_nav": moved, "realloc_cost_bps_per_year": ex1[START:].mean() * 252 * 1e4, "round_trips": trips,
                         "decisions_with_a_change": int((np.abs(chg).max(axis=1) > 1e-9).sum()), "avg_21d_return_pct_after_raise": float(np.mean(after_up)) if after_up else np.nan,
                         "avg_21d_return_pct_after_cut": float(np.mean(after_dn)) if after_dn else np.nan, "n_raises": len(after_up), "n_cuts": len(after_dn),
                         "avg_share_mom": float(a[START:, 0].mean()), "min_share_mom": float(a[START:, 0].min()), "max_share_mom": float(a[START:, 0].max())})
            C.log_trial(reg, "A3.4", f"{wn}_{rule}", C.sharpe(n1), role="allocation rule", world=wn)
            if rule in ("raw", "all_guards", "static"):
                for i in range(0, len(a) - START, EVERY):
                    alloc_rows.append({"world": wn, "rule": rule, "eval_day": i, "share_mom": a[START + i, 0], "share_trend": a[START + i, 1], "share_mkt": a[START + i, 2]})
    df = pd.DataFrame(rows)
    C.save_csv("grd_results", df.round(4))
    C.save_csv("grd_alloc_monthly", pd.DataFrame(alloc_rows).round(4))
    ok, msg = reg.verify()
    C.save_json("grd_summary", {"results": df.round(4).to_dict("records"), "params": {"total_vol": TOTAL_VOL, "static": STATIC.tolist(), "cap_pts": CAP_PTS, "dwell_days": DWELL, "hysteresis_pts": BAND, "shrink": SHRINK, "decision_every": EVERY,
                                                                                      "decay_mean_daily_return_removed": float(mu), "decay_from_eval_day": 1200, "decay_to_eval_day": 1700},
                                "registry": {"rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}})
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(3).to_string()); print(msg)


if __name__ == "__main__":
    main()
