"""I7.1: execution styles. What a participation cap costs a slow signal and a fast one, and the shapes of the four schedules.

Run:   python3 course_lab/experiments/i7_execution.py      (numpy + pandas, about 40 s)

What it does
  A. Participation cap in daily terms ([SIM]). A cap c means: no name trades more than c x ADV in a day; the rest of the order
     is carried to the next day (a working order, the daily-bar version of POV). Run at AUM = US$20m (synthetic dollars) on
       - the 120/5 weekly momentum book (slow: ranking 95% unchanged after a week; I3.1), and
       - the planted 5-day reversal book, rebalanced daily (fast: its ranking is unrelated to itself a week later; I3.1).
     Outputs per cap: gross Sharpe (what the signal keeps), net Sharpe with spread only (the factory's costs), the tracking gap
     against the paper book (how much of the book is not the book you designed), the share of order dollars finished on the first
     day and the 95th-percentile days to finish. Impact is deliberately NOT charged here: the square-root formula has no speed term, while Almgren et al. find
     slower execution cheaper (their Table 3, R3 section 2.1 #5), so the benefit of patience is something you must measure in your own
     fills. This script measures the other side of the trade: what patience costs, in days to finish and in tracking gap against the paper book.
  B. Four schedules for one parent order of 6% of a day's volume on an ILLUSTRATIVE U-shaped intraday volume curve (78 five-minute bars):
     market (all in the first bar), TWAP (equal slices), VWAP (slices proportional to expected volume), POV 10% (10% of each bar's volume
     until done). Pure arithmetic: no randomness, no price model.  [ILLUSTRATIVE] shapes only.
  C. Copies the participation facts for the momentum book at three AUMs from i7_capacity.py's output (the I7.1 cold open).

Outputs (course_lab/outputs/L2/i7/)
  execution_caps.csv         A: book x cap
  execution_schedules.csv    B: bar, volume share, cumulative share done for each style
  execution_summary.json     headline numbers
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from i7_common import OUT, START, CostEngine, adv_prev, decile_weights, mean_annual_pct, momentum_scores, run_fills, save_csv, save_json, setup, sharpe
import gtm  # noqa: E402
from factory import FactoryConfig  # noqa: E402
from factory.parts import Reversal  # noqa: E402

AUM = 20.0                                  # US$ m, synthetic dollars
CAPS = (None, 0.20, 0.10, 0.05, 0.02)


def capped_book(g, panel, target: np.ndarray, aum: float, cap: float | None) -> np.ndarray:
    """Executed book when no name trades more than cap x ADV per day; the remainder is carried (a working order)."""
    T, N = target.shape
    adv = adv_prev(g)
    h = np.zeros((T, N))
    cur = np.zeros(N)
    for t in range(T):
        tgt = target[t - 1] if t >= 1 else np.zeros(N)
        gap = tgt - cur
        if cap is not None:
            lim = cap * adv[t] / aum                          # largest trade as a fraction of AUM
            gap = np.clip(gap, -lim, lim)
        cur = cur + gap
        same = np.ones(N, bool) if t == 0 else (g.sid[t] == g.sid[t - 1])
        cur = np.where(panel.pit[t] & same, cur, 0.0)
        h[t] = cur
    return h


def run_book(g, panel, h):
    w = np.vstack([h[1:], np.zeros((1, h.shape[1]))])
    return gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0)


def main():
    g, panel = setup()
    scores = momentum_scores(panel)
    books = {"momentum_weekly": decile_weights(panel, scores, every=5)}
    rev_feat = Reversal(5).compute(panel)
    books["reversal_5d_daily"] = decile_weights(panel, rev_feat, every=1)
    adv = adv_prev(g)
    rows = []
    for name, W in books.items():
        paper = capped_book(g, panel, W, AUM, None)
        eng = CostEngine(g, paper)
        q = (eng.traded * AUM / adv)[START:]
        tr = eng.traded[START:]
        m = tr > 1e-12
        for cap in CAPS:
            h = paper if cap is None else capped_book(g, panel, W, AUM, cap)
            p = run_book(g, panel, h)
            days = np.ceil(q[m] / cap) if cap else np.ones(m.sum())
            wts = tr[m]
            order = np.argsort(days)
            cum = np.cumsum(wts[order]) / wts.sum()
            p95_days = float(days[order][np.searchsorted(cum, 0.95)])
            rows.append({"book": name, "cap_pct_adv": 0 if cap is None else int(cap * 100), "gross_sharpe": sharpe(p["gross"]), "net_sharpe_spread_only": sharpe(p["net"]),
                         "net_mean_pct": mean_annual_pct(p["net"]),
                         "tracking_gap_vs_paper_book": float(np.abs(h[START:] - paper[START:]).sum(axis=1).mean() / np.abs(paper[START:]).sum(axis=1).mean()),
                         "share_order_dollars_done_day1": float(wts[days <= 1].sum() / wts.sum()), "p95_days_to_finish_dollars": p95_days})
    caps = pd.DataFrame(rows)
    save_csv("execution_caps", caps)

    # --- B. schedules on an illustrative U-shaped volume curve ---
    K = 78
    x = (np.arange(K) - (K - 1) / 2) / ((K - 1) / 2)
    v = 1 + 3 * x ** 2
    v = v / v.sum()                                              # share of the day's volume in each 5-minute bar
    order_share = 0.06                                           # parent order = 6% of the day's volume
    market = np.zeros(K); market[0] = 1.0
    twap = np.full(K, 1.0 / K)
    vwap = v.copy()
    pov = np.minimum(0.10 * v, np.maximum(order_share - np.concatenate([[0], np.cumsum(0.10 * v)[:-1]]), 0)) / order_share
    sched = pd.DataFrame({"bar": np.arange(1, K + 1), "volume_share": v, "market_cum": np.cumsum(market), "twap_cum": np.cumsum(twap),
                          "vwap_cum": np.cumsum(vwap), "pov10_cum": np.cumsum(pov)})
    assert abs(sched.pov10_cum.iloc[-1] - 1.0) < 1e-12 and abs(sched.vwap_cum.iloc[-1] - 1.0) < 1e-12
    finish_bar_pov = int(sched[sched.pov10_cum >= 1 - 1e-12].bar.iloc[0])
    save_csv("execution_schedules", sched)

    part = pd.read_csv(os.path.join(OUT, "capacity_participation.csv"))
    summary = {"aum_musd": AUM, "caps": caps.to_dict("records"),
               "schedule": {"bars": K, "order_pct_of_day_volume": order_share * 100, "pov10_finishes_at_bar": finish_bar_pov,
                            "pov10_finishes_at_share_of_day": float(sched.bar.iloc[finish_bar_pov - 1] / K),
                            "volume_in_first_and_last_12_bars_pct": float((v[:12].sum() + v[-12:].sum()) * 100),
                            "volume_share_first_bar_pct": float(v[0] * 100), "volume_share_mid_bar_pct": float(v[K // 2] * 100)},
               "participation_momentum_book": part.to_dict("records")}
    save_json("execution_summary", summary)
    pd.set_option("display.width", 200)
    print(caps.round(3).to_string(index=False))
    print(sched.iloc[[0, 5, 11, 25, 38, 51, 65, 77]].round(3).to_string(index=False))
    print(summary["schedule"])
    print(part.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
