"""I4.5 experiment: event-driven strategies with point-in-time discipline.

Run (numpy + pandas only; about 2 minutes, deterministic; every run goes through course_lab/factory with a fixed-clock registry):
    python3 course_lab/experiments/i4_events.py

THE GROUND-TRUTH MARKET HAS NO EVENTS. So this file builds a SIMULATED EXTENSION, seeded and labelled, on a COPY of the market:

  quarterly earnings events   every stock announces every 63 days (random phase, +-2 days of jitter). The period ENDS 30-50 days earlier.
  timestamp                   half the announcements come BEFORE the open (pre), half AFTER the close (post). The reaction day R is the first day whose OPEN
                              can trade on the news: R = A for pre, R = A + 1 for post.
  surprise s                  standard normal, known at the announcement
  planted effects             a JUMP in the overnight return at the open of R: 1.5 * 0.018 * s (about 2.7% per 1-sigma surprise), and a POST-EVENT DRIFT:
                              0.02 * 0.018 * s per day for the 20 days after R (about 0.72% per 1-sigma surprise in total). Both are teaching assumptions.
Decision day D (the close at which weights are decided; the T+1 rule then fills at the NEXT open) under three joins of the same surprise to the same prices:
  J1 period end         D = the quarter end, hold 63 days            (the column called `date`; the surprise is not known for 30-50 days)
  J2 announcement date  D = A for every event, hold 20 days          (right day, no time of day: post-close events are 'known' a day early)
  J3 timestamp          D = R, hold 20 days                          (known_at honoured: this is the honest join)
Strategy (all three): while an event's window is open, hold it at a FIXED 3% of capital, long if the surprise is >= +1.28, short if <= -1.28 (the top and bottom 10% of
surprises); total gross capped at 1.9. Entered once, left once: an event book that re-ranked the open events every day would trade more. Factory costs 1x with a 2x sweep.
Also here: an event study (average signed abnormal return by event day under three alignments) and a calendar-effect null check on the market itself.
Outputs (course_lab/outputs/L2/i4/): events_ladder.csv events_study_alignments.csv events_calendar_null.json events_summary.json fam_events.csv trials_i4_5.jsonl
Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT  # noqa: E402
from factory import FactoryConfig, FeatureCache, Strategy, evaluate, panel_from_gtm  # noqa: E402
from factory.contracts import Panel  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.parts import DecileLongShort, PassThrough  # noqa: E402
from factory.testing import perturbation_gap  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")
SIGMA0 = 0.018
PARAMS = dict(jump=1.5, drift=0.02, drift_days=20, quarter=63, seed=23, lag_range=(30, 50))
HOLD_HONEST, HOLD_PERIOD_END = 20, 63


def build_world(g, seed: int | None = None, p: dict = PARAMS):
    """Returns (modified GTM copy, events DataFrame). The event table is what a data vendor would give you: period_end, announce_day, timing, surprise."""
    rng = np.random.default_rng(p["seed"] if seed is None else seed)
    T, N = g.r.shape
    a_on = 0.4
    ev = []
    phase = rng.integers(0, p["quarter"], N)
    plag = rng.integers(p["lag_range"][0], p["lag_range"][1] + 1, N)
    r_on, r_id = g.r_on.copy(), g.r_id.copy()
    for i in range(N):
        A = phase[i] + p["quarter"] * np.arange(0, T // p["quarter"] + 1) + rng.integers(-2, 3, T // p["quarter"] + 1)
        for a in A:
            if a < 5 or a >= T - 2:
                continue
            s = float(rng.standard_normal())
            post = bool(rng.random() < 0.5)
            R = a + 1 if post else a
            if R >= T or g.sid[a, i] < 0 or g.age[a, i] < 20 or g.sid[R, i] != g.sid[a, i]:
                continue
            ev.append((i, int(g.sid[a, i]), int(a - plag[i]), int(a), "post" if post else "pre", int(R), s))
            # the jump: overnight return at the open of R
            r_on[R, i] = (1 + r_on[R, i]) * (1 + p["jump"] * SIGMA0 * s) - 1
            # the drift: the 20 days after R, same stock only
            for k in range(1, p["drift_days"] + 1):
                t = R + k
                if t >= T or g.sid[t, i] != g.sid[R, i]:
                    break
                ext = p["drift"] * SIGMA0 * s
                r_on[t, i] = (1 + r_on[t, i]) * (1 + a_on * ext) - 1
                r_id[t, i] = (1 + r_id[t, i]) * (1 + (1 - a_on) * ext) - 1
    events = pd.DataFrame(ev, columns=["slot", "stock_id", "period_end", "announce_day", "timing", "reaction_day", "surprise"])
    r = np.where(g.age >= 1, (1 + r_on) * (1 + r_id) - 1, np.nan)
    g2 = dataclasses.replace(g, r=r, r_on=r_on, r_id=r_id)
    return g2, events


def decision_day(events: pd.DataFrame, join: str) -> np.ndarray:
    if join == "period_end":
        return events.period_end.to_numpy()
    if join == "announce_date":
        return events.announce_day.to_numpy()
    if join == "timestamp":
        return events.reaction_day.to_numpy()
    raise ValueError(join)


def active_surprise(events: pd.DataFrame, join: str, hold: int, shape: tuple) -> np.ndarray:
    """T x N array: the event's surprise on the days (close of D .. D + hold - 1) while its window is open, NaN otherwise. Row t is known by the close of t."""
    T, N = shape
    out = np.full((T, N), np.nan)
    D = decision_day(events, join)
    for d, i, s in zip(D, events.slot.to_numpy(), events.surprise.to_numpy()):
        lo, hi = max(int(d), 0), min(int(d) + hold, T)
        if lo < hi:
            out[lo:hi, i] = s
    return out


@dataclass(frozen=True)
class EventBook:
    """Portfolio: each open event is held at `size` of capital, long if score >= thr, short if <= -thr. Gross is scaled down if it would pass `max_gross`."""
    thr: float = 1.28
    size: float = 0.03
    max_gross: float = 1.9

    @property
    def gross_cap(self) -> float:
        return 2.0

    def weights(self, ctx, scores: np.ndarray) -> np.ndarray:
        s = np.nan_to_num(scores)
        w = np.where(s >= self.thr, self.size, np.where(s <= -self.thr, -self.size, 0.0)) * ctx.universe
        gross = np.abs(w).sum(axis=1, keepdims=True)
        return w * np.minimum(1.0, self.max_gross / np.maximum(gross, 1e-12))


@dataclass(frozen=True)
class EventFeature:
    join: str
    hold: int
    world: str = "events"
    version: str = "1"
    lookback: int = 1
    _data: Any = None

    @property
    def name(self) -> str:
        return f"surprise_{self.join}_hold{self.hold}__known_at_le_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"join": self.join, "hold": self.hold, "world": self.world}

    def compute(self, panel: Panel) -> np.ndarray:
        return np.where(panel.pit, np.array(self._data, dtype=float), np.nan)


def event_strategy(events: pd.DataFrame, shape: tuple, join: str, hold: int, thr: float = 1.28, world: str = "events") -> Strategy:
    f = EventFeature(join, hold, world=world, _data=active_surprise(events, join, hold, shape))
    return Strategy(name=f"event_{join}_hold{hold}_thr{thr:g}" + ("" if world == "events" else f"_{world}"), features=(f,), signal=PassThrough(f.name), portfolio=EventBook(thr=thr), family="event")


def study(g, events: pd.DataFrame, zero: np.ndarray, beta: np.ndarray, ks=range(-5, 21)) -> np.ndarray:
    """Average signed abnormal return (bps) by event day for events with |surprise| >= 1: AR = r - beta * market, times sign(surprise)."""
    T = g.r.shape[0]
    big = np.abs(events.surprise.to_numpy()) >= 1.0
    acc = np.zeros(len(list(ks)))
    cnt = np.zeros(len(list(ks)))
    for z, i, s in zip(zero[big], events.slot.to_numpy()[big], events.surprise.to_numpy()[big]):
        for q, k in enumerate(ks):
            t = int(z) + k
            if 1 <= t < T and np.isfinite(g.r[t, i]) and g.sid[t, i] == g.sid[min(max(int(z), 0), T - 1), i]:
                acc[q] += np.sign(s) * (g.r[t, i] - np.nan_to_num(beta[t - 1, i], nan=1.0) * g.mkt[t])
                cnt[q] += 1
    return 1e4 * acc / np.maximum(cnt, 1)


def calendar_null(g, n_perm: int = 1000, seed: int = 5) -> dict:
    """Is there a calendar effect in the market factor? Buckets: 5 weekdays, 12 calendar months, turn of the month (last day + first 3 days). N = 18 tests.
    The dates are synthetic labels, no effect is planted. For each bucket: t-stat of its mean daily return against all other days. Null: shuffle the labels."""
    dates = g.dates[START:]
    x = g.mkt[START:]
    labels = {f"weekday_{d}": np.asarray(dates.dayofweek == d) for d in range(5)}
    labels.update({f"month_{m:02d}": np.asarray(dates.month == m) for m in range(1, 13)})
    ser = dates.to_series()
    month_end = np.asarray(ser.groupby([dates.year, dates.month]).transform("max") == ser)
    first3 = np.asarray(ser.groupby([dates.year, dates.month]).cumcount() < 3)
    labels["turn_of_month"] = month_end | first3

    def tstats(lab):
        out = {}
        for k, m in lab.items():
            a, b = x[m], x[~m]
            out[k] = (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return out

    obs = tstats(labels)
    best = max(obs, key=lambda k: abs(obs[k]))
    rng = np.random.default_rng(seed)
    maxes = []
    for _ in range(n_perm):
        perm = rng.permutation(len(x))
        maxes.append(max(abs(v) for v in tstats({k: m[perm] for k, m in labels.items()}).values()))
    maxes = np.array(maxes)
    return {"n_tests": len(labels), "best_bucket": best, "best_t": round(float(obs[best]), 2), "best_mean_bps_vs_rest": round(1e4 * float(x[labels[best]].mean() - x[~labels[best]].mean()), 1),
            "naive_p_value": round(2 * (1 - 0.5 * (1 + math.erf(abs(obs[best]) / math.sqrt(2)))), 4), "share_of_shuffles_with_a_best_bucket_at_least_this_good_pct": round(100 * float((maxes >= abs(obs[best])).mean()), 1),
            "median_best_t_under_the_null": round(float(np.median(maxes)), 2), "buckets_with_abs_t_over_2": int(sum(abs(v) > 2 for v in obs.values())), "expected_over_2_by_chance": round(0.05 * len(labels), 1)}


def main() -> None:
    import json
    import time
    t0 = time.time()
    reg = C.fresh_registry("i4_5")
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    panel0 = GTMData().load(cfg)
    g = panel0.g
    g2, events = build_world(g)
    pw = panel_from_gtm(g2)
    shape = g.r.shape
    ev_win = events[(events.reaction_day >= START)]
    out: dict = {"n_events": int(len(events)), "share_post_close_pct": round(100 * float((events.timing == "post").mean()), 1),
                 "period_end_to_announcement_days": [int((events.announce_day - events.period_end).min()), int((events.announce_day - events.period_end).max())],
                 "events_per_stock_per_year": round(len(events) / 500 / 13, 2)}
    rows, fam = [], {}
    plan = [("period_end", HOLD_PERIOD_END, 1.28), ("announce_date", HOLD_HONEST, 1.28), ("timestamp", HOLD_HONEST, 1.28),
            ("timestamp", 10, 1.28), ("timestamp", 40, 1.28), ("timestamp", HOLD_HONEST, 0.84), ("timestamp", HOLD_HONEST, 1.65), ("announce_date", 10, 1.28), ("announce_date", 40, 1.28)]
    for join, hold, thr in plan:
        st = event_strategy(events, shape, join, hold, thr)
        ts = evaluate(st, cfg, data=pw, registry=reg, cache=cache)
        rows.append({"strategy": ts.strategy, "join": join, "hold_days": hold, "threshold_sigma": thr, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"],
                     "net_sharpe_2x": ts.cost_net_sharpe["2x"], "lag_t1_close": ts.lag_gross_sharpe["t+1_close"], "lag_t1_open": ts.lag_gross_sharpe["t+1_open"], "lag_t2_open": ts.lag_gross_sharpe["t+2_open"],
                     "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct, "max_dd_pct": ts.net["max_dd_pct"], "market_sharpe": ts.market["sharpe"]})
        fam[ts.strategy] = ts.net_returns
        print(ts.headline(), "lags", ts.lag_gross_sharpe, flush=True)
    ladder = pd.DataFrame(rows)
    C.save_csv("events_ladder", ladder)
    pd.DataFrame(fam).to_csv(os.path.join(OUT, "fam_events.csv"), index=False, float_format="%.6f")

    # a control: the same honest strategy on the world with NO planted effects (does the harness invent an edge?)
    null_events = events.copy()
    null_events["surprise"] = np.random.default_rng(99).standard_normal(len(events))          # surprises unrelated to any return
    ts_null = evaluate(event_strategy(null_events, shape, "timestamp", HOLD_HONEST, world="shuffled_surprises"), cfg, data=pw, registry=reg, cache=cache)
    out["control_shuffled_surprises"] = {"net_sharpe": ts_null.net["sharpe"], "gross_sharpe": ts_null.gross["sharpe"]}

    # ---------- the event study under three alignments ----------
    beta = __import__("i4_stat_arb").rolling_beta(g2)
    ks = list(range(-5, 21))
    tab = pd.DataFrame({"event_day": ks,
                        "aligned_on_period_end": study(g2, events, events.period_end.to_numpy(), beta, ks),
                        "aligned_on_announcement_date": study(g2, events, events.announce_day.to_numpy(), beta, ks),
                        "aligned_on_reaction_day": study(g2, events, events.reaction_day.to_numpy(), beta, ks)})
    C.save_csv("events_study_alignments", tab, float_format="%.2f")
    r0 = tab[tab.event_day == 0].iloc[0]
    r1 = tab[tab.event_day == 1].iloc[0]
    out["study"] = {"reaction_day_0_bps": round(float(r0.aligned_on_reaction_day), 1), "reaction_day_plus1_bps": round(float(r1.aligned_on_reaction_day), 1),
                    "avg_after_day_plus1_to_20_bps_per_day": round(float(tab[(tab.event_day >= 1) & (tab.event_day <= 20)].aligned_on_reaction_day.mean()), 1),
                    "announce_date_day_0_bps": round(float(r0.aligned_on_announcement_date), 1), "announce_date_day_plus1_bps": round(float(r1.aligned_on_announcement_date), 1),
                    "period_end_day_0_bps": round(float(r0.aligned_on_period_end), 1), "period_end_max_abs_bps_days_0_to_5": round(float(tab[(tab.event_day >= 0) & (tab.event_day <= 5)].aligned_on_period_end.abs().max()), 1),
                    "events_used": int((np.abs(events.surprise) >= 1).sum())}
    out["calendar_null"] = calendar_null(g)
    with open(os.path.join(OUT, "events_calendar_null.json"), "w") as f:
        json.dump(out["calendar_null"], f, indent=2)
    out["feature_perturbation_gap"] = perturbation_gap(event_strategy(events, shape, "timestamp", HOLD_HONEST).features[0], pw)
    ok, msg = reg.verify()
    out["trial_counter"] = {"registry_rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}
    out["finalist"] = event_strategy(events, shape, "timestamp", HOLD_HONEST).name
    C.save_json("events_summary", out)
    pd.set_option("display.width", 250)
    print(ladder.to_string(index=False))
    print(tab.round(1).to_string(index=False))
    print(json.dumps(out, indent=1, default=float)[:3500])
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
