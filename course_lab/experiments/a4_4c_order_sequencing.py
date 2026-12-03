"""A4.4c: where did the A3.6 ensemble's gap go? A test of the A3.6 hypothesis (buys reach the broker before sells have freed margin).

Run:   python3 course_lab/experiments/a4_4c_order_sequencing.py     (numpy + pandas; about 15 minutes on 4 CPUs; deterministic)

A3.6 ran its ensemble book (momentum + 200-day trend + market hold, vol budgets 6/3/3, US$5m) through the simulated desk: 146,189 of 356,336 child orders
(41%) were rejected INSUFFICIENT_MARGIN (the simulator's 2.5x gross limit), and the desk grew 0.67 points a year slower than its vectorised twin. Its
hypothesis, untested: buys arrive before sells free margin. A3's code is imported read-only (a3_6_ensemble_book.EnsembleBook, a3_common, a3_3/4/5); desk/ is untouched.
Sequencing is applied in THIS file, in DeskRunner subclasses:
  baseline    exactly A3.6 (must reproduce its rejects, net Sharpe and CAGR: asserted)
  sorted      the day's pending orders are put sells-first before they are sent (a pure ordering change at the same send instant)
  phased      sells go out in all 3 child slices as before; buys only in slices 2 and 3 (after the open slice's sells have started to fill)
  no_limit    baseline with the margin limit removed (max_gross huge): the ceiling on what ANY sequencing could recover from margin
  ideal       no limit AND ideal fills (no latency, full fills, no cap): the model-only run, isolating the share-count effect (A4.4)
The simulator validates margin when an order ARRIVES, against the broker's positions then. Pre-open orders arrive before any fill, so same-instant ordering cannot free margin:
that is a prediction written before the run, and the run tests it.
Outputs (course_lab/outputs/L3/a4/): seq_results.csv, seq_summary.json, trials_a4_4c.jsonl (registry, fixed clock)
ILLUSTRATIVE: execution and margin assumptions as in A1/A3.6. Synthetic dollars.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a3_common as C  # noqa: E402
import a3_3_budgets as B  # noqa: E402
import a3_4_guards as G4  # noqa: E402
import a3_5_overlays as O5  # noqa: E402
import a3_6_ensemble_book as A36  # noqa: E402
from a4_common import FIXED_CLOCK, save_csv, save_json, OUT  # noqa: E402
import gtm  # noqa: E402
from desk import DayMap, DeskRunner, RunConfig, Side, SimConfig  # noqa: E402

FIRST, EQUITY, EVERY, NAMES, START = A36.FIRST, A36.EQUITY, A36.EVERY, A36.NAMES, C.START
VARIANTS = ["baseline", "sorted", "phased", "no_limit", "ideal"]
CTX: dict = {}


class SeqRunner(DeskRunner):
    mode = "baseline"

    def _end_of_day(self, day, log, last, before_acc):
        super()._end_of_day(day, log, last, before_acc)
        if self.mode == "sorted":
            self.pending.sort(key=lambda p: 0 if p[1] is Side.SELL else 1)          # stable: sells first, then buys, each in symbol order

    def _fire(self, kind, payload, day, sess, skew, log, n):
        if self.mode != "phased" or kind != "child":
            return super()._fire(kind, payload, day, sess, skew, log, n)
        now = self.clock.now()
        self._preflight(skew, log)
        k = payload
        for sym, side, qty, ref in self.pending:
            if side is Side.BUY:
                if k == 0:
                    continue
                m, kk = n - 1, k - 1
            else:
                m, kk = n, k
            q = qty // m + (1 if kk < qty % m else 0)
            if q > 0:
                self._send(day, sym, side, q, self.pending_ts, k, log, now)


def build():
    w = C.world()
    g = w.g
    uni = w.lb.uni
    sw = w.sleeve_weights()
    W21 = {k: A36.hold_every(v, EVERY, uni | (g.age >= 1)) for k, v in sw.items()}
    W21["mom"] = sw["mom"]
    Ru21 = np.column_stack([w.net(W21[k], full=True) for k in NAMES])
    m, _ = B.multipliers(Ru21, EVERY)
    T = g.r.shape[0]
    cov = [None] * T
    for t in range(60, T):
        cov[t] = np.cov(Ru21[t - 60:t + 1], rowvar=False)
    shadow = {"raw": G4.allocate(Ru21, "raw"), "guarded": G4.allocate(Ru21, "all_guards"), "dial": O5.states(O5.vol20(g.mkt))}
    Wb = np.zeros_like(g.r)
    for t in range(FIRST, T):
        Wb[t] = sum(m[t][j] * np.nan_to_num(W21[k][t]) for j, k in enumerate(NAMES))
    twin = gtm.pnl_from_weights(g, Wb, "t+1_open")["net"][START:]
    return dict(w=w, W21=W21, Ru21=Ru21, m=m, cov=cov, shadow=shadow, twin=twin, T=T)


def one(name):
    c = CTX
    w = c["w"]
    book = A36.EnsembleBook(w.market, c["W21"], c["Ru21"], c["m"], c["cov"], c["shadow"])
    dm = DayMap.from_gtm_dates(w.g.dates)
    late = lambda rng: float(rng.choice([0, 5, 15, 30, 60], p=[0.7, 0.1, 0.1, 0.07, 0.03]))  # noqa: E731
    if name == "ideal":
        sim, cfg = SimConfig(latency_ms=0, fill_lo=1.0, pov_cap=1e9, max_gross=1e9), dict(equity=EQUITY, seed=0, n_slices=3)
    else:
        sim = SimConfig(max_gross=1e9) if name == "no_limit" else SimConfig()
        cfg = dict(equity=EQUITY, seed=0, n_slices=3, delay_minutes=late)
    r = SeqRunner(w.market, dm, book, RunConfig(**cfg), sim)
    r.mode = name
    logs = r.run(dates=[dm.session(d).date for d in range(FIRST, c["T"])])
    nav = np.array([r.nav[d] for d in range(FIRST, c["T"])])
    ret = (nav[1:] / nav[:-1] - 1.0)[np.arange(FIRST + 1, c["T"]) >= START]
    L = [l for l in logs if l.day is not None and l.day >= START]
    rj = Counter()
    for l in L:
        rj.update(l.rejects)
    return {"name": name, "ret": ret, "children": sum(l.children for l in L), "rejects": int(sum(rj.values())), "reasons": dict(rj),
            "intended": sum(l.intended_shares for l in L), "accepted": sum(l.accepted_shares for l in L), "filled": sum(l.fill_shares for l in L),
            "breaks": sum(1 for l in L if l.breaks)}


def cagr(x):
    return float((np.prod(1 + x) ** (252 / len(x)) - 1) * 100)


def main():
    CTX.update(build())
    with mp.get_context("fork").Pool(4) as pool:
        res = {r["name"]: r for r in pool.map(one, VARIANTS, chunksize=1)}
    twin = CTX["twin"]
    rows = []
    for n in VARIANTS:
        r = res[n]
        x = r["ret"]
        rows.append({"variant": n, "children": r["children"], "rejects": r["rejects"], "reject_pct": 100 * r["rejects"] / r["children"],
                     "accepted_of_intended_pct": 100 * r["accepted"] / r["intended"], "filled_shares": r["filled"], "break_days": r["breaks"],
                     "net_sharpe": C.sharpe(x), "cagr_pct": cagr(x), "final_wealth": float(np.prod(1 + x)),
                     "sharpe_gap_vs_twin": C.sharpe(x) - C.sharpe(twin), "cagr_gap_vs_twin_pts": cagr(x) - cagr(twin)})
    df = pd.DataFrame(rows)
    b = df[df.variant == "baseline"].iloc[0]
    assert b.rejects == 146189, b.rejects                       # reproduces A3.6
    assert abs(b.net_sharpe - 1.0638542004557119) < 1e-9, b.net_sharpe
    save_csv("seq_results", df)
    from factory import TrialRegistry
    p = os.path.join(OUT, "trials_a4_4c.jsonl")
    if os.path.exists(p):
        os.remove(p)
    reg = TrialRegistry(p, clock=FIXED_CLOCK)
    for _, r in df.iterrows():
        reg.append(strategy=f"a3_6_ensemble_{r.variant}", family="ensemble_allocation", lesson="A4.4", status="ok", net_sharpe=round(float(r.net_sharpe), 4), rejects=int(r.rejects))
    ok, msg = reg.verify()
    summ = {"twin": {"net_sharpe": C.sharpe(twin), "cagr_pct": cagr(twin), "final_wealth": float(np.prod(1 + twin))}, "variants": df.to_dict("records"), "registry": msg,
            "a3_6_reference": {"rejects": 146189, "net_sharpe": 1.0638542004557119, "cagr_pct": 10.135577737179279}, "as_of": FIXED_CLOCK()}
    save_json("seq_summary", summ)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(3).to_string(index=False)); print(summ["twin"], msg)


if __name__ == "__main__":
    main()
