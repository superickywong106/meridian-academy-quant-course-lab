"""I1.3: the vendor restates one field. Same code, same config, same seed, a different Sharpe, and nothing in git changed.

Run (numpy + pandas only, about 20 s, deterministic):
    python3 course_lab/experiments/i1_data_drift.py

The scenario (SIMULATED, a teaching device, not a claim about any real vendor): Friday's file restates the final-day return of
every distress delisting, from the original -50% to -30%. One field, about 150 cells out of 1.6 million. We rerun Course 1's
strategies through the harness on Monday's file and on Friday's file with the IDENTICAL config.
Without a data version the two runs look like the same experiment. With it, the registry shows the config hash unchanged and the
data version changed, and a manifest check (the CI guard) fails before anything is reported.
Writes course_lab/outputs/L2/i1/data_drift.json.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from i1_common import FIXED_CLOCK, OUT, factory as F, save_json  # noqa: E402

cfg = F.FactoryConfig(cost_mult=1.0, lags=(), cost_sweep=())
monday = F.GTMData().load(cfg)
g = monday.g

ev = g.events[g.events.event == "delist_distress"]
r, r_id = g.r.copy(), g.r_id.copy()
n_restated = 0
for day, stock in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
    slot = np.flatnonzero(g.sid[int(day)] == stock)
    if len(slot) == 0:
        continue
    i = int(slot[0])
    old_total = 1.0 + r[int(day), i]
    new_total = old_total / (1.0 - 0.50) * (1.0 - 0.30)           # undo the -50% delisting return, apply -30%
    r_id[int(day), i] = (new_total) / (1.0 + g.r_on[int(day), i]) - 1.0
    r[int(day), i] = new_total - 1.0
    n_restated += 1
friday = F.panel_from_gtm(dataclasses.replace(g, r=r, r_id=r_id))

books = [F.strategy_zero(), F.momentum_120_5()]
reg = F.TrialRegistry(OUT + "/data_drift_trials.jsonl", clock=FIXED_CLOCK)
import os  # noqa: E402
if os.path.exists(reg.path):
    os.remove(reg.path)
rows = []
for s in books:
    a = F.evaluate(s, cfg, data=monday, registry=reg)
    b = F.evaluate(s, cfg, data=friday, registry=reg)
    rows.append({"strategy": s.name, "config_hash_monday": a.run["config_hash"], "config_hash_friday": b.run["config_hash"],
                 "data_version_monday": a.run["data_version"], "data_version_friday": b.run["data_version"],
                 "net_sharpe_monday": a.net["sharpe"], "net_sharpe_friday": b.net["sharpe"],
                 "gross_sharpe_monday": a.gross["sharpe"], "gross_sharpe_friday": b.gross["sharpe"]})


def exposure_to_restated_cells(strategy) -> dict:
    """Which side of the book sat in the restated names on their delisting day (weights decided at the close before, traded at the open)."""
    ctx = F.Context(monday, cfg, cfg.rng())
    feats = {f.name: f.compute(monday) for f in strategy.features}
    w = strategy.portfolio.weights(ctx, strategy.signal.score(ctx, feats))
    side = {"short": 0, "long": 0, "not_held": 0}
    for day, stock in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
        slot = np.flatnonzero(g.sid[int(day)] == stock)
        if len(slot):
            x = w[int(day) - 1, int(slot[0])]
            side["short" if x < 0 else "long" if x > 0 else "not_held"] += 1
    return side


def manifest(panel) -> dict:
    """What a CI guard stores next to the code: one hash per array the harness reads."""
    return {n: hashlib.sha256(np.ascontiguousarray(getattr(panel.g, n)).tobytes()).hexdigest()[:12] for n in ("r", "r_on", "r_id", "close", "sid", "age")}


m_mon, m_fri = manifest(monday), manifest(friday)
changed = [k for k in m_mon if m_mon[k] != m_fri[k]]
cells_changed = int(np.sum(~((monday.g.r == friday.g.r) | (np.isnan(monday.g.r) & np.isnan(friday.g.r)))))
out = {"scenario": "simulated vendor restatement: final-day return of distress delistings -50% -> -30%",
       "cells_restated": n_restated, "cells_changed_in_r": cells_changed, "cells_total": int(g.r.size),
       "runs": rows, "book_side_in_restated_cells": {b.name: exposure_to_restated_cells(b) for b in books}, "manifest_arrays_that_changed": changed, "registry_rows": reg.n,
       "same_config_hash_both_runs": all(r_["config_hash_monday"] == r_["config_hash_friday"] for r_ in rows),
       "data_version_changed": monday.version != friday.version}
save_json("data_drift", out)
print(f"restated {n_restated} cells of {g.r.size:,} | arrays whose hash changed: {changed}")
for r_ in rows:
    print(f"{r_['strategy']:<16} net Sharpe monday {r_['net_sharpe_monday']:>5.2f} -> friday {r_['net_sharpe_friday']:>5.2f}   (gross {r_['gross_sharpe_monday']:.2f} -> {r_['gross_sharpe_friday']:.2f})"
          f"   config {r_['config_hash_monday']} == {r_['config_hash_friday']}   data {r_['data_version_monday']} != {r_['data_version_friday']}")
print("side of the book in the 151 restated names:", {b.name: exposure_to_restated_cells(b) for b in books})
print("registry rows:", reg.n, [(x["strategy"], x["data_version"]) for x in reg.rows()])
