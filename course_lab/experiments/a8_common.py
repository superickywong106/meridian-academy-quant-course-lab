"""Shared helpers for the Module A8 experiments and demos (Research Ops and Team). Not run on its own.

Imported by a8_1_sprint_hygiene.py, a8_2_committee.py, a8_5_cadence.py, a8_6_lab.py and by course_lab/demos/a8_*.py. Run those from the repo root, e.g.

    python3 course_lab/experiments/a8_1_sprint_hygiene.py

Conventions (same as A1-A7):
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/*, desk/*, riskdesk/* and every existing output are imported or read, NEVER edited.
    Outputs of this module go to course_lab/outputs/L3/a8/.
  * Every registry or log written to outputs uses FIXED_CLOCK (2026-11-04T00:00:00Z), so re-runs are byte-identical.
  * Ground-Truth Market seed 3, evaluation from index 252 where a market is used. Dollars and people are SYNTHETIC / fictional composites.

SIMULATED EXTENSION (A8.1 and A8.2): the 'research sprint' world
  The Ground-Truth Market has no 'researcher'. So we simulate the part of research that matters for false discoveries, and say so on screen:
  a sprint of 50 backtests over a grid of 5 knobs x 5 values, on ONE data sample of 12 years. The estimate of a configuration's annual Sharpe is
  SR_hat(c) = SR_true(c) + noise(c), where noise has standard deviation 1/sqrt(12) = 0.289 (the standard error of a 12-year Sharpe), and noise(c) is built
  from per-(knob, value) components, so two configurations that differ in ONE knob share 4/5 of their noise (correlation 0.8) and two that differ in five knobs share none.
  In a null world SR_true = 0 everywhere. In a real world one (knob, value) adds ILLUSTRATIVE +0.8 annual Sharpe. 30% of worlds are real (ILLUSTRATIVE).
  This is a model of the process, not of any market. It cannot tell you your real false-discovery rate; it shows which way each habit pushes it.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
for _p in (HERE, LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evalkit.sharpe_stats import expected_max_sharpe  # noqa: E402  (read-only)

OUT = os.path.join(LAB, "outputs", "L3", "a8")
TEMPLATES = os.path.join(LAB, "templates")
START = 252
FIXED_CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
TODAY = "2026-11-04"
os.makedirs(OUT, exist_ok=True)


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def save_json(name: str, obj) -> None:
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_default)
        fh.write("\n")


def save_csv(name: str, rows: list[dict], cols: list[str] | None = None) -> None:
    cols = cols or list(rows[0].keys())
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


# ---------------------------------------------------------------------------------------------------------------------------------------
# the sprint world (A8.1, reused by A8.2)
# ---------------------------------------------------------------------------------------------------------------------------------------
K, V = 5, 5                      # five knobs, five values each
YEARS = 12.0
SD = 1.0 / math.sqrt(YEARS)      # standard error of a 12-year annual Sharpe, ~0.289
BASE = (2, 2, 2, 2, 2)
RUNS = 50                        # backtests per sprint: 1 baseline + 49 variants (10 nights x 5 runs)
NIGHTS = 10
P_REAL = 0.30                    # ILLUSTRATIVE share of worlds that contain a real edge
EDGE = 0.80                      # ILLUSTRATIVE annual Sharpe added by the real (knob, value)
Z95 = 1.6449                     # DSR >= 0.95 for normal returns: SR_hat >= SR0(N) + 1.645 * SD
KNOBS = ("lookback", "skip", "rebalance", "buffer", "universe_filter")   # names for the exemplar registry rows (labels only)


def make_world(seed: int) -> dict:
    rng = np.random.default_rng([8, 1, seed])
    z = rng.standard_normal((K, V))
    real = rng.random() < P_REAL
    kstar, vstar = int(rng.integers(K)), int(rng.choice([v for v in range(V) if v != BASE[0]]))
    return {"seed": seed, "z": z, "real": bool(real), "kstar": kstar, "vstar": vstar, "rng": np.random.default_rng([8, 2, seed])}


def sr_hat(world: dict, c) -> float:
    noise = SD / math.sqrt(K) * sum(world["z"][k, c[k]] for k in range(K))
    true = EDGE if (world["real"] and c[world["kstar"]] == world["vstar"]) else 0.0
    return float(true + noise)


def is_true_config(world: dict, c) -> bool:
    return bool(world["real"] and c[world["kstar"]] == world["vstar"])


def run_five_knobs(world: dict) -> list[dict]:
    """The overnight style: every run re-draws ALL five knobs. 1 baseline + 49 runs. Returns one record per run."""
    rng = world["rng"]
    runs = [{"run": 1, "config": BASE, "changed": [], "parent": 0}]
    for i in range(2, RUNS + 1):
        c = tuple(int(x) for x in rng.integers(0, V, K))
        runs.append({"run": i, "config": c, "changed": [k for k in range(K) if c[k] != BASE[k]], "parent": 1})
    for r in runs:
        r["sr_hat"] = sr_hat(world, r["config"])
    return runs


def run_one_change(world: dict) -> list[dict]:
    """The one-change rule: each run changes exactly ONE knob of the currently accepted configuration; keep it only if SR_hat improves. 1 baseline + 49 runs."""
    rng = world["rng"]
    cur, cur_run = BASE, 1
    runs = [{"run": 1, "config": BASE, "changed": [], "parent": 0, "sr_hat": sr_hat(world, BASE), "accepted": True}]
    best = runs[0]["sr_hat"]
    for i in range(2, RUNS + 1):
        k = (i - 2) % K
        v = int(rng.choice([x for x in range(V) if x != cur[k]]))
        c = tuple(v if j == k else cur[j] for j in range(K))
        s = sr_hat(world, c)
        ok = s > best
        runs.append({"run": i, "config": c, "changed": [k], "parent": cur_run, "sr_hat": s, "accepted": bool(ok)})
        if ok:
            cur, cur_run, best = c, i, s
    return runs


def bar(n_trials: int) -> float:
    """Annual Sharpe a claim must clear: expected best-of-N null Sharpe plus 1.645 standard errors (DSR >= 0.95, normal returns)."""
    return expected_max_sharpe(n_trials, SD) + Z95 * SD


NAIVE_BAR = 2.0 * SD             # t >= 2 over 12 years: SR >= 0.577


def best_of(runs: list[dict], style: str) -> dict:
    if style == "one_change":                       # the accepted configuration at the end (the greedy path's last accepted run)
        acc = [r for r in runs if r.get("accepted")]
        return acc[-1]
    return max(runs, key=lambda r: r["sr_hat"])


def one_change_violations(rows: list[dict]) -> list[dict]:
    """The guard: any registry row (after the baseline) that changed more than one knob relative to its parent. Reads rows, never edits them."""
    return [r for r in rows if r.get("parent_trial", 0) and len(r.get("changed_knobs", [])) > 1]
