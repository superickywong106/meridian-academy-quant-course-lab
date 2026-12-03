"""Shared helpers for the Module A5 experiments (Edge Decay, Crowding and Strategy Lifecycle). Not run directly.

Imported by a5_1_decay_detect.py, a5_2_crowding.py, a5_3_capacity_refit.py, a5_4_lifecycle.py, a5_5_postmortem.py and a5_6_lab.py,
and by the demos a5_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a5_1_decay_detect.py

Conventions (same as A1-A4):
  * Ground-Truth Market, seed 3 unless a seed list is named, 13 synthetic years of 252 days; statistics from index 252 (START).
    Y00 is warm-up. Y05 (index 1260-1511) holds the 45-day synthetic crash.
  * The book is the A1 live candidate: Momentum(120, 5), decile long-short, rebalance every 21 days, exit buffer 1.0, gross 2.0
    (course_lab/desk/book.py BufferedDecile, factory GTMExecution). Vectorised model, 1x costs: net Sharpe 1.23 on seed 3.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/*, desk/*, riskdesk/*, i7_common.py and every existing output are imported or read,
    never edited. Outputs of this module go to course_lab/outputs/L3/a5/.
  * Any "as of" stamp written to an output uses FIXED_CLOCK, so reruns are byte-identical.

SIMULATED EXTENSION 1 (decay), labelled everywhere it is used
  The GTM has ONE fixed momentum coefficient k_mom = 0.0020. It cannot decay by itself. decayed_market() calls the unmodified gtm.generate()
  with a config object whose k_mom is read once per simulated day (gtm.py reads cfg.k_mom exactly once per day, in day order) and returns
  k_mom * d(t) for a schedule d(t). Same seed, same random shocks, only the planted coefficient changes. Checked: a constant schedule d = 1
  reproduces the stock market bit for bit (assert in decayed_market).
  "Publication date": PUB_DAY = 1764, the first day of Y07. The decay is linear from d = 1 at PUB_DAY to d = FINAL over DECAY_DAYS = 504 days
  (two years) and flat after. FINAL = 0.5 ("halve the edge", the syllabus case) or 0.0 (the edge dies). These are ILLUSTRATIVE choices; the
  real-world size of post-publication decay is a [FACT-TBC] in the scripts, not an input here.
Dollars are SYNTHETIC dollars. Simulated data. Not investment advice.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit"), os.path.join(LAB, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
from factory import FactoryConfig, GTMExecution, panel_from_gtm  # noqa: E402
from factory.parts import Momentum  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L3", "a5")
START = 252
PPY = 252
PUB_DAY = 1764            # first day of Y07: the ILLUSTRATIVE publication date
DECAY_DAYS = 504          # two years of linear decay
CALIB = (252, 1008)       # Y01-Y03: the window the monitor learns its baseline on
FIXED_CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
os.makedirs(OUT, exist_ok=True)


def save_json(name: str, obj) -> None:
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_default)
        fh.write("\n")


def save_csv(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, float_format="%.6g")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


# ------------------------------------------------------------------------------------------------ decay market (SIMULATED EXTENSION)
def decay_schedule(final: float, n_days: int | None = None, pub: int = PUB_DAY, span: int = DECAY_DAYS) -> np.ndarray:
    T = n_days or gtm.GTMConfig().n_days
    d = np.ones(T)
    t = np.arange(T)
    ramp = np.clip((t - pub) / span, 0.0, 1.0)
    return 1.0 - (1.0 - final) * ramp


class _ScheduledCfg(gtm.GTMConfig):
    """GTMConfig whose k_mom is read once per simulated day and returns k_mom * schedule[day]."""

    def __getattribute__(self, name):
        if name == "k_mom":
            sched = object.__getattribute__(self, "_sched")
            n = object.__getattribute__(self, "_reads")
            object.__setattr__(self, "_reads", n + 1)
            return object.__getattribute__(self, "_base_k") * float(sched[min(n, len(sched) - 1)])
        return object.__getattribute__(self, name)


def decayed_market(final: float, seed: int = 3, pub: int = PUB_DAY, span: int = DECAY_DAYS):
    """gtm.generate() with the planted momentum coefficient decaying from `pub`. final=1.0 is the stock market (asserted bit for bit)."""
    cfg = _ScheduledCfg(seed=seed)
    object.__setattr__(cfg, "_base_k", gtm.GTMConfig().k_mom)
    object.__setattr__(cfg, "_sched", decay_schedule(final, cfg.n_days, pub, span))
    object.__setattr__(cfg, "_reads", 0)
    g = gtm.generate(cfg)
    assert object.__getattribute__(cfg, "_reads") == cfg.n_days, "gtm.generate no longer reads k_mom once per day"
    return g


# ------------------------------------------------------------------------------------------------ the book
class _Ctx:
    def __init__(self, universe):
        self.universe = universe


def book_on(g, every: int = 21, buffer: float = 1.0):
    """The live candidate on any GTM: returns (panel, scores, fills). Net = fills.net (1x costs)."""
    panel = panel_from_gtm(g)
    scores = Momentum(120, 5).compute(panel)
    w = BufferedDecile(0.1, every, buffer, 2.0).weights(_Ctx(panel.pit), scores)
    fills = GTMExecution().run(panel, w, FactoryConfig(cost_mult=1.0))
    return panel, scores, fills


def rank_ic(scores: np.ndarray, r: np.ndarray, pit: np.ndarray) -> np.ndarray:
    """Daily cross-sectional rank IC of the score known at close t-1 against the close-to-close return of day t (the T+1 rule,
    close-to-close flavour). NaN where fewer than 50 names qualify."""
    T, N = scores.shape
    s = pd.DataFrame(np.where(pit & np.isfinite(scores) & (scores != 0), scores, np.nan)).shift(1)
    x = pd.DataFrame(np.where(pit, r, np.nan))
    ok = s.notna() & x.notna()
    sr = s.where(ok).rank(axis=1)
    xr = x.where(ok).rank(axis=1)
    n = ok.sum(axis=1)
    sm, xm = sr.sub(sr.mean(axis=1), axis=0), xr.sub(xr.mean(axis=1), axis=0)
    ic = (sm * xm).sum(axis=1) / np.sqrt((sm**2).sum(axis=1) * (xm**2).sum(axis=1))
    return np.where(n >= 50, ic.to_numpy(), np.nan)


def sharpe(x: np.ndarray, lo: int = START, hi: int | None = None) -> float:
    return qk.sharpe(np.asarray(x)[lo:hi])


def distress_mask(g) -> np.ndarray:
    """True on the delisting day (the last trading day, carrying the -50% distress return) of every distress delisting (T x N)."""
    m = np.zeros(g.r.shape, dtype=bool)
    ev = g.events[g.events.event == "delist_distress"]
    for d, sid in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
        d = int(d)
        if d < m.shape[0]:
            hit = np.where(g.sid[d] == sid)[0]
            if len(hit):
                m[d, hit[0]] = True
    return m


def book_series(g, every: int = 21, buffer: float = 1.0) -> dict:
    """Everything a monitor sees about the book on market g: net/gross daily series, the same ex distress-delisting days, rank IC (all names
    and ex delisting-day returns), turnover and cost. `net_x` removes the exec_w * r contribution of distress delisting days from net."""
    panel, scores, f = book_on(g, every, buffer)
    dm = distress_mask(g)
    contrib = (f.exec_w * np.where(dm, np.nan_to_num(g.r), 0.0)).sum(axis=1)
    return {"panel": panel, "scores": scores, "fills": f, "net": f.net, "gross": f.gross, "net_x": f.net - contrib, "delist_pnl": contrib,
            "ic": rank_ic(scores, g.r, panel.pit), "ic_x": rank_ic(scores, np.where(dm, np.nan, g.r), panel.pit),
            "turnover": f.turnover, "cost": f.cost}
