"""Helpers for the tests every feature and strategy should pass: truncation and perturbation.

truncate_panel(panel, t)   the market as it looked at the close of day t (everything after t is gone)
perturbation_gap(feature, panel, days, seed)
                           change the returns AFTER day t, recompute the feature; the largest change in any row <= t.
                           Must be exactly 0.0. A centred window, a full-sample statistic or a back-fill makes it > 0.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .contracts import Panel


def truncate_panel(panel: Panel, t: int) -> Panel:
    g = panel.g
    T = g.r.shape[0]
    cut = {f.name: getattr(g, f.name)[: t + 1] for f in dataclasses.fields(g)
           if isinstance(getattr(g, f.name), (np.ndarray, pd.DatetimeIndex)) and len(getattr(g, f.name)) == T}
    g2 = dataclasses.replace(g, events=g.events[g.events.day <= t].copy(), **cut)
    return panel_from_gtm_unchecked(g2, panel.periods_per_year)


def panel_from_gtm_unchecked(g, ppy: int) -> Panel:
    pit = (g.sid >= 0) & (g.age >= 1)
    return Panel(g=g, dates=g.dates, periods_per_year=ppy, pit=pit, survivors=g.survivors_mask() & pit)


def perturb_after(panel: Panel, t: int, seed: int = 0, scale: float = 0.05) -> Panel:
    """Same panel, but every return after day t is multiplied by a random factor near 1 (the 'future' is rewritten)."""
    rng = np.random.default_rng(seed)
    g = panel.g
    noise = 1.0 + scale * rng.standard_normal(g.r.shape)
    r, r_on, r_id = g.r.copy(), g.r_on.copy(), g.r_id.copy()
    for a in (r, r_on, r_id):
        a[t + 1:] = a[t + 1:] * noise[t + 1:]
    return panel_from_gtm_unchecked(dataclasses.replace(g, r=r, r_on=r_on, r_id=r_id), panel.periods_per_year)


def perturbation_gap(feature, panel: Panel, days=(400, 1200, 2400), seed: int = 0) -> float:
    base = np.asarray(feature.compute(panel))
    gap = 0.0
    for t in days:
        alt = np.asarray(feature.compute(perturb_after(panel, t, seed)))
        a, b = base[: t + 1], alt[: t + 1]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        d = np.where(same, 0.0, np.abs(np.nan_to_num(a - b, nan=np.inf)))
        gap = max(gap, float(d.max()))
    return gap
