"""DataSource for the Ground-Truth Market: gtm.GTM -> a point-in-time Panel with a content-hash version."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import _paths  # noqa: F401  (puts course_lab/ on sys.path)
import gtm  # noqa: E402

from .config import FactoryConfig
from .contracts import ContractError, Panel

_FREQ = ((4.0, 252), (9.0, 52), (35.0, 12))      # median gap in days -> periods per year


def infer_periods_per_year(dates: pd.DatetimeIndex) -> int:
    """Annualisation inferred from the index, never typed by hand: daily -> 252, weekly -> 52, monthly -> 12."""
    gaps = np.diff(dates.values) / np.timedelta64(1, "D")      # never asi8: pandas 3 indexes may count microseconds, not nanoseconds
    if len(gaps) < 2:
        raise ContractError("need at least 3 dates to infer a frequency")
    med = float(np.median(gaps))
    for limit, ppy in _FREQ:
        if med <= limit:
            return ppy
    raise ContractError(f"cannot infer a frequency from a median gap of {med:.1f} days")


def panel_from_gtm(g: "gtm.GTM", declared_periods_per_year: int | None = None) -> Panel:
    """Wrap any GTM object (including a restated or truncated copy) as a Panel. The declared annualisation is
    asserted against the calendar: a daily index that claims 365 periods a year is refused."""
    inferred = infer_periods_per_year(g.dates)
    declared = declared_periods_per_year or g.cfg.days_per_year
    if inferred != 252 or declared != 252:
        raise ContractError(f"annualisation mismatch: calendar says {inferred}, source declares {declared}")
    pit = (g.sid >= 0) & (g.age >= 1)
    survivors = g.survivors_mask() & pit
    return Panel(g=g, dates=g.dates, periods_per_year=declared, pit=pit, survivors=survivors)


@lru_cache(maxsize=4)
def _generate(seed: int):
    return gtm.generate(gtm.GTMConfig(seed=seed))


@lru_cache(maxsize=4)
def _panel(seed: int) -> Panel:
    return panel_from_gtm(_generate(seed))


@dataclass(frozen=True)
class GTMData:
    """DataSource: the Ground-Truth Market for config.market_seed (seed 3 is the course's market, ~1.5 s to build)."""

    def load(self, config: FactoryConfig) -> Panel:
        return _panel(config.market_seed)
