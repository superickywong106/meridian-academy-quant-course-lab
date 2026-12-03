"""Shared helpers for the Module A7 experiments (Institutional Scale, the Veteran's Module). Not run directly.

Imported by a7_1_fundamental_law.py ... a7_6_track_record.py and by the demos a7_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a7_1_fundamental_law.py

Conventions (same as A1-A6):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days. Y00 is warm-up; statistics start at index 252.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/*, desk/*, riskdesk/*, i7_common.py, a5_common.py and every existing output are imported or
    read, never edited. Outputs of this module go to course_lab/outputs/L3/a7/.
  * Any "as of" stamp written to an output uses FIXED_CLOCK, so reruns are byte-identical.
Dollars are SYNTHETIC dollars (the GTM's ADV is 0.4% of market cap). Simulated data. Not investment advice.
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

OUT = os.path.join(LAB, "outputs", "L3", "a7")
START = 252
PPY = 252
FIXED_CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
os.makedirs(OUT, exist_ok=True)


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


def save_json(name: str, obj) -> None:
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=_default)
        fh.write("\n")


def save_csv(name: str, df: pd.DataFrame) -> None:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False, float_format="%.6g")


def ann_sharpe(x, lo: int = START) -> float:
    x = np.asarray(x, dtype=float)[lo:]
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(PPY))
