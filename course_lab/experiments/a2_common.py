"""Shared helpers for the Module A2 experiments (Risk Systems & Kill Switches). Not run directly.

Imported by a2_1_runaway.py ... a2_6_redteam.py and by the demos a2_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/a2_1_runaway.py

Conventions (same as the I and A1 experiments):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days. Y00 is warm-up (index 0-251); Y01-Y12 start at START = 252.
    Y05 (the synthetic crash year) is index 1260-1511; the 45-day crash starts at index 1335.
  * desk/ (Module A1), gtm.py, strategies.py, toolkit/*, factory/*, evalkit/*, i7_common.py and every existing output are imported or read, never edited.
    Everything new lives in course_lab/riskdesk/, this file, the a2_*.py experiments and course_lab/outputs/L3/a2/.
  * Deterministic: no unseeded randomness anywhere. Re-running an experiment rewrites byte-identical files.
Simulated data. Illustrative inputs are labelled as such in the files that use them. Not investment advice.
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

OUT = os.path.join(LAB, "outputs", "L3", "a2")
START = 252
Y05 = (1260, 1512)
CRASH = (1335, 1380)
CALIBRATION = (252, 1260)          # Y01-Y04: the calm years every limit rule is calibrated on


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")
    return path


def save_csv(name: str, df: pd.DataFrame) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def save_text(name: str, text: str) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(text)
    return path


def load_json(name: str):
    with open(os.path.join(OUT, f"{name}.json")) as f:
        return json.load(f)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o).__name__)


def clean(d: dict) -> dict:
    """Drop the private (underscore) keys a result carries for further computation."""
    return {k: v for k, v in d.items() if not k.startswith("_")}
