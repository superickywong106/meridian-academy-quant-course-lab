"""Shared helpers for the Module I1 experiments (Course 2, the Research Factory harness).

Not run directly. Imported by i1_*.py, which all run from the repo root, for example:

    python3 course_lab/experiments/i1_harness_parity.py

Conventions
  * Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12), exactly as in Course 1.
  * Everything goes through course_lab/factory (the harness v0). gtm.py, strategies.py, toolkit/* and the Level 1 outputs
    are imported or read, never edited. Outputs of this module go to course_lab/outputs/L2/i1/.
  * Deterministic: seeded rngs, and a FIXED clock for any trial registry written to outputs, so files re-generate byte for byte.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAB not in sys.path:
    sys.path.insert(0, LAB)

import factory  # noqa: E402,F401  (puts gtm, strategies, quantkit on sys.path)

OUT = os.path.join(LAB, "outputs", "L2", "i1")
L1 = os.path.join(LAB, "outputs", "L1")
FIXED_CLOCK = lambda: "2026-10-24T00:00:00Z"   # noqa: E731  (registries written to outputs use a fixed clock so reruns are identical)


def save_json(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> None:
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=index, float_format="%.4f")


def load_l1(*parts):
    with open(os.path.join(L1, *parts)) as f:
        return json.load(f)
