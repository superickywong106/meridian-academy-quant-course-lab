"""Shared helpers for the Module A6 experiments (AI Systems at the Desk: Advanced ML, Agents and Governance). Not run directly.

Imported by a6_1_representations.py, a6_2_sequences.py, a6_3_drift_gates.py, a6_4_agent_ops.py, a6_5_injection_drill.py and a6_6_lab.py, and by
the demos a6_*.py in course_lab/demos/. Run those from the repo root, e.g.

    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with scipy \
        --with torch --with lightgbm python course_lab/experiments/a6_1_representations.py

Conventions (same as A1-A5):
  * Ground-Truth Market, seed 3, 13 synthetic years of 252 days; out-of-sample scoring from index 756 (Y03), as I5. Y05 (1260-1511) holds the 45-day crash,
    which starts at index 1335.
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/*, desk/*, riskdesk/*, i5_common.py, a5_common.py and every existing output are imported or
    read, never edited. Everything new lives in this file, the a6_*.py experiments, the a6_* demos and course_lab/outputs/L3/a6/.
  * Any "as of" stamp written to an output uses FIXED_CLOCK, so reruns are byte-identical. Wall-clock time is never written to an output:
    compute is reported as a deterministic proxy (multiply-adds), not seconds.
  * Torch (CPU, one thread, deterministic algorithms, fixed seeds) is used where a lesson needs a neural network. Results can differ across hardware and
    library versions even with fixed seeds (R1 section 7): torch_versions() is recorded in every output that depends on it.
Simulated data. Not investment advice.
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

import i5_common as I5  # noqa: E402,F401  (World, BandBook, run, cfg_for ... read-only)
from i5_common import (BandBook, MLSpec, World, cfg_for, evalkit, load_world, rank_ic_by_date, run, cs_z, lag)  # noqa: E402,F401
from factory import TrialRegistry  # noqa: E402

OUT = os.path.join(LAB, "outputs", "L3", "a6")
START, OOS0, CRASH0 = 252, 756, 1335
FIXED_CLOCK = lambda: "2026-11-04T00:00:00Z"  # noqa: E731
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
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o).__name__)


def save_json(name: str, obj) -> str:
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")
    return path


def save_csv(name: str, df: pd.DataFrame) -> str:
    path = os.path.join(OUT, name + ".csv")
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def fresh_registry(name: str) -> TrialRegistry:
    """A new append-only, hash-chained registry in outputs/L3/a6/<name>.jsonl with the fixed clock."""
    path = os.path.join(OUT, name + ".jsonl")
    if os.path.exists(path):
        os.remove(path)
    return TrialRegistry(path, clock=FIXED_CLOCK)


def sharpe(x, ppy: int = 252) -> float:
    return round(float(evalkit.sharpe_ratio(np.asarray(x, dtype=float), ppy)), 2)


def torch_setup(seed: int = 3):
    """CPU, one thread, deterministic algorithms, fixed seed. Returns the torch module."""
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    return torch


def torch_versions() -> dict:
    import sklearn
    import torch
    import numpy
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__.split("+")[0],
            "scikit_learn": sklearn.__version__, "threads": 1, "device": "cpu"}


def spearman_cols(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rank correlation of every column of A with y (pooled across all rows)."""
    ry = pd.Series(y).rank().to_numpy()
    out = []
    for j in range(A.shape[1]):
        rj = pd.Series(A[:, j]).rank().to_numpy()
        out.append(float(np.corrcoef(rj, ry)[0, 1]))
    return np.array(out)
