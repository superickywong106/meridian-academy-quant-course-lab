"""Shared helpers for the Module I10 experiments (Course 2 capstone). Not run on its own.

Run the I10 experiments from the repo root with the pinned environment (the freeze file records these pins):
    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with scipy==1.18.1 \
        --with scikit-learn==1.9.1 --with cvxpy==1.9.3 python course_lab/experiments/i10_freeze.py      # then i10_gate.py, then i10_redteam.py

Conventions: Ground-Truth Market seed 3, evaluation from index 252. factory/ and evalkit/ are imported READ-ONLY. Every registry written to outputs uses the FIXED clock
2026-10-27T00:00:00Z, so a re-run regenerates the files byte for byte. Dollars are SYNTHETIC. Nothing here is a real-world number.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
for _p in (HERE, LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from i2_common import parse_flat_yaml  # noqa: E402,F401

START = 252
OUT = os.path.join(LAB, "outputs", "L2", "i10")
L2 = os.path.join(LAB, "outputs", "L2")
DEMOS = os.path.join(LAB, "demos")
FREEZE_RULES = os.path.join(DEMOS, "i10_1_freeze_rules.yaml")
POLICY_V1 = os.path.join(DEMOS, "i2_6_policy_v1.yaml")
POLICY_V11 = os.path.join(DEMOS, "i10_2_policy_v1_1.yaml")
FIXED_CLOCK = lambda: "2026-10-27T00:00:00Z"   # noqa: E731
PINS = {"python": "3.12", "numpy": "2.5.4", "pandas": "3.0.5", "scipy": "1.18.1", "scikit-learn": "1.9.1", "cvxpy": "1.9.3"}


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


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name if name.endswith(".json") else f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
        f.write("\n")
    return path


def save_csv(name: str, df: pd.DataFrame, index: bool = False, float_format: str = "%.6g") -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=index, float_format=float_format)
    return path


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def fresh_registry(filename: str):
    from factory import TrialRegistry
    path = os.path.join(OUT, filename)
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    return TrialRegistry(path, clock=FIXED_CLOCK)


def n_ledger() -> dict:
    """The book's N: the strategy-level ledger (236, I4.6) plus the verified I8 registries (78). Asserts the chains."""
    from factory import TrialRegistry
    led = load_json(os.path.join(L2, "i4", "bakeoff_n_ledger.json"))
    parts = {"strategy_level_bake_off": led["n_true"]}
    heads = {}
    for k in range(1, 7):
        reg = TrialRegistry(os.path.join(L2, "i8", f"trials_i8_{k}.jsonl"))
        ok, msg = reg.verify()
        assert ok, msg
        parts[f"I8.{k}"] = reg.n
        heads[f"trials_i8_{k}"] = reg.anchor()[1]
    return {"parts": parts, "n_book": sum(parts.values()), "i8_heads": heads}


def tail_ratio(x) -> dict:
    """Worst single day's loss divided by the mean daily net return (days of average earnings, lesson I4.4)."""
    x = np.asarray(x, dtype=float)
    mu, worst = float(x.mean()), float(x.min())
    sd = float(x.std(ddof=1))
    return {"mean_daily_bps": 1e4 * mu, "worst_day_pct": 100 * worst, "worst_day_sds": worst / sd,
            "tail_ratio": (-worst / mu) if mu > 0 and worst < 0 else float("nan"), "n_days": len(x)}


def gaussian_ratio(sharpe: float, n: int) -> float:
    """[MATH] expected worst day of n Gaussian days, in daily sds, over the mean daily return sharpe/sqrt(252) (Blom plotting position)."""
    z = -NormalDist().inv_cdf((1 - 0.375) / (n + 0.25))
    return z * math.sqrt(252) / sharpe


def gaussian_false_fail(sharpe: float, n: int, limit: float, draws: int = 2000, seed: int = 10) -> float:
    rng = np.random.default_rng(seed)
    fails = 0
    for _ in range(draws):
        x = rng.normal(sharpe / math.sqrt(252), 1.0, n)
        mu = x.mean()
        fails += not (mu > 0 and -x.min() / mu <= limit)
    return fails / draws
