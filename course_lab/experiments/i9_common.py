"""Shared helpers for the Module I9 experiments (Data and Software Engineering for Trading Systems).

Not run directly. Imported by i9_ingest.py, i9_pit_db.py, i9_parity.py, i9_repro.py, i9_repro_worker.py, i9_ci_canary.py and
i9_observability.py, and by the demos i9_*.py in course_lab/demos/. Run those from the repo root, e.g.

    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 --with duckdb==2.0.0 \
        --with pyarrow==26.0.0 --with pydantic==2.14.1 python course_lab/experiments/i9_ingest.py

Conventions (same as the I3, I4 and I7 experiments):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days. Y00 is warm-up; every statistic covers Y01-Y12
    (index 252 onward, START = 252). Weights decided at close t trade at the next open (T+1).
  * gtm.py, strategies.py, toolkit/*, factory/*, evalkit/* and every existing output are imported or read, never edited.
    Outputs of this module go to course_lab/outputs/L2/i9/.
  * Registries written to outputs use a FIXED clock, so a re-run is byte-identical: TrialRegistry(path, clock=FIXED_CLOCK).
  * Everything an "engineering" experiment adds to the market (a vendor file, a corrections feed, a live engine, a log) is a small SYNTHETIC
    extension, seeded and labelled as such where it is built. The Ground-Truth Market has no vendor, no feed and no clock; we simulate those.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (LAB, os.path.join(LAB, "toolkit"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

START = 252
OUT = os.path.join(LAB, "outputs", "L2", "i9")
L1 = os.path.join(LAB, "outputs", "L1")
L2 = os.path.join(LAB, "outputs", "L2")
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"  # noqa: E731  (registries written to outputs are byte-identical on rerun)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serialisable: {type(o).__name__}")


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_default)
        f.write("\n")
    return path


def save_csv(name: str, df: pd.DataFrame, index: bool = False) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=index, float_format="%.6g", lineterminator="\n")
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def content_hash(df: pd.DataFrame, keys: list[str]) -> str:
    """Hash of the CONTENT of a table: sorted by key, fixed column order, NaN as a sentinel, floats at stored precision.
    Does not change when a library upgrade changes how Parquet is written (the E5.6 idea)."""
    d = df.sort_values(keys).reset_index(drop=True)
    h = hashlib.sha256()
    for col in d.columns:
        h.update(col.encode())
        s = d[col]
        if pd.api.types.is_float_dtype(s):
            h.update(np.nan_to_num(s.to_numpy("float64"), nan=-9.999999e9).tobytes())
        elif pd.api.types.is_integer_dtype(s):
            h.update(s.to_numpy("int64").tobytes())
        else:
            h.update("\x1f".join(map(str, s)).encode())
    return h.hexdigest()


def sharpe(x, start: int = START) -> float:
    import quantkit as qk
    return qk.tear_sheet(x, start=start)["sharpe"]


def versions() -> dict:
    """Library versions of what this process actually loaded (so an output does not change just because an extra package was installed)."""
    import platform
    out = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("duckdb", "pyarrow", "pydantic"):
        m = sys.modules.get(mod)
        if m is not None and hasattr(m, "__version__"):
            out[mod] = m.__version__
    return out
