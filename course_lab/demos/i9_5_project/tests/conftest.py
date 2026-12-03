"""Shared fixtures: a small market built from the Ground-Truth Market (seed 3): the 258 slots that never change stock, with 0.3% of closes missing at random
(vendor gaps, seeded), so that a back-fill has something to fill. PIPELINE_PATH points the tests at a different copy of pipeline.py (that is how the
lesson plants a bug 'in a pull request' without touching the clean file)."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(LAB)]
import gtm  # noqa: E402

HERE = Path(__file__).resolve().parents[1]


def load_pipeline():
    path = Path(os.environ.get("PIPELINE_PATH", HERE / "pipeline.py"))
    spec = importlib.util.spec_from_file_location("pipeline_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


@pytest.fixture(scope="session")
def market():
    g = gtm.generate()
    keep = (g.sid == g.sid[0]).all(axis=0)
    idx = pd.DatetimeIndex(g.dates)
    px = pd.DataFrame(g.adjusted_index()[:, keep], index=idx)
    r = pd.DataFrame(g.r[:, keep], index=idx).fillna(0.0)
    opn = px.shift(1) * (1 + pd.DataFrame(g.r_on[:, keep], index=idx).fillna(0.0))
    gaps = np.random.default_rng(11).random(px.shape) < 0.003
    return {"px": px.mask(gaps), "open": opn.mask(gaps), "r": r, "n_gaps": int(gaps.sum())}


@pytest.fixture(scope="session")
def pipeline():
    return load_pipeline()
