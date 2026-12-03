"""I9.4 worker: run the I3.6 lab candidate once and print bit-level digests of what it produced. Called by i9_repro.py, one process per environment.

    uv run --no-project --python 3.12 --with numpy==2.5.4 --with pandas==3.0.5 python course_lab/experiments/i9_repro_worker.py

Prints one JSON line: library versions, thread settings, sha256 of the weight matrix and of the daily net returns (raw float64 bytes),
the net Sharpe to 17 significant digits (and the 2-decimal figure the toolkit prints), and the net-return series itself (so the parent can measure the largest absolute difference).
The lab candidate is lab_mom_21d_neutral_tradable (factory Momentum 120/5, rank within sector, cap >= US$0.5bn, decile long-short, every 21 days).
"""
from __future__ import annotations

import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i9_common as C  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

try:
    from factory import FactoryConfig, GTMData, GTMExecution  # noqa: E402
    from i3_lab_ship import make_strategy, pipeline_weights  # noqa: E402
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    W = pipeline_weights(make_strategy(21, True, True), panel, cfg)
    net = GTMExecution().run(panel, W, cfg).net
    x = net[C.START:]
    sh = repr(float(x.mean() / x.std(ddof=1) * np.sqrt(252)))        # unrounded: the toolkit rounds to 2 decimals, a bit comparison must not
    # three steps that are NOT in the book itself but sit next to it on a real desk: a rolling volatility feature (pandas), a covariance matrix
    # and its top eigenvalue (BLAS/LAPACK), and one long dot product (BLAS level 1)
    import pandas as pd
    g = panel.g
    rets = np.nan_to_num(g.r[C.START:, :], nan=0.0)
    roll = pd.DataFrame(g.r).rolling(60, min_periods=60).std().to_numpy()
    cov = np.cov(rets, rowvar=False)
    rng = np.random.default_rng(0)
    xv, yv = rng.normal(0, 0.01, 4_000_000), rng.normal(0, 0.01, 4_000_000)
    out = {"ok": True,
           "rolling_std60_sha256": C.sha256_array(np.nan_to_num(roll, nan=-1.0)), "cov_sha256": C.sha256_array(cov),
           "eig_top_repr": repr(float(np.linalg.eigvalsh(cov)[-1])), "dot_repr": repr(float(np.dot(xv, yv))), "versions": C.versions(), "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
           "weights_sha256": C.sha256_array(W), "net_sha256": C.sha256_array(net[C.START:]), "data_version": panel.version, "net_sharpe_full": sh, "net_sharpe_2dp": C.sharpe(net),
           "net_sum_repr": repr(float(np.sum(net[C.START:]))), "net": net[C.START:].tolist()}
except Exception as e:  # noqa: BLE001  (a clean failure IS a result: the environment cannot run the code)
    out = {"ok": False, "versions": C.versions(), "error": f"{type(e).__name__}: {str(e)[:300]}"}
print(json.dumps(out))
