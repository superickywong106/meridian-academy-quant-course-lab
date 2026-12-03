"""E2.3 demo: a seed fixes the dice, not the table they roll over. Stamp every result with a run manifest.

Run (Python 3.12, numpy 2.5.4; standard library otherwise):
    uv run --no-project --python 3.12 --with numpy==2.5.4 python course_lab/demos/e2_3_run_manifest.py

Synthetic daily returns (750 days). The "experiment" is a bootstrap 90% interval for the annualised Sharpe.
We show: (1) same data + same seed + same config -> same run id; (2) the SAME numbers in a different row order
with the SAME seed -> a different interval, and a different data hash that tells you why;
(3) compounding the same numbers in a different order changes the last digits, so golden-file tests need a tolerance.
(4) the cliffhanger for E2.4: a returns function that SUMS daily returns instead of compounding them is wrong in every commit,
so `git bisect` has no good commit to find.
In a real repo add the code version: `git describe --always --dirty` (the string ends in -dirty if you have uncommitted edits).
"""
import hashlib
import json
import os

import numpy as np


def sha(obj) -> str:
    raw = obj.tobytes() if isinstance(obj, np.ndarray) else json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def run(returns: np.ndarray, seed: int, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(returns), size=(n_boot, len(returns)))
    sample = returns[idx]
    boot = sample.mean(axis=1) / sample.std(axis=1, ddof=1) * np.sqrt(252)
    lo, hi = np.percentile(boot, [5, 95])
    config = {"experiment": "sharpe_bootstrap", "n_boot": n_boot, "annualisation": 252, "ddof": 1}
    manifest = {"config": config, "seed": seed, "data_sha256": sha(returns)[:12], "numpy": np.__version__,
                "code": os.environ.get("GIT_DESCRIBE", "not-recorded"), "trial_no": 1}
    manifest["run_id"] = sha(manifest)[:12]
    manifest["result"] = {"sharpe_90pct_interval": [round(float(lo), 3), round(float(hi), 3)]}
    return manifest


returns = np.random.default_rng(2026).normal(0.0004, 0.01, 750)
a, b = run(returns, seed=42), run(returns, seed=42)
print("run 1 manifest:", json.dumps(a))
print("run 2 same run_id and same result:", a["run_id"] == b["run_id"] and a["result"] == b["result"])

shuffled = returns.copy()
np.random.default_rng(1).shuffle(shuffled)
c = run(shuffled, seed=42)
print("same numbers, same seed, rows in a different order:")
print("  data hash  ", a["data_sha256"], "->", c["data_sha256"])
print("  interval   ", a["result"]["sharpe_90pct_interval"], "->", c["result"]["sharpe_90pct_interval"])
print("  run_id     ", a["run_id"], "->", c["run_id"])

g1, g2 = float(np.prod(1 + returns)), float(np.prod(1 + shuffled))
print(f"growth of $1, same 750 returns in two orders: {g1!r} vs {g2!r} | identical bits: {g1 == g2} | np.isclose: {bool(np.isclose(g1, g2, rtol=1e-12, atol=0))}")

total_sum, total_compounded = float(np.sum(returns)), float(np.prod(1 + returns) - 1)
print(f"total return of the same 750 days: sum of daily returns {total_sum:.4f} vs compounded {total_compounded:.4f}")
