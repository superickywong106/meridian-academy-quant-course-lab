"""I1.3 demo: ask the registry which results moved when only the data changed. Five lines of query, no new tool.

Run (numpy + pandas only, about 1 s; reads course_lab/outputs/L2/i1/data_drift_trials.jsonl, written by experiments/i1_data_drift.py):
    python3 course_lab/demos/i1_3_registry_drift_query.py

Group the rows by (strategy, config hash). Any group that saw more than one data version is a candidate for 'the data moved'.
Print the net Sharpe on each version and flag a move bigger than 0.05. The registry is opened for reading only.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factory import TrialRegistry  # noqa: E402

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "L2", "i1", "data_drift_trials.jsonl")
reg = TrialRegistry(path)
print(reg.verify()[1])

seen = collections.defaultdict(dict)                                   # (strategy, config_hash) -> {data_version: net_sharpe}
for r in reg.rows():
    seen[(r["strategy"], r["config_hash"])][r["data_version"]] = r["net_sharpe"]

for (strategy, cfg_hash), versions in seen.items():
    if len(versions) > 1:                                              # same config, more than one data version
        lo, hi = min(versions.values()), max(versions.values())
        flag = "MOVED" if hi - lo > 0.05 else "stable"
        print(f"{strategy:<16} config {cfg_hash}  " + "  ".join(f"{v}: {s:>5.2f}" for v, s in versions.items()) + f"   {flag} ({hi - lo:.2f})")
