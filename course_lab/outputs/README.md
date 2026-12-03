# Canonical [SIM] fixtures

The files in `L1/`, `L2/`, and `L3/` are the committed **canonical [SIM] fixtures**: the simulated numbers the official lessons show. They are not live-market results, not real prices, and not investment advice. Dates use the synthetic calendar (Y01–Y13). Stocks have numeric IDs.

You can read these files without re-running anything. The whole folder is about 12 MiB.

Re-running an experiment may overwrite a fixture in a working copy. The Course 1 smoke check (`python3 tools/smoke.py` at the lab root) copies this lab to a temporary directory before re-running `l1_experiments.py`, so it does not overwrite the fixtures in your copy. Treat the committed files as the frozen canonical [SIM] record unless a later pack says otherwise.

There is no `l2_experiments.py` or `l3_experiments.py` runner. Course 2 and 3 fixtures were produced by the per-lesson modules under `experiments/`.
