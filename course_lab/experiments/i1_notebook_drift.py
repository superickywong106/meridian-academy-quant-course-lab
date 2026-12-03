"""I1.1 cold open: three notebooks, one strategy, three Sharpe ratios. Each notebook is a copy of the one before, plus ONE edit.

Run (numpy + pandas only, about 10 s, deterministic):
    python3 course_lab/experiments/i1_notebook_drift.py

The strategy is Course 1's 120/5 momentum book (the one edge that survived, net Sharpe 0.54). The three 'notebooks' are the same
harness called with the config a copy-pasted notebook would silently carry:
  notebook 1  the Course 1 notebook: evaluation starts after the warm-up year, costs on                       -> 0.54
  notebook 2  copy of 1; the line that slices off the warm-up year was deleted as clutter                      -> 0.50
  notebook 3  copy of 2; costs switched off 'to see the raw signal' and never switched back on               -> 1.27
Illustrative scenario: the three edits are typical, not a measured rate. The numbers are real runs.
Writes course_lab/outputs/L2/i1/notebook_drift.json : the three Sharpe ratios, the three config hashes, and the exact config fields that differ.
"""
from __future__ import annotations

from i1_common import factory as F, save_json  # noqa: E402

panel = F.GTMData().load(F.FactoryConfig(cost_mult=1.0))
book = F.momentum_120_5()
notebooks = [("notebook 1: the Course 1 notebook", {}),
             ("notebook 2: copy of 1, warm-up slice deleted", {"start": 0}),
             ("notebook 3: copy of 2, costs switched off", {"start": 0, "cost_mult": 0.0})]
rows, cfgs = [], []
for label, edit in notebooks:
    cfg = F.FactoryConfig(**{"cost_mult": 1.0, "lags": (), "cost_sweep": (), **edit})
    ts = F.evaluate(book, cfg, data=panel)
    cfgs.append(cfg.to_dict())
    rows.append({"notebook": label, "edit": edit or "none", "net_sharpe": ts.net["sharpe"], "cagr_pct": ts.net["cagr_pct"],
                 "config_hash": cfg.hash()})
base = cfgs[0]
for r, c in zip(rows, cfgs):
    r["fields_that_differ_from_notebook_1"] = {k: c[k] for k in c if c[k] != base[k]}
assert [r["net_sharpe"] for r in rows] == [0.54, 0.50, 1.27], rows
save_json("notebook_drift", {"strategy": book.name, "data_version": panel.version, "notebooks": rows,
                             "note": "Same strategy, same market, same code. Three different Sharpe ratios; the harness names the difference."})
for r in rows:
    print(f"{r['net_sharpe']:>5.2f}  {r['notebook']:<46} hash {r['config_hash']}  differs: {r['fields_that_differ_from_notebook_1']}")
