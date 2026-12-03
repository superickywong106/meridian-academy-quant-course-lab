"""I1.2 / I1.4: the capstone's 89 variants rerun through the harness, one registry row each. The Trial Counter reads 89.

Run (numpy + pandas only, about 3 minutes, deterministic):
    python3 course_lab/experiments/i1_trial_sweep.py

Variants (the same ones Course 1 tried in lesson E10.5): 60 breakouts (12 look-backs x 5 holds), 28 momentum settings
(7 look-backs x 4 skips) and the 5-day reversal. All point-in-time, T+1 open, 1x costs. Every variant is one evaluate() call with a
TrialRegistry and a FeatureCache. The registry uses a fixed clock so it regenerates byte for byte.
Writes to course_lab/outputs/L2/i1/ :
  sweep_trials.jsonl      the registry: one JSON row per variant, hash-chained, failures included (89 rows)
  sweep_best_so_far.csv   trial number, strategy, net Sharpe, best net Sharpe so far (the curve that N is hiding)
  sweep_summary.json      N, best by family, charter tally (promote / hold / kill), cache computed vs reused,
                          and parity with course_lab/outputs/L1/e10/capstone_trials.csv (every net Sharpe at 1x and 2x must match)
Charter (lesson E10.1): P1 net Sharpe at 1x >= 0.50, P2 net Sharpe at 2x > 0, P3 t >= 3.0 with t = Sharpe x sqrt(12) [MATH].
"""
from __future__ import annotations

import math
import os

import pandas as pd

from i1_common import FIXED_CLOCK, L1, OUT, factory as F, save_csv, save_json  # noqa: E402

os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, "sweep_trials.jsonl")
if os.path.exists(path):
    os.remove(path)
reg = F.TrialRegistry(path, clock=FIXED_CLOCK)
cache = F.FeatureCache()
cfg = F.FactoryConfig(cost_mult=1.0)
panel = F.GTMData().load(cfg)

variants = [(f"high{L}_hold{H}", F.strategy_zero(L, H)) for L in range(10, 121, 10) for H in (1, 2, 5, 10, 20)]
variants += [(f"mom{L}_skip{S}", F.momentum(L, S)) for L in (40, 60, 80, 100, 120, 160, 200) for S in (0, 5, 10, 21)]
variants += [("rev5_daily", F.reversal_5d())]
assert len(variants) == 89

rows, best = [], -99.0
for name, strat in variants:
    ts = F.evaluate(strat, cfg, data=panel, registry=reg, cache=cache)
    best = max(best, ts.net["sharpe"])
    rows.append({"trial": ts.n_trials, "config": name, "family": strat.family, "net_sharpe": ts.net["sharpe"],
                 "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x, "best_so_far": best})
df = pd.DataFrame(rows)
df["t_stat"] = (df.net_sharpe * math.sqrt(12)).round(2)
df["status"] = ["promote" if (s >= 0.5 and s2 > 0 and t >= 3.0) else ("hold" if s >= 0.5 else "kill") for s, s2, t in zip(df.net_sharpe, df.net_sharpe_2x, df.t_stat)]
save_csv("sweep_best_so_far", df[["trial", "config", "family", "net_sharpe", "best_so_far"]])

old = pd.read_csv(os.path.join(L1, "e10", "capstone_trials.csv"))
match = bool((old.config.tolist() == df.config.tolist()) and (old.net_sharpe_full.round(2).tolist() == df.net_sharpe.round(2).tolist())
             and (old.net_sharpe_2x.round(2).tolist() == df.net_sharpe_2x.round(2).tolist()) and (old.status.tolist() == df.status.tolist()))
assert match, "harness sweep disagrees with course_lab/outputs/L1/e10/capstone_trials.csv"
ok, msg = reg.verify(expected_n=89)
assert ok, msg
fam_best = {f: {"config": d.loc[d.net_sharpe.idxmax(), "config"], "net_sharpe": float(d.net_sharpe.max())} for f, d in df.groupby("family")}
summary = {"n_trials": reg.n, "n_distinct_configs": reg.n_distinct_configs(), "by_family": df.family.value_counts().to_dict(),
           "best_by_family": fam_best, "tally": df.status.value_counts().to_dict(), "registry_verify": msg,
           "anchor": list(reg.anchor()), "feature_cache": {"computed": cache.misses, "reused": cache.hits, "evaluate_calls": len(variants)},
           "matches_course1_capstone_trials_csv": match, "data_version": panel.version}
save_json("sweep_summary", summary)
print("N =", reg.n, "| distinct configs", reg.n_distinct_configs(), "|", msg, "| anchor", reg.anchor())
print("best by family:", fam_best)
print("tally:", summary["tally"], "| matches Course 1 capstone_trials.csv:", match)
print("feature cache: computed", cache.misses, "reused", cache.hits, "over", len(variants), "evaluate() calls")
print(df.loc[[0, 9, 19, 29, 59, 87, 88], ["trial", "config", "net_sharpe", "best_so_far"]].to_string(index=False))
