"""I1.4: the two feature bugs the harness is built to catch, with real numbers.

Run (numpy + pandas only, about 30 s, deterministic):
    python3 course_lab/experiments/i1_feature_pitfalls.py

Part A, a STALE CACHE. A naive cache keyed on (feature name, params) is warmed with the 120/5 momentum feature. Someone then edits the
feature's definition (the look-back is quietly shortened from 120 to 60 days) but keeps its name and params. The naive cache serves the OLD array: the report says
'new definition', the numbers are the old ones. The factory's cache key includes the compute() bytecode hash, so it recomputes.
Part B, a CENTRED WINDOW. One rolling(20, center=True) feature is added to the 120/5 momentum signal (the 'recent' leg is smoothed with
a centred window; after the 5-day skip it still reaches 4 days past day t). We report the Sharpe with and without it, the lag test, and the perturbation test
(change returns after day t; no feature at or before t may move).
Both bugs are planted on purpose. Writes course_lab/outputs/L2/i1/feature_pitfalls.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from i1_common import factory as F, save_json  # noqa: E402
from factory.parts import DecileLongShort, Momentum, PassThrough, _shift_down  # noqa: E402
from factory.testing import perturbation_gap  # noqa: E402

cfg = F.FactoryConfig(cost_mult=1.0)
panel = F.GTMData().load(cfg)


class NaiveCache:
    """What most notebooks do: key = (name, params). Blind to the feature's code and to the data."""

    def __init__(self):
        self.store, self.hits, self.misses = {}, 0, 0

    def get(self, feature, panel):
        k = (feature.name, json.dumps(dict(feature.params), sort_keys=True))
        if k in self.store:
            self.hits += 1
        else:
            self.misses += 1
            self.store[k] = np.asarray(feature.compute(panel))
        return self.store[k]


@dataclass(frozen=True)
class MomentumV2(Momentum):
    """Someone 'made it faster' by shortening the look-back to 60 days inside compute(). Same name, same params, different numbers."""

    def compute(self, panel):
        idx = panel.adj_index
        elig = panel.pit & (panel.g.age >= self.window + self.skip + 5)
        return np.where(elig, _shift_down(idx, self.skip) / _shift_down(idx, 60 + self.skip) - 1, np.nan)


@dataclass(frozen=True)
class CentredMomentum(Momentum):
    """BUG: the 'recent' leg is a centred 20-day mean of the index, so it averages in days after t."""

    @property
    def name(self) -> str:
        return f"mom_{self.window}_{self.skip}_centred20__asof_close_t"

    def compute(self, panel):
        idx = panel.adj_index
        smooth = pd.DataFrame(idx).rolling(20, center=True).mean().to_numpy()
        elig = panel.pit & (panel.g.age >= self.window + self.skip + 5)
        return np.where(elig, _shift_down(smooth, self.skip) / _shift_down(idx, self.window + self.skip) - 1, np.nan)


def book(feature):
    return F.Strategy(f"book[{feature.name}]", (feature,), PassThrough(feature.name), DecileLongShort(0.1, 5), family="momentum")


def sharpes(strategy, **kw):
    return F.evaluate(strategy, F.FactoryConfig(cost_mult=1.0, **kw), data=panel, **kw.pop("extra", {}))


# ---- Part A: stale cache ------------------------------------------------------------------------
v1, v2 = Momentum(120, 5), MomentumV2(120, 5)
assert v1.name == v2.name and dict(v1.params) == dict(v2.params)
naive, fixed = NaiveCache(), F.FeatureCache()
day1_naive = F.evaluate(book(v1), cfg, data=panel, cache=naive)
day1_fixed = F.evaluate(book(v1), cfg, data=panel, cache=fixed)
day2_naive = F.evaluate(book(v2), cfg, data=panel, cache=naive)        # stale: the old array comes back
day2_fixed = F.evaluate(book(v2), cfg, data=panel, cache=fixed)        # recomputed: the key changed
day2_truth = F.evaluate(book(v2), cfg, data=panel)                     # no cache at all
stale = {"day1_net_sharpe_both_caches": day1_naive.net["sharpe"], "day1_factory_cache": day1_fixed.net["sharpe"],
         "day2_naive_cache_net_sharpe": day2_naive.net["sharpe"], "day2_factory_cache_net_sharpe": day2_fixed.net["sharpe"],
         "day2_no_cache_net_sharpe": day2_truth.net["sharpe"],
         "naive_cache_hits_misses_after_day2": [naive.hits, naive.misses], "factory_cache_hits_misses_after_day2": [fixed.hits, fixed.misses],
         "key_day1": fixed.key(v1, panel), "key_day2": fixed.key(v2, panel)}
assert stale["day2_naive_cache_net_sharpe"] == stale["day1_net_sharpe_both_caches"] != stale["day2_no_cache_net_sharpe"] == stale["day2_factory_cache_net_sharpe"]

# ---- Part B: a centred window -------------------------------------------------------------------
clean = F.evaluate(book(v1), cfg, data=panel)
leaky = F.evaluate(book(CentredMomentum(120, 5)), cfg, data=panel)
centred = {"clean": {"gross_sharpe": clean.gross["sharpe"], "net_sharpe": clean.net["sharpe"], "lag_gross_sharpe": clean.lag_gross_sharpe},
           "with_centred_window": {"gross_sharpe": leaky.gross["sharpe"], "net_sharpe": leaky.net["sharpe"], "lag_gross_sharpe": leaky.lag_gross_sharpe},
           "perturbation_gap_clean_feature": perturbation_gap(v1, panel, days=(400, 1500, 2400)),
           "perturbation_gap_centred_feature": perturbation_gap(CentredMomentum(120, 5), panel, days=(400, 1500, 2400)),
           "days_past_t_that_the_window_reaches": 4}
save_json("feature_pitfalls", {"stale_cache": stale, "centred_window": centred})
print("A stale cache:", json.dumps(stale, indent=1))
print("B centred window:", json.dumps(centred, indent=1))
