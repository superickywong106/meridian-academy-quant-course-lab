"""I1.6: ten one-line 'improvements' a refactor could make during a migration, and which parity check catches each.

Run (numpy + pandas only, about 60 s, deterministic):
    python3 course_lab/experiments/i1_migration_mutants.py

We do NOT claim an AI makes these edits at any rate; they are plausible tidy-ups, planted on purpose (the same device as lesson E2.4's
'break it on purpose'). Each mutant is applied to the harness version of Course 1's momentum book or Strategy Zero. Four checks:
  golden   gross and net tear sheets equal the Course 1 golden file exactly (real_edge_momentum.json, strategy_zero.json stages C and D)
  weights  the weight matrix equals the clean strategy's, cell for cell (catches code changes; blind to config changes)
  contract an exception: ContractError from the harness, or ValueError from the config / annualisation assertion
  perturb  a feature at or before day t moves when returns after t are rewritten (catches look-ahead; blind to everything else)
A mutant that nothing catches is either harmless (an equivalent mutant) or a hole in the checks. We say which.
Writes course_lab/outputs/L2/i1/migration_mutants.json and migration_mutants.csv.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from i1_common import factory as F, load_l1, save_csv, save_json  # noqa: E402
from factory import parts  # noqa: E402
from factory.testing import perturbation_gap  # noqa: E402

panel = F.GTMData().load(F.FactoryConfig(cost_mult=1.0))
mom_gold = load_l1("real_edge_momentum.json")
zero_gold = load_l1("strategy_zero.json")["stages"]
gold = {"momentum": (mom_gold["gross"], mom_gold["net"]), "zero": (zero_gold["C_fix_survivorship_PIT"], zero_gold["D_add_costs"])}
CLEAN = {"momentum": F.momentum_120_5(), "zero": F.strategy_zero()}


def weights_of(s, cfg):
    ctx = F.Context(panel, cfg, cfg.rng())
    feats = {f.name: f.compute(panel) for f in s.features}
    return s.portfolio.weights(ctx, s.signal.score(ctx, feats))


@dataclass(frozen=True)
class PriorMaxCentred(parts.PriorMax):
    def compute(self, panel):
        return pd.DataFrame(panel.adj_index).shift(1).rolling(self.window, min_periods=self.window, center=True).max().to_numpy()


@dataclass(frozen=True)
class MomentumNoMargin(parts.Momentum):
    def compute(self, panel):
        idx, e = panel.adj_index, panel.pit & (panel.g.age >= self.window + self.skip)
        return np.where(e, parts._shift_down(idx, self.skip) / parts._shift_down(idx, self.window + self.skip) - 1, np.nan)


@dataclass(frozen=True)
class MomentumNanToZero(parts.Momentum):
    def compute(self, panel):
        return np.nan_to_num(super().compute(panel))


@dataclass(frozen=True)
class BreakoutStrict(parts.BreakoutFlag):
    def score(self, ctx, features):
        g = ctx.panel.g
        return (((g.age >= self.window + 1) & (g.sid >= 0)) & (features["adjidx__asof_close_t"] > features[f"priormax_{self.window}__asof_close_t"])).astype(float)


def swap_feature(s, new):
    return dataclasses.replace(s, features=tuple(new if f.name == new.name else f for f in s.features))


mutants = [
    ("M1", "hold loop runs 9 days, not 10", "zero", lambda: (dataclasses.replace(CLEAN["zero"], portfolio=parts.HoldEqualWeight(9)), {})),
    ("M2", "'tidy' >= to > in the breakout test", "zero", lambda: (dataclasses.replace(CLEAN["zero"], signal=BreakoutStrict(20)), {})),
    ("M3", "rolling max made centred 'for symmetry'", "zero", lambda: (swap_feature(CLEAN["zero"], PriorMaxCentred(20)), {})),
    ("M4", "drop the +5 age margin on momentum", "momentum", lambda: (swap_feature(CLEAN["momentum"], MomentumNoMargin(120, 5)), {})),
    ("M5", "fill NaN scores with 0 'to avoid NaNs'", "momentum", lambda: (swap_feature(CLEAN["momentum"], MomentumNanToZero(120, 5)), {})),
    ("M6", "rebalance every 7 days, not 5", "momentum", lambda: (dataclasses.replace(CLEAN["momentum"], portfolio=parts.DecileLongShort(0.1, 7)), {})),
    ("M7", "default fill moved to the close ('cleaner')", "momentum", lambda: (CLEAN["momentum"], {"execution": "t+1_close"})),
    ("M8", "universe switched to today's survivors", "momentum", lambda: (CLEAN["momentum"], {"universe": "survivors"})),
    ("M9", "costs off 'for a cleaner chart'", "momentum", lambda: (CLEAN["momentum"], {"cost_mult": 0.0})),
    ("M10", "annualise with 365 'like the crypto tutorial'", "momentum", lambda: (CLEAN["momentum"], {"_ppy": 365})),
]

rows = []
for mid, edit, target, build in mutants:
    strat, kw = build()
    ppy = kw.pop("_ppy", None)
    cfg = F.FactoryConfig(**{"cost_mult": 1.0, **kw})
    base_cfg = F.FactoryConfig(cost_mult=1.0)
    caught, net = {"golden": False, "weights": False, "contract": False, "perturb": False}, None
    try:
        data = F.panel_from_gtm(panel.g, declared_periods_per_year=ppy) if ppy else panel
        ts = F.evaluate(strat, cfg, data=data)
        net = ts.net["sharpe"]
        caught["golden"] = (ts.gross, ts.net) != gold[target]
        caught["weights"] = not np.array_equal(weights_of(strat, cfg), weights_of(CLEAN[target], base_cfg))
        caught["perturb"] = any(perturbation_gap(f, panel, days=(400, 1500)) > 0 for f in strat.features)
    except (F.ContractError, ValueError):
        caught["contract"] = True
    verdict = ", ".join(k for k, v in caught.items() if v) or "NOTHING"
    rows.append({"mutant": mid, "edit": edit, "target": target, "net_sharpe": "" if net is None else net,
                 "clean_net_sharpe": gold[target][1]["sharpe"], **caught, "caught_by": verdict})
df = pd.DataFrame(rows)
save_csv("migration_mutants", df)
save_json("migration_mutants", {"rows": rows, "n_mutants": len(rows), "n_caught": int(sum(r["caught_by"] != "NOTHING" for r in rows)),
                                "survivors": [r["mutant"] for r in rows if r["caught_by"] == "NOTHING"]})
print(df[["mutant", "edit", "net_sharpe", "clean_net_sharpe", "caught_by"]].to_string(index=False))
