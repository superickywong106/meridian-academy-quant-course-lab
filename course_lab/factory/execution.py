"""ExecutionSim: the only code that turns target weights into P&L. A thin wrapper over gtm.pnl_from_weights.

Defaults to the T+1 rule: weights decided at the close of day t trade at the open of day t+1, with the half-spread
cost model scaled by config.cost_mult. The same-bar bug is available only when the config says allow_bug=True.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import _paths  # noqa: F401
import gtm  # noqa: E402

from .config import FactoryConfig
from .contracts import Fills, Panel


@dataclass(frozen=True)
class GTMExecution:
    def run(self, panel: Panel, weights, config: FactoryConfig) -> Fills:
        p = gtm.pnl_from_weights(panel.g, weights, config.execution, cost_mult=float(config.cost_mult),
                                 commission_bps=config.commission_bps)
        return Fills(gross=p["gross"], net=p["net"], cost=p["cost"], turnover=p["turnover"], exec_w=p["exec_w"])
