"""factory: research harness v0 (Course 2, Module I1).

    import sys; sys.path.insert(0, "course_lab")          # from the repo root
    from factory import FactoryConfig, evaluate, strategy_zero, momentum_120_5, TrialRegistry, FeatureCache

    cfg = FactoryConfig(cost_mult=1.0)                    # cost_mult has no default
    ts  = evaluate(momentum_120_5(), cfg, registry=TrialRegistry("results/trials.jsonl"), cache=FeatureCache())
    print(ts.headline())                                  # ... net Sharpe 0.54 ... N=1

Contracts live in contracts.py, concrete parts in parts.py, the strategies in library.py.
Tests: uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pytest python -m pytest course_lab/factory -q -p no:cacheprovider
"""
from . import _paths  # noqa: F401
from .cache import FeatureCache, code_digest
from .config import FactoryConfig
from .contracts import (Context, ContractError, DataSource, ExecutionSim, Feature, Fills, Panel, Portfolio, Signal, Strategy,
                        check_weights)
from .data import GTMData, infer_periods_per_year, panel_from_gtm
from .execution import GTMExecution
from .harness import TearSheet, code_version, evaluate
from .library import legacy_strategy, momentum, momentum_120_5, reversal_5d, strategy_zero
from .registry import TrialRegistry

__all__ = ["FactoryConfig", "evaluate", "TearSheet", "TrialRegistry", "FeatureCache", "Strategy", "ContractError", "check_weights",
           "Panel", "Context", "Fills", "DataSource", "Feature", "Signal", "Portfolio", "ExecutionSim", "GTMData", "GTMExecution",
           "panel_from_gtm", "infer_periods_per_year", "code_digest", "code_version",
           "strategy_zero", "momentum", "momentum_120_5", "reversal_5d", "legacy_strategy"]
