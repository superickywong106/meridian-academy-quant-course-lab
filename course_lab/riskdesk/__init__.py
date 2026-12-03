"""riskdesk: Module A2 (Risk Systems & Kill Switches) of Course 3, built ON TOP of the desk (course_lab/desk/, read-only).

    import sys; sys.path.insert(0, "course_lab")          # from the repo root
    from riskdesk import HardenedGate, MessageRate, NotionalPerWindow, PositionLimits, ParentBudget, DeployParity, Heartbeat

The desk's RiskGate takes plug-in checks, (intent, ctx) -> Breach | None. This package supplies the plug-ins and one subclass.
    checks.py      A2.1  pre-trade checks, kill switch with heartbeat, fail-closed gate, signed router
    replay.py      A2.1  the runaway-algo replay (Knight-style), the kill-switch drill
    limits.py      A2.2  limit book (YAML), intraday limit engine, severities, breach log, overrides
    stress.py      A2.3  stress engine: historical replays and hypothetical factor shocks, crowd unwind
    liquidity.py   A2.4  exit-time table, position caps, impact-aware liquidation, the deleveraging spiral
    modelrisk.py   A2.5  model inventory, tiers, hashes, validation cadence, retire-on-breach
    redteam.py     A2.6  the attack harness, the v1 and v2 stacks, the red-team log
    world.py             the Ground-Truth Market + desk market + books, shared by all experiments

Tests:  uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with pytest --with pyyaml --with hypothesis \\
            python -m pytest course_lab/riskdesk -q -p no:cacheprovider
No network and no real broker are used anywhere. Simulated data. Not investment advice.
"""
from . import _paths  # noqa: F401
from .checks import (DeployParity, DuplicateOrder, ExposureLedger, HardenedGate, Heartbeat, MessageRate, NodeContext, NodeQuarantine,
                     NotionalPerWindow, ParentBudget, ParticipationCap, PersistentKillSwitch, PositionLimits, SignedRouter, StrategyHalt)

__all__ = [n for n in dir() if not n.startswith("_")]
