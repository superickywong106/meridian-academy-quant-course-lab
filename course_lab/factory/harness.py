"""evaluate(strategy, config): the one door every strategy goes through.

    features (cached) -> signal -> portfolio -> check_weights -> execution sim -> tear sheet (course_lab/toolkit/quantkit.py)
    and, if you pass a registry, one trial row appended at the end (or on rejection).

The evaluator knows nothing about any particular strategy. Rejected runs (a component broke its contract) are logged
as trials too, because trying a variant is a trial even when it fails.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import _paths  # noqa: F401
import quantkit as qk  # noqa: E402  (course_lab/toolkit/quantkit.py, read-only)

from .cache import FeatureCache
from .config import FactoryConfig
from .contracts import Context, ContractError, DataSource, ExecutionSim, Panel, Strategy, check_weights
from .data import GTMData
from .execution import GTMExecution
from .registry import TrialRegistry


@lru_cache(maxsize=1)
def code_version() -> str:
    """Names the code that produced a result. In a git repo set FACTORY_CODE_VERSION=$(git describe --always --dirty);
    otherwise a hash of the factory sources plus gtm.py, strategies.py and quantkit.py, which changes on ANY edit."""
    env = os.environ.get("FACTORY_CODE_VERSION")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(os.path.join(here, f) for f in os.listdir(here) if f.endswith(".py"))
    files += [os.path.join(_paths.LAB, "gtm.py"), os.path.join(_paths.LAB, "strategies.py"),
              os.path.join(_paths.LAB, "toolkit", "quantkit.py")]
    h = hashlib.sha256()
    for f in files:
        if os.path.exists(f):
            h.update(os.path.basename(f).encode())
            with open(f, "rb") as fh:
                h.update(fh.read())
    return "src-" + h.hexdigest()[:12]


@dataclass(frozen=True)
class TearSheet:
    """What evaluate() returns. A Sharpe never travels without its N (or the word 'unregistered')."""
    strategy: str
    family: str
    gross: dict                      # quantkit.tear_sheet keys: sharpe, cagr_pct, vol_pct, max_dd_pct, longest_underwater_days, final_wealth
    net: dict
    market: dict                     # buy-and-hold the market factor over the same days
    turnover_x: float                # turnover, units traded per year
    cost_drag_pct: float             # cost drag, % of capital per year
    lag_gross_sharpe: dict           # gross Sharpe under t+1_close / t+1_open / t+2_open ({} if switched off)
    cost_net_sharpe: dict            # net Sharpe at 0x / 1x / 2x / 3x costs ({} if switched off)
    random_net_sharpe: dict          # net Sharpe of seeded random 20-stock books under the same rules ({} if monkeys=0)
    n_trials: int | None             # registry rows after this run (None = no registry was passed)
    run: dict                        # config_hash, data_version, code_version, seed, trial
    gross_returns: np.ndarray = field(repr=False, compare=False)
    net_returns: np.ndarray = field(repr=False, compare=False)

    def headline(self) -> str:
        n = "unregistered" if self.n_trials is None else str(self.n_trials)
        return (f"{self.strategy:<22} net Sharpe {self.net['sharpe']:>6.2f}  gross {self.gross['sharpe']:>6.2f}  "
                f"market {self.market['sharpe']:>5.2f}  N={n}")

    def cite(self) -> str:
        """The only way to quote a number: refuses a run that is not in a registry."""
        if self.n_trials is None:
            raise ValueError("unregistered run: pass a TrialRegistry to evaluate() before you quote this number")
        return f"net Sharpe {self.net['sharpe']:.2f}  N={self.n_trials}  run {self.run['config_hash']} on {self.run['data_version']}"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("gross_returns"), d.pop("net_returns")
        return d


def _result(ts_fields: dict) -> dict:
    return {k: ts_fields[k] for k in ("gross", "net", "market", "turnover_x", "cost_drag_pct", "lag_gross_sharpe", "cost_net_sharpe", "random_net_sharpe")}


def _random_baseline(panel: Panel, config: FactoryConfig, sim: ExecutionSim, net_sharpe: float) -> dict:
    """`config.monkeys` zero-skill books: every 21 days pick 20 random tradable stocks, equal weight, hold. Same sim, same costs.
    Seeded from config.seed, independent of the strategy. Tells you where your Sharpe sits among coin flips."""
    T, N = panel.shape
    rng = np.random.default_rng([config.seed, 7919])
    g, out = panel.g, []
    for _ in range(config.monkeys):
        w, cur = np.zeros((T, N)), np.zeros(N)
        for t in range(T):
            if t % 21 == 0:
                live = np.flatnonzero(panel.pit[t])
                cur = np.zeros(N)
                if len(live) >= 20:
                    cur[rng.choice(live, 20, replace=False)] = 1 / 20
            elif t:
                cur = np.where(g.sid[t] == g.sid[t - 1], cur, 0.0)
            w[t] = cur
        out.append(qk.tear_sheet(sim.run(panel, w, config).net, start=config.start, periods_per_year=panel.periods_per_year)["sharpe"])
    out = np.array(out)
    return {"n": int(len(out)), "median": round(float(np.median(out)), 2), "p95": round(float(np.percentile(out, 95)), 2),
            "max": round(float(out.max()), 2), "share_at_or_above_strategy": round(float((out >= net_sharpe).mean()), 3)}


def evaluate(strategy: Strategy, config: FactoryConfig, *, data: DataSource | Panel | None = None,
             registry: TrialRegistry | None = None, cache: FeatureCache | None = None,
             sim: ExecutionSim | None = None) -> TearSheet:
    panel = data if isinstance(data, Panel) else (data or GTMData()).load(config)
    sim = sim or GTMExecution()
    ctx = Context(panel, config, config.rng())
    ident = {"strategy": strategy.name, "family": strategy.family, "config_hash": config.hash(), "seed": config.seed,
             "cost_multiple": config.cost_mult, "universe": config.universe, "data_version": panel.version,
             "code_version": code_version(), "config": config.to_dict()}
    try:
        feats = {}
        for f in strategy.features:
            feats[f.name] = cache.get(f, panel) if cache is not None else np.asarray(f.compute(panel))
        scores = strategy.signal.score(ctx, feats)
        cap = min(config.gross_cap, getattr(strategy.portfolio, "gross_cap", config.gross_cap))   # the stricter of the two limits
        w = check_weights(strategy.portfolio.weights(ctx, scores), panel, cap, strategy.name)
    except ContractError as e:
        if registry is not None:
            registry.append(**ident, status="rejected", error=str(e))
        raise

    ppy, s = panel.periods_per_year, config.start
    fills = sim.run(panel, w, config)
    gross, net = qk.tear_sheet(fills.gross, start=s, periods_per_year=ppy), qk.tear_sheet(fills.net, start=s, periods_per_year=ppy)
    market = qk.tear_sheet(panel.g.mkt, start=s, periods_per_year=ppy)
    lag = {ex: qk.tear_sheet(sim.run(panel, w, dataclasses.replace(config, execution=ex)).gross, start=s, periods_per_year=ppy)["sharpe"]
           for ex in config.lags}
    sweep = {f"{cm:g}x": qk.tear_sheet(sim.run(panel, w, dataclasses.replace(config, cost_mult=cm)).net, start=s, periods_per_year=ppy)["sharpe"]
             for cm in config.cost_sweep}
    rand = _random_baseline(panel, config, sim, net["sharpe"]) if config.monkeys else {}
    fields = {"gross": gross, "net": net, "market": market, "random_net_sharpe": rand,
              "turnover_x": round(float(fills.turnover[s:].mean() * ppy), 1),
              "cost_drag_pct": round(float(fills.cost[s:].mean() * ppy * 100), 2),
              "lag_gross_sharpe": lag, "cost_net_sharpe": sweep}
    n, trial = None, None
    if registry is not None:
        row = registry.append(**ident, status="ok", net_sharpe=net["sharpe"], result=_result(fields))
        n, trial = row["trial"], row["trial"]
    run = {k: ident[k] for k in ("config_hash", "data_version", "code_version", "seed")} | {"trial": trial}
    return TearSheet(strategy=strategy.name, family=strategy.family, n_trials=n, run=run,
                     gross_returns=fills.gross[s:], net_returns=fills.net[s:], **fields)
