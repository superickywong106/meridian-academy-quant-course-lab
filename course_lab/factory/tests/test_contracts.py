"""Contract conformance: what every strategy must satisfy before the evaluator will touch it."""
import numpy as np
import pytest

from factory import (Context, ContractError, FactoryConfig, Feature, Portfolio, Signal, Strategy, check_weights, evaluate,
                     infer_periods_per_year, momentum_120_5, reversal_5d, strategy_zero)
from factory.parts import NoSignal
from factory.testing import perturbation_gap, truncate_panel

STRATEGIES = (strategy_zero, momentum_120_5, reversal_5d)


@pytest.mark.parametrize("make", STRATEGIES)
def test_library_strategies_implement_the_protocols(make):
    s = make()
    assert all(isinstance(f, Feature) for f in s.features)
    assert isinstance(s.signal, Signal) and isinstance(s.portfolio, Portfolio)


@pytest.mark.parametrize("make", STRATEGIES)
def test_weights_conform(panel, cfg, make):
    s = make()
    ctx = Context(panel, cfg, cfg.rng())
    feats = {f.name: f.compute(panel) for f in s.features}
    w = check_weights(s.portfolio.weights(ctx, s.signal.score(ctx, feats)), panel, 2.0, s.name)
    assert w.shape == panel.shape and np.isfinite(w).all()


def test_check_weights_rejects_each_kind_of_breach(panel):
    T, N = panel.shape
    good = np.zeros((T, N))
    check_weights(good, panel, 1.0)
    with pytest.raises(ContractError, match="shape"):
        check_weights(good[:-1], panel, 1.0)
    nan = good.copy(); nan[10, 3] = np.nan
    with pytest.raises(ContractError, match="NaN"):
        check_weights(nan, panel, 1.0)
    big = good.copy(); i = np.flatnonzero(panel.pit[300])[:4]; big[300, i] = 0.5      # gross 2.0 against a cap of 1.0
    with pytest.raises(ContractError, match="exceeds the cap"):
        check_weights(big, panel, 1.0)
    ghost = good.copy(); j, k = np.argwhere(~panel.pit)[0]; ghost[j, k] = 0.1
    with pytest.raises(ContractError, match="not trading"):
        check_weights(ghost, panel, 1.0)


def test_the_cap_is_a_rejection_not_a_rescale(panel):
    class Greedy:
        gross_cap = 2.0

        def weights(self, ctx, scores):
            w = np.zeros(ctx.panel.shape)
            w[300:, np.flatnonzero(panel.pit[300])[:6]] = 0.5          # gross 3.0
            return w * ctx.panel.pit

    with pytest.raises(ContractError, match="exceeds the cap"):
        evaluate(Strategy("greedy", (), NoSignal(), Greedy()), FactoryConfig(cost_mult=1.0), data=panel)


@pytest.mark.parametrize("make", STRATEGIES)
def test_truncation_weights_at_t_do_not_change_when_the_future_is_deleted(panel, cfg, make):
    s = make()

    def weights(p):
        ctx = Context(p, cfg, cfg.rng())
        feats = {f.name: f.compute(p) for f in s.features}
        return s.portfolio.weights(ctx, s.signal.score(ctx, feats))

    full = weights(panel)
    for t in (400, 1500):
        assert np.abs(weights(truncate_panel(panel, t))[t] - full[t]).max() == 0.0


@pytest.mark.parametrize("make", STRATEGIES)
def test_perturbation_no_feature_at_t_moves_when_prices_after_t_change(panel, make):
    for f in make().features:
        assert perturbation_gap(f, panel, days=(400, 1500)) == 0.0, f.name


def test_perturbation_test_catches_a_centred_window(panel):
    import pandas as pd

    class CentredSmooth:
        name, version, params, lookback = "smooth20_centred__asof_close_t", "1", {"window": 20}, 20

        def compute(self, p):
            return pd.DataFrame(p.adj_index).rolling(20, center=True).mean().to_numpy()

    assert perturbation_gap(CentredSmooth(), panel, days=(400,)) > 0


def test_annualisation_is_inferred_from_the_calendar_and_asserted(panel):
    import pandas as pd
    assert infer_periods_per_year(panel.dates) == panel.periods_per_year == 252
    assert infer_periods_per_year(pd.date_range("2020-01-03", periods=60, freq="W-FRI")) == 52
    assert infer_periods_per_year(pd.date_range("2020-01-31", periods=24, freq="ME")) == 12
    from factory import panel_from_gtm
    with pytest.raises(ContractError, match="annualisation"):
        panel_from_gtm(panel.g, declared_periods_per_year=365)
