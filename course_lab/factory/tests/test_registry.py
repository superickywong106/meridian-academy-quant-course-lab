"""The trial registry: append-only, one row per variant, failures included, and tamper-evident."""
import json

import numpy as np
import pytest

from factory import ContractError, FactoryConfig, Strategy, TrialRegistry, evaluate, momentum_120_5, strategy_zero
from factory.parts import HoldEqualWeight, NoSignal


@pytest.fixture
def reg(tmp_path):
    return TrialRegistry(str(tmp_path / "trials.jsonl"), clock=lambda: "2026-10-24T00:00:00Z")


def test_each_evaluate_appends_exactly_one_row_and_n_is_the_row_count(panel, cfg, reg):
    assert reg.n == 0
    a = evaluate(momentum_120_5(), cfg, data=panel, registry=reg)
    b = evaluate(strategy_zero(), cfg, data=panel, registry=reg)
    assert (a.n_trials, b.n_trials, reg.n) == (1, 2, 2)
    row = reg.rows()[0]
    for key in ("trial", "utc_time", "strategy", "family", "config_hash", "code_version", "data_version", "seed", "cost_multiple",
                "universe", "status", "net_sharpe", "result", "prev", "hash"):
        assert key in row, key
    assert row["status"] == "ok" and row["net_sharpe"] == a.net["sharpe"] == 0.54
    assert row["config_hash"] == cfg.hash() and row["data_version"] == panel.version
    assert a.headline().endswith("N=1") and b.headline().endswith("N=2")


def test_without_a_registry_the_headline_says_unregistered(panel, cfg):
    assert evaluate(momentum_120_5(), cfg, data=panel).headline().endswith("N=unregistered")


def test_a_rejected_run_is_still_a_trial(panel, cfg, reg):
    class NanPortfolio:
        gross_cap = 2.0

        def weights(self, ctx, scores):
            w = np.zeros(ctx.panel.shape)
            w[5, 0] = np.nan
            return w

    bad = Strategy("nan_book", (), NoSignal(), NanPortfolio())
    with pytest.raises(ContractError, match="NaN"):
        evaluate(bad, cfg, data=panel, registry=reg)
    assert reg.n == 1 and reg.rows()[0]["status"] == "rejected" and "NaN" in reg.rows()[0]["error"]


def test_rerunning_the_same_config_adds_a_row_but_not_a_distinct_config(panel, cfg, reg):
    for _ in range(3):
        evaluate(momentum_120_5(), cfg, data=panel, registry=reg)
    assert reg.n == 3 and reg.n_distinct_configs() == 1
    assert reg.count("momentum") == 3 and reg.count("breakout") == 0


def test_the_file_is_jsonl_and_old_rows_are_never_rewritten(tmp_path):
    path = tmp_path / "t.jsonl"
    reg = TrialRegistry(str(path), clock=lambda: "t")
    reg.append(strategy="a", family="f", config_hash="1")
    first = path.read_bytes()
    reg.append(strategy="b", family="f", config_hash="2")
    assert path.read_bytes().startswith(first)                     # byte-for-byte prefix: append only
    assert [json.loads(l)["trial"] for l in path.read_text().splitlines()] == [1, 2]
    assert not any(hasattr(reg, m) for m in ("delete", "update", "remove", "clear", "rewrite"))


def test_verify_detects_edit_delete_reorder_and_truncation(tmp_path):
    path = tmp_path / "t.jsonl"
    reg = TrialRegistry(str(path), clock=lambda: "t")
    for i in range(5):
        reg.append(strategy=f"s{i}", family="f", config_hash=str(i), net_sharpe=float(i))
    assert reg.verify() == (True, "5 rows, chain intact")
    original = path.read_text().splitlines()

    edited = [json.loads(l) for l in original]
    edited[2]["net_sharpe"] = 9.9                                    # "improve" a failed trial
    path.write_text("\n".join(json.dumps(r) for r in edited) + "\n")
    ok, msg = reg.verify()
    assert not ok and "row 3" in msg and "edited" in msg

    path.write_text("\n".join(original[:1] + original[2:]) + "\n")  # delete a failure
    ok, msg = reg.verify()
    assert not ok and "deleted" in msg

    path.write_text("\n".join(original[:3]) + "\n")                 # cut the tail: only the anchor can tell
    assert reg.verify()[0] is True
    ok, msg = reg.verify(expected_n=5)
    assert not ok and "expected 5" in msg
    path.write_text("\n".join(original) + "\n")
    assert reg.verify(expected_n=5)[0]


def test_config_hash_is_stable_and_sensitive():
    a = FactoryConfig(cost_mult=1.0)
    assert a.hash() == FactoryConfig(cost_mult=1.0).hash()
    assert len({a.hash(), FactoryConfig(cost_mult=2.0).hash(), FactoryConfig(cost_mult=1.0, seed=1).hash(),
                FactoryConfig(cost_mult=1.0, universe="survivors").hash()}) == 4


def test_cost_mult_has_no_default_and_the_bug_needs_permission():
    with pytest.raises(TypeError):
        FactoryConfig()
    with pytest.raises(ValueError, match="allow_bug"):
        FactoryConfig(cost_mult=1.0, execution="same_bar")
    with pytest.raises(ValueError):
        FactoryConfig(cost_mult=True)
    with pytest.raises(ValueError):
        FactoryConfig(cost_mult=-1.0)


def test_same_config_same_seed_same_result(panel, cfg):
    a = evaluate(strategy_zero(), cfg, data=panel)
    b = evaluate(strategy_zero(), cfg, data=panel)
    assert a.to_dict() == b.to_dict() and np.array_equal(a.net_returns, b.net_returns)
    assert cfg.rng().integers(0, 10**9) == cfg.rng().integers(0, 10**9)


def test_cite_refuses_an_unregistered_run(panel, cfg, reg):
    with pytest.raises(ValueError, match="unregistered"):
        evaluate(momentum_120_5(), cfg, data=panel).cite()
    cited = evaluate(momentum_120_5(), cfg, data=panel, registry=reg).cite()
    assert "N=1" in cited and cfg.hash() in cited and panel.version in cited


def test_random_baseline_is_off_by_default_seeded_and_part_of_the_config_hash(panel):
    base = FactoryConfig(cost_mult=1.0, lags=(), cost_sweep=())
    assert evaluate(momentum_120_5(), base, data=panel).random_net_sharpe == {}
    cfg = FactoryConfig(cost_mult=1.0, lags=(), cost_sweep=(), monkeys=8)
    a, b = evaluate(momentum_120_5(), cfg, data=panel), evaluate(strategy_zero(), cfg, data=panel)
    assert a.random_net_sharpe["n"] == 8 and a.random_net_sharpe["median"] == b.random_net_sharpe["median"]    # same monkeys for every strategy
    assert a.random_net_sharpe == evaluate(momentum_120_5(), cfg, data=panel).random_net_sharpe              # deterministic
    assert cfg.hash() != base.hash()
    with pytest.raises(ValueError):
        FactoryConfig(cost_mult=1.0, monkeys=-1)
