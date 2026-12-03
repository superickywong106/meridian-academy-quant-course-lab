"""Tests for the stationary block bootstrap, Sharpe CIs and the reality check."""
import numpy as np
import pytest

from evalkit import bootstrap_sharpes, default_block_len, reality_check, sharpe_ci, stationary_bootstrap_indices


def test_indices_are_valid_and_deterministic():
    a = stationary_bootstrap_indices(500, 10, 50, seed=3)
    b = stationary_bootstrap_indices(500, 10, 50, seed=3)
    assert a.shape == (50, 500) and a.min() >= 0 and a.max() < 500
    assert np.array_equal(a, b) and not np.array_equal(a, stationary_bootstrap_indices(500, 10, 50, seed=4))


@pytest.mark.parametrize("L", [1, 5, 20, 60])
def test_mean_block_length_matches(L):
    idx = stationary_bootstrap_indices(4000, L, 200, seed=1)
    cont = (np.diff(idx, axis=1) % 4000) == 1                      # step continues the same block
    mean_len = 1.0 / (1.0 - cont.mean()) if cont.mean() < 1 else np.inf
    assert mean_len == pytest.approx(L, rel=0.12)


def test_block_length_one_is_iid():
    idx = stationary_bootstrap_indices(1000, 1, 100, seed=2)
    assert ((np.diff(idx, axis=1) % 1000) == 1).mean() < 0.01      # only chance continuations (1/1000)


def test_coverage_of_true_sharpe():
    rng = np.random.default_rng(5)
    mu, sd = 0.0003, 0.01                                          # true annual Sharpe = mu/sd*sqrt(252) = 0.476
    truth = mu / sd * np.sqrt(252)
    hits, reps = 0, 150
    for i in range(reps):
        x = rng.normal(mu, sd, 1008)
        ci = sharpe_ci(x, block_len=1, n_boot=300, seed=i)
        hits += ci["lo"] <= truth <= ci["hi"]
    assert 0.88 <= hits / reps <= 0.99


def test_block_bootstrap_widens_the_interval_for_autocorrelated_returns():
    rng = np.random.default_rng(6)
    e = rng.normal(0, 0.01, 3000)
    x = np.empty(3000)
    x[0] = e[0]
    for t in range(1, 3000):                                        # AR(1), phi = 0.5: iid resampling understates the risk
        x[t] = 0.5 * x[t - 1] + e[t]
    x += 0.0003
    iid = sharpe_ci(x, block_len=1, n_boot=800, seed=1)
    blk = sharpe_ci(x, block_len=25, n_boot=800, seed=1)
    assert (blk["hi"] - blk["lo"]) > 1.3 * (iid["hi"] - iid["lo"])


def test_bootstrap_sharpes_are_centred_near_the_point_estimate():
    x = np.random.default_rng(7).normal(0.0004, 0.01, 2000)
    b = bootstrap_sharpes(x, 10, 1500, seed=1)
    ci = sharpe_ci(x, 10, 1500, seed=1)
    assert abs(np.median(b) - ci["point"]) < 0.15
    assert ci["lo"] < ci["point"] < ci["hi"] and 0 <= ci["p_below_zero"] <= 1
    assert default_block_len(3024) == 14


def test_reality_check_separates_luck_from_edge():
    rng = np.random.default_rng(8)
    noise = rng.normal(0, 0.01, (1500, 40))
    edge = noise.copy()
    edge[:, 7] += 0.0012                                            # one rule with a real edge (Sharpe ~ 1.9)
    res = reality_check(edge, block_len=5, n_boot=400, seed=1)
    assert res["best"] == 7 and res["p_value"] < 0.05
    ps =[reality_check(rng.normal(0, 0.01, (800, 30)), block_len=5, n_boot=200, seed=i)["p_value"] for i in range(40)]
    assert sum(p < 0.05 for p in ps) <= 6                           # false-positive rate stays near 5%


def test_reality_check_uses_the_benchmark():
    rng = np.random.default_rng(9)
    bench = rng.normal(0.0008, 0.01, 1200)
    rules = bench[:, None] + rng.normal(0, 0.004, (1200, 10))       # all rules are the benchmark plus noise
    assert reality_check(rules, benchmark=bench, block_len=5, n_boot=300, seed=1)["p_value"] > 0.05
