"""Tests for PBO by CSCV."""
from itertools import combinations
from math import comb

import numpy as np
import pytest

from evalkit import pbo_cscv


def brute_force_pbo(x, S):
    """A slow, obviously-correct CSCV for tiny inputs (loops, no tricks)."""
    T, N = x.shape
    L = T // S
    x = x[T - L * S:]
    blocks = [x[i * L:(i + 1) * L] for i in range(S)]
    logits = []
    for ins in combinations(range(S), S // 2):
        out = [b for b in range(S) if b not in ins]
        a = np.vstack([blocks[b] for b in ins])
        o = np.vstack([blocks[b] for b in out])
        sa = a.mean(0) / a.std(0, ddof=1)
        so = o.mean(0) / o.std(0, ddof=1)
        j = int(sa.argmax())
        rank = (so < so[j]).sum() + (so == so[j]).sum() / 2 + 0.5          # average rank, 1-based
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
    logits = np.array(logits)
    return float((logits <= 0).mean()), logits


def test_matches_brute_force():
    x = np.random.default_rng(0).standard_normal((120, 6)) * 0.01 + np.linspace(0, 0.002, 6)
    r = pbo_cscv(x, n_blocks=6)
    pbo, logits = brute_force_pbo(x, 6)
    assert r.pbo == pytest.approx(pbo)
    assert np.allclose(np.sort(r.logits), np.sort(logits))
    assert r.n_combos == comb(6, 3) == 20


def test_pure_noise_gives_pbo_near_one_half_on_average_but_one_draw_is_noisy():
    pbos = []
    for seed in range(12):
        x = np.random.default_rng(seed).standard_normal((1600, 30)) * 0.01
        r = pbo_cscv(x, n_blocks=16)
        assert r.n_combos == 12870
        pbos.append(r.pbo)
        assert r.mean_oos_sharpe < 0.5 * r.mean_is_sharpe     # the in-sample winner's edge mostly vanishes
    assert 0.40 < float(np.mean(pbos)) < 0.60
    assert max(pbos) - min(pbos) > 0.1                        # a single PBO is a noisy estimate: the lesson says so


def test_persistent_differences_give_pbo_near_zero():
    rng = np.random.default_rng(2)
    drift = np.linspace(-0.001, 0.002, 30)       # config 29 is genuinely best, every block
    x = rng.standard_normal((1600, 30)) * 0.01 + drift
    r = pbo_cscv(x, n_blocks=16)
    assert r.pbo < 0.1
    assert r.winner_counts().argmax() >= 26                   # one of the genuinely best configs wins, not a noise config
    assert r.prob_oos_loss < 0.05 and r.mean_oos_sharpe > 0


def test_a_one_block_fluke_is_overfit():
    """Every config is noise except that config 0 gets one huge lucky block: it wins in-sample when it is included."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1600, 25)) * 0.01
    x[200:300, 0] += 0.01
    r = pbo_cscv(x, n_blocks=16)
    assert r.pbo > 0.3


def test_ties_and_flat_columns_do_not_win():
    x = np.random.default_rng(4).standard_normal((320, 8)) * 0.01
    x[:, 3] = 0.0                                 # a strategy that never trades has no Sharpe: it must not be the 'best'
    r = pbo_cscv(x, n_blocks=8)
    assert 3 not in set(r.chosen.tolist())


def test_max_combos_samples_deterministically():
    x = np.random.default_rng(5).standard_normal((640, 10)) * 0.01
    a = pbo_cscv(x, n_blocks=16, max_combos=500, seed=9)
    b = pbo_cscv(x, n_blocks=16, max_combos=500, seed=9)
    assert a.n_combos == 500 and a.pbo == b.pbo


def test_input_validation():
    x = np.zeros((100, 4))
    with pytest.raises(ValueError):
        pbo_cscv(x, n_blocks=5)                   # odd
    with pytest.raises(ValueError):
        pbo_cscv(x[:, :1], n_blocks=4)            # one config
    bad = np.random.default_rng(0).standard_normal((100, 4))
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        pbo_cscv(bad, n_blocks=4)
