"""Tests for expected max Sharpe, PSR/DSR, units and the effective number of trials."""
import math

import numpy as np
import pytest

from evalkit import (deflated_sharpe, deflated_sharpe_report, effective_n, expected_max_sharpe, moments,
                     null_sharpe_std, probabilistic_sharpe, sharpe_for_t, sharpe_ratio)


# ---------------- expected maximum ----------------
def test_one_trial_has_no_selection_bias():
    assert expected_max_sharpe(1, 0.5) == 0.0


def test_expected_max_grows_with_n_and_scales_with_std():
    vals = [expected_max_sharpe(n, 1.0) for n in (2, 5, 10, 100, 1000, 10000)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert expected_max_sharpe(100, 0.4) == pytest.approx(0.4 * expected_max_sharpe(100, 1.0))


def test_expected_max_matches_scipy_and_monte_carlo():
    sp = pytest.importorskip("scipy.stats")
    g = 0.5772156649015329
    n = 250
    ref = (1 - g) * sp.norm.ppf(1 - 1 / n) + g * sp.norm.ppf(1 - 1 / (n * math.e))
    assert expected_max_sharpe(n, 1.0) == pytest.approx(ref, rel=1e-9)
    sim = np.random.default_rng(0).standard_normal((4000, n)).max(axis=1).mean()      # the thing it approximates
    assert abs(expected_max_sharpe(n, 1.0) - sim) < 0.08


def test_known_value_for_a_thousand_trials():
    # [MATH] N = 1000, sd = 1: (1 - 0.5772) * Phi^-1(0.999) + 0.5772 * Phi^-1(1 - 1/(1000 e)) = 3.2551
    assert expected_max_sharpe(1000, 1.0) == pytest.approx(3.2551, abs=5e-4)


# ---------------- PSR / DSR ----------------
def test_psr_is_one_half_at_the_benchmark_and_monotone():
    assert probabilistic_sharpe(0.05, 0.05, 500) == pytest.approx(0.5)
    a, b, c = (probabilistic_sharpe(s, 0.0, 500) for s in (0.02, 0.05, 0.10))
    assert a < b < c


def test_psr_hand_calculation_normal_returns():
    sp = pytest.importorskip("scipy.stats")
    sr, T = 0.08, 1000
    expected = sp.norm.cdf(sr * math.sqrt(T - 1) / math.sqrt(1 + 0.5 * sr * sr))
    assert probabilistic_sharpe(sr, 0.0, T) == pytest.approx(expected, rel=1e-12)


def test_negative_skew_and_fat_tails_lower_the_probability():
    base = probabilistic_sharpe(0.06, 0.0, 800)
    assert probabilistic_sharpe(0.06, 0.0, 800, skew=-1.0, kurt=3.0) < base
    assert probabilistic_sharpe(0.06, 0.0, 800, skew=0.0, kurt=10.0) < base


def test_dsr_with_one_trial_equals_psr_against_zero():
    assert deflated_sharpe(0.07, 900, 1, 0.03) == pytest.approx(probabilistic_sharpe(0.07, 0.0, 900))


def test_dsr_falls_with_more_trials_and_rises_with_more_data():
    d = [deflated_sharpe(0.08, 1000, n, 0.03) for n in (1, 10, 100, 1000)]
    assert all(b < a for a, b in zip(d, d[1:]))
    assert deflated_sharpe(0.08, 4000, 100, 0.03) > deflated_sharpe(0.08, 1000, 100, 0.03)


def test_units_matter_annualised_inputs_give_a_different_answer():
    """The classic bug: feeding an ANNUALISED Sharpe where the formula wants a per-period one."""
    sr_pp, sd_pp, T = 0.06, 0.03, 1260
    right = deflated_sharpe(sr_pp, T, 100, sd_pp)
    wrong = deflated_sharpe(sr_pp * math.sqrt(252), T, 100, sd_pp * math.sqrt(252))
    assert abs(right - wrong) > 0.05


def test_dsr_report_deannualises_and_respects_registry_n():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0006, 0.01, 1260)
    trials = rng.normal(0.0, 0.5, 40)
    r = deflated_sharpe_report(x, trials)
    assert r["n_trials"] == 40 and r["sr_annual"] == pytest.approx(sharpe_ratio(x, 252))
    manual = deflated_sharpe(sharpe_ratio(x), 1260, 40, float(np.std(trials, ddof=1)) / math.sqrt(252), *moments(x))
    assert r["dsr"] == pytest.approx(manual)
    assert deflated_sharpe_report(x, trials, n_trials=400)["dsr"] < r["dsr"]        # registry N overrides the list length
    assert r["t_stat"] == pytest.approx(r["sr_annual"] * math.sqrt(5.0))


def test_dsr_controls_false_discoveries_where_the_raw_sharpe_does_not():
    """50 skill-free strategies, pick the best. The raw test 'finds' skill most of the time; the DSR almost never."""
    rng = np.random.default_rng(7)
    T, N, reps = 750, 50, 300
    raw_hits = dsr_hits = 0
    for _ in range(reps):
        x = rng.normal(0.0, 0.01, (T, N))
        srs = x.mean(0) / x.std(0, ddof=1)
        j = int(srs.argmax())
        raw_hits += probabilistic_sharpe(srs[j], 0.0, T, *moments(x[:, j])) > 0.95
        dsr_hits += deflated_sharpe(srs[j], T, N, float(srs.std(ddof=1)), *moments(x[:, j])) > 0.95
    assert raw_hits / reps > 0.5
    assert dsr_hits / reps < 0.12


def test_helpers():
    assert null_sharpe_std(1260, 252) == pytest.approx(1 / math.sqrt(5))
    assert sharpe_for_t(3.0, 9.0) == pytest.approx(1.0)
    assert math.isnan(sharpe_ratio([0.01] * 10))
    s, k = moments(np.random.default_rng(0).standard_normal(200000))
    assert abs(s) < 0.03 and abs(k - 3) < 0.1


def test_effective_n_between_one_and_n():
    rng = np.random.default_rng(3)
    ind = rng.standard_normal((2000, 20))
    assert 15 < effective_n(ind) <= 20
    same = np.repeat(rng.standard_normal((2000, 1)), 20, axis=1) + 1e-6 * rng.standard_normal((2000, 20))
    assert effective_n(same) < 1.2
    common = ind + 2.0 * rng.standard_normal((2000, 1))
    assert 1.0 < effective_n(common) < effective_n(ind)
