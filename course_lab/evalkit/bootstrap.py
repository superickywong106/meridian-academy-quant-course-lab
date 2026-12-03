"""evalkit.bootstrap: error bars for a Sharpe ratio, and a reality check for the best of many rules.

stationary_bootstrap_indices : Politis-Romano stationary bootstrap. Blocks have random (geometric) length with mean
                               `block_len`, wrap around the sample, and the result is a stationary resample.
bootstrap_sharpes            : Sharpe of each resampled return series
sharpe_ci                    : percentile confidence interval for the Sharpe (annualised)
reality_check                : White's reality check: is the BEST of K rules better than a benchmark by more than
                               chance, given that you looked at K rules? (Hansen's SPA is in the `arch` package.)

block_len = 1 is the plain iid bootstrap, which is only right when returns have no serial dependence.
Deterministic: every function takes a seed.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["stationary_bootstrap_indices", "bootstrap_sharpes", "sharpe_ci", "reality_check", "default_block_len"]


def default_block_len(n: int) -> int:
    """Rule of thumb n^(1/3), rounded. A starting point, not an optimum: always show the sensitivity."""
    return max(1, int(round(n ** (1.0 / 3.0))))


def stationary_bootstrap_indices(n: int, block_len: float, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, n) integer indices. Each step starts a new random block with probability 1/block_len, else continues."""
    if block_len < 1:
        raise ValueError("block_len must be >= 1")
    rng = np.random.default_rng(seed)
    p = 1.0 / block_len
    new = rng.random((n_boot, n)) < p
    new[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    pos = np.where(new, np.arange(n)[None, :], 0)
    block_start_pos = np.maximum.accumulate(pos, axis=1)         # where the current block began, along the resample
    offset = np.arange(n)[None, :] - block_start_pos
    base = np.take_along_axis(starts, block_start_pos, axis=1)
    return (base + offset) % n


def bootstrap_sharpes(returns, block_len: float | None = None, n_boot: int = 2000, seed: int = 0,
                      periods_per_year: int = 252) -> np.ndarray:
    x = np.asarray(returns, dtype=float)
    n = len(x)
    bl = default_block_len(n) if block_len is None else block_len
    idx = stationary_bootstrap_indices(n, bl, n_boot, seed)
    r = x[idx]
    sd = r.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, r.mean(axis=1) / sd * math.sqrt(periods_per_year), np.nan)


def sharpe_ci(returns, block_len: float | None = None, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
              periods_per_year: int = 252) -> dict:
    """Percentile CI for the annualised Sharpe. Keys: point, lo, hi, se, block_len, n_boot, alpha, p_below_zero."""
    x = np.asarray(returns, dtype=float)
    bl = default_block_len(len(x)) if block_len is None else block_len
    b = bootstrap_sharpes(x, bl, n_boot, seed, periods_per_year)
    b = b[np.isfinite(b)]
    point = float(x.mean() / x.std(ddof=1) * math.sqrt(periods_per_year))
    return {"point": point, "lo": float(np.quantile(b, alpha / 2)), "hi": float(np.quantile(b, 1 - alpha / 2)),
            "se": float(b.std(ddof=1)), "block_len": bl, "n_boot": int(len(b)), "alpha": alpha,
            "p_below_zero": float((b <= 0).mean())}


def reality_check(returns, benchmark=None, block_len: float | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """White's reality check on a (T, K) matrix of rule returns against a benchmark (default: zero).

    H0: no rule has a higher expected return than the benchmark. Statistic: max over rules of sqrt(T) * mean(d_k),
    d_k = rule_k - benchmark. The null distribution comes from stationary-bootstrap resamples of the *centred* d_k.
    Returns best rule index, its mean excess per period, and the p-value (small = the best rule's edge is not just
    the luck of having tried K rules).
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 2:
        raise ValueError("returns must be (T, K)")
    T, K = r.shape
    b = np.zeros(T) if benchmark is None else np.asarray(benchmark, dtype=float)
    d = r - b[:, None]
    mean_d = d.mean(axis=0)
    stat = float(math.sqrt(T) * mean_d.max())
    bl = default_block_len(T) if block_len is None else block_len
    idx = stationary_bootstrap_indices(T, bl, n_boot, seed)
    boot_means = np.stack([d[idx[i]].mean(axis=0) for i in range(n_boot)])          # (n_boot, K)
    null = math.sqrt(T) * (boot_means - mean_d[None, :]).max(axis=1)
    return {"best": int(mean_d.argmax()), "best_mean_excess_per_period": float(mean_d.max()), "statistic": stat,
            "p_value": float((null >= stat).mean()), "n_rules": K, "block_len": bl, "n_boot": n_boot}
