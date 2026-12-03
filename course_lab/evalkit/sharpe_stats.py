"""evalkit.sharpe_stats: what is a Sharpe ratio worth after you searched for it?

Units rule (the bug AI assistants and humans both write): the Bailey & Lopez de Prado formulas below take
PER-PERIOD Sharpe ratios (daily mean / daily std) and the number of periods T. Annualised numbers go in
only through the *_report helpers, which de-annualise for you and say so.

  expected_max_sharpe(N, sd)   expected best Sharpe among N skill-free trials whose Sharpe estimates have std `sd`
  probabilistic_sharpe(...)    P(true Sharpe > benchmark), allowing for skewness and fat tails
  deflated_sharpe(...)         probabilistic Sharpe against the expected-max benchmark: "is the winner real?"
  effective_n(returns)         how many independent trials a set of correlated variants is worth (participation ratio)

Only NumPy and the standard library (statistics.NormalDist); no SciPy needed.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

__all__ = ["EULER_GAMMA", "sharpe_ratio", "moments", "null_sharpe_std", "expected_max_sharpe", "probabilistic_sharpe",
           "deflated_sharpe", "deflated_sharpe_report", "sharpe_for_t", "effective_n"]

EULER_GAMMA = 0.5772156649015329
_ND = NormalDist()


def sharpe_ratio(x, periods_per_year: int = 1) -> float:
    """mean / std (ddof=1) * sqrt(periods_per_year). periods_per_year=1 gives the PER-PERIOD Sharpe."""
    x = np.asarray(x, dtype=float)
    if x.size < 2 or np.ptp(x) == 0.0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(periods_per_year))


def moments(x) -> tuple[float, float]:
    """(skewness, kurtosis) with kurtosis NOT excess: a normal distribution has kurtosis 3."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    m2 = float((d ** 2).mean())
    if m2 == 0.0:
        return 0.0, 3.0
    return float((d ** 3).mean() / m2 ** 1.5), float((d ** 4).mean() / m2 ** 2)


def null_sharpe_std(n_periods: int, periods_per_year: int = 252) -> float:
    """Std of an ANNUALISED Sharpe estimate when the true Sharpe is ~0 and returns are independent: sqrt(ppy / T)."""
    return math.sqrt(periods_per_year / n_periods)


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """E[max of N skill-free Sharpe estimates], in the same units as `sr_std`.

    SR0 = sr_std * ( (1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)) ),   g = Euler-Mascheroni constant
    N = 1 returns 0: one trial has no selection bias.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    return float(sr_std * ((1 - g) * _ND.inv_cdf(1 - 1 / n_trials) + g * _ND.inv_cdf(1 - 1 / (n_trials * math.e))))


def probabilistic_sharpe(sr: float, sr_ref: float, n_periods: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true Sharpe > sr_ref) given an observed PER-PERIOD Sharpe `sr` over `n_periods` returns.

    PSR = Phi( (sr - sr_ref) * sqrt(T - 1) / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr^2) ),  kurt is NOT excess.
    """
    if n_periods < 2:
        return float("nan")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    return float(_ND.cdf((sr - sr_ref) * math.sqrt(n_periods - 1) / math.sqrt(denom)))


def deflated_sharpe(sr: float, n_periods: int, n_trials: int, sr_std: float, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Deflated Sharpe ratio: PSR of the best trial against the expected best of `n_trials` skill-free trials.

    sr, sr_std are PER-PERIOD. sr_std is the std of the Sharpe estimates ACROSS the trials you ran.
    """
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, sr_std), n_periods, skew, kurt)


def deflated_sharpe_report(returns, trial_sharpes, n_trials: int | None = None, periods_per_year: int = 252) -> dict:
    """DSR for a winner's raw returns. `trial_sharpes` are the ANNUALISED Sharpes of every variant you tried.

    n_trials defaults to len(trial_sharpes); pass the registry's N when the list you have is only a shortlist.
    The cross-trial std still comes from `trial_sharpes`.
    """
    x = np.asarray(returns, dtype=float)
    ts = np.asarray(trial_sharpes, dtype=float)
    ts = ts[np.isfinite(ts)]
    n = int(n_trials if n_trials is not None else len(ts))
    sr_pp = sharpe_ratio(x)
    skew, kurt = moments(x)
    sd_pp = float(ts.std(ddof=1) / math.sqrt(periods_per_year)) if len(ts) > 1 else 0.0
    sr0_pp = expected_max_sharpe(n, sd_pp)
    ann = math.sqrt(periods_per_year)
    years = len(x) / periods_per_year
    return {"sr_annual": sr_pp * ann, "sr0_annual": sr0_pp * ann, "sr_std_annual": sd_pp * ann, "n_trials": n,
            "n_periods": int(len(x)), "years": years, "skew": skew, "kurt": kurt,
            "t_stat": sr_pp * ann * math.sqrt(years),
            "psr_vs_zero": probabilistic_sharpe(sr_pp, 0.0, len(x), skew, kurt),
            "dsr": probabilistic_sharpe(sr_pp, sr0_pp, len(x), skew, kurt)}


def sharpe_for_t(t_hurdle: float, years: float) -> float:
    """The annualised Sharpe you need for a t-statistic of `t_hurdle` over `years` of independent returns: t / sqrt(years)."""
    return t_hurdle / math.sqrt(years)


def effective_n(returns_matrix) -> float:
    """Participation ratio of the correlation matrix: (sum of eigenvalues)^2 / sum of squared eigenvalues.

    N identical variants give 1. N uncorrelated variants give N. Constant columns are ignored.
    A diagnostic for 'how many independent bets did this grid contain', not a substitute for the registry's N.
    It reads LOW when N is not much smaller than the number of rows: noise eigenvalues pull it down (the 1,000 independent
    coin-flip strategies over 1,259 days score about 57). Trust it for small grids (N well below T), and keep the registry's N as the default.
    """
    m = np.asarray(returns_matrix, dtype=float)
    m = m[:, m.std(axis=0) > 0]
    if m.shape[1] == 0:
        return float("nan")
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(m, rowvar=False)), 0, None) if m.shape[1] > 1 else np.array([1.0])
    return float(lam.sum() ** 2 / (lam ** 2).sum())
