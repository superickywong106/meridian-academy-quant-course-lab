"""evalkit.pbo: probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV).

Input: a (T, N) matrix, column j = the return series of configuration j (every variant you tried, failures included).
Method: cut the T rows into S contiguous blocks (S even). For every way to pick S/2 blocks as "in-sample" (the other
S/2 are "out-of-sample"): find the in-sample best configuration, then find where that configuration ranks out of
sample. omega = rank / (N + 1) in (0, 1), logit = ln(omega / (1 - omega)).
PBO = share of combinations whose logit <= 0, i.e. the in-sample winner landed at or below the OUT-OF-SAMPLE median.

What PBO measures: how reliably *selection by backtest* picks something that stays good relative to the other
configurations you tried. It says nothing about whether the winner beats a baseline.

Pure NumPy. The Sharpe of any union of blocks comes from per-block sums, so S = 16 (12,870 combinations) is instant.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

__all__ = ["PBOResult", "pbo_cscv"]


@dataclass
class PBOResult:
    pbo: float                    # share of combinations with logit <= 0
    n_combos: int
    n_blocks: int
    n_configs: int
    block_len: int                # rows per block (leading remainder rows are dropped)
    logits: np.ndarray            # one per combination
    omega: np.ndarray             # relative OOS rank of the in-sample winner, in (0, 1)
    chosen: np.ndarray            # column index of the in-sample winner, per combination
    is_sharpe: np.ndarray         # per-period Sharpe of the winner in sample
    oos_sharpe: np.ndarray        # per-period Sharpe of the same configuration out of sample
    prob_oos_loss: float          # share of combinations where the winner's OOS mean return is <= 0
    mean_is_sharpe: float         # average per-period Sharpe of the in-sample winner, in sample
    mean_oos_sharpe: float        # average per-period Sharpe of those same winners, out of sample

    def winner_counts(self) -> np.ndarray:
        """How often each configuration was the in-sample winner (length n_configs)."""
        return np.bincount(self.chosen, minlength=self.n_configs)


def _sharpe_from_sums(s1: np.ndarray, s2: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Per-period Sharpe (ddof=1) from sums; zero-variance columns become -inf so they never win a ranking."""
    mean = s1 / n[:, None]
    var = (s2 - n[:, None] * mean ** 2) / (n[:, None] - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = mean / np.sqrt(var)
    return np.where(np.isfinite(sr) & (var > 1e-18), sr, -np.inf)


def pbo_cscv(returns, n_blocks: int = 16, max_combos: int | None = None, seed: int = 0) -> PBOResult:
    """Run CSCV on a (T, N) return matrix. See the module docstring.

    max_combos: if C(S, S/2) is larger, sample that many combinations (seeded) instead of using all of them.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("returns must be a (T, N) matrix with N >= 2 configurations")
    if not np.isfinite(x).all():
        raise ValueError("returns contain NaN/inf: fix the data, do not fill it")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even number >= 2")
    T, N = x.shape
    L = T // n_blocks
    if L < 2:
        raise ValueError("not enough rows for that many blocks")
    x = x[T - L * n_blocks:]                                  # drop the leading remainder so blocks are equal
    blocks = x.reshape(n_blocks, L, N)
    s1, s2 = blocks.sum(axis=1), (blocks ** 2).sum(axis=1)    # (S, N)
    half = n_blocks // 2
    if max_combos is not None and comb(n_blocks, half) > max_combos:
        rng = np.random.default_rng(seed)
        picks = set()
        while len(picks) < max_combos:
            picks.add(tuple(sorted(rng.choice(n_blocks, half, replace=False).tolist())))
        combos = sorted(picks)
    else:
        combos = list(combinations(range(n_blocks), half))
    C = np.zeros((len(combos), n_blocks))
    for i, c in enumerate(combos):
        C[i, list(c)] = 1.0
    Cout = 1.0 - C
    n_is = np.full(len(combos), half * L, dtype=float)
    sr_is = _sharpe_from_sums(C @ s1, C @ s2, n_is)
    sr_oos = _sharpe_from_sums(Cout @ s1, Cout @ s2, n_is)
    chosen = sr_is.argmax(axis=1)
    rows = np.arange(len(combos))
    sr_chosen_oos = sr_oos[rows, chosen]
    less = (sr_oos < sr_chosen_oos[:, None]).sum(axis=1)
    equal = (sr_oos == sr_chosen_oos[:, None]).sum(axis=1)
    rank = less + (equal + 1) / 2.0                           # 1 = worst ... N = best; ties share the average rank
    omega = rank / (N + 1.0)
    logits = np.log(omega / (1.0 - omega))
    oos_mean_chosen = ((Cout @ s1) / n_is[:, None])[rows, chosen]
    sr_is_chosen = sr_is[rows, chosen]
    # NOTE: do not regress oos_sharpe on is_sharpe across combinations. In CSCV the two halves are complements of the
    # same data, so that slope is negative even for a genuinely good strategy. Compare the averages instead.
    return PBOResult(pbo=float((logits <= 0).mean()), n_combos=len(combos), n_blocks=n_blocks, n_configs=N, block_len=L,
                     logits=logits, omega=omega, chosen=chosen, is_sharpe=sr_is_chosen, oos_sharpe=sr_chosen_oos,
                     prob_oos_loss=float((oos_mean_chosen <= 0).mean()),
                     mean_is_sharpe=float(sr_is_chosen[np.isfinite(sr_is_chosen)].mean()),
                     mean_oos_sharpe=float(sr_chosen_oos[np.isfinite(sr_chosen_oos)].mean()))
