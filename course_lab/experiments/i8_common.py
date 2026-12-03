"""Shared helpers for the Module I8 experiments (Course 2: portfolio construction). Not run on its own.

Imported by i8_streams.py, i8_mean_variance.py, i8_risk_parity.py, i8_constraints.py, i8_allocation.py, i8_overlays.py and i8_book.py, and by the demos
i8_*.py in course_lab/demos/. Run those from the repo root, for example:

    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn --with cvxpy \
        python course_lab/experiments/i8_streams.py

Conventions (the same as Modules I1-I7)
  * Ground-Truth Market (GTM), seed 3, 13 synthetic years of 252 days. Y00 is warm-up; every statistic covers Y01-Y12 (index 252 onward, START = 252).
  * Strategies come out of course_lab/factory (harness v0) or out of the Module I4 files. factory/ and evalkit/ are imported READ-ONLY, and so are gtm.py,
    strategies.py, toolkit/*, every existing output and every I4/I7 experiment.
  * Every registry written to outputs uses a FIXED clock, so re-running regenerates the files byte for byte.
  * Dollars are SYNTHETIC dollars. Nothing here is a real-world number.

What lives here
  * paths, JSON/CSV writers and the fixed-clock registry
  * the daily return streams of the bake-off candidates (built once by i8_streams.py into outputs/L2/i8/streams_daily.csv)
  * the allocation recipes used across the module: equal weight, inverse volatility, equal-risk-contribution (ERC), hierarchical risk parity (HRP),
    long-only minimum variance and maximum Sharpe, mean-variance with shrunk means, a Ledoit-Wolf covariance
  * effective number of bets (two definitions) and risk shares
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (LAB, os.path.join(LAB, "toolkit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import quantkit as qk  # noqa: E402
from evalkit import sharpe_ratio  # noqa: E402

START = 252
PPY = 252
OUT = os.path.join(LAB, "outputs", "L2", "i8")
L1 = os.path.join(LAB, "outputs", "L1")
L2 = os.path.join(LAB, "outputs", "L2")
I4 = os.path.join(L2, "i4")
FIXED_CLOCK = lambda: "2026-10-26T00:00:00Z"   # noqa: E731
CRASH_START, CRASH_END = 1335, 1380            # the GTM's synthetic crash: absolute days [1335, 1380), inside Y05
CRASH_EVAL = (CRASH_START - START, CRASH_END - START)   # the same window in evaluation-day coordinates (1083 to 1128)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def save_json(name: str, obj) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False, default=_default)
        f.write("\n")
    return path


def save_csv(name: str, df: pd.DataFrame, index: bool = False, float_format: str = "%.6g") -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.csv")
    df.to_csv(path, index=index, float_format=float_format)
    return path


def fresh_registry(name: str):
    """A new, empty TrialRegistry in outputs/L2/i8/trials_<name>.jsonl (any old file removed first), FIXED clock."""
    from factory import TrialRegistry
    path = os.path.join(OUT, f"trials_{name}.jsonl")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    return TrialRegistry(path, clock=FIXED_CLOCK)


def log_trial(reg, lesson: str, name: str, net_sharpe: float | None, **extra) -> dict:
    """One registry row per portfolio-construction variant tried (a recipe, a constraint set, an overlay). Trying it is a trial even if it fails.
    net_sharpe=None records a run that produced no return score (for example a weight-stability run)."""
    return reg.append(strategy=name, family="portfolio_construction", lesson=lesson, status="ok",
                      net_sharpe=None if net_sharpe is None else round(float(net_sharpe), 4), **extra)


# ---------------------------------------------------------------------------
# small numerics
# ---------------------------------------------------------------------------
def sharpe(x, start: int = 0) -> float:
    return float(sharpe_ratio(np.asarray(x, dtype=float)[start:], PPY))


def tear(x, start: int = 0) -> dict:
    return qk.tear_sheet(np.asarray(x, dtype=float), start=start)


def monthly_growth(series: dict, step: int = 21) -> pd.DataFrame:
    """Month-end growth of $1 for each named daily return series (21-day months, evaluation window)."""
    df = pd.DataFrame({k: np.cumprod(1 + np.asarray(v, dtype=float)) for k, v in series.items()})
    df = df.iloc[np.arange(step - 1, len(df), step)].reset_index(drop=True)
    df.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(len(df))]
    df.index.name = "month"
    return df


def streams(cols=None) -> pd.DataFrame:
    """Daily NET returns (1x costs, trade at the next open) of the bake-off candidates and the Course 1 comparators, Y01-Y12 (3,024 rows).
    Built by i8_streams.py. Row 0 is evaluation day 0 (absolute day 252)."""
    path = os.path.join(OUT, "streams_daily.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("run i8_streams.py first: " + path)
    df = pd.read_csv(path)
    return df if cols is None else df[list(cols)]


# ---------------------------------------------------------------------------
# covariance estimators
# ---------------------------------------------------------------------------
def cov_sample(R: np.ndarray) -> np.ndarray:
    return np.cov(np.asarray(R, dtype=float), rowvar=False)


def cov_lw(R: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrinkage towards a scaled identity (scikit-learn)."""
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(np.asarray(R, dtype=float)).covariance_


# ---------------------------------------------------------------------------
# allocation recipes. All return weights that sum to 1.
# ---------------------------------------------------------------------------
def w_equal(n: int) -> np.ndarray:
    return np.ones(n) / n


def w_invvol(cov: np.ndarray) -> np.ndarray:
    iv = 1.0 / np.sqrt(np.diag(cov))
    return iv / iv.sum()


def risk_shares(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of the book's variance contributed by each position; adds to 1."""
    return w * (cov @ w) / (w @ cov @ w)


def w_erc(cov: np.ndarray, budget: np.ndarray | None = None, iters: int = 2000) -> np.ndarray:
    """Equal risk contribution (equal budget) or any risk budget. Same maths as the E8.5 solver: minimise 0.5 w'Cw - sum(b_i ln w_i) by cyclical
    coordinate descent; at the optimum w_i (Cw)_i = b_i."""
    n = cov.shape[0]
    b = np.ones(n) / n if budget is None else np.asarray(budget, dtype=float) / np.sum(budget)
    w = np.ones(n) / n
    for _ in range(iters):
        w_old = w.copy()
        for i in range(n):
            c = cov[i] @ w - cov[i, i] * w[i]
            w[i] = (-c + math.sqrt(c * c + 4.0 * cov[i, i] * b[i])) / (2.0 * cov[i, i])
        if np.abs(w - w_old).max() < 1e-13:
            break
    return w / w.sum()


def _cluster_var(cov: np.ndarray, items) -> float:
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp_order(cov: np.ndarray) -> list:
    """Quasi-diagonal order of the assets from single-linkage clustering of the correlation distance sqrt(0.5 (1 - rho))."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt(0.5 * (1.0 - corr))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    return [int(i) for i in leaves_list(link)]


def w_hrp(cov: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity (Lopez de Prado): cluster, put similar assets next to each other, then split the budget top-down by
    recursive bisection, each half getting weight in inverse proportion to its (inverse-variance) cluster variance. No matrix inversion."""
    order = hrp_order(cov)
    w = np.ones(cov.shape[0])
    groups = [order]
    while groups:
        groups = [g[j:k] for g in groups for j, k in ((0, len(g) // 2), (len(g) // 2, len(g))) if len(g) > 1]
        for i in range(0, len(groups), 2):
            left, right = groups[i], groups[i + 1]
            v0, v1 = _cluster_var(cov, left), _cluster_var(cov, right)
            a = 1.0 - v0 / (v0 + v1)
            w[left] *= a
            w[right] *= 1.0 - a
    return w / w.sum()


def w_hier(cov: np.ndarray, families: list, family_budget: np.ndarray | None = None) -> np.ndarray:
    """A two-level risk budget with a tree chosen by economics, not by clustering (a hand-made cousin of HERC): inside each family the streams share the family's
    risk equally (ERC); across families the family composites share the book's risk by `family_budget` (equal by default). Weights sum to 1."""
    n = cov.shape[0]
    inner = []
    for fam in families:
        wi = np.zeros(n)
        wi[fam] = w_erc(cov[np.ix_(fam, fam)]) if len(fam) > 1 else 1.0
        inner.append(wi)
    M = np.column_stack(inner)
    top = w_erc(M.T @ cov @ M, family_budget)
    return M @ top


def w_minvar_longonly(cov: np.ndarray) -> np.ndarray:
    from scipy.optimize import minimize
    n = cov.shape[0]
    res = minimize(lambda w: w @ cov @ w, np.ones(n) / n, jac=lambda w: 2 * cov @ w, bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    return res.x / res.x.sum()


def w_maxsharpe_longonly(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    from scipy.optimize import minimize
    n = len(mu)

    def neg_sr(w):
        v = w @ cov @ w
        return -(w @ mu) / math.sqrt(max(v, 1e-18))

    res = minimize(neg_sr, np.ones(n) / n, bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def w_mv(mu: np.ndarray, cov: np.ndarray, mean_shrink: float = 0.0) -> np.ndarray:
    """Unconstrained mean-variance (maximum-Sharpe direction) w ~ inverse(cov) @ mu, scaled to sum to 1 (net 100% invested; shorts allowed).
    mean_shrink pulls each mean towards the cross-sectional average: 0 = raw, 1 = all means equal (then it is the minimum-variance portfolio)."""
    mu_s = (1.0 - mean_shrink) * mu + mean_shrink * mu.mean()
    w = np.linalg.solve(cov, mu_s)
    s = w.sum()
    return w / s if abs(s) > 1e-12 else w


# ---------------------------------------------------------------------------
# effective number of bets
# ---------------------------------------------------------------------------
def enb_set(R: np.ndarray) -> float:
    """Participation ratio of the correlation matrix: n identical streams give 1, n uncorrelated streams give n. Ignores weights."""
    corr = np.corrcoef(np.asarray(R, dtype=float), rowvar=False)
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def enb_weighted(w: np.ndarray, cov: np.ndarray) -> float:
    """Weight-aware effective number of bets: the squared diversification ratio, ENB = (sum |w_i| sigma_i)^2 / (w' cov w).
    Identical streams give 1; n uncorrelated streams of equal volatility and equal weight give n; for n equal-weight equal-volatility streams with average correlation rho it
    equals n / (1 + (n - 1) rho), the pairwise formula of lesson E8.2. It needs no eigenvectors. It can exceed n when streams are negatively correlated (more diversified than n independent bets), which is why lesson I8.2 does not quote it for the bench with the event stream. (A principal-component version, exp(entropy) of the risk on the eigenvectors,
    was tried and dropped: when the spectrum is nearly flat the eigenvectors are an arbitrary rotation and n uncorrelated equal streams scored 2.3 instead of 4.)"""
    w = np.asarray(w, dtype=float)
    return float((np.abs(w) @ np.sqrt(np.diag(cov))) ** 2 / (w @ cov @ w))


def turnover_of_weights(W: np.ndarray) -> float:
    """Average one-way change in weights per rebalance, summed over assets (0 = never moves, 2 = flips completely)."""
    d = np.abs(np.diff(W, axis=0)).sum(axis=1)
    return float(d.mean()) if len(d) else 0.0
