"""Shared helpers for the Module I3 experiments (Alpha Factory: features, horizons, neutralization).

Not run directly. Imported by i3_horizons.py, i3_pit_scaling.py, i3_neutralize.py, i3_pca.py, i3_construction.py,
i3_exposures.py and i3_lab_ship.py, and by the demos i3_*.py in course_lab/demos/. Run those from the repo root, e.g.

    python3 course_lab/experiments/i3_horizons.py

Conventions (same as course_lab/l1_experiments.py and the Module E6 experiments):
  * Ground-Truth Market, seed 3 (gtm.generate() default), 13 synthetic years of 252 days.
  * Y00 is warm-up; every statistic covers evaluation years Y01-Y12 (index 252 onward, START = 252).
  * Weights decided at close t trade at the next open (the T+1 rule): execution = "t+1_open".
  * Scores come from course_lab/toolkit/quantkit.py (252-day year, ddof=1, compounded CAGR).
  * gtm.py, strategies.py, toolkit/* and every existing output are imported or read, never edited.
    Outputs of this module go to course_lab/outputs/L2/i3/.
  * course_lab/factory/ (Module I1) and course_lab/evalkit/ (Module I2) are owned by other modules and are NOT imported here:
    this module calls gtm / strategies / quantkit directly, and the lab (i3_lab_ship.py) carries its own small evaluate().

The GTM gives us a luxury real data never does: g.true_mom and g.true_rev are the planted signals, so a feature can be
GRADED (how well does it line up with the truth?) instead of admired.
"""
from __future__ import annotations

import dataclasses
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

import gtm  # noqa: E402
import quantkit as qk  # noqa: E402
import strategies as S  # noqa: E402

START = 252                                   # Y00 is the warm-up year
OUT = os.path.join(LAB, "outputs", "L2", "i3")
L1 = os.path.join(LAB, "outputs", "L1")
CRASH_START, CRASH_END = 1335, 1380           # the synthetic crash: [1335, 1380)
K_MOM, K_REV = 0.0020, 0.0100                 # the planted strengths (gtm.GTMConfig)


# ---------------------------------------------------------------------------
# setup and I/O
# ---------------------------------------------------------------------------
def setup():
    """Generate the market once (seed 3, ~3 s). Returns (g, pit): pit[t, i] is True for stocks that really traded on day t."""
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    return g, pit


def save_json(name: str, obj) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def save_csv(name: str, df: pd.DataFrame, index: bool = True) -> None:
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=index, float_format="%.5f")


def load_l1(name: str):
    with open(os.path.join(L1, name)) as f:
        return json.load(f)


def tear(x, start: int = START) -> dict:
    """The six headline numbers (Sharpe, CAGR, vol, max drawdown, longest underwater, final wealth)."""
    return qk.tear_sheet(x, start=start)


def sharpe(x, start: int = START) -> float:
    return tear(x, start)["sharpe"]


# ---------------------------------------------------------------------------
# array helpers
# ---------------------------------------------------------------------------
def lag(a: np.ndarray, k: int) -> np.ndarray:
    """Value k rows ago (row t holds a[t-k]); the first k rows are NaN."""
    if k == 0:
        return a.astype(float)
    return np.vstack([np.full((k, a.shape[1]), np.nan), a[:-k]])


def lead(a: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    """Value k rows ahead (row t holds a[t+k]). Only for LABELS. Never for features."""
    if k == 0:
        return a.astype(float)
    out = np.full(a.shape, fill, dtype=float)
    out[:-k] = a[k:]
    return out


def sid_lead(g, k: int) -> np.ndarray:
    out = np.full(g.sid.shape, -2, dtype=np.int64)
    if k == 0:
        return g.sid.copy()
    out[:-k] = g.sid[k:]
    return out


def adjusted(g) -> np.ndarray:
    """Total-return index per slot segment (restarts at 1.0 on each IPO day). Point-in-time safe: built from returns only."""
    return g.adjusted_index()


def momentum_signal(g, pit: np.ndarray, skip: int = 5, look: int = 125):
    """The course's 120/5 cross-sectional momentum: return from t-125 to t-5. Eligible = tradable and age >= 130."""
    idx = adjusted(g)
    elig = pit & (g.age >= look + 5)
    return np.where(elig, lag(idx, skip) / lag(idx, look) - 1, np.nan), elig


def reversal_signal(g, pit: np.ndarray, n: int = 5):
    """The planted fast signal: minus the last n days' return. Eligible = tradable and age >= n + 1."""
    idx = adjusted(g)
    uni = pit & (g.age >= n + 1)
    return np.where(uni, -(idx / lag(idx, n) - 1), np.nan), uni


def true_alpha(g) -> np.ndarray:
    """The planted expected idiosyncratic return (sigma units) known at close t: k_mom * true_mom - k_rev * true_rev."""
    return K_MOM * g.true_mom - K_REV * g.true_rev


# ---------------------------------------------------------------------------
# labels: what you could actually earn after the close of day t
# ---------------------------------------------------------------------------
def day_return(g, k: int) -> np.ndarray:
    """Return earned on day t+k by the stock held in the slot at t (NaN if the stock is gone).
    k = 1 is the INTRADAY return of day t+1 (open to close): the signal exists only after the close of t, so the overnight is gone."""
    arr = g.r_id if k == 1 else g.r
    same = sid_lead(g, k) == g.sid
    return np.where(same, lead(arr, k), np.nan)


def forward_returns(g, horizons: list[int]) -> dict[int, np.ndarray]:
    """Compounded return from the OPEN of t+1 to the CLOSE of t+h, for each h. Same stock only; after a delisting the
    money sits in cash (return 0), so a stock that delists keeps its delisting return (no dropna on the label)."""
    out, acc = {}, np.zeros(g.r.shape)
    for k in range(1, max(horizons) + 1):
        arr = g.r_id if k == 1 else g.r
        same = sid_lead(g, k) == g.sid
        acc = acc + np.where(same, np.log1p(np.nan_to_num(lead(arr, k, 0.0))), 0.0)
        if k in horizons:
            out[k] = np.expm1(acc)
    return out


def sector_demean(A: np.ndarray, sector: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Subtract each date's sector mean (mean over the valid names in the same sector on the same date). NaN stays NaN."""
    valid = np.isfinite(A) if valid is None else (valid & np.isfinite(A))
    out = np.full(A.shape, np.nan)
    for s in range(int(sector.max()) + 1):
        m = (sector == s) & valid
        cnt = m.sum(axis=1, keepdims=True)
        mean_s = np.where(cnt > 0, np.where(m, A, 0.0).sum(axis=1, keepdims=True) / np.maximum(cnt, 1), 0.0)
        out = np.where(m, A - mean_s, out)
    return out


def cs_rank(A: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Cross-sectional percentile rank per date in (0, 1]; NaN where invalid."""
    B = np.where(valid, A, np.nan) if valid is not None else A
    return pd.DataFrame(B).rank(axis=1, pct=True).to_numpy()


def within_sector_rank(A: np.ndarray, sector: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Percentile rank of each name among the names of the SAME sector on the same date."""
    valid = np.isfinite(A) if valid is None else (valid & np.isfinite(A))
    out = np.full(A.shape, np.nan)
    for s in range(int(sector.max()) + 1):
        m = (sector == s) & valid
        out = np.where(m, pd.DataFrame(np.where(m, A, np.nan)).rank(axis=1, pct=True).to_numpy(), out)
    return out


def cs_z(A: np.ndarray, valid: np.ndarray | None = None, clip: float | None = 3.0) -> np.ndarray:
    """Cross-sectional z-score per date (uses only that date's data, so it is point-in-time safe by construction)."""
    B = np.where(valid, A, np.nan) if valid is not None else A
    mu = np.nanmean(B, axis=1, keepdims=True)
    sd = np.nanstd(B, axis=1, keepdims=True)
    z = (B - mu) / np.where(sd > 0, sd, np.nan)
    return np.clip(z, -clip, clip) if clip else z


def rank_ic(F: np.ndarray, R: np.ndarray, min_n: int = 50) -> np.ndarray:
    """Spearman rank correlation across stocks of factor F[t] and outcome R[t], one number per date (NaN if < min_n pairs).
    Ranks are taken over the pairs where both are finite, so every IC is an exact Spearman correlation."""
    valid = np.isfinite(F) & np.isfinite(R)
    Fm, Rm = np.where(valid, F, np.nan), np.where(valid, R, np.nan)
    rf, rr = pd.DataFrame(Fm).rank(axis=1).to_numpy(), pd.DataFrame(Rm).rank(axis=1).to_numpy()
    a = rf - np.nanmean(rf, axis=1, keepdims=True)
    b = rr - np.nanmean(rr, axis=1, keepdims=True)
    num = np.nansum(a * b, axis=1)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    return np.where(valid.sum(axis=1) >= min_n, num / np.where(den > 0, den, np.nan), np.nan)


def ic_summary(ic: np.ndarray, start: int = START, stop: int | None = None, overlap: int = 1) -> dict:
    """Mean IC over dates start..stop with a standard error. overlap = h for h-day outcomes (consecutive dates share h-1 days
    of return), which divides the effective sample size by h: conservative and honest."""
    v = ic[start:stop]
    v = v[np.isfinite(v)]
    n_eff = len(v) / overlap
    se = float(v.std(ddof=1) / math.sqrt(n_eff))
    return {"ic": float(v.mean()), "se": se, "t": float(v.mean() / se), "n_dates": int(len(v))}


# ---------------------------------------------------------------------------
# portfolios and scoring
# ---------------------------------------------------------------------------
def decile_book(signal: np.ndarray, universe: np.ndarray, every: int = 5, frac: float = 0.1) -> np.ndarray:
    return S.decile_long_short(signal, universe, frac, every)


def run(g, W: np.ndarray, execution: str = "t+1_open", cost_mult: float = 1.0) -> dict:
    """gtm.pnl_from_weights plus the numbers every table needs. All statistics from START on."""
    p = gtm.pnl_from_weights(g, np.nan_to_num(W), execution, cost_mult=cost_mult)
    return {"p": p, "gross": tear(p["gross"]), "net": tear(p["net"]),
            "turnover_x": round(float(p["turnover"][START:].mean() * 252), 1),
            "cost_drag_pct": round(float(p["cost"][START:].mean() * 252 * 100), 2),
            "gross_exposure": round(float(np.abs(W[START:]).sum(axis=1).mean()), 2)}


def edge_bps_per_unit(p: dict) -> float:
    """Gross return per year divided by turnover per year, in basis points per unit traded (lesson E1.4)."""
    turn = p["turnover"][START:].mean() * 252
    return float(p["gross"][START:].mean() * 252 / turn * 1e4) if turn > 0 else float("nan")


def alpha_beta(x: np.ndarray, m: np.ndarray) -> dict:
    """OLS of strategy returns on market returns (daily, annualised) with the ordinary (non-HAC) standard error."""
    x, m = np.asarray(x, float), np.asarray(m, float)
    X = np.column_stack([np.ones(len(m)), m])
    coef = np.linalg.lstsq(X, x, rcond=None)[0]
    resid = x - X @ coef
    s2 = resid @ resid / (len(x) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return {"alpha_pct_per_year": round(float(coef[0] * 252 * 100), 2), "beta": round(float(coef[1]), 3),
            "t_alpha": round(float(coef[0] / se[0]), 2), "corr_with_market": round(float(np.corrcoef(x, m)[0, 1]), 3)}


def sector_net(w: np.ndarray, sector: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Net weight per sector (long minus short, in units of capital) on each of the given rows. Shape (len(rows), 10)."""
    out = np.zeros((len(rows), 10))
    for a, t in enumerate(rows):
        for s in range(10):
            out[a, s] = w[t][sector[t] == s].sum()
    return out


def rebalance_rows(w: np.ndarray, every: int = 5, start: int = START) -> list[int]:
    return [t for t in range(start, len(w)) if t % every == 0 and np.abs(w[t]).sum() > 0]


# ---------------------------------------------------------------------------
# the truncation test, for a whole pipeline
# ---------------------------------------------------------------------------
def truncate(g, t: int):
    """The market as it looked at the close of day t: every array cut at t, the event ledger cut at t."""
    T = g.r.shape[0]
    cut = {f.name: getattr(g, f.name)[: t + 1] for f in dataclasses.fields(g)
           if isinstance(getattr(g, f.name), (np.ndarray, pd.DatetimeIndex)) and len(getattr(g, f.name)) == T}
    return dataclasses.replace(g, events=g.events[g.events.day <= t].copy(), **cut)


def truncation_gap(weights_fn, g, W: np.ndarray, days=(300, 900, 1500, 2100, 2800)) -> float:
    """Largest absolute difference between the weights decided on day t with ALL the data and with data cut off at t."""
    return max(float(np.abs(np.nan_to_num(weights_fn(truncate(g, t)))[t] - np.nan_to_num(W)[t]).max()) for t in days)


def pct(x: float, nd: int = 1) -> float:
    return round(100 * float(x), nd)
