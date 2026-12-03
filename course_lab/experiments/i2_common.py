"""Shared helpers for the Module I2 experiments (robust evaluation). Not run on its own.

Rebuilds, from the Ground-Truth Market (seed 3, evaluation from index 252 = Y01-Y12), the DAILY return series behind
Course 1's search grids, because the published files only keep per-combo Sharpe summaries and CSCV/CPCV/DSR need the
returns themselves:
  breakout_grid   60 settings, net of costs, T+1 open, point-in-time universe   (== outputs/L1/e10/breakout_grid_full.csv)
  momentum_grid   28 settings (7 look-backs x 4 skips), same accounting          (== outputs/L1/e10/momentum_blind_grid.csv)
  ma_grid         50 moving-average timing rules on the market factor            (== outputs/L1/ma_timing_grid_table.csv)
  reversal        the 5-day reversal book, net                                    (== registry row T089)
  coin_flips      1,000 zero-skill timing strategies, last 5 years                (== outputs/L1/random_strategies.json)
Every rebuilt series is ASSERTED to reproduce the published Course 1 number to 2 decimals before anything uses it.
gtm, strategies, quantkit and the Course 1 outputs are imported / read read-only.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [LAB, os.path.join(LAB, "toolkit")]
import gtm  # noqa: E402
import strategies as S  # noqa: E402
import quantkit as qk  # noqa: E402,F401
import evalkit  # noqa: E402,F401

L1 = os.path.join(LAB, "outputs", "L1")
OUT = os.path.join(LAB, "outputs", "L2", "i2")
START = 252
SPLIT = START + 6 * 252
YEARS = 12
LOOKBACKS, SKIPS = [40, 60, 80, 100, 120, 160, 200], [0, 5, 10, 21]
BREAK_L, BREAK_H = list(range(10, 121, 10)), [1, 2, 5, 10, 20]
MA_FASTS, MA_SLOWS = [5, 10, 15, 20, 30, 40, 50], [20, 40, 60, 80, 100, 150, 200, 250]


def ensure_out() -> str:
    os.makedirs(OUT, exist_ok=True)
    return OUT


def save_json(name: str, obj) -> str:
    ensure_out()
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def save_csv(name: str, df: pd.DataFrame, **kw) -> str:
    ensure_out()
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, float_format=kw.pop("float_format", "%.4f"), **kw)
    return path


def sharpe(x, start: int = 0) -> float:
    return evalkit.sharpe_ratio(np.asarray(x)[start:], 252)


def load_gtm():
    g = gtm.generate()
    pit = (g.sid >= 0) & (g.age >= 1)
    return g, pit


def _net(g, w) -> np.ndarray:
    return gtm.pnl_from_weights(g, w, "t+1_open", cost_mult=1.0)["net"]


def momentum_weights(g, pit, lookback: int, skip: int) -> np.ndarray:
    """Same construction as experiments/e10_trial_counter.py (120/5 is exactly l1_experiments.exp_real_edge)."""
    elig = pit & (g.age >= lookback + skip + 5)
    idx = g.adjusted_index()
    N = idx.shape[1]
    past = np.vstack([np.full((lookback + skip, N), np.nan), idx[: -(lookback + skip)]])
    recent = idx if skip == 0 else np.vstack([np.full((skip, N), np.nan), idx[:-skip]])
    mom = np.where(elig, recent / past - 1, np.nan)
    return S.decile_long_short(mom, elig, 0.1, 5)


def _check(label: str, got: float, want: float) -> None:
    assert round(got, 2) == round(want, 2), f"reproduction failed for {label}: rebuilt {got:.4f} vs published {want}"


def build_grids(g, pit, verbose: bool = True) -> dict:
    """All grids as DataFrames of daily net returns for rows START: (3,024 days), plus a registry-aligned table."""
    cache = os.environ.get("I2_CACHE")
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: pd.DataFrame(z[k], columns=list(z[k + "_cols"])) for k in ("breakout", "momentum", "ma", "reversal")}
    out = {}
    # ---- breakout 60
    cols, mat = [], []
    for L in BREAK_L:
        for H in BREAK_H:
            cols.append(f"high{L}_hold{H}")
            mat.append(_net(g, S.breakout(g, L, H, pit))[START:])
    out["breakout"] = pd.DataFrame(np.array(mat).T, columns=cols)
    # ---- momentum 28
    cols, mat = [], []
    for L in LOOKBACKS:
        for k in SKIPS:
            cols.append(f"mom{L}_skip{k}")
            mat.append(_net(g, momentum_weights(g, pit, L, k))[START:])
    out["momentum"] = pd.DataFrame(np.array(mat).T, columns=cols)
    # ---- MA timing 50 (gross timing of the market factor, as in exp_ma_timing_grid)
    px = pd.Series(np.cumprod(1 + g.mkt))
    cols, mat = [], []
    for f in MA_FASTS:
        for s_ in MA_SLOWS:
            if f >= s_:
                continue
            on = (px.rolling(f).mean() > px.rolling(s_).mean()).to_numpy().astype(float)
            x = np.concatenate([[0.0], on[:-1] * g.mkt[1:]])
            cols.append(f"ma{f}_{s_}")
            mat.append(x[START:])
    out["ma"] = pd.DataFrame(np.array(mat).T, columns=cols)
    # ---- reversal book (as l1_experiments.main)
    idx = g.adjusted_index()
    rev_sig = np.where(pit & (g.age >= 6), -(idx / np.vstack([np.full((5, idx.shape[1]), np.nan), idx[:-5]]) - 1), np.nan)
    rev_w = S.decile_long_short(rev_sig, pit & (g.age >= 6), 0.1, 1)
    out["reversal"] = pd.DataFrame({"rev5_daily": _net(g, rev_w)[START:]})
    if cache:
        np.savez(cache, **{k: v.to_numpy() for k, v in out.items()}, **{k + "_cols": np.array(v.columns) for k, v in out.items()})
    return out


def verify_grids(grids: dict) -> dict:
    """Assert the rebuilt series reproduce Course 1's published tables. Returns the published tables for convenience."""
    bo = pd.read_csv(os.path.join(L1, "e10", "breakout_grid_full.csv"))
    for _, r in bo.iterrows():
        c = f"high{int(r.lookback)}_hold{int(r.hold)}"
        x = grids["breakout"][c].to_numpy()
        _check(c, sharpe(x), r.net_sharpe_full)
        _check(c + " IS", sharpe(x[: SPLIT - START]), r.net_sharpe_IS)
        _check(c + " OOS", sharpe(x[SPLIT - START:]), r.net_sharpe_OOS)
    mo = pd.read_csv(os.path.join(L1, "e10", "momentum_blind_grid.csv"))
    for _, r in mo.iterrows():
        c = f"mom{int(r.lookback)}_skip{int(r.skip)}"
        _check(c, sharpe(grids["momentum"][c]), r.net_sharpe_full)
    ma = pd.read_csv(os.path.join(L1, "ma_timing_grid_table.csv"))
    for _, r in ma.iterrows():
        x = grids["ma"][f"ma{int(r.fast)}_{int(r.slow)}"].to_numpy()
        _check("ma IS", sharpe(x[: SPLIT - START]), r.is_sharpe)
        _check("ma OOS", sharpe(x[SPLIT - START:]), r.oos_sharpe)
    _check("momentum 120/5 net", sharpe(grids["momentum"]["mom120_skip5"]), json.load(open(os.path.join(L1, "real_edge_momentum.json")))["net"]["sharpe"])
    _check("reversal net", sharpe(grids["reversal"]["rev5_daily"]), -8.37)
    return {"breakout": bo, "momentum": mo, "ma": ma}


def coin_flip_returns(g) -> np.ndarray:
    """1,000 zero-skill timing strategies over the last 5 years (T x 1000), exactly l1_experiments.exp_random's loop."""
    rng = np.random.default_rng(11)
    T = len(g.mkt)
    m = g.mkt[T - 5 * 252:]
    cols = []
    for _ in range(1000):
        flips = rng.random(len(m)) < 1 / 20
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        cols.append(side[:-1] * m[1:])
    x = np.array(cols).T
    pub = json.load(open(os.path.join(L1, "random_strategies.json")))["coin_flip_timing_5y"]
    sh = np.array([c.mean() / c.std() * math.sqrt(252) for c in x.T])               # population std, as published
    assert round(float(sh.max()), 2) == pub["best_sharpe"] and int((sh > 1).sum()) == pub["count_sharpe_above_1"] and int((sh > 0.5).sum()) == pub["count_sharpe_above_0_5"], "coin-flip reproduction failed"
    return x


def parse_flat_yaml(path: str) -> dict:
    """Tiny reader for the policy file's YAML subset: `key: value` lines, one level of `section:` nesting, # comments.
    (In real projects use PyYAML; this keeps the lab dependency-free.)"""
    out, section = {}, None
    for raw in open(path, encoding="utf-8"):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        val = val.strip()
        if indent == 0 and val == "":
            section = key
            out[section] = {}
            continue
        if val.lower() in ("true", "false"):
            parsed = val.lower() == "true"
        else:
            try:
                parsed = int(val)
            except ValueError:
                try:
                    parsed = float(val)
                except ValueError:
                    parsed = val.strip("'\"")
        (out[section] if indent and section else out)[key] = parsed
    return out
