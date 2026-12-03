"""A small daily long-short pipeline: how far a price sits BELOW its 20-day average (a dip-buying score), standardised per stock through time, plus a monthly return and a breakout leg.

Every function says what it knows and when. Signals are known at the CLOSE of day t; weights decided at that close are paired with the NEXT day's return in pnl().
This file is the clean target of lesson I9.5: course_lab/experiments/i9_ci_canary.py plants six look-ahead bugs in copies of it, one per pull request.
"""
import numpy as np
import pandas as pd

WINDOW, GAP_LIMIT, QUANTILE = 20, 3, 0.2


def features(px: pd.DataFrame, open_px: pd.DataFrame) -> dict:
    """Signals known at the close of day t. Uses data through day t only."""
    filled = px.ffill(limit=GAP_LIMIT)
    dist = 1.0 - filled / filled.rolling(WINDOW).mean()
    z = (dist - dist.expanding(min_periods=60).mean()) / dist.expanding(min_periods=60).std()
    month = filled.resample("ME", label="right", closed="right").last().pct_change()
    month_ret = month.reindex(px.index, method="ffill")
    high = np.maximum(open_px, filled)
    prior_high = filled.shift(1).rolling(WINDOW).max()
    return {"score": z.rank(axis=1, pct=True) + 0.25 * month_ret.rank(axis=1, pct=True), "breakout": (high >= prior_high).astype(float)}


def weights(feats: dict) -> tuple:
    """Dollar-neutral long-short on the score, and an equal-weight long breakout leg. Decided at the close of day t."""
    rank = feats["score"].rank(axis=1, pct=True)
    long, short = (rank >= 1 - QUANTILE).astype(float), (rank <= QUANTILE).astype(float)
    w_ls = (long.div(long.sum(axis=1), axis=0) - short.div(short.sum(axis=1), axis=0)).fillna(0.0)
    hit = feats["breakout"]
    w_bo = hit.div(hit.sum(axis=1), axis=0).fillna(0.0)
    return w_ls, w_bo


def pnl(w_ls: pd.DataFrame, w_bo: pd.DataFrame, r: pd.DataFrame) -> pd.Series:
    """Weights decided at the close of t earn the return of t+1 (the T+1 rule)."""
    leg_ls = (w_ls.shift(1) * r).sum(axis=1)
    leg_bo = (w_bo.shift(1) * r).sum(axis=1)
    return 0.5 * leg_ls + 0.5 * leg_bo
