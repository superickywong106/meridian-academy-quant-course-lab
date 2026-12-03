"""E1.6 demo: a rule in a markdown file is advice. Tests are the verdict. And no single test catches every leak.

Run (Python 3.12, pandas 3.0.5, numpy 2.5.4):
    uv run --no-project --python 3.12 --with pandas==3.0.5 --with numpy==2.5.4 python course_lab/demos/e1_6_rules_vs_tests.py

Setup: 30 synthetic stocks x 1,000 days of PURE NOISE (true edge = 0 by construction, seed 7, 2% of prices missing).
Any Sharpe above noise level is therefore fake. We plant four classic bugs by hand (written the way a hurried
AI coding assistant might write them, not recorded from a model) and ask three cheap guardrails which bug each one catches:
  truncation test : weights for day t must not change when the data after t is deleted
  lag test        : delay what you built by one more day; if the edge more than halves, suspect timing
  ban-list grep   : source text contains center=True, .bfill(, shift(-n) or fillna(method=...)
"""
import inspect
import re

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n_days, n_stocks = 1000, 30
rets = rng.normal(0.0, 0.015, size=(n_days, n_stocks))
px = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=pd.bdate_range("2020-01-01", periods=n_days),
                  columns=[f"S{i:02d}" for i in range(n_stocks)])
px = px.mask(rng.random(px.shape) < 0.02)                    # 2% of prices missing
ret = px.ffill().pct_change()                                # what the portfolio really earns


def to_weights(sig):                                         # dollar-neutral, gross exposure 1
    w = sig.sub(sig.mean(axis=1), axis=0)
    return w.div(w.abs().sum(axis=1), axis=0).fillna(0.0)

def w_clean(px):                                             # trailing 20-day mean return, forward-filled gaps
    return to_weights(px.ffill().pct_change().rolling(20).mean())

def w_centered(px):                                          # BUG B: a 21-day window centred on t uses the next 10 days
    return to_weights(px.ffill().pct_change().rolling(21, center=True).mean())

def w_fullsample(px):                                        # BUG C: z-score with whole-sample mean and std
    sig = px.ffill().pct_change().rolling(20).mean()
    return to_weights((sig - sig.mean()) / sig.std())

def w_bfill(px):                                             # BUG D: back-fill copies a future price into the gap
    return to_weights(px.bfill().pct_change().rolling(20).mean())

# (name, weights function, lag it was BUILT with). Bug A lives in the P&L line: same weights, lag 0.
variants = [("clean (control)", w_clean, 1), ("A same-bar P&L pairing", w_clean, 0),
            ("B centred window", w_centered, 1), ("C full-sample z-score", w_fullsample, 1), ("D bfill", w_bfill, 1)]

def sharpe(w, lag):
    pnl = (w.shift(lag) * ret).sum(axis=1).iloc[30:]
    return float(pnl.mean() / pnl.std() * np.sqrt(252))

def truncation_catches(make_w, cuts=(300, 600, 900)):
    full = make_w(px)
    return any(not np.allclose(full.iloc[t].to_numpy(), make_w(px.iloc[: t + 1]).iloc[t].to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
               for t in cuts)

def lag_catches(make_w, built_lag):
    w = make_w(px)
    return sharpe(w, built_lag) > 2 * max(sharpe(w, built_lag + 1), 0.0) + 0.3

BANNED = re.compile(r"center\s*=\s*True|\.bfill\(|\.shift\(\s*-|fillna\(\s*method")
def grep_catches(make_w):
    return bool(BANNED.search(inspect.getsource(make_w)))

print(f"{'variant':<24}{'Sharpe on noise':>16}{'truncation':>12}{'lag test':>10}{'ban-list':>10}")
mark = lambda caught: "CAUGHT" if caught else "-"
for name, fn, lag in variants:
    print(f"{name:<24}{sharpe(fn(px), lag):>16.2f}{mark(truncation_catches(fn)):>12}{mark(lag_catches(fn, lag)):>10}{mark(grep_catches(fn)):>10}")
print("(A's P&L bug is invisible to anything that only reads the weights function; C barely moves the Sharpe but still leaks.)")
