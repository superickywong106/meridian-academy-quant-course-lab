"""I1.5: one strategy, one return series, many 'Sharpe ratios'. Where do the conventions part ways?

Run (needs the two tear-sheet libraries; about 40 s the first time while uv fetches them, deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with quantstats --with empyrical-reloaded \
        python course_lab/experiments/i1_annualisation.py

Series: Strategy Zero's daily returns through the harness. 'As built' is the same-bar bug (Sharpe 2.47); 'honest gross' is T+1 open on the
point-in-time universe (0.46). Both on Y01-Y12 (index 252 onward, 3,024 days). Tools compared:
  quantkit        the course's 10-line-style function (course_lab/toolkit/quantkit.py): sqrt(252), ddof=1, rf=0, compounded CAGR
  QuantStats      qs.stats.sharpe / qs.stats.cagr, library defaults (version printed below; pre-1.0, so definitions can change)
  empyrical       empyrical-reloaded sharpe_ratio / cagr with period='daily'
  by hand         one convention changed at a time: sqrt(365), ddof=0, risk-free 2%, CAGR as mean x 252, Sharpe of log returns
Then the weekly trap: compound the same daily returns into 5-day blocks and annualise with sqrt(252) instead of sqrt(252/5).
Writes course_lab/outputs/L2/i1/annualisation_matrix.json and annualisation_matrix.csv. Risk-free 2% is an illustrative input, not a market rate.
"""
from __future__ import annotations

import math

import empyrical as ep
import numpy as np
import pandas as pd
import quantstats as qs

from i1_common import factory as F, save_csv, save_json  # noqa: E402
import quantkit as qk  # noqa: E402

panel = F.GTMData().load(F.FactoryConfig(cost_mult=1.0))
S = 252
dates = panel.dates[S:]
zero = F.strategy_zero()
as_built = F.evaluate(zero, F.FactoryConfig(cost_mult=1.0, universe="survivors", execution="same_bar", allow_bug=True, lags=(), cost_sweep=()), data=panel)
honest = F.evaluate(zero, F.FactoryConfig(cost_mult=1.0, lags=(), cost_sweep=()), data=panel)
series = {"as_built": pd.Series(as_built.gross_returns, index=dates), "honest_gross": pd.Series(honest.gross_returns, index=dates)}


def by_hand(x: pd.Series, ppy=252.0, ddof=1, rf=0.0) -> float:
    e = x - rf / ppy
    return float(e.mean() / e.std(ddof=ddof) * math.sqrt(ppy))


def cagr_hand(x: pd.Series, how: str) -> float:
    if how == "compounded":
        return float((1 + x).prod() ** (252 / len(x)) - 1)
    return float(x.mean() * 252)


rows = []
for key, x in series.items():
    rows.append({"series": key, "convention": "quantkit (course toolkit): sqrt(252), ddof=1, rf=0", "sharpe": round(qk.sharpe(x.to_numpy()), 2),
                 "cagr_pct": round(qk.cagr(x.to_numpy()) * 100, 1)})
    rows.append({"series": key, "convention": "QuantStats defaults", "sharpe": round(float(qs.stats.sharpe(x)), 2), "cagr_pct": round(float(qs.stats.cagr(x)) * 100, 1)})
    rows.append({"series": key, "convention": "empyrical-reloaded, period='daily'", "sharpe": round(float(ep.sharpe_ratio(x)), 2),
                 "cagr_pct": round(float(ep.cagr(x, period="daily")) * 100, 1)})
    rows.append({"series": key, "convention": "by hand: sqrt(365) instead of sqrt(252)", "sharpe": round(by_hand(x, ppy=365), 2), "cagr_pct": ""})
    rows.append({"series": key, "convention": "by hand: ddof=0 instead of ddof=1", "sharpe": round(by_hand(x, ddof=0), 2), "cagr_pct": ""})
    rows.append({"series": key, "convention": "by hand: risk-free 2% a year subtracted", "sharpe": round(by_hand(x, rf=0.02), 2), "cagr_pct": ""})
    rows.append({"series": key, "convention": "by hand: CAGR as mean x 252 (not compounded)", "sharpe": "", "cagr_pct": round(cagr_hand(x, "mean") * 100, 1)})
    lg = np.log1p(x)
    rows.append({"series": key, "convention": "by hand: Sharpe of LOG returns", "sharpe": round(float(lg.mean() / lg.std(ddof=1) * math.sqrt(252)), 2), "cagr_pct": ""})
df = pd.DataFrame(rows)

# the weekly trap: 5-day blocks of the same returns
x = series["honest_gross"]
blocks = (1 + x).groupby(np.arange(len(x)) // 5).prod() - 1
weekly = {"right_sqrt_252_over_5": round(float(blocks.mean() / blocks.std(ddof=1) * math.sqrt(252 / 5)), 2),
          "wrong_sqrt_252": round(float(blocks.mean() / blocks.std(ddof=1) * math.sqrt(252)), 2),
          "inflation_factor": round(math.sqrt(252) / math.sqrt(252 / 5), 3), "n_blocks": int(len(blocks))}

tool_default = {k: {r["convention"]: r["sharpe"] for r in rows if r["series"] == k and r["sharpe"] != ""} for k in series}
print(f"QuantStats {qs.__version__}, empyrical-reloaded {getattr(ep, '__version__', 'n/a')}")
print(df.to_string(index=False))
print("weekly trap:", weekly)
save_csv("annualisation_matrix", df)
save_json("annualisation_matrix", {"libraries": {"quantstats": qs.__version__, "empyrical_reloaded": getattr(ep, "__version__", "n/a")},
                                   "rows": rows, "weekly_trap_honest_gross": weekly, "risk_free_input": 0.02,
                                   "harness_net_and_gross_for_reference": {"honest_gross_sharpe": honest.gross["sharpe"], "as_built_sharpe": as_built.gross["sharpe"]}})
