"""I1.1 / I1.5 / I1.6: Strategy Zero and its two siblings through the factory harness, against Course 1's golden files.

Run (numpy + pandas only, about 15 s, deterministic):
    python3 course_lab/experiments/i1_harness_parity.py

Writes to course_lab/outputs/L2/i1/ :
  harness_parity.json    the Lie Ledger through the harness (2.47 -> 0.60 -> 0.46 -> 0.01 vs market 0.50), the momentum book (gross 1.32 / net 0.54)
                         and the 5-day reversal (0.66 / -8.37), each compared with the Course 1 golden file; plus weights-level parity
                         (max |new - legacy| over every cell of the weight matrix) for the three strategies migrated into contracts.
  siblings_tear_sheet.csv  one row per strategy: the same evaluator, the same columns (chart series for I1.1 and I1.5).
Nothing here is a real-world number.
"""
from __future__ import annotations

import numpy as np

from i1_common import factory as F, load_l1, save_csv, save_json  # noqa: E402
import strategies as legacy  # noqa: E402
import pandas as pd  # noqa: E402

panel = F.GTMData().load(F.FactoryConfig(cost_mult=1.0))
cache = F.FeatureCache()


def run(strategy, **kw):
    return F.evaluate(strategy, F.FactoryConfig(**{"cost_mult": 1.0, **kw}), data=panel, cache=cache)


zero_ref, mom_ref, cost_ref = load_l1("strategy_zero.json"), load_l1("real_edge_momentum.json"), load_l1("cost_sensitivity.json")["rows"]
sz = F.strategy_zero()
a = run(sz, universe="survivors", execution="same_bar", allow_bug=True, lags=(), cost_sweep=())
b = run(sz, universe="survivors", lags=(), cost_sweep=())
c = run(sz)
mom, rev = run(F.momentum_120_5()), run(F.reversal_5d())

ledger = [("As built by the AI: same-bar fill, survivors, no costs", a.gross["sharpe"]),
          ("Lie #1 removed: trade at the next open", b.gross["sharpe"]),
          ("Lie #2 removed: point-in-time universe", c.gross["sharpe"]),
          ("Lie #3 removed: pay the spread", c.net["sharpe"])]
stages = zero_ref["stages"]
parity = {
    "strategy_zero_A_equals_golden": a.gross == stages["A_as_built_by_AI"],
    "strategy_zero_B_equals_golden": b.gross == stages["B_fix_lookahead_T+1"],
    "strategy_zero_C_equals_golden": c.gross == stages["C_fix_survivorship_PIT"],
    "strategy_zero_D_equals_golden": c.net == stages["D_add_costs"],
    "market_equals_golden": c.market == stages["baseline_market_buy_hold"],
    "momentum_gross_equals_golden": mom.gross == mom_ref["gross"],
    "momentum_net_equals_golden": mom.net == mom_ref["net"],
    "reversal_sharpes_equal_golden": (rev.gross["sharpe"], rev.net["sharpe"]) == (cost_ref["reversal_5d_daily"]["0x"]["sharpe"], cost_ref["reversal_5d_daily"]["1x"]["sharpe"]),
}
assert all(parity.values()), parity

cfg = F.FactoryConfig(cost_mult=1.0)
ctx = F.Context(panel, cfg, cfg.rng())


def new_weights(s):
    feats = {f.name: f.compute(panel) for f in s.features}
    return s.portfolio.weights(ctx, s.signal.score(ctx, feats))


g, pit = panel.g, panel.pit
elig = pit & (g.age >= 130)
idx = g.adjusted_index()
mom_sig = np.where(elig, np.vstack([np.full((5, 500), np.nan), idx[:-5]]) / np.vstack([np.full((125, 500), np.nan), idx[:-125]]) - 1, np.nan)
uni6 = pit & (g.age >= 6)
rev_sig = np.where(uni6, -(idx / np.vstack([np.full((5, 500), np.nan), idx[:-5]]) - 1), np.nan)
old = {"breakout_20_10": legacy.breakout(g, 20, 10, pit), "momentum_120_5": legacy.decile_long_short(mom_sig, elig, 0.1, 5),
       "reversal_5": legacy.decile_long_short(rev_sig, uni6, 0.1, 1)}
weights_diff = {s.name: float(np.abs(new_weights(s) - old[s.name]).max()) for s in (sz, F.momentum_120_5(), F.reversal_5d())}

rows = []
for ts in (c, mom, rev):
    rows.append({"strategy": ts.strategy, "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"], "market_sharpe": ts.market["sharpe"],
                 "net_cagr_pct": ts.net["cagr_pct"], "net_max_dd_pct": ts.net["max_dd_pct"], "turnover_x": ts.turnover_x,
                 "cost_drag_pct": ts.cost_drag_pct, "lag_t1_close": ts.lag_gross_sharpe["t+1_close"], "lag_t1_open": ts.lag_gross_sharpe["t+1_open"],
                 "lag_t2_open": ts.lag_gross_sharpe["t+2_open"], "net_sharpe_2x": ts.cost_net_sharpe["2x"]})
save_csv("siblings_tear_sheet", pd.DataFrame(rows))
out = {"ledger_through_harness": [{"line": l, "sharpe": s} for l, s in ledger], "market_sharpe": c.market["sharpe"],
       "momentum": {"gross": mom.gross, "net": mom.net, "turnover_x": mom.turnover_x, "net_sharpe_2x": mom.cost_net_sharpe["2x"]},
       "reversal": {"gross_sharpe": rev.gross["sharpe"], "net_sharpe": rev.net["sharpe"], "turnover_x": rev.turnover_x},
       "strategy_zero": {"turnover_x": c.turnover_x, "cost_drag_pct": c.cost_drag_pct},
       "parity_with_course1_golden_files": parity,
       "weights_max_abs_diff_vs_legacy": weights_diff,
       "data_version": panel.version, "periods_per_year": panel.periods_per_year,
       "feature_cache": {"computed": cache.misses, "reused": cache.hits}}
save_json("harness_parity", out)
for l, s in ledger:
    print(f"{s:>6.2f}  {l}")
print("market", c.market["sharpe"], "| momentum gross/net", mom.gross["sharpe"], mom.net["sharpe"], "| reversal gross/net", rev.gross["sharpe"], rev.net["sharpe"])
print("parity:", all(parity.values()), "| weights diff vs legacy:", weights_diff)
print("data version", panel.version, "| cache computed", cache.misses, "reused", cache.hits)
for ts in (c, mom, rev):
    print(ts.headline())
