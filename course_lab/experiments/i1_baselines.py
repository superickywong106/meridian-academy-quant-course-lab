"""I1.5: baselines built into the evaluator. Where do Strategy Zero and its two siblings sit next to buy-and-hold, cash and 100 coin-flip books?

Run (numpy + pandas only, about 2 minutes, deterministic):
    python3 course_lab/experiments/i1_baselines.py

Every strategy goes through the same evaluate() call with monkeys=100. A 'monkey' is a zero-skill book: every 21 trading days it picks 20
random tradable stocks, equal weight, long-only, under the same T+1 open rule and the same 1x costs. The monkeys are seeded from
config.seed (0) and are identical for every strategy, so the comparison is like for like. Cash earns nothing in the Ground-Truth Market
(Sharpe undefined). This is the harness's own random baseline, not the Course 1 monkeys of lesson E6.4.
Writes course_lab/outputs/L2/i1/baselines.json: per strategy net Sharpe, the market's, the monkeys' median / 95th percentile / max, and the
share of monkeys at or above the strategy.
"""
from __future__ import annotations

from i1_common import factory as F, save_json  # noqa: E402

cfg = F.FactoryConfig(cost_mult=1.0, monkeys=100)
panel = F.GTMData().load(cfg)
cache = F.FeatureCache()
rows = {}
for s in (F.strategy_zero(), F.momentum_120_5(), F.reversal_5d()):
    ts = F.evaluate(s, cfg, data=panel, cache=cache)
    rows[s.name] = {"net_sharpe": ts.net["sharpe"], "gross_sharpe": ts.gross["sharpe"], "market_sharpe": ts.market["sharpe"],
                    "beats_market": ts.net["sharpe"] > ts.market["sharpe"], "monkeys": ts.random_net_sharpe}
save_json("baselines", {"n_monkeys": 100, "rule": "every 21 days, 20 random tradable stocks, equal weight, long-only, T+1 open, 1x costs", "cash": "earns nothing; Sharpe undefined",
                        "strategies": rows})
for k, v in rows.items():
    m = v["monkeys"]
    print(f"{k:<16} net {v['net_sharpe']:>6.2f} | market {v['market_sharpe']:.2f} | monkeys median {m['median']:.2f} p95 {m['p95']:.2f} max {m['max']:.2f} | {m['share_at_or_above_strategy']:.0%} of monkeys at or above")
