"""I1.2 demo: an append-only trial registry, the winner-only logger it replaces, and what tampering looks like.

Run (numpy + pandas only, about 30 s):
    python3 course_lab/demos/i1_2_trial_registry.py

An 'agent' sweeps Course 1's 28 momentum settings (7 look-backs x 4 skips). Two loggers watch it:
  winner-only   the shortcut: remember the best run and nothing else      -> N = 1
  the registry  one row per evaluate() call, written by the harness       -> N = 28
Then we edit one row and delete three, and ask the registry to verify itself. Writes only to a temporary folder.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from factory import FactoryConfig, FeatureCache, TrialRegistry, evaluate, momentum  # noqa: E402

tmp = tempfile.mkdtemp()
reg = TrialRegistry(os.path.join(tmp, "trials.jsonl"), clock=lambda: "2026-10-24T00:00:00Z")
cache = FeatureCache()
cfg = FactoryConfig(cost_mult=1.0, lags=(), cost_sweep=())

best = None                                                           # the winner-only logger's whole memory
for L in (40, 60, 80, 100, 120, 160, 200):
    for S in (0, 5, 10, 21):
        ts = evaluate(momentum(L, S), cfg, registry=reg, cache=cache)
        if best is None or ts.net["sharpe"] > best[1]:
            best = (ts.strategy, ts.net["sharpe"])
print(f"winner-only logger: best {best[0]} net Sharpe {best[1]:.2f}   N = 1")
print(f"the registry:       best {max(r['net_sharpe'] for r in reg.rows()):.2f}   N = {reg.n}   ({reg.verify()[1]})")

row = next(r for r in reg.rows() if r['strategy'] == 'momentum_120_5')
print("one row (momentum_120_5):", json.dumps({k: row[k] for k in ("trial", "strategy", "config_hash", "data_version", "seed", "cost_multiple", "status", "net_sharpe")}))
print("code_version:", row["code_version"], "| head of chain:", row["hash"][:12], "| prev:", row["prev"][:12])

path = reg.path
lines = open(path).read().splitlines()
rows = [json.loads(x) for x in lines]
rows[9]["net_sharpe"] = 1.5                                           # 'improve' a failed trial
open(path, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
print("after editing trial 10:       ", reg.verify())
open(path, "w").write("\n".join(lines[:9] + lines[12:]) + "\n")      # delete the three 'ugly' rows 10-12
print("after deleting trials 10-12:  ", reg.verify())
open(path, "w").write("\n".join(lines[:25]) + "\n")                   # cut off the end
print("after cutting off the tail:   ", reg.verify(), "|", reg.verify(expected_n=28))
