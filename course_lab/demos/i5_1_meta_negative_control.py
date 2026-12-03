"""I5.1 demo: the negative control for a meta-labeling claim. Swap the primary for a coin flip; if the meta model still 'adds value', it is theater.

Run (Python 3.12; about 40 s; imports the I5.1 experiment's functions, so the numbers match labels_meta.csv):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scikit-learn --with lightgbm --with scipy python course_lab/demos/i5_1_meta_negative_control.py
A coin-flip primary picks a random 10% long and 10% short each week. The meta model (LightGBM, annual refit) learns which of those trades to act on, with side-blind features and
with side-aware features. Both books exit with the same stop / target / 20-day rule. Costs: half-spread at 1x. Simulated data. Not investment advice.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "experiments")]
from factory import TrialRegistry  # noqa: E402
from i5_common import OOS0, BarrierBook, cfg_for, load_world, run  # noqa: E402
from i5_labels import C0, H, meta_features, meta_walk, side_of  # noqa: E402

W, panel = load_world()
reg = TrialRegistry(str(Path(tempfile.mkdtemp()) / "demo.jsonl"), clock=lambda: "2026-10-26T00:00:00Z")
cfg, oos = cfg_for(), W.rt >= OOS0
exit_ret = W.barrier(H, C0)["exit_ret"][W.d_idx, W.i_idx]
side = side_of(W, "coin", 0.10)
cand = side != 0
y_meta = np.where(np.isfinite(exit_ret), (side * exit_ret > 0).astype(float), np.nan)
alpha20 = side * W.alpha_cum(H) * 100                                             # planted return over the hold, hundredths of a daily sigma (grader only)
print(f"coin-flip primary: {int(cand.sum()):,} candidate trades, win rate {100 * np.nanmean(y_meta[cand]):.2f}% (a coin: 50%)\n")
book = BarrierBook(H=H, c=C0, select="sign")
res = {}
for name, kind in (("coin flip alone", None), ("coin flip + side-blind meta", "blind"), ("coin flip + side-aware meta", "aware")):
    act = cand & oos
    if kind:
        P, thr = meta_walk(W, meta_features(W, side, kind), y_meta, cand, H)
        act = cand & oos & np.isfinite(P) & (P >= thr)
    ts = run("demo_" + name.replace(" ", "_").replace("+", "plus"), "demo", W.to_scores(np.where(act, side, np.nan), act), book, panel, reg, cfg)
    res[name] = ts
    rej = cand & oos & ~act
    sep = f"planted 20-day return, accepted {np.nanmean(alpha20[act]):+.2f} vs rejected {np.nanmean(alpha20[rej]):+.2f}" if kind else ""
    print(f"{name:<30} net Sharpe {ts.net['sharpe']:>5.2f} (2x {ts.cost_net_sharpe['2x']:>5.2f})  turnover {ts.turnover_x:>5.1f}x  {sep}")
base = res["coin flip alone"].net["sharpe"]
for name in ("coin flip + side-blind meta", "coin flip + side-aware meta"):
    gain = res[name].net["sharpe"] - base
    print(f"\n{name}: +{gain:.2f} net Sharpe on a primary with NO edge  ->  {'THEATER' if gain > 0.15 else 'no gain'}"
          f"  (turnover {res['coin flip alone'].turnover_x:.1f}x -> {res[name].turnover_x:.1f}x: a filter that trades less saves costs even when it knows nothing)")
