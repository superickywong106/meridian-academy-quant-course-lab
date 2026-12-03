"""I8.3 demo: the shadow-price table, the 'delete the limits priced at zero' test, and a soft limit priced at its shadow price.

Run (needs cvxpy; about 30 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with scikit-learn --with cvxpy \
        python course_lab/demos/i8_3_shadow_prices.py

The book is the one in course_lab/experiments/i8_constraints.py: weekly, the factory's Momentum(120, 5) z-score as the signal, a diagonal risk budget of 10%, and six limits (gross 2.0, net 2%, beta 0.05,
sector 3%, name 1.5%, turnover 0.4 per week). The demo walks the book to day 755 (a calm day in Y03) so the turnover limit has a real previous book, then reads the duals of that one solve.

Part A  The table: limit, bound, shadow price (the extra expected return one more unit of the bound would buy), in annual basis points per 1% of capital relaxed.
Part B  Delete the limits whose price is zero and solve again: the objective must not move (the weights may wiggle inside the optimal face, a few hundredths of 1% of capital).
        A limit that can be deleted without changing the answer was decoration for that solve.
Part C  A limit is a price. Replace the gross limit by a penalty on every unit of gross above 2.0: priced at or above its shadow price the same book comes back; priced at half of it the
        book takes as much gross as the other limits allow. A soft limit set below its shadow price is not a limit.
Simulated data. The alpha scale (0.002 x sigma x z) is an assumption. Not investment advice.
"""
import os
import sys

import cvxpy as cp
import numpy as np

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [LAB, os.path.join(LAB, "experiments"), os.path.join(LAB, "toolkit")]
import gtm  # noqa: E402
import i8_constraints as K  # noqa: E402
from factory import panel_from_gtm  # noqa: E402
from factory.parts import Momentum  # noqa: E402
from i7_common import trailing_vol  # noqa: E402

DAY = 755
g = gtm.generate()
panel = panel_from_gtm(g)
score = Momentum(120, 5).compute(panel)
elig = panel.pit & np.isfinite(score)
with np.errstate(all="ignore"):
    z = (score - np.nanmean(score, axis=1, keepdims=True)) / np.nanstd(score, axis=1, keepdims=True)
sig, beta = trailing_vol(g), K.trailing_beta(g)
layer = K.Layer(g.r.shape[1])
sl = slice(0, DAY + 1)
W, info, rows, snaps = K.run_set(layer, g, panel, z[sl], elig[sl], sig[sl], beta[sl], g.sector[sl], K.LIMITS, "ALL ON", snap_days=(DAY,), keep_duals=True)
d = snaps[DAY]
w_ref = layer.w.value.copy()
args = (layer.alpha.value.copy(), layer.sig.value.copy(), layer.beta.value.copy(), layer.S.value.copy(), layer.ub.value > 0, layer.wprev.value.copy())
print(f"walked {info['solves']} weekly solves to day {DAY}, failed {info['fails']}; names held {int((np.abs(w_ref) > 1e-9).sum())}, gross {np.abs(w_ref).sum():.3f}\n")

unit = {"vol": 0.01 / np.sqrt(252), "gross": 0.01, "net": 0.01, "beta": 0.01, "sector": 0.01, "name": 0.01, "turnover": 0.01}
print("Part A. shadow prices of the six limits and the risk budget, day 755")
print(f"  {'limit':10s} {'bound':>8s} {'dual':>11s} {'annual bps per 1% relaxed':>26s}   note")
price = {}
for k in ["vol", "gross", "net", "beta", "sector", "name", "turnover"]:
    bound = K.VOL_TARGET if k == "vol" else K.LIMITS[k]
    dual = d["sector_max"] if k == "sector" else d[k]
    per = dual * unit[k] * 252 * 1e4 / (max(d["name_binding"], 1) if k == "name" else 1)
    price[k] = dual
    note = {"name": f"{d['name_binding']} names at the cap; price is per binding name", "sector": "largest of the ten sector duals", "vol": "risk budget slack: gross binds first"}.get(k, "")
    print(f"  {k:10s} {bound:8.3f} {dual:11.3e} {per:26.2f}   {note}")

print("\nPart B. delete the limits priced at zero and solve again")
zero = [k for k in ("vol", "beta") if price[k] < 1e-9]
lim2 = dict(K.LIMITS)
for k in zero:
    if k != "vol":
        lim2[k] = K.OFF[k]
saved_vol = K.VOL_TARGET
if "vol" in zero:
    K.VOL_TARGET = 1.0                                                   # a risk budget so loose it cannot bind
ok = layer.solve(*args, lim2)
K.VOL_TARGET = saved_vol
alpha0 = args[0]
print(f"  deleted: {zero}; solve ok: {ok}; expected alpha {alpha0 @ w_ref * 252 * 1e4:.2f} -> {alpha0 @ layer.w.value * 252 * 1e4:.2f} bps a year; largest change in any weight {np.abs(layer.w.value - w_ref).max() * 100:.3f}% of capital")

print("\nPart C. the gross limit as a price instead of a wall")
alpha, sg, bt, Sx, m, wp = args
n = len(alpha)


def solve_soft(lam):
    w = cp.Variable(n)
    cons = [cp.norm(cp.multiply(sg, w), 2) <= K.VOL_TARGET / np.sqrt(252), cp.abs(cp.sum(w)) <= K.LIMITS["net"], cp.abs(bt @ w) <= K.LIMITS["beta"], cp.abs(Sx @ w) <= K.LIMITS["sector"],
            cp.abs(w) <= np.where(m, K.LIMITS["name"], 0.0), cp.norm1(w - wp) <= K.LIMITS["turnover"]]
    cp.Problem(cp.Maximize(alpha @ w - lam * cp.pos(cp.norm1(w) - K.LIMITS["gross"])), cons).solve(solver=cp.CLARABEL)
    return w.value


p_g = price["gross"]
print(f"  hard limit: gross {np.abs(w_ref).sum():.2f}, shadow price {p_g:.3e} per unit of gross (daily expected return)")
for label, lam in (("penalty = 1.1 x shadow price", 1.1 * p_g), ("penalty = 0.5 x shadow price", 0.5 * p_g), ("penalty = 0", 0.0)):
    w = solve_soft(lam)
    print(f"  {label:30s} gross {np.abs(w).sum():5.2f}   risk used {np.linalg.norm(sg * w) / (K.VOL_TARGET / np.sqrt(252)) * 100:5.1f}% of budget   expected alpha {alpha @ w * 252 * 1e4:7.1f} bps a year")
print(f"  (hard book: gross {np.abs(w_ref).sum():5.2f}, expected alpha {alpha @ w_ref * 252 * 1e4:7.1f} bps a year)")
