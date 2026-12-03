"""I7.2 demo: a cost model with no defaults, four laws it must obey, three typical AI shortcuts that break them, and how many fills it takes to calibrate it.

Run (numpy only; about 1 s):
    python3 course_lab/demos/i7_2_cost_model.py

Part A  CostModel: spread + one dated fee line + square-root impact + delay + fill rate. Every field is required: there is no default to forget.
Part B  Six laws as plain asserts (Hypothesis from lesson E2.4 would hunt for counterexamples; plain loops over seeded random inputs keep this file dependency-free).
        They run on the right model and on three wrong ones: a flat 5 bps, a fill-at-the-mid model, and a model with unseeded random fills.
Part C  Calibrating humbly: simulated fills (SEEDED, made-up true cost) show how wide the error bar on your mean slippage is after n fills.
Simulated data and illustrative inputs. Not investment advice.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    half_spread_bps: float          # no defaults on purpose
    fee_bps: float                  # ONE dated fee line per instance; add a second model for a second line
    y: float                        # impact constant, of order one
    delay_days: int                 # between decision and trade
    fill_rate: float                # share of the gap that fills per day

    def cost_bps(self, order_usd, adv_usd, daily_vol, mult=1.0):
        """Cost per unit traded, in bps, for an order that is order_usd of a stock trading adv_usd a day with daily volatility daily_vol."""
        q = np.maximum(order_usd, 0.0) / adv_usd
        impact = self.y * daily_vol * np.sqrt(q) * 1e4
        return mult * (self.half_spread_bps + impact) + self.fee_bps


class FlatBps:                       # shortcut 1: "assume 5 bps"
    def cost_bps(self, order_usd, adv_usd, daily_vol, mult=1.0):
        return mult * 5.0 + 0 * np.asarray(order_usd, dtype=float)


class FillAtMid:                     # shortcut 2: fills at the mid, so the toll is zero
    def cost_bps(self, order_usd, adv_usd, daily_vol, mult=1.0):
        return 0.0 * np.asarray(order_usd, dtype=float)


class UnseededFills(CostModel):      # shortcut 3: a "partial fill" model that draws from the global generator
    def cost_bps(self, order_usd, adv_usd, daily_vol, mult=1.0):
        base = super().cost_bps(order_usd, adv_usd, daily_vol, mult)
        return base * (1 + 0.05 * np.random.standard_normal(np.shape(base)))      # never seeded


def cost_usd(model, order_usd, adv_usd, daily_vol, mult=1.0):
    return np.asarray(order_usd, dtype=float) * model.cost_bps(order_usd, adv_usd, daily_vol, mult) / 1e4


def laws(model, label):
    """Returns {law: passed}. Inputs are seeded so the demo prints the same every time."""
    rng = np.random.default_rng(7)
    order = rng.uniform(1e3, 2e6, 200)
    adv, vol = 8e6, 0.02
    out = {}
    out["no trade, no cost (dollars)"] = bool(np.all(cost_usd(model, np.zeros(5), adv, vol) == 0))
    out["cost never negative"] = bool(np.all(model.cost_bps(order, adv, vol) >= 0))
    out["pays at least the half-spread (15.8 bps)"] = bool(np.all(model.cost_bps(order, adv, vol) >= 15.8 - 1e-9))
    c1, c2 = model.cost_bps(order, adv, vol), model.cost_bps(order, adv, vol, mult=2.0)
    fee = model.__dict__.get("fee_bps", 0.0)
    out["2x multiplier doubles the variable cost"] = bool(np.allclose(c2 - fee, 2 * (c1 - fee), rtol=1e-9))
    small, big = model.cost_bps(np.array([1e4]), adv, vol)[0], model.cost_bps(np.array([2e6]), adv, vol)[0]
    out["a 200x bigger order costs more per unit"] = bool(big > small + 1e-9)
    a, b = model.cost_bps(order, adv, vol), model.cost_bps(order, adv, vol)
    out["same inputs, same answer"] = bool(np.array_equal(a, b))
    return out


if __name__ == "__main__":
    right = CostModel(half_spread_bps=15.8, fee_bps=0.0, y=0.5, delay_days=1, fill_rate=1.0)
    print("Part A. one 2% account position in a stock that trades US$8m a day, daily volatility 2%, y = 0.5, half-spread 15.8 bps")
    for acct in (5e6, 50e6, 500e6):
        order = 0.02 * acct
        pct = 100 * order / 8e6
        flag = "" if 0.1 <= pct <= 10 else "   <- outside the 0.1%-10% window: an extrapolation"
        print(f"  account US${acct / 1e6:>5.0f}m  order US${order / 1e6:>5.2f}m ({pct:>6.1f}% of ADV)  right model {right.cost_bps(order, 8e6, 0.02):>7.1f} bps/unit   flat 5 bps {FlatBps().cost_bps(order, 8e6, 0.02):>4.1f}{flag}")
    print()
    models = {"right model": right, "flat 5 bps": FlatBps(), "fill at the mid": FillAtMid(), "unseeded fills": UnseededFills(15.8, 0.0, 0.5, 1, 1.0)}
    results = {name: laws(m, name) for name, m in models.items()}
    names = list(results["right model"])
    print("Part B. laws (rows) against models (columns)")
    print(f"  {'law':<44}" + "".join(f"{n:>18}" for n in models))
    for law in names:
        print(f"  {law:<44}" + "".join(f"{('pass' if results[n][law] else 'FAIL'):>18}" for n in models))
    print()
    rng = np.random.default_rng(11)
    true_mean, true_sd = 9.0, 25.0                                     # made-up: mean slippage 9 bps, spread of single fills 25 bps
    fills = rng.normal(true_mean, true_sd, 2000)
    print(f"Part C. calibrating from simulated fills (true mean {true_mean} bps, single-fill sd {true_sd} bps; both made up)")
    for n in (10, 30, 100, 400, 1600):
        x = fills[:n]
        se = x.std(ddof=1) / np.sqrt(n)
        print(f"  n = {n:>4} fills: mean {x.mean():>6.1f} bps, 95% interval {x.mean() - 1.96 * se:>6.1f} to {x.mean() + 1.96 * se:>6.1f}  (half-width {1.96 * se:>4.1f} bps)")
    need = (1.96 * true_sd / 2.0) ** 2
    print(f"  fills needed for a +/-2 bps half-width when single fills have sd {true_sd:.0f} bps: (1.96 x {true_sd:.0f} / 2)^2 = {need:.0f}")
