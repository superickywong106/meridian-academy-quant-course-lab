"""A4.2: child orders and scheduling. What a schedule trades off (expected cost against timing risk), and what a volume surprise does to it.

Run:   python3 course_lab/experiments/a4_2_scheduling.py        (numpy + pandas, about 30 s)

I7.1 drew the shapes (market, TWAP, VWAP, POV) and priced a participation cap in days. This script PRICES the schedules: a simulated
intraday price path, a square-root temporary impact on the trading rate, a random volume surprise, and many seeded paths.

THE INTRADAY SIMULATION IS BUILT HERE AND IS ILLUSTRATIVE. The Ground-Truth Market has daily bars only. What comes from it: the typical daily
volatility (median trailing 60-day sigma across tradable names, i7_common.trailing_vol), the typical half-spread, and the planted alpha per day
of each book (gross return per unit of gross exposure). Everything intraday is a stated assumption:
  * 78 five-minute bars per day, expected volume curve 1 + 3x^2 (the I7.1 curve: U-shaped).
  * Realised volume in each bar = expected share x a day multiplier (lognormal, sd 0.30, mean 1) x a bar multiplier (lognormal, sd 0.50, mean 1).
  * Price: a random walk. Intraday variance is 60% of the day's, an overnight jump carries 40% (the GTM's overnight_share is 0.4).
  * Impact (temporary, gone as soon as the child is done): bps = Y x sigma_day x sqrt(p) x 1e4, p = our shares / the bar's market volume, capped at 100%.
    Y = 0.75, the middle of the R3 section 2.5 A bracket 0.5-1.0. A uniform schedule over one day gives p = X (the order as a share of ADV) and
    recovers the I7 charge Y x sigma x sqrt(X). Permanent impact is left out: in Almgren-Chriss it does not depend on the schedule.
  * Spread: the half-spread on every share, whatever the schedule.
  * Shortfall (bps) = average fill price against the arrival price for a buy, plus the opportunity cost of whatever is left unfilled at the end of the horizon.
  * Alpha drift: the price drifts in the direction of the trade at `alpha` bps per day. This is what slowness costs. Alpha=0 is the pure frontier.

Parts
  A. Frontier (alpha=0): shortfall mean and standard deviation by duration, for orders of 1%, 5% and 10% of ADV, TWAP over 1 bar ... 5 days.
  B. Policies on a 5%-of-ADV order with a volume surprise: market (first bar), TWAP 6/13/78 bars, VWAP 78, POV 10% and 15%, an Almgren-Chriss
     front-loaded shape (linear-impact solution) at two risk aversions. Mean, sd, completion, the worst participation in any bar.
  C. Urgency: the same schedules with the momentum book's measured alpha per day, then a scan: how many bps of alpha per day would make hurrying pay?
  D. Almgren-Chriss closed form [MATH]: the trajectory x(t) = X sinh(k(T-t))/sinh(kT) and the half-life theta = 1/k; the share left at 0.5 day for T = 1, 2, 5 days.
  E. Scale: the momentum book's order sizes (% of ADV) at five account sizes (i7_common.CostEngine) and the whole-day impact charge.

What each output means (course_lab/outputs/L3/a4/)
  sched_frontier.csv    A: order size x duration -> mean / sd / p95 shortfall (bps)
  sched_policies.csv    B and C: policy x alpha scenario -> mean, sd, completion, worst participation
  sched_ac_closed_form.csv   D: share of the order still unsold over time, for three horizons
  sched_breakeven.csv   C: alpha per day -> mean shortfall of hurrying vs waiting
  sched_scale.csv       E: account size -> order-size percentiles and impact in bps
  sched_summary.json    headline numbers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from a4_common import FIXED_CLOCK, save_csv, save_json
from i7_common import START, CostEngine, decile_weights, momentum_scores, run_fills, setup, trailing_vol
from factory.parts import Reversal

B = 78
Y = 0.75
RNG_SEED = 3
N_PATHS = 4000
DAY_SD, BAR_SD = 0.30, 0.50
ON_SHARE = 0.4


def profile() -> np.ndarray:
    x = (np.arange(B) - (B - 1) / 2) / ((B - 1) / 2)
    v = 1 + 3 * x ** 2
    return v / v.sum()


def market_inputs(g, panel):
    sig = trailing_vol(g)[START:]
    tradable = (g.sid[START:] >= 0) & (g.age[START:] >= 1)
    sigma = float(np.median(sig[tradable]))
    hs = float(np.nanmedian(np.where(tradable, g.half_spread_bps[START:], np.nan)))
    mom_w = decile_weights(panel, momentum_scores(panel), 21)
    rev_w = decile_weights(panel, Reversal(5).compute(panel), 1)
    out = {}
    for name, w in (("momentum", mom_w), ("reversal", rev_w)):
        f = run_fills(panel, w)
        gross_ret = f.gross[START:]
        gross_exp = np.abs(w[START:]).sum(axis=1).mean()
        out[name] = float(gross_ret.mean() / gross_exp * 1e4)           # bps of position value per day
    return sigma, hs, out


class Sim:
    def __init__(self, ndays: int, sigma: float, hs_bps: float, rng: np.random.Generator, n: int = N_PATHS):
        self.nd, self.n, self.sigma, self.hs = ndays, n, sigma, hs_bps
        self.nb = B * ndays
        prof = np.tile(profile(), ndays)
        dm = np.exp(rng.normal(-DAY_SD ** 2 / 2, DAY_SD, (n, ndays)))
        bm = np.exp(rng.normal(-BAR_SD ** 2 / 2, BAR_SD, (n, self.nb)))
        self.vol = prof[None, :] * np.repeat(dm, B, axis=1) * bm                  # market volume per bar, as a fraction of expected ADV
        self.exp_vol = prof * 1.0
        sd_bar = sigma * np.sqrt((1 - ON_SHARE) / B)
        inc = rng.normal(0.0, sd_bar, (n, self.nb))
        if ndays > 1:
            jump_idx = np.arange(B, self.nb, B)
            inc[:, jump_idx] += rng.normal(0.0, sigma * np.sqrt(ON_SHARE), (n, len(jump_idx)))
        inc[:, 0] += rng.normal(0.0, sigma * np.sqrt(ON_SHARE), n) * 0                # arrival price is the first bar's start
        self.noise = np.cumsum(inc, axis=1)                                           # log-price noise before drift

    def paths(self, alpha_bps_day: float) -> np.ndarray:
        drift = alpha_bps_day / 1e4 / B * (np.arange(self.nb) + 1)
        return np.exp(self.noise + drift[None, :])                                    # price relative to arrival (=1)

    def run(self, x: np.ndarray, alpha_bps_day: float = 0.0):
        """x: shares per bar as a fraction of ADV, shape (nb,) fixed schedule or (n, nb) adaptive. Returns shortfall bps per path, completion, worst participation."""
        P = self.paths(alpha_bps_day)
        x = np.broadcast_to(x, (self.n, self.nb))
        p = np.minimum(np.divide(x, self.vol, out=np.zeros_like(x), where=self.vol > 0), 1.0)
        impact = Y * self.sigma * np.sqrt(p)
        px = P * (1.0 + impact + self.hs / 1e4)
        done = x.sum(axis=1)
        cost = (x * (px - 1.0)).sum(axis=1)
        return cost, done, p.max(axis=1), P[:, -1]


def sched_twap(nb: int, nbars: int, X: float) -> np.ndarray:
    x = np.zeros(nb)
    x[:nbars] = X / nbars
    return x


def sched_vwap(nb: int, X: float) -> np.ndarray:
    return X * np.tile(profile(), nb // B)


def sched_pov(sim: Sim, X: float, rate: float = 0.10) -> np.ndarray:
    x = np.zeros((sim.n, sim.nb))
    rem = np.full(sim.n, X)
    for k in range(sim.nb):
        q = np.minimum(rem, rate * sim.vol[:, k])
        x[:, k] = q
        rem = rem - q
    return x


def sched_ac(nb: int, X: float, kappa_per_day: float) -> np.ndarray:
    """Almgren-Chriss (linear impact) trajectory: shares left x(t) = X sinh(k(T-t))/sinh(kT), traded in equal-time bars."""
    T = nb / B
    t = np.arange(nb + 1) / B
    left = np.sinh(kappa_per_day * (T - t)) / np.sinh(kappa_per_day * T)
    return X * (left[:-1] - left[1:])


def summarize(cost, done, X, P_end, nb_days) -> tuple:
    unfilled = X - done
    total = cost + unfilled * (P_end - 1.0)                                          # opportunity cost on the rest, marked at the end of the horizon
    bps = total / X * 1e4
    return float(bps.mean()), float(bps.std(ddof=1)), float(np.percentile(bps, 95))


def main():
    g, panel = setup()
    sigma, hs, alpha = market_inputs(g, panel)
    rng = np.random.default_rng(RNG_SEED)
    sim1 = Sim(1, sigma, hs, rng)

    # ---- A. frontier
    rows = []
    for X in (0.01, 0.05, 0.10):
        for nd, nbars in ((1, 1), (1, 6), (1, 13), (1, 26), (1, 39), (1, 78), (2, 156), (5, 390)):
            sim = sim1 if nd == 1 else Sim(nd, sigma, hs, np.random.default_rng([RNG_SEED, nd]))
            x = sched_twap(sim.nb, nbars, X)
            c, d, pm, pe = sim.run(x, 0.0)
            m, s, p95 = summarize(c, d, X, pe, nd)
            rows.append({"order_pct_adv": X * 100, "bars": nbars, "hours": round(nbars * 5 / 60, 2), "mean_bps": m, "sd_bps": s, "p95_bps": p95,
                         "impact_only_bps": float((Y * sigma * np.sqrt(np.minimum(x / sim.vol, 1.0)) * x[None, :]).sum(axis=1).mean() / X * 1e4)})
    front = pd.DataFrame(rows)
    save_csv("sched_frontier", front)

    # ---- B/C. policies on X = 5% with a volume surprise, at three alpha scenarios
    X = 0.05
    kap = {"AC_k1.5/day": 1.5, "AC_k4/day": 4.0}
    pol_rows = []
    for scen, a in (("no_alpha", 0.0), ("momentum_alpha", alpha["momentum"])):
        pols = {"market_first_bar": sched_twap(B, 1, X), "TWAP_30min": sched_twap(B, 6, X), "TWAP_1h": sched_twap(B, 13, X), "TWAP_2h": sched_twap(B, 26, X),
                "TWAP_full_day": sched_twap(B, 78, X), "VWAP_full_day": sched_vwap(B, X), "POV_10%": sched_pov(sim1, X, 0.10), "POV_15%": sched_pov(sim1, X, 0.15)}
        for nm, k in kap.items():
            pols[nm] = sched_ac(B, X, k)
        for nm, x in pols.items():
            c, d, pm, pe = sim1.run(x, a)
            m, s, p95 = summarize(c, d, X, pe, 1)
            pol_rows.append({"scenario": scen, "alpha_bps_day": round(a, 2), "policy": nm, "mean_bps": m, "sd_bps": s, "p95_bps": p95,
                             "completed_pct": float(100 * (d / X).mean()), "share_paths_incomplete_pct": float(100 * (d < X * 0.999).mean()),
                             "worst_participation_p50_pct": float(100 * np.median(pm)), "share_paths_over_20pct_bar_participation": float((pm > 0.20).mean() * 100)})
    pol = pd.DataFrame(pol_rows)
    save_csv("sched_policies", pol)

    # ---- C2. urgency: how much alpha per day would make hurrying pay? (mean shortfall, market first bar vs the whole-day TWAP and the 1-hour TWAP)
    be = []
    for a in (0, 2.5, 25, 100, 250, 500, 1000):
        r = {"alpha_bps_day": a}
        for nm, x in (("market_first_bar", sched_twap(B, 1, X)), ("TWAP_1h", sched_twap(B, 13, X)), ("TWAP_full_day", sched_twap(B, 78, X))):
            c, d, pm, pe = sim1.run(x, float(a))
            r[nm] = summarize(c, d, X, pe, 1)[0]
        be.append(r)
    be = pd.DataFrame(be)
    save_csv("sched_breakeven", be)
    gap = (be.TWAP_full_day - be.market_first_bar).to_numpy()
    k = int(np.flatnonzero(gap > 0)[0])
    a0, a1 = be.alpha_bps_day.iloc[k - 1], be.alpha_bps_day.iloc[k]
    breakeven_day = float(a0 + (a1 - a0) * (-gap[k - 1]) / (gap[k] - gap[k - 1]))          # linear interpolation between the two scan points

    # ---- D. Almgren-Chriss closed form: the half-life does not depend on the horizon
    kappa = 2.0                                                    # per day  ->  theta = 0.5 day (ILLUSTRATIVE)
    t = np.linspace(0, 1.0, 21)
    ac = pd.DataFrame({"t_days": t})
    for T in (1.0, 2.0, 5.0):
        ac[f"left_T{T:g}d"] = np.sinh(kappa * (T - t)) / np.sinh(kappa * T)
    ac["left_infinite_horizon"] = np.exp(-kappa * t)
    save_csv("sched_ac_closed_form", ac)
    at_half = {f"T={T:g}d": float(np.sinh(kappa * (T - 0.5)) / np.sinh(kappa * T)) for T in (1.0, 2.0, 5.0)}

    # ---- E. scale: order sizes at four account sizes, and whole-day vs first-30-minutes impact
    w_mom = decile_weights(panel, momentum_scores(panel), 21)
    eng = CostEngine(g, run_fills(panel, w_mom).exec_w)
    sig_t = eng.sigma[START:]
    sc = []
    for aum in (0.05, 2.0, 5.0, 20.0, 100.0):
        q = eng.participation(aum)[START:]
        tr = eng.traded[START:]
        m = tr > 1e-12
        qq, ww = q[m], tr[m]
        order = np.argsort(qq)
        cum = np.cumsum(ww[order]) / ww.sum()
        med = float(qq[order][np.searchsorted(cum, 0.5)] * 100)
        p95 = float(qq[order][np.searchsorted(cum, 0.95)] * 100)
        imp_day = float((ww * Y * sig_t[m] * np.sqrt(qq)).sum() / ww.sum() * 1e4)                       # whole-day uniform: Y sigma sqrt(X), dollar-weighted
        sc.append({"account_musd": aum, "dollar_weighted_median_order_pct_adv": med, "dollar_weighted_p95_order_pct_adv": p95,
                   "share_dollars_above_1pct_adv": float(ww[qq > 0.01].sum() / ww.sum() * 100), "share_dollars_above_10pct_adv": float(ww[qq > 0.10].sum() / ww.sum() * 100),
                   "impact_bps_whole_day": imp_day})
    scale = pd.DataFrame(sc)
    save_csv("sched_scale", scale)

    pv = pol.set_index(["scenario", "policy"])
    fr = front.set_index(["order_pct_adv", "bars"])
    summary = {
        "inputs": {"sigma_day_pct": sigma * 100, "half_spread_bps": hs, "Y": Y, "alpha_bps_day": alpha, "paths": N_PATHS, "seed": RNG_SEED, "bars": B},
        "frontier_5pct": front[front.order_pct_adv == 5.0][["bars", "hours", "mean_bps", "sd_bps", "p95_bps"]].to_dict("records"),
        "policies_no_alpha": pol[pol.scenario == "no_alpha"].drop(columns=["scenario"]).to_dict("records"),
        "policies_momentum": pol[pol.scenario == "momentum_alpha"].drop(columns=["scenario"]).to_dict("records"),
        "breakeven": be.to_dict("records"), "breakeven_alpha_bps_day_market_vs_full_day": breakeven_day,
        "ac_left_at_half_day": at_half, "ac_theta_days": 1 / kappa, "ac_infinite_horizon_left_at_half_day": float(np.exp(-kappa * 0.5)),
        "scale": scale.to_dict("records"), "as_of": FIXED_CLOCK(),
    }
    save_json("sched_summary", summary)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print({k: summary["inputs"][k] for k in summary["inputs"]})
    print(front.round(2).to_string(index=False))
    print(pol.round(2).to_string(index=False))
    print(ac.iloc[[0, 5, 10, 15, 20]].round(3).to_string(index=False), at_half, np.exp(-kappa * 0.5))
    print(scale.round(2).to_string(index=False)); print("breakeven", breakeven_day)


if __name__ == "__main__":
    main()
