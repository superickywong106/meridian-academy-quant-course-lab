"""I4.2 experiment: value and carry with the data you actually have.

Run (numpy + pandas only; about 2 minutes, deterministic; every run goes through course_lab/factory with a fixed-clock registry):
    python3 course_lab/experiments/i4_value_carry.py

THE GROUND-TRUTH MARKET HAS NO FUNDAMENTALS. So this file builds a SIMULATED EXTENSION, seeded and labelled, on a COPY of the market:

  latent cheapness x     per stock, slow (half-life 1 year), partly driven by past losses (a stock that fell is cheaper), standardised across stocks each day
  value premium          expected extra return per day = k(t) * 0.018 * x(t-1)   (0.018 = the GTM's median idiosyncratic volatility). PLANTED. k(t) is a path:
                           world 'bleed' : k0 for ~2.6 years, then -kb for ~4.4 years (the long drawdown), then k0 again (recovery)
                           world 'decay' : identical to 'bleed' until day 2000, then k = 0 for ever (the premium has died)
                           world 'null'  : k = 0 and no carry (the control: nothing is there)
  quarterly book value   measured every 63 days (random phase per stock) with noise, KNOWN only after a filing lag of 35-60 days (known_at)
  B/P you can compute    the last KNOWN book measure, adjusted for the price move since the quarter end. Stale by construction.
  carry                  a persistent 'yield' characteristic (half-life 3 years, correlated 0.4 with cheapness: an ASSUMPTION), planted premium
                         kc * 0.018 * y(t-1) per day, and a planted stress loss: during the GTM crash window the high-yield names take an extra hit.
All parameters are TEACHING ASSUMPTIONS. The real-world value drawdown (Jan 2007 to Jun 2020, [FACT-TBC] R5 F052) is NOT replicated here.

Strategies (all through the factory, 1x costs with a 2x sweep, monthly rebalance, decile long-short, T+1 open):
  value_bp        long the highest known B/P, short the lowest
  value_peek      the same, but the book value is used at the QUARTER END, before its filing (look-ahead on the filing date)
  value_price_only 'cheap = it fell': minus the 504-day return skipping the last 21 days. A price-only proxy for value
  carry_yield     long the highest known yield
Outputs (course_lab/outputs/L2/i4/): value_ladder.csv value_worlds.csv value_curves_monthly.csv value_checkpoint.json value_rule_table.csv
  carry_shapes.csv value_data_card.csv value_summary.json fam_value.csv trials_i4_2.jsonl
Nothing here is a real-world number.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT, lag  # noqa: E402
from factory import FactoryConfig, FeatureCache, Strategy, evaluate, panel_from_gtm  # noqa: E402
from factory.contracts import Context, Panel  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.parts import DecileLongShort, PassThrough  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")
SIGMA0 = 0.018                     # the GTM's median idiosyncratic daily volatility (GTMConfig.idio_vol_median)
PHI_X = 0.5 ** (1 / 252)           # cheapness half-life: one year
PHI_Y = 0.5 ** (1 / 756)           # yield half-life: three years
PARAMS = dict(k0=0.005, kb=0.003, kc=0.003, kc_crash=0.07, lam=0.0, s_eps=0.06, rho_xy=0.4, book_noise=0.3, filing_lag=(35, 60), quarter=63,
              bleed=(900, 2000), seed=17)
WORLDS = ("bleed", "decay", "null")


# ---------------------------------------------------------------------------
# the simulated extension
# ---------------------------------------------------------------------------
def k_path(world: str, T: int, p: dict = PARAMS) -> np.ndarray:
    k = np.full(T, p["k0"])
    a, b = p["bleed"]
    if world == "null":
        return np.zeros(T)
    k[a:b] = -p["kb"]
    if world == "decay":
        k[b:] = 0.0
    return k


def build_world(g, world: str, seed: int | None = None, p: dict = PARAMS):
    """Returns (modified GTM copy, aux dict). aux holds T x N arrays: x (cheapness, standardised), y (yield), bp_known, bp_peek, y_known."""
    assert world in WORLDS
    rng = np.random.default_rng(p["seed"] if seed is None else seed)
    T, N = g.r.shape
    a_on = 0.4
    k = k_path(world, T, p)
    kc = 0.0 if world == "null" else p["kc"]
    kcc = 0.0 if world == "null" else p["kc_crash"]
    trading = g.age >= 1
    r_on0, r_id0 = np.nan_to_num(g.r_on), np.nan_to_num(g.r_id)
    x = np.zeros((T, N))
    y = np.zeros((T, N))
    xs = np.zeros((T, N))
    ys = np.zeros((T, N))
    xr = rng.standard_normal((T, N))
    yr = rng.standard_normal((T, N))
    x_raw = rng.standard_normal(N) * 0.7
    y_raw = rng.standard_normal(N) * 0.7
    r_on, r_id = g.r_on.copy(), g.r_id.copy()
    for t in range(T):
        if t > 0:
            ext = k[t] * SIGMA0 * xs[t - 1] + kc * SIGMA0 * ys[t - 1]
            if CRASH[0] <= t < CRASH[1]:
                ext = ext - kcc * SIGMA0 * np.maximum(ys[t - 1], 0.0)
            ext = np.where(trading[t], ext, 0.0)
            r_on[t] = np.where(trading[t], (1 + g.r_on[t]) * (1 + a_on * ext) - 1, np.nan)
            r_id[t] = np.where(trading[t], (1 + g.r_id[t]) * (1 + (1 - a_on) * ext) - 1, np.nan)
        rt = np.where(trading[t], (1 + r_on[t]) * (1 + r_id[t]) - 1, 0.0)
        live = trading[t] & np.isfinite(rt)
        rbar = rt[live].mean() if live.any() else 0.0
        newborn = g.age[t] == 0
        x_raw = PHI_X * x_raw - p["lam"] * np.where(live, rt - rbar, 0.0) / SIGMA0 + p["s_eps"] * xr[t]
        y_raw = PHI_Y * y_raw + math.sqrt(1 - PHI_Y ** 2) * yr[t]
        x_raw = np.where(newborn, rng.standard_normal(N) * 0.7, x_raw)
        y_raw = np.where(newborn, rng.standard_normal(N) * 0.7, y_raw)
        x[t], y[t] = x_raw, y_raw
        m = g.sid[t] >= 0
        for arr, out in ((x_raw, xs), (y_raw, ys)):
            v = arr[m]
            out[t] = np.where(m, (arr - v.mean()) / (v.std() + 1e-12), 0.0)
        # carry is correlated with cheapness by construction of the standardised scores
        ys[t] = np.where(m, p["rho_xy"] * xs[t] + math.sqrt(1 - p["rho_xy"] ** 2) * ys[t], 0.0)
    r = np.where(trading, (1 + r_on) * (1 + r_id) - 1, np.nan)
    g2 = dataclasses.replace(g, r=r, r_on=np.where(trading, r_on, np.nan), r_id=np.where(trading, r_id, np.nan))
    # ---- what the analyst can actually observe: quarterly measures released with a lag ----
    adj = g2.adjusted_index()
    lw = np.log(adj)
    phase = rng.integers(0, p["quarter"], N)
    lagd = rng.integers(p["filing_lag"][0], p["filing_lag"][1] + 1, N)
    bp_known, bp_peek, bp_fresh, y_known = (np.full((T, N), np.nan) for _ in range(4))
    for i in range(N):
        qend = np.flatnonzero((np.arange(T) + phase[i]) % p["quarter"] == 0)
        obs_x = xs[qend, i] + p["book_noise"] * rng.standard_normal(len(qend))
        obs_y = ys[qend, i] + 0.2 * rng.standard_normal(len(qend))
        lwq = lw[qend, i]
        # known value at day t = the measure of the latest quarter end q with q + lag <= t, adjusted for the price move since q
        rel = qend + lagd[i]
        idx = np.searchsorted(rel, np.arange(T), side="right") - 1
        ok = idx >= 0
        ii = np.where(ok, idx, 0)
        bp_known[:, i] = np.where(ok, obs_x[ii], np.nan)                                   # last FILED book measure, price at the book date (the academic construction)
        bp_fresh[:, i] = np.where(ok, obs_x[ii] - (lw[:, i] - lwq[ii]), np.nan)            # the same book over TODAY'S price: reacts to every price move
        y_known[:, i] = np.where(ok, obs_y[ii], np.nan)
        idp = np.searchsorted(qend, np.arange(T), side="right") - 1
        okp = idp >= 0
        ip = np.where(okp, idp, 0)
        bp_peek[:, i] = np.where(okp, obs_x[ip], np.nan)                                    # the quarter-end measure used BEFORE its filing (no lag)
    elig = (g.sid >= 0) & (g.age >= 130)
    aux = {"x": xs, "y": ys, "bp_known": np.where(elig, bp_known, np.nan), "bp_peek": np.where(elig, bp_peek, np.nan), "bp_fresh": np.where(elig, bp_fresh, np.nan),
           "y_known": np.where(elig, y_known, np.nan),
           "k": k, "world": world, "filing_lag_days": (int(lagd.min()), int(lagd.max()))}
    return g2, aux


CRASH = (C.CRASH_START, C.CRASH_END)


# ---------------------------------------------------------------------------
# factory pieces over the extension arrays
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AuxFeature:
    """A feature that reads a precomputed array from the extension (the array already honours known_at). Row t uses data known at the close of t."""
    key: str
    array_id: str = ""                      # which world: part of the cache key through `params`
    version: str = "1"
    lookback: int = 130
    _data: Any = None

    @property
    def name(self) -> str:
        return f"{self.key}__known_at_le_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"key": self.key, "world": self.array_id}

    def compute(self, panel: Panel) -> np.ndarray:
        return np.array(self._data, dtype=float)


@dataclass(frozen=True)
class PriceOnlyValue:
    """Minus the `window`-day return skipping the last `skip` days: 'cheap means it fell'. Needs nothing but prices."""
    window: int = 504
    skip: int = 21
    version: str = "1"

    @property
    def name(self) -> str:
        return f"ltr_{self.window}_{self.skip}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window, "skip": self.skip}

    @property
    def lookback(self) -> int:
        return self.window + self.skip

    def compute(self, panel: Panel) -> np.ndarray:
        idx = panel.adj_index
        ok = panel.pit & (panel.g.age >= self.window + self.skip + 5)
        return np.where(ok, -(lag(idx, self.skip) / lag(idx, self.window + self.skip) - 1), np.nan)


def strat(name: str, feat, every: int = 21) -> Strategy:
    return Strategy(name=name, features=(feat,), signal=PassThrough(feat.name), portfolio=DecileLongShort(0.1, every), family="value")


def make_strategies(aux: dict, world: str) -> dict:
    return {
        "value_bp": strat("value_bp", AuxFeature("bp_known", world, _data=aux["bp_known"])),
        "value_peek": strat("value_peek", AuxFeature("bp_peek", world, _data=aux["bp_peek"])),
        "value_fresh_price": strat("value_fresh_price", AuxFeature("bp_fresh", world, _data=aux["bp_fresh"])),
        "value_price_only": strat("value_price_only", PriceOnlyValue()),
        "carry_yield": Strategy(name="carry_yield", features=(AuxFeature("y_known", world, _data=aux["y_known"]),),
                                signal=PassThrough("y_known__known_at_le_t"), portfolio=DecileLongShort(0.1, 21), family="carry"),
    }


FINALIST_NAME = "value_bp"


def drawdown_rule_scale(x: np.ndarray, trigger: float = 0.20, rearm_days: int = 126) -> np.ndarray:
    """A pre-committed risk rule applied to a return series: when the drawdown (from the running peak, known at the close) is deeper than `trigger`,
    run at half size from the next day; go back to full size only after the book has made a new high-water mark OR `rearm_days` days pass without
    a new low. Causal: the scale on day t uses returns through t-1."""
    T = len(x)
    scale = np.ones(T)
    wealth, peak, half, since_low, low = 1.0, 1.0, False, 0, 0.0
    for t in range(T):
        scale[t] = 0.5 if half else 1.0
        wealth *= 1 + scale[t] * x[t]
        peak = max(peak, wealth)
        dd = wealth / peak - 1
        if dd < low:
            low, since_low = dd, 0
        else:
            since_low += 1
        if not half and dd < -trigger:
            half, since_low, low = True, 0, dd
        elif half and (wealth >= peak or since_low >= rearm_days):
            half, low = False, 0.0
    return scale


def main() -> None:
    import json
    import time
    t0 = time.time()
    reg = C.fresh_registry("i4_2")
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    panel0 = GTMData().load(cfg)
    g = panel0.g
    ladder_rows, daily, curves, aux_by_world, sheets = [], {}, {}, {}, {}
    for world in WORLDS:
        g2, aux = build_world(g, world)
        pw = panel_from_gtm(g2)
        aux_by_world[world] = (g2, aux)
        for name, st in make_strategies(aux, world).items():
            ts = evaluate(st, cfg, data=pw, registry=reg, cache=cache)
            sheets[(world, name)] = ts
            ladder_rows.append({"world": world, "strategy": name, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"],
                                "net_sharpe_2x": ts.cost_net_sharpe["2x"], "max_dd_pct": ts.net["max_dd_pct"], "longest_underwater_days": ts.net["longest_underwater_days"],
                                "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct, "lag_t1_open": ts.lag_gross_sharpe["t+1_open"], "lag_t2_open": ts.lag_gross_sharpe["t+2_open"],
                                "market_sharpe": ts.market["sharpe"]})
            daily[f"{world}:{name}"] = ts.net_returns
            print(world, ts.headline(), "| maxdd", ts.net["max_dd_pct"], "uw", ts.net["longest_underwater_days"], flush=True)
    ladder = pd.DataFrame(ladder_rows)
    C.save_csv("value_ladder", ladder)
    pd.DataFrame({k: v for k, v in daily.items() if k.startswith("bleed:")}).rename(columns=lambda c: c.split(":")[1]).to_csv(os.path.join(OUT, "fam_value.csv"), index=False, float_format="%.6f")

    # ---------- the checkpoint: bleed vs decay are the SAME world until the end of the bleed ----------
    xb, xd = daily["bleed:value_bp"], daily["decay:value_bp"]
    cut = PARAMS["bleed"][1] - START + 5                 # a few days past the end of the bleed window (fills are T+1 and the factory evaluates from day 252)
    same_until = int(np.argmax(np.abs(xb - xd) > 1e-12)) if np.any(np.abs(xb - xd) > 1e-12) else len(xb)
    a, b = PARAMS["bleed"][0] - START, PARAMS["bleed"][1] - START
    pre, bl = xb[:a], xb[a:b]
    tear = lambda x: qk.tear_sheet(x, start=0)
    dd_stats = {"first_day_returns_differ_eval_index": same_until, "bleed_window_eval_index": [a, b],
                "pre_bleed": tear(pre), "bleed_window": tear(bl), "through_checkpoint": tear(xb[:b]),
                "after_bleed_recovery_world": tear(xb[b:]), "after_bleed_decay_world": tear(xd[b:]), "full_recovery_world": tear(xb), "full_decay_world": tear(xd)}
    # how unusual is the drawdown for a book with the pre-bleed Sharpe? (iid bootstrap of the pre-bleed days, same length as the bleed window)
    rng = np.random.default_rng(26)
    boot_dd = np.array([qk.max_drawdown(rng.choice(pre, size=b, replace=True)) for _ in range(2000)])
    obs_dd = qk.max_drawdown(xb[:b])
    dd_stats["drawdown_at_checkpoint_pct"] = round(100 * obs_dd, 1)
    dd_stats["share_of_bootstrap_paths_with_drawdown_at_least_as_deep_pct"] = round(100 * float((boot_dd <= obs_dd).mean()), 1)
    dd_stats["bootstrap_dd_median_pct"] = round(100 * float(np.median(boot_dd)), 1)
    # rolling 3-year Sharpe t-stat at the checkpoint
    last3 = xb[b - 756:b]
    dd_stats["last_3_years_sharpe_at_checkpoint"] = round(float(qk.sharpe(last3)), 2)
    dd_stats["last_3_years_t_stat"] = round(float(qk.sharpe(last3)) * math.sqrt(3), 2)
    # ---------- the pre-committed rule: a 2 x 2 (rule or not) x (recovery or decay) ----------
    rule_rows = []
    for wname, x in (("recovery (premium returns)", xb), ("decay (premium is dead)", xd)):
        sc = drawdown_rule_scale(x, 0.20, 126)
        xr_ = x * sc
        for lab, y_ in (("no rule", x), ("rule: half size below -20% drawdown, re-arm on new high or 126 quiet days", xr_)):
            t_ = tear(y_)
            rule_rows.append({"world": wname, "policy": lab, "final_wealth": t_["final_wealth"], "max_dd_pct": t_["max_dd_pct"], "sharpe": t_["sharpe"],
                              "days_at_half_size": int((sc < 1).sum()) if lab != "no rule" else 0, "wealth_at_checkpoint": round(float(np.prod(1 + y_[:b])), 3),
                              "wealth_after_checkpoint": round(float(np.prod(1 + y_[b:])), 3)})
    C.save_csv("value_rule_table", pd.DataFrame(rule_rows))

    # ---------- the shape of pain: momentum, value (bleed world), carry (bleed world) ----------
    mom = pd.read_csv(os.path.join(OUT, "fam_momentum.csv"))["momentum_120_5"].to_numpy()
    shapes = []
    for lab, x in (("momentum 120/5 (real GTM)", mom), ("value, B/P with filing lag (simulated, bleed world)", xb), ("carry, yield (simulated)", daily["bleed:carry_yield"])):
        t_ = tear(x)
        blk = C.block_returns(x)
        shapes.append({"strategy": lab, "net_sharpe": t_["sharpe"], "max_dd_pct": t_["max_dd_pct"], "longest_underwater_days": t_["longest_underwater_days"],
                       "worst_month_pct": round(100 * float(blk.min()), 1), "months_down_pct": round(100 * float((blk < 0).mean()), 0),
                       "worst_month_over_monthly_vol": round(float(blk.min() / blk.std(ddof=1)), 1)})
    C.save_csv("carry_shapes", pd.DataFrame(shapes))
    cw = slice(CRASH[0] - START, CRASH[1] - START)
    carry_crash = round(100 * float(np.prod(1 + daily["bleed:carry_yield"][cw]) - 1), 1)
    carry_year_before = round(100 * float(np.prod(1 + daily["bleed:carry_yield"][CRASH[0] - START - 252:CRASH[0] - START]) - 1), 1)
    corr = pd.DataFrame({"mom": mom, "value": xb, "carry": daily["bleed:carry_yield"]}).corr().round(2)

    # ---------- curves ----------
    C.save_csv("value_curves_monthly", C.monthly_growth({"value_bleed_world": xb, "value_decay_world": xd, "value_null_world": daily["null:value_bp"],
                                                         "price_only_proxy_bleed_world": daily["bleed:value_price_only"], "carry_bleed_world": daily["bleed:carry_yield"]}), index=True)
    # ---------- the data card: what the data you have can and cannot do ----------
    card = pd.DataFrame([
        {"input": "prices and returns (free, adjusted)", "known_when": "close of day t", "value_proxy": "price-only 'cheap = fell' (504d)", "main_limit": "a proxy for a proxy; no book value in it"},
        {"input": "SEC filings via edgartools (free)", "known_when": "filing acceptance time", "value_proxy": "B/P from the latest filed book value", "main_limit": "stale by 35-60+ days; join on known_at, not period end"},
        {"input": "vendor fundamentals (paid)", "known_when": "depends: as-first-reported or restated?", "value_proxy": "B/P, E/P, etc.", "main_limit": "'latest value' fields are restated: look-ahead if used as history"},
        {"input": "dividend yield from filings or prices", "known_when": "declaration / filing", "value_proxy": "carry (yield)", "main_limit": "yield is not the whole carry; buybacks, taxes and borrow are missing"},
    ])
    C.save_csv("value_data_card", card)

    ok, msg = reg.verify()
    base_bp = sheets[("bleed", "value_bp")]
    summary = {"params": PARAMS, "ladder": ladder.to_dict("records"), "checkpoint": dd_stats, "rule_table": rule_rows, "shapes": shapes, "carry_crash_window_return_pct": carry_crash,
               "carry_prior_year_return_pct": carry_year_before, "correlations": corr.to_dict(), "cite_value_bp_bleed": base_bp.cite(),
               "trial_counter": {"registry_rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}}
    C.save_json("value_summary", summary)
    json.dump(dd_stats, open(os.path.join(OUT, "value_checkpoint.json"), "w"), indent=2, default=float)
    pd.set_option("display.width", 250)
    print(ladder.to_string(index=False))
    print(json.dumps(dd_stats, indent=1, default=float))
    print(pd.DataFrame(rule_rows).to_string(index=False))
    print(pd.DataFrame(shapes).to_string(index=False))
    print("carry crash window:", carry_crash, "prior year:", carry_year_before, "\n", corr)
    print("registry:", summary["trial_counter"], f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
