"""I4.1 experiment: momentum at desk depth. Formation, skip, volatility scaling, universes, crashes, crowding.

Run (numpy + pandas only; about 4 minutes, deterministic; every run goes through course_lab/factory with a fixed-clock registry):
    python3 course_lab/experiments/i4_momentum.py

Ground-Truth Market, seed 3, evaluation from index 252 (Y01-Y12). The factory and evalkit are imported READ-ONLY. Registry:
course_lab/outputs/L2/i4/trials_i4_1.jsonl (rewritten on every run). Every variant below is one row, so the lesson's N is on the page.

WHAT IS HERE
  A  formation x skip grid        momentum(window, skip) for window {60,120,250} x skip {0,5,21}: 9 runs, 1x costs, 2x in the sweep; rank correlation of each score
                                  with the PLANTED momentum signal (g.true_mom); then the same grid on a market whose delisting returns are set to 0%
  B  volatility scaling           the score divided by the stock's trailing 60-day volatility, plus two LEAKY twins used by the AI-assistant demo
  C  universes                    point-in-time vs survivors (the look-ahead universe), large-cap half, small-cap half; then 10 fresh markets (seeds 201-210)
  D  crash anatomy (real GTM)     the book through the Y05 crash: rolling beta, worst months, and where the P&L came from:
                                  the 151 distress delisting days (the book was short 85 of them) versus the rest
  E  SIMULATED EXTENSION          'snap-back': a V-shaped rebound after the Y05 crash in which past losers have the higher beta.
                                  The GTM has constant betas, so it cannot show a momentum crash by itself. Parameters are ASSUMPTIONS (see i4_common.snapback_world).
  F  the dynamic overlay          a causal 'panic' rule (bear market AND high volatility -> cut exposure), pre-registered: q = 0.70, exposure 0.5.
                                  The full 3 x 3 grid is reported (N = 9 per world), against a flat-exposure null and 2,000 shifted-label nulls.
                                  A second overlay (book-level volatility targeting, 63-day, 9% target, de-lever only) is reported next to it.
  G  crowd stress                 [MATH] what a forced liquidation of a crowded momentum book costs a factor-neutral book that has momentum exposure

OUTPUTS (course_lab/outputs/L2/i4/)
  mom_grid.csv  mom_grid_no_windfall.csv (the same grid with delisting returns set to 0%)  mom_volscale.csv  mom_universes.csv  mom_seeds.csv  mom_year_pnl.csv  mom_beta_monthly.csv  mom_delist_attribution.json
  mom_snapback_monthly.csv  mom_snapback_blocks.csv  mom_worst_months.csv  mom_overlay_grid.csv  mom_overlay_nulls.json  mom_crowd_stress.json
  mom_summary.json   fam_momentum.csv (daily net returns of the 9 grid cells: the family matrix the bake-off uses)   trials_i4_1.jsonl
Nothing here is a real-world number. The snap-back parameters are teaching assumptions, not estimates.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT, lag, panic_state, snapback_world  # noqa: E402
from factory import FactoryConfig, FeatureCache, Strategy, evaluate, momentum, momentum_120_5, panel_from_gtm  # noqa: E402
from factory.contracts import Context, Panel  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory.execution import GTMExecution  # noqa: E402
from factory.parts import DecileLongShort, Momentum, PassThrough  # noqa: E402
from factory.testing import perturbation_gap, truncate_panel  # noqa: E402
import gtm  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")                  # all-NaN medians on days with no eligible stock; 0/0 in the first days of a volatility window
GRID_WINDOWS, GRID_SKIPS = (60, 120, 250), (0, 5, 21)
PRIMARY_Q, PRIMARY_EXPOSURE = 0.70, 0.50           # the panic rule, fixed BEFORE any overlay result was looked at
OVERLAY_QS, OVERLAY_EXPOSURES = (0.50, 0.70, 0.90), (0.50, 0.25, 0.00)
FRESH_SEEDS = tuple(range(201, 211))


# ---------------------------------------------------------------------------
# pieces (factory contracts)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VolScaledMomentum:
    """Feature: the formation return divided by the stock's trailing `vol_days`-day daily volatility (window ends at t). Point-in-time."""
    window: int = 120
    skip: int = 5
    vol_days: int = 60
    version: str = "1"

    @property
    def name(self) -> str:
        return f"mom_{self.window}_{self.skip}_volscaled{self.vol_days}__asof_close_t"

    @property
    def params(self) -> Mapping[str, Any]:
        return {"window": self.window, "skip": self.skip, "vol_days": self.vol_days}

    @property
    def lookback(self) -> int:
        return self.window + self.skip

    def compute(self, panel: Panel) -> np.ndarray:
        base = Momentum(self.window, self.skip).compute(panel)
        vol = pd.DataFrame(panel.g.r).rolling(self.vol_days, min_periods=self.vol_days).std().to_numpy()
        return np.where(np.isfinite(vol) & (vol > 0), base / vol, np.nan)


@dataclass(frozen=True)
class LeakyMomentumRankAxis:
    """AN 'AI-WRITTEN' LEAK (axis bug): ranks each stock's momentum against its OWN WHOLE HISTORY (pandas rank() defaults to axis=0),
    when the book needs the rank across stocks on each day (axis=1). Uses feature values from the future. Demo only."""
    window: int = 120
    skip: int = 5
    version: str = "1"
    name: str = "mom_120_5_rank_axis0__LEAKY"
    params: Mapping[str, Any] = field(default_factory=lambda: {"window": 120, "skip": 5, "bug": "rank axis 0"})
    lookback: int = 125

    def compute(self, panel: Panel) -> np.ndarray:
        base = Momentum(self.window, self.skip).compute(panel)
        return pd.DataFrame(base).rank(axis=0, pct=True).to_numpy()


@dataclass(frozen=True)
class LeakyVolScaledMomentum:
    """AN 'AI-WRITTEN' LEAK (full-sample volatility): divides by each slot's standard deviation over the WHOLE sample. Demo only."""
    window: int = 120
    skip: int = 5
    version: str = "1"
    name: str = "mom_120_5_volscaled_fullsample__LEAKY"
    params: Mapping[str, Any] = field(default_factory=lambda: {"window": 120, "skip": 5, "bug": "full-sample std"})
    lookback: int = 125

    def compute(self, panel: Panel) -> np.ndarray:
        base = Momentum(self.window, self.skip).compute(panel)
        vol = np.nanstd(panel.g.r, axis=0, keepdims=True)
        return base / vol


@dataclass(frozen=True)
class CapHalf:
    """Signal: pass the score through for stocks in the large (or small) half by market cap ON THE DECISION DATE, NaN elsewhere."""
    feature_name: str
    large: bool = True

    def score(self, ctx: Context, features):
        x = features[self.feature_name]
        cap = np.where(ctx.universe & np.isfinite(x), ctx.panel.g.cap_bn, np.nan)
        med = np.nanmedian(cap, axis=1, keepdims=True)
        keep = (cap >= med) if self.large else (cap < med)
        return np.where(keep, x, np.nan)


@dataclass(frozen=True)
class PanicScaled:
    """Portfolio: the standard decile long-short book, scaled to `exposure` on days the causal panic label is on (decided at the close)."""
    exposure: float = PRIMARY_EXPOSURE
    q: float = PRIMARY_Q
    every: int = 5
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def state(self, ctx: Context) -> np.ndarray:
        return panic_state(ctx.panel.g.mkt, q=self.q)

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        w0 = DecileLongShort(0.1, self.every, self.gross).weights(ctx, scores)
        return w0 * np.where(self.state(ctx), self.exposure, 1.0)[:, None]


@dataclass(frozen=True)
class VolTargeted:
    """Portfolio: the same book, scaled by min(1, target / trailing 63-day vol of the BOOK'S OWN gross returns). De-lever only.
    The vol estimate at close t uses book returns through t; the book's return on day t depends only on weights decided up to t-1."""
    target_vol: float = 0.09
    days: int = 63
    every: int = 5
    gross: float = 2.0

    @property
    def gross_cap(self) -> float:
        return self.gross

    def weights(self, ctx: Context, scores: np.ndarray) -> np.ndarray:
        w0 = DecileLongShort(0.1, self.every, self.gross).weights(ctx, scores)
        pg = gtm.pnl_from_weights(ctx.panel.g, w0, ctx.config.execution, cost_mult=0.0)["gross"]
        vol = pd.Series(pg).rolling(self.days).std().to_numpy() * math.sqrt(252)
        scale = np.where(np.isfinite(vol) & (vol > 0), np.minimum(1.0, self.target_vol / vol), 1.0)
        return w0 * scale[:, None]


def mom_with(portfolio, label: str, window: int = 120, skip: int = 5) -> Strategy:
    f = Momentum(window, skip)
    return Strategy(name=label, features=(f,), signal=PassThrough(f.name), portfolio=portfolio, family="momentum")


def panic_strategy(exposure: float, q: float) -> Strategy:
    return mom_with(PanicScaled(exposure, q), f"mom_120_5_panic_q{int(round(q * 100))}_e{int(round(exposure * 100))}")


def voltarget_strategy() -> Strategy:
    return mom_with(VolTargeted(), "mom_120_5_voltarget_9pct")


def volscaled_strategy(vol_days: int = 60) -> Strategy:
    f = VolScaledMomentum(120, 5, vol_days)
    return Strategy(name=f"mom_120_5_volscaled_{vol_days}", features=(f,), signal=PassThrough(f.name), portfolio=DecileLongShort(0.1, 5), family="momentum")


def leaky_strategy(feat) -> Strategy:
    return Strategy(name=feat.name, features=(feat,), signal=PassThrough(feat.name), portfolio=DecileLongShort(0.1, 5), family="momentum")


def cap_strategy(large: bool) -> Strategy:
    f = Momentum(120, 5)
    return Strategy(name=f"mom_120_5_{'large' if large else 'small'}_cap_half", features=(f,), signal=CapHalf(f.name, large), portfolio=DecileLongShort(0.1, 5), family="momentum")


FINALIST = momentum_120_5                              # the pre-registered representative the bake-off uses


def strategy_weights(strategy: Strategy, panel: Panel, config: FactoryConfig) -> np.ndarray:
    ctx = Context(panel, config, config.rng())
    feats = {f.name: np.asarray(f.compute(panel)) for f in strategy.features}
    return strategy.portfolio.weights(ctx, strategy.signal.score(ctx, feats))


def truncation_gap(strategy: Strategy, panel: Panel, config: FactoryConfig, days=(300, 900, 1500, 2100, 2800)) -> float:
    """Weights decided on day t with ALL the data vs with the data cut off at t. Must be exactly 0.0."""
    full = strategy_weights(strategy, panel, config)
    return max(float(np.abs(strategy_weights(strategy, truncate_panel(panel, t), config)[t] - full[t]).max()) for t in days)


def row_of(ts, extra: dict | None = None) -> dict:
    return {"strategy": ts.strategy, "trial": ts.run["trial"], "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"],
            "net_sharpe_2x": ts.cost_net_sharpe["2x"], "net_sharpe_3x": ts.cost_net_sharpe["3x"], "max_dd_pct": ts.net["max_dd_pct"],
            "longest_underwater_days": ts.net["longest_underwater_days"], "turnover_x": ts.turnover_x, "cost_drag_pct": ts.cost_drag_pct,
            "lag_t1_open": ts.lag_gross_sharpe["t+1_open"], "lag_t2_open": ts.lag_gross_sharpe["t+2_open"], **(extra or {})}


def restate_delistings(panel: Panel, new_delist_return: float):
    """Scenario copy of the market in which every distress delisting's final day carries `new_delist_return` instead of -50%
    (the ordinary move of the day is kept). 0.0 means 'the stock simply stops trading'; -0.30 is Module I1's data-drift scenario."""
    g = panel.g
    r, r_id = g.r.copy(), g.r_id.copy()
    ev = g.events[g.events.event == "delist_distress"]
    for day, stock in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
        d = int(day)
        slot = np.flatnonzero(g.sid[d] == stock)
        if not len(slot):
            continue
        i = int(slot[0])
        total = (1.0 + r[d, i]) / (1.0 - 0.50) * (1.0 + new_delist_return)
        r_id[d, i] = total / (1.0 + g.r_on[d, i]) - 1.0
        r[d, i] = total - 1.0
    return panel_from_gtm(dataclasses.replace(g, r=r, r_id=r_id))


# ---------------------------------------------------------------------------
def main() -> None:
    import time
    t_start = time.time()
    reg = C.fresh_registry("i4_1")
    cache = FeatureCache()
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    mk = g.mkt[START:]
    out: dict = {}
    fam: dict = {}

    # ---------- A. formation x skip --------------------------------------------------------------------------------------------
    rows = []
    for w in GRID_WINDOWS:
        for s in GRID_SKIPS:
            ts = evaluate(momentum(w, s), cfg, data=panel, registry=reg, cache=cache)
            rows.append(row_of(ts, {"window": w, "skip": s, "edge_bps_per_unit": round(ts.gross["cagr_pct"] / max(ts.turnover_x, 1e-9) * 100, 1)}))
            fam[ts.strategy] = ts.net_returns
            print(ts.headline(), flush=True)
    # truth check (only possible in a market where we planted the signal): how well does each score line up with the planted momentum signal?
    elig = panel.pit & (g.age >= 255)
    truth = np.where(elig, g.true_mom, np.nan)
    for r_ in rows:
        sc = Momentum(r_["window"], r_["skip"]).compute(panel)
        ok = elig & np.isfinite(sc)
        a = pd.DataFrame(np.where(ok, sc, np.nan)).rank(axis=1).to_numpy()
        b = pd.DataFrame(np.where(ok, truth, np.nan)).rank(axis=1).to_numpy()
        a, b = a - np.nanmean(a, axis=1, keepdims=True), b - np.nanmean(b, axis=1, keepdims=True)
        den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        cc = np.nansum(a * b, axis=1) / np.where(den > 0, den, np.nan)
        r_["rank_corr_with_planted_signal"] = round(float(np.nanmean(cc[START:])), 3)
    grid = pd.DataFrame(rows)
    C.save_csv("mom_grid", grid)
    ts_base = evaluate(momentum_120_5(), cfg, data=panel, registry=reg, cache=cache)           # the Course 1 book, again, as a registered run
    print(ts_base.headline(), "|", ts_base.cite())
    assert ts_base.gross["sharpe"] == 1.32 and ts_base.net["sharpe"] == 0.54
    out["book"] = {"gross": ts_base.gross, "net": ts_base.net, "market": ts_base.market, "turnover_x": ts_base.turnover_x, "cost_drag_pct": ts_base.cost_drag_pct,
                   "cost_net_sharpe": ts_base.cost_net_sharpe, "lag_gross_sharpe": ts_base.lag_gross_sharpe}
    pd.DataFrame(fam).to_csv(os.path.join(OUT, "fam_momentum.csv"), index=False, float_format="%.6f")

    # ---------- B. volatility scaling + the two leaky twins --------------------------------------------------------------------
    vrows = []
    for st in (volscaled_strategy(60), leaky_strategy(LeakyMomentumRankAxis()), leaky_strategy(LeakyVolScaledMomentum())):
        ts = evaluate(st, cfg, data=panel, registry=reg, cache=cache)
        vrows.append(row_of(ts))
        print(ts.headline(), flush=True)
    clean_feat = VolScaledMomentum(120, 5, 60)
    gaps = {"clean_momentum_120_5": perturbation_gap(Momentum(120, 5), panel), "volscaled_clean": perturbation_gap(clean_feat, panel),
            "leaky_rank_axis0": perturbation_gap(LeakyMomentumRankAxis(), panel), "leaky_fullsample_vol": perturbation_gap(LeakyVolScaledMomentum(), panel)}
    pd.DataFrame(vrows).to_csv(os.path.join(OUT, "mom_volscale.csv"), index=False, float_format="%.4f")
    out["volscale"] = {"rows": vrows, "perturbation_gaps": gaps}
    fam["mom_120_5_volscaled_60"] = evaluate(volscaled_strategy(60), cfg, data=panel, cache=cache).net_returns

    # ---------- C. universes ---------------------------------------------------------------------------------------------------
    urows = []
    ts = evaluate(momentum_120_5(), dataclasses.replace(cfg, universe="survivors"), data=panel, registry=reg, cache=cache)
    urows.append(row_of(ts, {"universe": "survivors only (the look-ahead universe)"}))
    ts_pit = ts_base
    urows.insert(0, row_of(ts_pit, {"universe": "point-in-time (stocks that really traded)"}))
    for large, lab in ((True, "large-cap half"), (False, "small-cap half")):
        ts = evaluate(cap_strategy(large), cfg, data=panel, registry=reg, cache=cache)
        urows.append(row_of(ts, {"universe": lab}))
    uni = pd.DataFrame(urows)
    C.save_csv("mom_universes", uni)
    out["universes"] = urows
    for r_ in urows:
        print(f"{r_['universe']:<45} gross {r_['gross_sharpe']:5.2f} net {r_['net_sharpe']:5.2f} 2x {r_['net_sharpe_2x']:5.2f} turn {r_['turnover_x']}", flush=True)
    srows = []
    for s in FRESH_SEEDS:
        cs = dataclasses.replace(cfg, market_seed=s)
        ts = evaluate(momentum_120_5(), cs, registry=reg, cache=cache)
        srows.append({"seed": s, "gross_sharpe": ts.gross["sharpe"], "net_sharpe": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe["2x"],
                      "market_sharpe": ts.market["sharpe"], "max_dd_pct": ts.net["max_dd_pct"]})
        print("seed", s, srows[-1], flush=True)
    seeds = pd.DataFrame(srows)
    C.save_csv("mom_seeds", seeds)
    out["fresh_markets"] = {"seeds": f"{FRESH_SEEDS[0]}-{FRESH_SEEDS[-1]}", "net_sharpe_min": float(seeds.net_sharpe.min()), "net_sharpe_median": float(seeds.net_sharpe.median()),
                            "net_sharpe_max": float(seeds.net_sharpe.max()), "n_positive": int((seeds.net_sharpe > 0).sum()), "n_above_market_0_50": int((seeds.net_sharpe > 0.50).sum()),
                            "n_positive_at_2x": int((seeds.net_sharpe_2x > 0).sum()), "median_net_2x": float(seeds.net_sharpe_2x.median())}

    # ---------- D. crash anatomy on the real GTM ------------------------------------------------------------------------------
    fills = GTMExecution().run(panel, strategy_weights(momentum_120_5(), panel, cfg), cfg)
    gross, net, ex = fills.gross, fills.net, fills.exec_w
    contrib = np.zeros(len(net))
    ev = g.events[g.events.event == "delist_distress"]
    side = {"short": 0, "long": 0, "not_held": 0}
    w0 = strategy_weights(momentum_120_5(), panel, cfg)
    n_events = 0
    delist_days = []
    for day, stock in zip(ev.day.to_numpy(), ev.stock_id.to_numpy()):
        d = int(day)
        slot = np.flatnonzero(g.sid[d] == stock)
        if not len(slot):
            continue
        i = int(slot[0])
        n_events += 1
        contrib[d] += ex[d - 1, i] * np.nan_to_num(g.r_on[d, i]) + ex[d, i] * np.nan_to_num(g.r_id[d, i])
        x = w0[d - 1, i]
        side["short" if x < 0 else "long" if x > 0 else "not_held"] += 1
        delist_days.append(d)
    sum_g, sum_n, sum_c = float(gross[START:].sum()), float(net[START:].sum()), float(contrib[START:].sum())
    in_crash = [d for d in delist_days if CRASH_RANGE[0] <= d < CRASH_RANGE[1]]
    crash_window_contrib = float(contrib[CRASH_RANGE[0]:CRASH_RANGE[1]].sum())
    cw = slice(CRASH_RANGE[0], CRASH_RANGE[1])
    crash_gross_pct = round(100 * float(np.prod(1 + gross[cw]) - 1), 1)
    crash_mkt_pct = round(100 * float(np.prod(1 + g.mkt[cw]) - 1), 1)
    assert crash_gross_pct == 23.5 and crash_mkt_pct == -12.3, (crash_gross_pct, crash_mkt_pct)       # equals I3.6's cliffhanger (ranking_book.json)
    p_zero = restate_delistings(panel, 0.0)
    ts0 = evaluate(momentum_120_5(), cfg, data=p_zero, registry=reg, cache=cache)
    ts30 = evaluate(momentum_120_5(), cfg, data=restate_delistings(panel, -0.30), registry=reg, cache=cache)
    # the same 3 x 3 grid again with the delisting windfall removed: does the skip convention show up once the casualty days are gone?
    nrows = []
    for w in GRID_WINDOWS:
        for s in GRID_SKIPS:
            ts_ = evaluate(momentum(w, s), cfg, data=p_zero, registry=reg, cache=cache)
            nrows.append({"window": w, "skip": s, "gross_sharpe": ts_.gross["sharpe"], "net_sharpe": ts_.net["sharpe"], "net_sharpe_2x": ts_.cost_net_sharpe["2x"], "trial": ts_.run["trial"]})
    C.save_csv("mom_grid_no_windfall", pd.DataFrame(nrows))
    out["grid_no_windfall"] = nrows
    y5 = slice(START + 4 * 252 - START, START + 5 * 252 - START)       # Y05 inside the evaluation window
    attrib = {"distress_delistings": n_events, "book_side_on_delisting_day": side,
              "sum_daily_gross_return_pct": round(100 * sum_g, 1), "sum_daily_net_return_pct": round(100 * sum_n, 1), "sum_from_delisting_days_pct": round(100 * sum_c, 1),
              "share_of_gross_pnl_from_delisting_days_pct": round(100 * sum_c / sum_g, 1), "share_of_net_pnl_from_delisting_days_pct": round(100 * sum_c / sum_n, 1),
              "net_pnl_without_delisting_days_pct": round(100 * (sum_n - sum_c), 1),
              "y05_gross_sum_pct": round(100 * float(gross[START + 1008:START + 1260].sum()), 1), "y05_from_delisting_days_pct": round(100 * float(contrib[START + 1008:START + 1260].sum()), 1),
              "distress_delistings_inside_crash_window": len(in_crash), "crash_window_days": CRASH_RANGE[1] - CRASH_RANGE[0],
              "crash_window_gross_return_pct": crash_gross_pct, "crash_window_market_pct": crash_mkt_pct,
              "crash_window_gross_sum_pct": round(100 * float(gross[cw].sum()), 1), "crash_window_sum_from_delisting_days_pct": round(100 * crash_window_contrib, 1),
              "scenario_delisting_return_0pct": {"net_sharpe": ts0.net["sharpe"], "gross_sharpe": ts0.gross["sharpe"]},
              "scenario_delisting_return_minus30pct": {"net_sharpe": ts30.net["sharpe"], "gross_sharpe": ts30.gross["sharpe"]},
              "scenario_delisting_return_minus50pct_as_simulated": {"net_sharpe": ts_base.net["sharpe"], "gross_sharpe": ts_base.gross["sharpe"]}}
    # check the arithmetic against the registry-free tear sheet
    assert abs(float(net[START:].sum()) - float(ts_base.net_returns.sum())) < 1e-9
    out["delist_attribution"] = attrib
    with open(os.path.join(OUT, "mom_delist_attribution.json"), "w") as f:
        import json
        json.dump(attrib, f, indent=2)
    print("delist attribution:", attrib, flush=True)

    # per-year table
    yr_rows = []
    for y in range(12):
        sl = slice(y * 252, (y + 1) * 252)
        yr_rows.append({"year": f"Y{y + 1:02d}", "book_net_pct": round(100 * (np.prod(1 + net[START:][sl]) - 1), 1), "book_gross_pct": round(100 * (np.prod(1 + gross[START:][sl]) - 1), 1),
                        "market_pct": round(100 * (np.prod(1 + mk[sl]) - 1), 1), "gross_sum_from_delisting_days_pct": round(100 * float(contrib[START:][sl].sum()), 1),
                        "gross_sum_pct": round(100 * float(gross[START:][sl].sum()), 1)})
    C.save_csv("mom_year_pnl", pd.DataFrame(yr_rows))

    # rolling beta of the book on the market, and the net beta of the weights (126-day stock betas known at t)
    s_g, m_s = pd.Series(gross), pd.Series(g.mkt)
    rb = (s_g.rolling(63).cov(m_s) / m_s.rolling(63).var()).to_numpy()
    R = pd.DataFrame(g.r)
    beta_est = (R.rolling(126, min_periods=100).cov(m_s) / m_s.rolling(126, min_periods=100).var().to_numpy()[:, None]).to_numpy()
    nbeta = np.array([np.nansum(w0[t] * np.nan_to_num(beta_est[t])) for t in range(len(w0))])
    days = np.arange(START + 20, len(net), 21)
    C.save_csv("mom_beta_monthly", pd.DataFrame({"day": days, "year": [f"Y{(d - START) // 252 + 1:02d}" for d in days], "book_beta_63d": rb[days], "weights_net_beta": nbeta[days],
                                                  "market_21d_pct": [100 * (np.prod(1 + g.mkt[d - 20:d + 1]) - 1) for d in days]}))
    lo = int(np.nanargmin(nbeta[START:]) + START)
    out["beta"] = {"weights_net_beta_min": round(float(np.nanmin(nbeta[START:])), 2), "day_of_min": lo, "weights_net_beta_at_crash_end": round(float(nbeta[CRASH_RANGE[1]]), 2),
                   "book_beta_63d_min": round(float(np.nanmin(rb[START:])), 2), "book_beta_63d_at_crash_end": round(float(rb[CRASH_RANGE[1]]), 2)}
    print("beta:", out["beta"], flush=True)

    # ---------- E. the simulated snap-back world ------------------------------------------------------------------------------
    worlds = {"base": (panel, g)}
    for spread in (0.0, 0.5, 0.8):
        gs = snapback_world(g, spread=spread)
        worlds[f"snapback_{spread}"] = (panel_from_gtm(gs), gs)
    sb_rows, sb_curves = [], {}
    for name, (pw, gw) in worlds.items():
        if name == "base":
            continue
        ts = evaluate(momentum_120_5(), cfg, data=pw, registry=reg, cache=cache)
        sb_rows.append(row_of(ts, {"world": name, "spread": float(name.split("_")[1])}))
        sb_curves[name] = ts.net_returns
        print(name, ts.headline(), flush=True)
    sb = pd.DataFrame(sb_rows)
    C.save_csv("mom_snapback_blocks", sb)
    # the rebound window: days 1381..1440 (evaluation index 1129..1188)
    w_a = 1381 - START

    def cumpct(x, a, b):
        return round(100 * float(np.prod(1 + x[a:b]) - 1), 1)

    reb = {"window": "days 1381-1440 (60 days)", "market_in_window_pct_base": cumpct(mk, w_a, w_a + 60)}
    for name, x in sb_curves.items():
        reb[f"book_{name}_pct"] = cumpct(x, w_a, w_a + 60)
    reb["book_base_pct"] = cumpct(net[START:], w_a, w_a + 60)
    reb["market_in_window_pct_snapback"] = cumpct(worlds["snapback_0.5"][1].mkt[START:], w_a, w_a + 60)
    out["snapback_rebound"] = reb
    primary_world, primary_g = worlds["snapback_0.5"]
    curves = C.monthly_growth({"book_base_world": net[START:], "book_snapback_world": sb_curves["snapback_0.5"], "market_base_world": mk,
                               "market_snapback_world": primary_g.mkt[START:]})
    C.save_csv("mom_snapback_monthly", curves, index=True)

    # worst 21-day blocks, base world and snap-back world, with the market in the same block and the panic label
    st = panic_state(g.mkt)
    wrows = []
    for name, x, m in (("base", net[START:], mk), ("snapback_0.5", sb_curves["snapback_0.5"], primary_g.mkt[START:])):
        nb = len(x) // 21
        blk = np.array([np.prod(1 + x[i * 21:(i + 1) * 21]) - 1 for i in range(nb)])
        mblk = np.array([np.prod(1 + m[i * 21:(i + 1) * 21]) - 1 for i in range(nb)])
        for rank, i in enumerate(np.argsort(blk)[:5], 1):
            wrows.append({"world": name, "rank": rank, "block_start_day": int(i * 21 + START), "year": f"Y{(i * 21) // 252 + 1:02d}", "book_pct": round(100 * blk[i], 1),
                          "market_pct": round(100 * mblk[i], 1), "panic_label_on_at_block_start": bool(st[i * 21 + START - 1])})
    C.save_csv("mom_worst_months", pd.DataFrame(wrows))
    out["worst_blocks"] = wrows

    # ---------- F. the dynamic overlay -----------------------------------------------------------------------------------------
    orows = []
    for wname in ("base", "snapback_0.5"):
        pw, gw = worlds[wname]
        base_ts = ts_base if wname == "base" else evaluate(momentum_120_5(), cfg, data=pw, cache=cache)
        orows.append({"world": wname, "q": np.nan, "exposure": 1.0, "label": "no overlay (the book as shipped)", "net_sharpe": base_ts.net["sharpe"], "gross_sharpe": base_ts.gross["sharpe"],
                      "max_dd_pct": base_ts.net["max_dd_pct"], "net_sharpe_2x": base_ts.cost_net_sharpe["2x"], "turnover_x": base_ts.turnover_x,
                      "rebound_window_pct": cumpct(base_ts.net_returns, w_a, w_a + 60), "trial": base_ts.run["trial"]})
        for q in OVERLAY_QS:
            for e in OVERLAY_EXPOSURES:
                ts = evaluate(panic_strategy(e, q), cfg, data=pw, registry=reg, cache=cache)
                orows.append({"world": wname, "q": q, "exposure": e, "label": f"panic q={q:.2f}, exposure {e:.2f}", "net_sharpe": ts.net["sharpe"], "gross_sharpe": ts.gross["sharpe"],
                              "max_dd_pct": ts.net["max_dd_pct"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x,
                              "rebound_window_pct": cumpct(ts.net_returns, w_a, w_a + 60), "trial": ts.run["trial"]})
        ts = evaluate(voltarget_strategy(), cfg, data=pw, registry=reg, cache=cache)
        orows.append({"world": wname, "q": np.nan, "exposure": np.nan, "label": "book-level vol target 9% (63-day)", "net_sharpe": ts.net["sharpe"], "gross_sharpe": ts.gross["sharpe"],
                      "max_dd_pct": ts.net["max_dd_pct"], "net_sharpe_2x": ts.cost_net_sharpe["2x"], "turnover_x": ts.turnover_x,
                      "rebound_window_pct": cumpct(ts.net_returns, w_a, w_a + 60), "trial": ts.run["trial"]})
        print(wname, "overlay rows done", flush=True)
    ov = pd.DataFrame(orows)
    C.save_csv("mom_overlay_grid", ov)

    # nulls for the PRIMARY overlay (returns-scaling approximation; see the docstring): flat exposure with the same average exposure, and shifted labels
    nulls = {}
    for wname in ("base", "snapback_0.5"):
        pw, gw = worlds[wname]
        x = (net[START:] if wname == "base" else sb_curves["snapback_0.5"])
        stt = panic_state(gw.mkt)[START:]
        sc = np.where(stt, PRIMARY_EXPOSURE, 1.0)
        # the label decided at the close of t sets the exposure from the next trading day: shift by one
        sc_eff = np.concatenate([[1.0], sc[:-1]])
        obs = qk.tear_sheet(x * sc_eff, start=0)
        avg = float(sc_eff.mean())
        flat = qk.tear_sheet(x * avg, start=0)
        rng = np.random.default_rng(2026)
        shifts = rng.integers(252, len(sc_eff) - 252, size=2000)
        sh_sharpe, sh_dd = [], []
        for k in shifts:
            y = x * np.roll(sc_eff, int(k))
            sh_sharpe.append(qk.sharpe(y))
            sh_dd.append(qk.max_drawdown(y))
        sh_sharpe, sh_dd = np.array(sh_sharpe), np.array(sh_dd)
        nulls[wname] = {"panic_share_of_days_pct": round(100 * float((sc_eff < 1).mean()), 1), "average_exposure": round(avg, 3),
                        "panic_days_share_of_book_net_profit_pct": round(100 * float(x[sc_eff < 1].sum() / x.sum()), 1),
                        "panic_label_on_share_of_crash_window_pct": round(100 * float(stt[C.CRASH_START - START:C.CRASH_END - START].mean()), 1),
                        "book_unscaled": qk.tear_sheet(x, start=0), "overlay_observed": obs, "flat_exposure_null": flat,
                        "shifted_label_null_net_sharpe_p5_p50_p95": [round(float(np.percentile(sh_sharpe, p)), 2) for p in (5, 50, 95)],
                        "shifted_label_null_max_dd_p5_p50_p95": [round(100 * float(np.percentile(sh_dd, p)), 1) for p in (5, 50, 95)],
                        "share_of_shifted_labels_with_sharpe_at_least_observed_pct": round(100 * float((sh_sharpe >= obs["sharpe"]).mean()), 1),
                        "share_of_shifted_labels_with_max_dd_at_least_as_good_pct": round(100 * float((sh_dd >= obs["max_dd_pct"] / 100).mean()), 1)}
        print(wname, nulls[wname], flush=True)
    with open(os.path.join(OUT, "mom_overlay_nulls.json"), "w") as f:
        import json
        json.dump(nulls, f, indent=2, default=float)
    out["overlay_nulls"] = nulls
    out["overlay_primary"] = {"q": PRIMARY_Q, "exposure": PRIMARY_EXPOSURE, "pre_registered": True}

    # audits: the whole pipeline passes the truncation test
    aud = {}
    for st_ in (momentum_120_5(), panic_strategy(PRIMARY_EXPOSURE, PRIMARY_Q), voltarget_strategy(), leaky_strategy(LeakyMomentumRankAxis())):
        aud[st_.name] = truncation_gap(st_, panel, cfg, days=(300, 1500, 2800))
    out["pipeline_truncation_gap"] = aud
    print("truncation gaps:", aud, flush=True)

    # ---------- G. crowd stress [MATH] ----------------------------------------------------------------------------------------
    book_vol_daily = float(np.std(net[START:], ddof=1))
    shock_long, shock_short = -0.010, +0.010                       # illustrative input: the crowd's forced sale moves winners -1%, losers +1% in one day
    loss = 1.0 * (-shock_long) + 1.0 * shock_short                 # per 1.0 gross long and 1.0 gross short
    out["crowd_stress"] = {"input_winners_move": shock_long, "input_losers_move": shock_short, "book_long_gross": 1.0, "book_short_gross": 1.0,
                           "one_day_loss_pct_of_capital": round(100 * loss, 2), "book_daily_vol_pct": round(100 * book_vol_daily, 2),
                           "loss_in_daily_sigmas": round(loss / book_vol_daily, 1), "label": "[MATH] illustrative input, not calibrated and not a backtest"}
    with open(os.path.join(OUT, "mom_crowd_stress.json"), "w") as f:
        import json
        json.dump(out["crowd_stress"], f, indent=2)

    # ---------- registry ---------------------------------------------------------------------------------------------------------
    ok, msg = reg.verify()
    out["trial_counter"] = {"registry_rows": reg.n, "verify": msg, "anchor": list(reg.anchor()), "distinct_configs": reg.n_distinct_configs()}
    out["grid_headline"] = grid[["window", "skip", "gross_sharpe", "net_sharpe", "net_sharpe_2x", "turnover_x"]].to_dict("records")
    C.save_json("mom_summary", out)
    pd.set_option("display.width", 250)
    print(grid.to_string(index=False))
    print(ov.to_string(index=False))
    print("registry:", out["trial_counter"], f"| {time.time() - t_start:.0f}s")


CRASH_RANGE = (C.CRASH_START, C.CRASH_END)

if __name__ == "__main__":
    main()
