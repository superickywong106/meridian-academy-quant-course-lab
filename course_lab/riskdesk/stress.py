"""The stress engine (lesson A2.3): historical replays and hypothetical shocks, in ONE mechanism.

A scenario is a set of FACTOR SHOCKS plus a LIQUIDITY and FUNDING leg:
    P&L        = sum_i w_i x (M x beta_i + S[sector_i] + F x z_i)        M market, S sector, F momentum-factor return per unit of score z
    liquidity  = spread multiple, volume multiple, vol multiple   (what it costs to get out when everyone is getting out)
    funding    = margin multiple                                  (what the broker asks for when volatility jumps)
A HISTORICAL scenario measures (M, S, F) from a window of the Ground-Truth Market with a cross-sectional regression and applies them to
TODAY'S book; a HYPOTHETICAL scenario writes them down. A CROWD-UNWIND scenario has no factor shock at all: other holders of the same
trade sell a fraction of their gross and the square-root law (I7.3) prices what that does to the names you hold.

Honest limits: first-order (delta) P&L only; idiosyncratic risk is set to zero in the shock; betas, sectors and score z-scores are estimated
at the window start; the real-world events in the library are TEMPLATES, never replays (the GTM has no real prices).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _paths  # noqa: F401
from .liquidity import VALID_HI, exit_cost, impact_bps
from .world import World

N_SECTORS = 10
MARGIN_RATE = 0.40            # ILLUSTRATIVE: equity / gross of 0.4 = the desk's max_gross 2.5 (desk.SimConfig default)


def trailing_beta(g, t: int, window: int = 252, min_obs: int = 126) -> np.ndarray:
    y, x = g.r[t - window:t], g.mkt[t - window:t][:, None]
    ok = np.isfinite(y)
    n = ok.sum(0)
    yz = np.where(ok, y, 0.0)
    xm = (x * ok).sum(0) / np.maximum(n, 1)
    ym = yz.sum(0) / np.maximum(n, 1)
    cov = ((x - xm) * (yz - ym) * ok).sum(0) / np.maximum(n - 1, 1)
    var = (((x - xm) ** 2) * ok).sum(0) / np.maximum(n - 1, 1)
    with np.errstate(all="ignore"):
        b = cov / var
    return np.where((n >= min_obs) & np.isfinite(b), b, 1.0)


@dataclass
class Exposures:
    t: int
    w: np.ndarray               # signed weights, fractions of NAV
    beta: np.ndarray
    sector: np.ndarray
    z: np.ndarray               # momentum score, cross-sectional z
    adv_usd: np.ndarray
    sigma: np.ndarray
    hs_bps: np.ndarray

    @property
    def gross(self) -> float:
        return float(np.abs(self.w).sum())


def build_exposures(world: World, t: int, w_row: np.ndarray) -> Exposures:
    g = world.g
    sc = np.where(world.universe[t], world.scores[t], np.nan)
    mu, sd = np.nanmean(sc), np.nanstd(sc)
    z = np.nan_to_num((sc - mu) / sd) if sd > 0 else np.zeros_like(sc)
    return Exposures(t, np.nan_to_num(w_row), trailing_beta(g, t), np.where(g.sid[t] >= 0, g.sector[t], 0), z,
                     world.adv_usd[t], world.sigma[t], np.nan_to_num(g.half_spread_bps[t], nan=10.0))


@dataclass
class Scenario:
    name: str
    kind: str                                   # replay | hypothetical | crowd
    source: str = ""                            # where the idea comes from (a FACT id or "course")
    window: tuple | None = None                 # replay: (start_index, end_index_exclusive) in full-sample days
    M: float = 0.0
    S: dict = field(default_factory=dict)
    F: float = 0.0
    spread_mult: float = 1.0
    adv_mult: float = 1.0
    margin_mult: float = 1.0
    crowd_usd: float = 0.0
    crowd_sells: float = 0.0
    note: str = ""


def measure_window(world: World, a: int, b: int, ex_ref: Exposures | None = None) -> dict:
    """Factor shocks (M, S[10], F) of the window [a, b) from a cross-sectional regression of compounded stock returns on beta, sector
    dummies and the momentum z-score, using only stocks that exist throughout the window. beta and z are as of day a-1."""
    g = world.g
    sid = g.sid[a:b]
    same = (sid == sid[0]).all(axis=0) & (sid[0] >= 0) & np.isfinite(g.r[a:b]).all(axis=0)
    R = np.prod(1 + np.nan_to_num(g.r[a:b]), axis=0) - 1
    beta = trailing_beta(g, a - 1)
    sc = np.where(world.universe[a - 1], world.scores[a - 1], np.nan)
    ok = same & np.isfinite(sc)
    mu, sd = np.nanmean(sc[ok]), np.nanstd(sc[ok])
    z = np.where(ok, (sc - mu) / sd, 0.0)
    sec = g.sector[a - 1]
    X = np.column_stack([beta[ok], z[ok]] + [(sec[ok] == s).astype(float) for s in range(N_SECTORS)])
    coef, *_ = np.linalg.lstsq(X, R[ok], rcond=None)
    res = R[ok] - X @ coef
    r2 = 1 - res.var() / R[ok].var()
    return {"M": float(coef[0]), "F": float(coef[1]), "S": {s: float(coef[2 + s]) for s in range(N_SECTORS)}, "n": int(ok.sum()), "r2": float(r2),
            "market_window_return": float(np.prod(1 + g.mkt[a:b]) - 1)}


def factor_pnl(ex: Exposures, M: float, S: dict, F: float) -> dict:
    """First-order P&L (fraction of NAV) and where it comes from."""
    sec_shock = np.array([S.get(int(s), 0.0) for s in ex.sector])
    parts = {"market": float((ex.w * ex.beta).sum() * M), "sector": float((ex.w * sec_shock).sum()),
             "momentum_factor": float((ex.w * ex.z).sum() * F)}
    parts["total"] = sum(parts.values())
    return parts


def crowd_pnl(ex: Exposures, nav_usd: float, crowd_usd: float, sells: float, y: float = 0.5) -> dict:
    """Other holders of the same trade sell `sells` of their gross, spread over names like OUR book (the same decile portfolio).
    Names we are long fall, names we are short rise: we lose |w_i| x impact_i on each. Impact = Y x sigma x sqrt(trade / ADV)."""
    gross_w = np.abs(ex.w)
    trade_usd = sells * crowd_usd * gross_w / max(gross_w.sum(), 1e-12)
    q = np.where(ex.adv_usd > 0, trade_usd / ex.adv_usd, 0.0)
    imp = y * ex.sigma * np.sqrt(q)
    loss = float((gross_w * imp).sum())
    live = gross_w > 0
    return {"pnl": -loss, "median_participation": float(np.median(q[live])) if live.any() else 0.0,
            "max_participation": float(q.max()), "share_gross_beyond_10pct_adv": float(gross_w[q > VALID_HI].sum() / max(gross_w.sum(), 1e-12)),
            "mean_move_bps": float((gross_w * imp).sum() / max(gross_w.sum(), 1e-12) * 1e4)}


class StressEngine:
    def __init__(self, world: World, nav_usd: float, stress_limit: float = 0.20, exit_days: float = 5.0, y: float = 0.5):
        self.w, self.nav, self.limit, self.exit_days, self.y = world, nav_usd, stress_limit, exit_days, y

    def run(self, ex: Exposures, sc: Scenario) -> dict:
        info = {}
        if sc.kind == "replay":
            m = measure_window(self.w, sc.window[0], sc.window[1])
            M, S, F = m["M"], m["S"], m["F"]
            info = {"window_market_return": m["market_window_return"], "fit_r2": m["r2"], "M": M, "F": F}
            parts = factor_pnl(ex, M, S, F)
        elif sc.kind == "hypothetical":
            parts = factor_pnl(ex, sc.M, sc.S, sc.F)
        elif sc.kind == "crowd":
            c = crowd_pnl(ex, self.nav, sc.crowd_usd, sc.crowd_sells, self.y)
            parts = {"market": 0.0, "sector": 0.0, "momentum_factor": 0.0, "crowd_impact": c["pnl"], "total": c["pnl"]}
            info = {k: v for k, v in c.items() if k != "pnl"}
        else:
            raise ValueError(sc.kind)
        pos_usd = ex.w * self.nav
        ec = exit_cost(pos_usd, ex.adv_usd, ex.sigma, ex.hs_bps, self.exit_days, self.y, sc.spread_mult, sc.adv_mult)
        exit_pct = ec["cost_usd"] / self.nav
        equity_after = 1.0 + parts["total"]
        gross_after = ex.gross * (1 + parts["total"] * 0)          # first-order: share counts do not change, only prices
        used = MARGIN_RATE * sc.margin_mult * gross_after / max(equity_after, 1e-9)
        gross_ok = max(equity_after, 0.0) / (MARGIN_RATE * sc.margin_mult)
        forced = max(gross_after - gross_ok, 0.0)
        total = parts["total"] - exit_pct
        return {"scenario": sc.name, "kind": sc.kind, "source": sc.source, "pnl_pct": parts["total"] * 100, "parts_pct": {k: v * 100 for k, v in parts.items() if k != "total"},
                "exit_cost_pct_nav": exit_pct * 100, "all_in_pct": total * 100, "margin_used": used, "forced_sale_x_nav": forced,
                "max_days_to_exit": ec["max_days_needed"], "within_stress_limit": bool(-total <= self.limit), "info": info}

    def action(self, res: dict) -> str:
        """A stress number is only useful if it names an action. Scale to the stress limit; flag forced selling."""
        loss = -res["all_in_pct"] / 100
        if loss <= self.limit and res["forced_sale_x_nav"] <= 0:
            return "inside the limit: no action"
        parts = []
        if loss > self.limit:
            parts.append(f"cut gross by {1 - self.limit / loss:.0%} to bring this scenario inside the {self.limit:.0%} stress limit")
        if res["forced_sale_x_nav"] > 0:
            parts.append(f"margin would force {res['forced_sale_x_nav']:.2f}x NAV of selling: pre-agree who sells what, first")
        return "; ".join(parts)
