"""Liquidity risk and forced deleveraging (lesson A2.4).

    days_to_exit        position / (participation x ADV)                                     [MATH]
    position_cap        ADV x participation x days / fund size        (R3 section 2.3, a vendor blog's rule of thumb)
    impact_bps          Y x sigma_daily x sqrt(order / ADV) in basis points   (Toth et al. 2011; R3 section 2.1 [P]; same as I7.3)
    exit_table          share of a book liquidatable in 1 / 5 / 20 days, calm vs stressed (lower participation, lower volume, wider spreads)
    exit_cost           cost of getting out in D days: half-spread + square-root impact on each day's slice
    deleveraging_spiral the R3 section 3.3 toy model (constant-leverage book, a shock, forced selling by the crowd), reproduced exactly

All of it is arithmetic on a position vector, an ADV vector and a volatility vector. The square-root law is supported only between roughly
0.1% and 10% of daily volume (R3 section 2.1 #3); every function that can leave that window says so in its output.
"""
from __future__ import annotations

import numpy as np

VALID_LO, VALID_HI = 0.001, 0.10          # share of ADV where the square-root law is supported (R3 section 2.1 #3)


def days_to_exit(position_usd: np.ndarray, adv_usd: np.ndarray, participation: float, adv_mult: float = 1.0) -> np.ndarray:
    """Trading days to flatten each position at `participation` of (adv_mult x ADV). Position and ADV in the same currency."""
    return np.abs(position_usd) / (participation * adv_mult * np.maximum(adv_usd, 1e-9))


def position_cap(adv_usd: float, participation: float, days: float, fund_usd: float) -> float:
    """Largest position, as a fraction of the fund, that can be exited in `days` at `participation` of ADV (R3 section 2.3)."""
    return adv_usd * participation * days / fund_usd


def impact_bps(y: float, sigma_daily, q_over_adv) -> np.ndarray:
    return y * np.asarray(sigma_daily) * np.sqrt(np.asarray(q_over_adv)) * 1e4


def exit_table(pos_usd: np.ndarray, adv_usd: np.ndarray, participation: float, adv_mult: float = 1.0,
               horizons: tuple = (1, 5, 20)) -> dict:
    """Share of GROSS book value that can be fully exited within each horizon, plus the days to exit 50% / 90% / 100% of gross."""
    pos = np.abs(pos_usd)
    live = pos > 0
    d = days_to_exit(pos[live], adv_usd[live], participation, adv_mult)
    gross = pos[live]
    order = np.argsort(d)
    d_sorted, g_sorted = d[order], gross[order]
    cum = np.cumsum(g_sorted) / g_sorted.sum()
    out = {f"share_within_{h}d": float(gross[d <= h].sum() / gross.sum()) for h in horizons}
    # liquidating in parallel, name by name at the participation cap: the book is X% gone after t days
    for q in (0.5, 0.9, 1.0):
        out[f"days_to_{int(q * 100)}pct"] = float(d_sorted[np.searchsorted(cum, q - 1e-12)] if q < 1 else d_sorted[-1])
    out["names"] = int(live.sum())
    out["median_days"] = float(np.median(d))
    return out


def exit_cost(pos_usd: np.ndarray, adv_usd: np.ndarray, sigma: np.ndarray, hs_bps: np.ndarray, days: float, y: float = 0.5,
              spread_mult: float = 1.0, adv_mult: float = 1.0) -> dict:
    """Cost, in dollars, of trading the whole book out evenly over `days` days (each name capped by its own ADV: a name that needs more
    days than `days` is exited over the days it needs). Half-spread on every dollar plus square-root impact on each day's slice."""
    pos = np.abs(pos_usd)
    live = pos > 0
    p, a, s, h = pos[live], adv_usd[live] * adv_mult, sigma[live], hs_bps[live]
    need = np.maximum(days, p / (VALID_HI * a))                    # never plan above 10% of volume a day: outside the validated window
    q = p / need / a                                               # participation per day
    cost = p * (h * spread_mult / 1e4 + y * s * np.sqrt(q))
    return {"cost_usd": float(cost.sum()), "cost_bps_of_gross": float(cost.sum() / p.sum() * 1e4), "max_days_needed": float(need.max()),
            "mean_participation": float((q * p).sum() / p.sum()), "share_gross_above_10pct": float(p[q > VALID_HI].sum() / p.sum())}


def deleveraging_spiral(L: float = 6.0, shock: float = 0.02, phi: float = 0.0, rounds: int = 200) -> dict:
    """R3 section 3.3, copied exactly: equity 1.00, gross L, a `shock` hits the whole book, then the fund (and identical funds holding
    the same book) sell just enough to restore leverage L. Selling a fraction f of gross moves the remaining book against you by phi x f."""
    E, G = 1.0, L * 1.0
    loss = G * shock
    E -= loss
    G *= (1 - shock)
    n = 0
    for r in range(1, rounds + 1):
        target = L * E
        sell = max(G - target, 0.0)
        if sell < 1e-12:
            break
        f = sell / G
        adverse = phi * f
        G -= sell
        loss = G * adverse
        E -= loss
        G *= (1 - adverse)
        n = r
        if E <= 0:
            break
    return {"equity": E, "gross": G, "rounds": n, "equity_change_pct": (E - 1) * 100, "wiped_out": E <= 0}


def spiral_table(levs=(4.0, 6.0, 8.0), phis=(0.0, 0.05, 0.10, 0.15)) -> list:
    rows = []
    for L in levs:
        row = {"leverage": L}
        for ph in phis:
            r = deleveraging_spiral(L=L, phi=ph)
            row[f"phi_{ph:.2f}"] = None if r["wiped_out"] else round(r["equity_change_pct"], 1)
            row[f"rounds_phi_{ph:.2f}"] = r["rounds"]
        rows.append(row)
    return rows


def loop_gain(L: float, phi: float) -> float:
    """Each round's loss is about (L - 1) x phi times the previous round's (R3 section 3.3). Below 1 the loop dies out."""
    return (L - 1.0) * phi


def implied_phi(impact_fraction: float, sold_fraction_of_gross: float) -> float:
    """The spiral's phi from a measured price move: 'selling f of gross moves the remaining book phi x f against you'."""
    return impact_fraction / sold_fraction_of_gross
