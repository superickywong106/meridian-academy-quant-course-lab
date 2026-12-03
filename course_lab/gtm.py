"""Ground-Truth Market (GTM) — a synthetic equity market where we KNOW the answer.

Every number in the course scripts tagged [SIM] is produced by this module or by the
experiment files that import it. Deterministic (seeded), numpy + pandas only.

Why synthetic?  In real data nobody knows the true edge, so nobody can prove which
backtest is lying. Here we plant exactly two real effects and nothing else:
  1. slow momentum   (k_mom)  — small, persistent, cheap to trade   -> survives costs
  2. short reversal  (k_rev)  — larger, fast, expensive to trade    -> dies after costs
Any other "edge" a backtest finds is, by construction, an artifact.

Timing convention (the T+1 rule, used everywhere in the course):
  day t has open O[t] and close C[t]
  r_on[t] = O[t]/C[t-1] - 1      overnight   (close t-1 -> open t)
  r_id[t] = C[t]/O[t]   - 1      intraday    (open t    -> close t)
  r[t]    = C[t]/C[t-1] - 1      close-to-close
  A signal computed from data up to close t can first trade at open t+1.

Storage is "slot space": n_slots columns; when a stock delists, a new stock IPOs into the
same slot. `sid[t, i]` says which stock occupies slot i on day t; `age[t, i]` is days since
its IPO (0 on IPO day, which has no return).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import numpy as np
import pandas as pd


@dataclass
class GTMConfig:
    seed: int = 3                          # representative path: realized mkt Sharpe = 40-seed mean (see README)
    n_slots: int = 500
    years: int = 13
    days_per_year: int = 252
    n_sectors: int = 10
    mkt_drift_daily: float = 0.0004       # ~10%/yr before the crash
    mkt_vol_daily: float = 0.010          # ~16%/yr
    sector_vol_daily: float = 0.006
    idio_vol_median: float = 0.018        # ~29%/yr
    t_df: float = 4.0                     # fat tails
    vol_phi: float = 0.985                # volatility clustering
    vol_shock: float = 0.06
    crash_start_year: float = 5.3         # one synthetic crash, for drawdown lessons
    crash_days: int = 45
    crash_drift_daily: float = -0.0045
    crash_vol_mult: float = 2.2
    k_mom: float = 0.0020                 # planted slow momentum (idio-sigma units / day); calibrated to a realistic net Sharpe
    mom_lookback: int = 120
    mom_skip: int = 5
    k_rev: float = 0.010                  # planted short-term reversal
    rev_lookback: int = 5
    overnight_share: float = 0.4          # share of variance and of alpha earned overnight
    ma_hazard_annual: float = 0.02        # takeover hazard
    ma_premium: float = 0.30              # final-day return when acquired
    distress_drawdown: float = 0.85       # delist when price < 15% of life-time peak
    distress_return: float = -0.50        # final-day (delisting) return
    split_trigger: float = 150.0          # 2-for-1 split when unadjusted price > this
    median_cap_bn: float = 2.0
    cap_dispersion: float = 1.2           # lognormal sigma of market cap
    daily_turnover: float = 0.004         # ADV as a share of market cap

    @property
    def n_days(self) -> int:
        return self.years * self.days_per_year


@dataclass
class GTM:
    cfg: GTMConfig
    dates: pd.DatetimeIndex
    r: np.ndarray          # close-to-close simple return (nan when not trading)
    r_on: np.ndarray       # overnight simple return
    r_id: np.ndarray       # intraday simple return
    close: np.ndarray      # unadjusted close
    sid: np.ndarray        # stock id per slot/day (-1 = empty)
    age: np.ndarray        # days since IPO
    sector: np.ndarray     # sector per slot/day
    cap_bn: np.ndarray     # market cap, $bn
    half_spread_bps: np.ndarray
    adv_musd: np.ndarray   # average daily dollar volume, $m
    mkt: np.ndarray        # market factor return (close-to-close)
    true_mom: np.ndarray   # standardized planted momentum signal known at close t (for t+1)
    true_rev: np.ndarray   # standardized planted reversal signal known at close t (for t+1)
    events: pd.DataFrame   # ipo / delist / split ledger

    # ---------- convenience views ----------
    def alive(self) -> np.ndarray:
        return self.sid >= 0

    def tradable(self, min_age: int = 1) -> np.ndarray:
        return (self.sid >= 0) & (self.age >= min_age)

    def survivors_mask(self) -> np.ndarray:
        """True where the slot holds a stock that is still listed on the LAST day (survivorship bias)."""
        last = set(self.sid[-1][self.sid[-1] >= 0].tolist())
        return np.isin(self.sid, list(last))

    def adjusted_index(self) -> np.ndarray:
        """Total-return index per slot segment (restarts at 1.0 on each IPO day)."""
        c = np.cumsum(np.log1p(np.nan_to_num(self.r)), axis=0)
        base = pd.DataFrame(np.where(self.age == 0, c, np.nan)).ffill().to_numpy()
        return np.exp(c - base)

    def back_adjusted_close(self) -> np.ndarray:
        """Vendor-style split-adjusted close as seen from the LAST day of the sample.

        Each past price is divided by every split that happened AFTER it — information
        nobody had at the time. This is the 'adjusted-price look-ahead' trap (lesson E5.4).
        """
        T, N = self.close.shape
        factor = np.ones((T, N))
        splits = self.events[self.events.event == "split_2for1"]
        if len(splits):
            # map stock_id -> slot via the day of the split
            for day, stock in zip(splits.day.to_numpy(), splits.stock_id.to_numpy()):
                day = int(day)
                if day >= T:
                    continue  # split would happen after the sample ends
                slot = np.where(self.sid[day] == stock)[0]
                if len(slot) == 0:
                    continue
                i = slot[0]
                rows = (self.sid[:day, i] == stock)
                factor[:day, i][rows] *= 2.0
        return self.close / factor


def _student_t(rng: np.random.Generator, df: float, size) -> np.ndarray:
    return rng.standard_t(df, size=size) / math.sqrt(df / (df - 2.0))


def _xs_z(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score over valid entries; 0 elsewhere."""
    out = np.zeros_like(x)
    if valid.sum() < 10:
        return out
    v = x[valid]
    sd = v.std()
    if sd <= 0:
        return out
    out[valid] = (v - v.mean()) / sd
    return out


def generate(cfg: GTMConfig | None = None) -> GTM:
    cfg = cfg or GTMConfig()
    rng = np.random.default_rng(cfg.seed)
    T, N, S = cfg.n_days, cfg.n_slots, cfg.n_sectors
    dates = pd.bdate_range("2012-01-02", periods=T)  # synthetic calendar, labels only

    # --- market volatility regime (log-vol AR(1), normalized so E[vm^2] ~ 1) ---
    h = np.zeros(T)
    for t in range(1, T):
        h[t] = cfg.vol_phi * h[t - 1] + cfg.vol_shock * rng.standard_normal()
    var_h = cfg.vol_shock**2 / (1 - cfg.vol_phi**2)
    vm = np.exp(h - var_h)
    crash0 = int(cfg.crash_start_year * cfg.days_per_year)
    crash = np.zeros(T, dtype=bool)
    crash[crash0 : crash0 + cfg.crash_days] = True
    vm = np.where(crash, vm * cfg.crash_vol_mult, vm)
    drift = np.where(crash, cfg.crash_drift_daily, cfg.mkt_drift_daily)

    a = cfg.overnight_share
    # market & sector factors split into overnight/intraday (log returns).
    # Every noise term gets a -0.5*variance correction so its expected SIMPLE return is zero:
    # otherwise equal-weighting volatile stocks earns a fake "convexity premium" (an artifact
    # we caught in our own first draft — exactly the kind of hidden bias the course warns about).
    mv = (cfg.mkt_vol_daily * vm) ** 2
    m_on = a * (drift - 0.5 * mv) + math.sqrt(a) * cfg.mkt_vol_daily * vm * _student_t(rng, cfg.t_df, T)
    m_id = (1 - a) * (drift - 0.5 * mv) + math.sqrt(1 - a) * cfg.mkt_vol_daily * vm * _student_t(rng, cfg.t_df, T)
    sv = (cfg.sector_vol_daily * vm**0.75) ** 2
    s_on = -0.5 * a * sv[:, None] + math.sqrt(a) * cfg.sector_vol_daily * (vm**0.75)[:, None] * _student_t(rng, cfg.t_df, (T, S))
    s_id = -0.5 * (1 - a) * sv[:, None] + math.sqrt(1 - a) * cfg.sector_vol_daily * (vm**0.75)[:, None] * _student_t(rng, cfg.t_df, (T, S))

    # --- per-slot state ---
    sid = np.full((T, N), -1, dtype=np.int64)
    age = np.zeros((T, N), dtype=np.int64)
    sector = np.zeros((T, N), dtype=np.int64)
    r = np.full((T, N), np.nan)
    r_on = np.full((T, N), np.nan)
    r_id = np.full((T, N), np.nan)
    close = np.full((T, N), np.nan)
    cap_bn = np.full((T, N), np.nan)
    true_mom = np.zeros((T, N))
    true_rev = np.zeros((T, N))

    cur_id = np.arange(N)
    next_id = N
    cur_sector = rng.integers(0, S, N)
    cur_beta = np.clip(rng.normal(1.0, 0.3, N), 0.3, 2.0)
    cur_sigma = np.clip(cfg.idio_vol_median * np.exp(rng.normal(0, 0.35, N)), 0.008, 0.045)
    cur_price = rng.uniform(10, 60, N)
    cur_peak = cur_price.copy()
    cur_shares = cfg.median_cap_bn * np.exp(rng.normal(0, cfg.cap_dispersion, N)) / cur_price  # bn shares
    cur_age = np.zeros(N, dtype=np.int64)
    zbuf = np.zeros((cfg.mom_lookback + cfg.mom_skip + 1, N))  # history of idio z-returns
    pending_ipo = np.zeros(N, dtype=bool)

    ev = []
    for i in range(N):
        ev.append((0, int(cur_id[i]), "ipo", float(cur_price[i])))

    L = zbuf.shape[0]
    for t in range(T):
        # IPOs scheduled from yesterday's delistings
        for i in np.where(pending_ipo)[0]:
            cur_id[i] = next_id
            next_id += 1
            cur_sector[i] = rng.integers(0, S)
            cur_beta[i] = np.clip(rng.normal(1.0, 0.3), 0.3, 2.0)
            cur_sigma[i] = np.clip(cfg.idio_vol_median * math.exp(rng.normal(0, 0.35)), 0.008, 0.045)
            cur_price[i] = rng.uniform(10, 60)
            cur_peak[i] = cur_price[i]
            cur_shares[i] = cfg.median_cap_bn * math.exp(rng.normal(0, cfg.cap_dispersion)) / cur_price[i]
            cur_age[i] = 0
            zbuf[:, i] = 0.0
            ev.append((t, int(cur_id[i]), "ipo", float(cur_price[i])))
        pending_ipo[:] = False

        # planted signals from history strictly before today (known at close t-1)
        hist_ok_mom = cur_age >= (cfg.mom_lookback + cfg.mom_skip)
        hist_ok_rev = cur_age >= cfg.rev_lookback
        # zbuf row (t-1) % L is the most recent day
        idx_recent = [((t - 1 - k) % L) for k in range(cfg.rev_lookback)]
        idx_mom = [((t - 1 - k) % L) for k in range(cfg.mom_skip, cfg.mom_skip + cfg.mom_lookback)]
        rev_raw = zbuf[idx_recent].sum(axis=0)
        mom_raw = zbuf[idx_mom].sum(axis=0)
        S_mom = _xs_z(mom_raw, hist_ok_mom)
        S_rev = _xs_z(rev_raw, hist_ok_rev)
        if t > 0:
            true_mom[t - 1] = S_mom   # stored as "known at close t-1"
            true_rev[t - 1] = S_rev
        alpha_z = cfg.k_mom * S_mom - cfg.k_rev * S_rev  # expected idio return in sigma units

        trading = cur_age >= 1
        # idiosyncratic log returns
        e_on = _student_t(rng, cfg.t_df, N)
        e_id = _student_t(rng, cfg.t_df, N)
        iv = cur_sigma**2 * vm[t]
        i_on = cur_sigma * (a * alpha_z + math.sqrt(a) * math.sqrt(vm[t]) * e_on) - 0.5 * a * iv
        i_id = cur_sigma * ((1 - a) * alpha_z + math.sqrt(1 - a) * math.sqrt(vm[t]) * e_id) - 0.5 * (1 - a) * iv
        lr_on = cur_beta * m_on[t] + s_on[t, cur_sector] + i_on
        lr_id = cur_beta * m_id[t] + s_id[t, cur_sector] + i_id

        # corporate events decided on today's close
        new_price = cur_price * np.exp(lr_on + lr_id)
        peak = np.maximum(cur_peak, new_price)
        distress = trading & (new_price < (1 - cfg.distress_drawdown) * peak)
        takeover = trading & ~distress & (rng.random(N) < cfg.ma_hazard_annual / cfg.days_per_year)

        ron = np.expm1(lr_on)
        rid = np.expm1(lr_id)
        rcc = (1 + ron) * (1 + rid) - 1
        # delisting returns are earned on the close of the last day
        rcc = np.where(distress, (1 + rcc) * (1 + cfg.distress_return) - 1, rcc)
        rid = np.where(distress, (1 + rcc) / (1 + ron) - 1, rid)
        rcc = np.where(takeover, (1 + rcc) * (1 + cfg.ma_premium) - 1, rcc)
        rid = np.where(takeover, (1 + rcc) / (1 + ron) - 1, rid)

        sid[t] = cur_id
        age[t] = cur_age
        sector[t] = cur_sector
        r[t] = np.where(trading, rcc, np.nan)
        r_on[t] = np.where(trading, ron, np.nan)
        r_id[t] = np.where(trading, rid, np.nan)
        px = np.where(trading, cur_price * (1 + rcc), cur_price)
        close[t] = px
        cap_bn[t] = px * cur_shares

        # update idio z history (realized idio z-return incl. alpha)
        z_today = np.where(trading, (i_on + i_id + 0.5 * iv) / cur_sigma, 0.0)  # exclude convexity term
        zbuf[t % L] = z_today

        # state transitions
        cur_price = px
        cur_peak = np.maximum(peak, px)
        cur_age = cur_age + 1
        gone = distress | takeover
        for i in np.where(gone)[0]:
            ev.append((t, int(cur_id[i]), "delist_distress" if distress[i] else "delist_takeover", float(px[i])))
        pending_ipo = gone.copy()
        # splits (effective tomorrow; returns unaffected, unadjusted price halves)
        split = ~gone & (cur_price > cfg.split_trigger)
        for i in np.where(split)[0]:
            ev.append((t + 1, int(cur_id[i]), "split_2for1", float(cur_price[i])))
        cur_price = np.where(split, cur_price / 2.0, cur_price)
        cur_peak = np.where(split, cur_peak / 2.0, cur_peak)
        cur_shares = np.where(split, cur_shares * 2.0, cur_shares)

    # last day's signals (known at close T-1, unused for returns)
    true_mom[T - 1] = 0.0
    true_rev[T - 1] = 0.0

    half_spread = np.clip(2.0 + 20.0 / np.sqrt(np.maximum(cap_bn, 1e-3)), 1.5, 60.0)
    adv = cap_bn * 1000.0 * cfg.daily_turnover  # $m
    mkt = np.expm1(m_on + m_id)
    events = pd.DataFrame(ev, columns=["day", "stock_id", "event", "price"])
    return GTM(cfg, dates, r, r_on, r_id, close, sid, age, sector, cap_bn, half_spread, adv, mkt,
               true_mom, true_rev, events)


# ---------------------------------------------------------------------------
# Portfolio accounting (shared by all experiments)
# ---------------------------------------------------------------------------

def pnl_from_weights(g: GTM, w: np.ndarray, execution: str = "t+1_open", cost_mult: float = 1.0,
                     commission_bps: float = 0.0) -> dict:
    """Daily portfolio returns for target weights decided at each close.

    w[t, i] = target weight decided with information up to close t.
    execution:
      "same_bar"   : (BUG) earns r[t] with w[t]  — uses the close that created the signal
      "t+1_close"  : trades at close t (MOC-style), earns r[t+1]; optimistic but common
      "t+1_open"   : trades at open t+1; overnight of t+1 still earns yesterday's book
      "t+2_open"   : one extra day of delay (robustness check)
    Costs: half-spread (bps, scaled by cost_mult) + commission on traded weight.
    """
    T, N = w.shape
    r = np.nan_to_num(g.r)
    r_on = np.nan_to_num(g.r_on)
    r_id = np.nan_to_num(g.r_id)
    w = np.nan_to_num(w)
    zero = np.zeros((1, N))
    if execution == "same_bar":
        held_on = w
        held_id = w
        gross = (w * r).sum(axis=1)
        exec_w = w
    elif execution == "t+1_close":
        exec_w = np.vstack([zero, w[:-1]])
        gross = (exec_w * r).sum(axis=1)
    elif execution in ("t+1_open", "t+2_open"):
        lag = 1 if execution == "t+1_open" else 2
        exec_w = np.vstack([np.zeros((lag, N)), w[:-lag]])          # book after today's open trades
        prev_w = np.vstack([zero, exec_w[:-1]])                       # book held overnight into today
        gross = (prev_w * r_on).sum(axis=1) + (exec_w * r_id).sum(axis=1)
    else:
        raise ValueError(execution)
    prev = np.vstack([zero, exec_w[:-1]])
    traded = np.abs(exec_w - prev)
    hs = np.nan_to_num(g.half_spread_bps, nan=0.0)
    cost = (traded * (hs * cost_mult + commission_bps)).sum(axis=1) / 1e4
    turnover = traded.sum(axis=1)
    net = gross - cost
    return {"gross": gross, "net": net, "cost": cost, "turnover": turnover, "exec_w": exec_w}


def stats(x: np.ndarray, days_per_year: int = 252, start: int = 0) -> dict:
    x = np.asarray(x)[start:]
    mu, sd = x.mean(), x.std(ddof=1)
    sharpe = (mu / sd) * math.sqrt(days_per_year) if sd > 0 else float("nan")
    wealth = np.cumprod(1 + x)
    peak = np.maximum.accumulate(wealth)
    dd = wealth / peak - 1
    years = len(x) / days_per_year
    cagr = wealth[-1] ** (1 / years) - 1 if wealth[-1] > 0 else -1.0
    # longest time under water (days)
    under = dd < 0
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return {
        "sharpe": round(float(sharpe), 2),
        "cagr_pct": round(float(cagr * 100), 1),
        "vol_pct": round(float(sd * math.sqrt(days_per_year) * 100), 1),
        "max_dd_pct": round(float(dd.min() * 100), 1),
        "longest_underwater_days": int(longest),
        "final_wealth": round(float(wealth[-1]), 3),
    }


def equity_curve(x: np.ndarray, start: int = 0) -> np.ndarray:
    return np.cumprod(1 + np.asarray(x)[start:])


def config_dict(cfg: GTMConfig) -> dict:
    return asdict(cfg)
