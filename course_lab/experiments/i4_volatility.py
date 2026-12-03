"""I4.4 experiment: volatility selling. Small steady gains, rare large losses, and what Sharpe says about it.

Run (numpy + pandas only; about 1 minute, deterministic; fixed-clock registry):
    python3 course_lab/experiments/i4_volatility.py

THE GROUND-TRUTH MARKET HAS NO OPTIONS. So this file builds two SIMULATED, ILLUSTRATIVE extensions, both seeded and labelled:

  1  A variance-swap seller on the GTM's market factor (the same 12 years, including the synthetic Y05 crash).
       Each day the seller sells one day of variance at a strike set from information known at the previous close:
           strike variance s_t = (m * ewma_vol_{t-1})^2 / 252      ewma_vol: RiskMetrics EWMA of daily market returns, lambda 0.94;
                                                                   m = 1.15 is an ASSUMED volatility risk premium (implied above forecast)
       and earns   theta * (1 - r_t^2 / s_t)   of capital that day   (a quiet day pays, a day of 4 strike-sigmas costs about 15 times as much).
       theta = 0.0015 (15 basis points of capital per unit of strike variance) was fixed BEFORE any result was looked at. Costs: ASSUMED 5% of the
       premium traded each day at 1x (the sweep shows 2x). This is not the cost model of the stock books and is labelled as assumed everywhere.
       Variants tried (all counted): m in {1.05, 1.15, 1.25}, EWMA lambda in {0.94, 0.97}.
  2  The toy option-seller of lesson E4.3 (earn +0.05% a day with 0.15% noise; with probability 1/750 a day, a -6% claim), re-implemented here, run on
     10,000 ten-year paths at leverage 1, 3, 5, 8, 10, and again with a NORMAL return that has the same mean and variance. Ruin probabilities.
Outputs (course_lab/outputs/L2/i4/): vol_sleeve.json vol_sleeve_monthly.csv vol_year_table.csv vol_ruin.csv vol_forecast_lag.csv vol_summary.json fam_vol.csv trials_i4_4.jsonl
Nothing here is a real-world number. The facts about February 2018 live in the script's Sources block, not in this file.
"""
from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i4_common as C  # noqa: E402
from i4_common import START, OUT  # noqa: E402
from factory.config import canonical_json, sha12  # noqa: E402
from factory.data import GTMData  # noqa: E402
from factory import FactoryConfig  # noqa: E402
import quantkit as qk  # noqa: E402

warnings.filterwarnings("ignore")
THETA = 0.0015
M_PRIMARY, LAMBDA_PRIMARY = 1.15, 0.94
COST_SHARE = 0.05                      # ASSUMED: 5% of the premium traded each day at 1x


def ewma_vol(mkt: np.ndarray, lam: float = 0.94, warm: int = 60) -> np.ndarray:
    """RiskMetrics EWMA daily volatility; value[t] uses returns through t (so it is known at the close of t)."""
    v = np.zeros(len(mkt))
    v[0] = np.var(mkt[:warm])
    for t in range(1, len(mkt)):
        v[t] = lam * v[t - 1] + (1 - lam) * mkt[t] ** 2
    return np.sqrt(v)


def sleeve(mkt: np.ndarray, m: float = M_PRIMARY, lam: float = LAMBDA_PRIMARY, theta: float = THETA, cost_mult: float = 1.0) -> dict:
    vol = ewma_vol(mkt, lam)
    strike_var = (m * vol[:-1]) ** 2                              # set at the close of t-1, applies to day t
    ratio = mkt[1:] ** 2 / strike_var
    gross = theta * (1 - ratio)
    cost = cost_mult * COST_SHARE * theta
    net = gross - cost
    return {"gross": np.concatenate([[0.0], gross]), "net": np.concatenate([[0.0], net]), "ratio": np.concatenate([[1.0], ratio]), "vol": vol}


def toy_paths(n_paths: int, days: int, lev: float, rng, normal: bool = False, gain=0.0005, noise=0.0015, p=1 / 750, claim=-0.06) -> np.ndarray:
    r = gain + noise * rng.standard_normal((n_paths, days))
    if normal:
        mean = gain * (1 - p) + claim * p
        var = (noise ** 2 + gain ** 2) * (1 - p) + claim ** 2 * p - mean ** 2
        r = mean + math.sqrt(var) * rng.standard_normal((n_paths, days))
    else:
        r = np.where(rng.random((n_paths, days)) < p, claim, r)
    return lev * r


def ruin_stats(r: np.ndarray) -> dict:
    wealth = np.cumprod(np.maximum(1 + r, 0.0), axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((len(r), 1)), wealth], axis=1), axis=1)[:, 1:]
    dd = wealth / peak - 1
    mdd = dd.min(axis=1)
    return {"p_dd_worse_than_50": float((mdd <= -0.5).mean()), "p_dd_worse_than_30": float((mdd <= -0.3).mean()), "p_wiped_out": float((wealth[:, -1] <= 1e-9).mean()),
            "median_end_wealth": float(np.median(wealth[:, -1])), "median_max_dd": float(np.median(mdd))}


def main() -> None:
    import json
    import time
    t0 = time.time()
    reg = C.fresh_registry("i4_4")
    cfg = FactoryConfig(cost_mult=1.0)
    panel = GTMData().load(cfg)
    g = panel.g
    mkt = g.mkt
    data_version = panel.version
    out: dict = {}
    fam, rows = {}, []
    for m in (1.05, M_PRIMARY, 1.25):
        for lam in (LAMBDA_PRIMARY, 0.97):
            s1, s2 = sleeve(mkt, m, lam), sleeve(mkt, m, lam, cost_mult=2.0)
            x = s1["net"][START:]
            tsh = qk.tear_sheet(x, start=0)
            name = f"short_var_m{m:g}_lam{lam:g}"
            cfg_d = {"m": m, "lam": lam, "theta": THETA, "cost_share": COST_SHARE, "cost_mult": 1.0}
            row = reg.append(strategy=name, family="vol", status="ok", config_hash=sha12(canonical_json(cfg_d)), data_version=data_version, seed=0, cost_multiple=1.0,
                             net_sharpe=tsh["sharpe"], kind="sleeve on the market factor, outside factory.evaluate (assumed costs)", config=cfg_d)
            rows.append({"strategy": name, "trial": row["trial"], "m": m, "lam": lam, "net_sharpe": tsh["sharpe"], "gross_sharpe": qk.tear_sheet(s1["gross"][START:], start=0)["sharpe"],
                         "net_sharpe_2x": qk.tear_sheet(s2["net"][START:], start=0)["sharpe"], "max_dd_pct": tsh["max_dd_pct"], "longest_underwater_days": tsh["longest_underwater_days"],
                         "worst_day_pct": round(100 * float(x.min()), 2), "cagr_pct": tsh["cagr_pct"]})
            fam[name] = x
    variants = pd.DataFrame(rows)
    C.save_csv("vol_variants", variants)
    pd.DataFrame(fam).to_csv(os.path.join(OUT, "fam_vol.csv"), index=False, float_format="%.6f")
    s = sleeve(mkt)
    x, xg = s["net"][START:], s["gross"][START:]
    ts = qk.tear_sheet(x, start=0)
    n = len(x)
    ratio = s["ratio"][START:]
    crash = slice(C.CRASH_START - START, C.CRASH_END - START)
    worst = np.argsort(x)[:5]
    # a year-by-year table: the sleeve vs the market
    ytab = []
    for y in range(12):
        sl = slice(y * 252, (y + 1) * 252)
        ytab.append({"year": f"Y{y + 1:02d}", "sleeve_net_pct": round(100 * (np.prod(1 + x[sl]) - 1), 1), "market_pct": round(100 * (np.prod(1 + mkt[START:][sl]) - 1), 1),
                     "sleeve_sharpe": round(qk.sharpe(x[sl]), 2)})
    C.save_csv("vol_year_table", pd.DataFrame(ytab))
    quiet = np.ones(n, bool)
    quiet[crash.start - 10:crash.stop + 60] = False
    skew = float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    kurt = float(((x - x.mean()) ** 4).mean() / x.std() ** 4)
    out["sleeve"] = {"name": "short_var_m1.15_lam0.94 (pre-registered)", "net": ts, "gross": qk.tear_sheet(xg, start=0), "net_sharpe_2x_costs": qk.tear_sheet(sleeve(mkt, cost_mult=2.0)["net"][START:], start=0)["sharpe"],
                     "share_of_days_positive_pct": round(100 * float((x > 0).mean()), 1), "mean_daily_bps": round(1e4 * float(x.mean()), 2), "daily_sd_bps": round(1e4 * float(x.std(ddof=1)), 2),
                     "worst_day_pct": round(100 * float(x.min()), 2), "worst_day_in_daily_sds": round(float(x.min() / x.std(ddof=1)), 1), "skew": round(skew, 2), "kurtosis": round(kurt, 1),
                     "sharpe_excluding_crash_window_plus_10_before_60_after": round(qk.sharpe(x[quiet]), 2),
                     "sharpe_before_the_crash_Y01_to_Y04": round(qk.sharpe(x[:crash.start - 10]), 2),
                     "crash_window_45d_return_pct": round(100 * float(np.prod(1 + x[crash]) - 1), 1), "market_crash_window_pct": round(100 * float(np.prod(1 + mkt[C.CRASH_START:C.CRASH_END]) - 1), 1),
                     "drawdown_start_to_trough_days": None, "variance_ratio_mean_in_crash": round(float(ratio[crash].mean()), 2), "variance_ratio_mean_elsewhere": round(float(ratio[quiet].mean()), 2),
                     "five_worst_days": [{"eval_day": int(i), "year": f"Y{i // 252 + 1:02d}", "pct": round(100 * float(x[i]), 2), "market_pct": round(100 * float(mkt[START:][i]), 2)} for i in worst]}
    # drawdown anatomy
    wealth = np.cumprod(1 + x)
    peak = np.maximum.accumulate(wealth)
    trough = int(np.argmin(wealth / peak))
    pk = int(np.argmax(wealth[:trough + 1]))
    out["sleeve"]["peak_day"], out["sleeve"]["trough_day"] = pk + START, trough + START
    out["sleeve"]["days_peak_to_trough"] = trough - pk
    out["sleeve"]["days_to_regain_peak"] = int(next((k for k in range(trough, n) if wealth[k] >= wealth[pk]), -1) - trough) if np.any(wealth[trough:] >= wealth[pk]) else None
    C.save_csv("vol_sleeve_monthly", C.monthly_growth({"short_variance_sleeve": x, "market": mkt[START:]}), index=True)

    # the forecast lag: vol forecast vs what happened, around the crash
    vol = s["vol"]
    lag_rows = []
    for k in (-5, 0, 1, 2, 3, 5, 10, 20, 30, 44):
        t = C.CRASH_START + k
        lag_rows.append({"day_of_crash": k, "forecast_daily_vol_pct_known_at_prior_close": round(100 * float(vol[t - 1]), 2),
                         "realised_abs_return_pct": round(100 * abs(float(mkt[t])), 2), "variance_ratio": round(float(s["ratio"][t]), 2), "sleeve_pct": round(100 * float(s["net"][t]), 2)})
    C.save_csv("vol_forecast_lag", pd.DataFrame(lag_rows))

    # ---------- 2: the toy seller, fat tails vs a normal assumption --------------------------------------------------------------
    rng = np.random.default_rng(7)
    rr = []
    for lev in (1, 3, 5, 8, 10):
        a = ruin_stats(toy_paths(10000, 2520, lev, rng))
        b = ruin_stats(toy_paths(10000, 2520, lev, rng, normal=True))
        rr.append({"leverage": lev, "fat_tail_p_dd_worse_than_50": a["p_dd_worse_than_50"], "normal_p_dd_worse_than_50": b["p_dd_worse_than_50"], "fat_tail_p_dd_worse_than_30": a["p_dd_worse_than_30"],
                   "normal_p_dd_worse_than_30": b["p_dd_worse_than_30"], "fat_tail_median_end_wealth": a["median_end_wealth"], "normal_median_end_wealth": b["median_end_wealth"],
                   "fat_tail_p_wiped_out": a["p_wiped_out"]})
    ruin = pd.DataFrame(rr)
    C.save_csv("vol_ruin", ruin)
    p, claim, gain, noise = 1 / 750, -0.06, 0.0005, 0.0015
    mean = gain * (1 - p) + claim * p
    var = (noise ** 2 + gain ** 2) * (1 - p) + claim ** 2 * p - mean ** 2
    out["toy"] = {"rules": "earn +0.05%/day with 0.15% noise; each day a claim of -6% with probability 1/750", "paths": 10000, "years": 10,
                  "true_long_run_sharpe": round(mean / math.sqrt(var) * math.sqrt(252), 2), "expected_claims_in_10_years": round(p * 2520, 2),
                  "claim_in_quiet_sigmas": round(abs(claim) / noise), "normal_chance_of_a_day_this_bad": "effectively zero: 40 sigma", "ruin_table": rr}
    ok, msg = reg.verify()
    out["trial_counter"] = {"registry_rows": reg.n, "verify": msg, "anchor": list(reg.anchor())}
    out["variants"] = rows
    C.save_json("vol_summary", out)
    with open(os.path.join(OUT, "vol_sleeve.json"), "w") as f:
        json.dump(out["sleeve"], f, indent=2, default=float)
    pd.set_option("display.width", 250)
    print(variants.to_string(index=False))
    print(json.dumps(out["sleeve"], indent=1, default=float))
    print(pd.DataFrame(ytab).to_string(index=False))
    print(pd.DataFrame(lag_rows).to_string(index=False))
    print(ruin.round(3).to_string(index=False))
    print(out["toy"]["true_long_run_sharpe"], out["trial_counter"], f"| {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
