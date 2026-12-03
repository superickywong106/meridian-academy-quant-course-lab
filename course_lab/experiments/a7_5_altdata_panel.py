"""A7.5 Alt-data compliance: a vendor panel that changes composition, and what it does to a signal that looks fine on the vendor's slide.

Run (about 10 seconds, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_5_altdata_panel.py

SIMULATED EXTENSION (the Ground-Truth Market has no alternative data), self-contained and seeded (rng seed 3). ILLUSTRATIVE, not a measurement of any vendor.
It addresses ONE item of the vendor checklist (R3 7.3 #5, "point-in-time history: did panel composition or coverage change over time? A panel that grows looks
like a trend"). Nothing here is about legality: provenance, consent, MNPI and licence are checklist items, not statistics (see the demo a7_5_vendor_card.py).

World: 400 companies, 96 months. True engagement E_i,t is a random walk in logs (drift 0.5% a month, shock sd 5%). The vendor sees usage U_i,t = E_i,t x P_i,t x noise,
where P_i,t is the panel coverage of company i: P_i,t = P0_i exp(kappa_i t), kappa_i ~ U(0, 0.08) per month for a "recruiting" panel and U(0, 0.01) for a "stable"
panel (two scenarios). Next-quarter revenue surprise s_i = rho_true x z(dlogE over the last 3 months) + sqrt(1 - rho_true^2) x noise; rho_true = 0.15 is the
PLANTED information content of clean engagement. Signals, scored by cross-sectional rank IC against s, month by month (months 12-93):
  clean     dlogE (3m)                      what the data would say with a constant panel (unknowable to the buyer)
  naive     dlog U (3m)                     what the vendor delivers
  per_panel dlog (U / panel members) (3m)   normalised by a panel-size series IF the vendor discloses it (P_i,t with 5% measurement noise)
  demeaned  naive minus its cross-sectional mean each month   (removes a common panel trend only)
Also: the share of the naive signal's cross-sectional variance that is panel growth, and the apparent "trend" in the aggregate usage level versus true engagement.

Outputs (course_lab/outputs/L3/a7/): ad_panel_ic.csv ad_panel_trend.csv ad_summary.json
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403

N, M, RHO = 400, 96, 0.15


def zs(x):
    return (x - x.mean()) / x.std()


def rank_ic(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def run(kappa_hi: float, seed: int = 3):
    rng = np.random.default_rng(seed)
    logE = np.cumsum(0.005 + 0.05 * rng.standard_normal((N, M)), axis=1)
    kappa = rng.uniform(0, kappa_hi, N)
    logP = np.log(rng.uniform(0.5, 2.0, N))[:, None] + kappa[:, None] * np.arange(M)[None, :]
    logU = logE + logP + 0.03 * rng.standard_normal((N, M))
    logP_seen = logP + 0.05 * rng.standard_normal((N, M))
    rev_noise = rng.standard_normal((N, M))
    out, rows = {}, []
    sig = {"clean": lambda t: logE[:, t] - logE[:, t - 3], "naive": lambda t: logU[:, t] - logU[:, t - 3],
           "per_panel": lambda t: (logU[:, t] - logP_seen[:, t]) - (logU[:, t - 3] - logP_seen[:, t - 3])}
    ics = {k: [] for k in list(sig) + ["demeaned"]}
    for t in range(12, M - 3):
        s = RHO * zs(logE[:, t] - logE[:, t - 3]) + np.sqrt(1 - RHO**2) * rev_noise[:, t]
        for k, f in sig.items():
            ics[k].append(rank_ic(f(t), s))
        v = sig["naive"](t)
        ics["demeaned"].append(rank_ic(v - v.mean(), s))
    for k, v in ics.items():
        v = np.array(v)
        rows.append({"panel": "recruiting" if kappa_hi > 0.05 else "stable", "signal": k, "ic_mean": float(v.mean()), "ic_se": float(v.std(ddof=1) / np.sqrt(len(v))),
                     "months": len(v)})
    t0 = 24
    dE = logE[:, t0 + 3] - logE[:, t0]
    dP = logP[:, t0 + 3] - logP[:, t0]
    share = float(dP.var() / (dP + dE).var())
    return rows, {"panel_growth_share_of_naive_variance": share, "kappa_hi": kappa_hi,
                  "level_trend_true_engagement_pct_per_year": float(np.exp(12 * 0.005) * 100 - 100),
                  "level_trend_naive_usage_pct_per_year": float((np.exp(logU[:, -1].mean() - logU[:, 0].mean()) ** (12 / (M - 1)) - 1) * 100),
                  "mean_panel_growth_pct_per_year": float((np.exp(12 * kappa.mean()) - 1) * 100)}


def main():
    rows, facts = [], []
    for hi in (0.08, 0.01):
        r, f = run(hi)
        rows += r
        facts.append(f)
    df = pd.DataFrame(rows)
    save_csv("ad_panel_ic", df)
    save_csv("ad_panel_trend", pd.DataFrame(facts))
    save_json("ad_summary", {"fixed_clock": FIXED_CLOCK(), "rho_true": RHO, "ic": rows, "facts": facts})
    print(df.round(4).to_string())
    print(pd.DataFrame(facts).round(3).to_string())


if __name__ == "__main__":
    main()
