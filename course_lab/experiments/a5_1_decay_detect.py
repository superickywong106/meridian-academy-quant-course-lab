"""A5.1 Detect edge decay with leading indicators: which indicator notices a slowly decaying momentum coefficient, and how late?

Run (about 6 minutes on 4 CPUs, deterministic):
    python3 course_lab/experiments/a5_1_decay_detect.py

SIMULATED EXTENSION (labelled): the GTM's k_mom is fixed. a5_common.decayed_market() re-generates the same seeded market with the planted
momentum coefficient decaying linearly after an ILLUSTRATIVE "publication date" (index 1764, first day of Y07): to 50% over 504 days ("halve"),
or to 0% ("dies"), or not at all ("null"). Same random shocks in all three; before the publication date the three markets are identical.
Book: the A1 live candidate (momentum 120/5, 21-day rebalance, exit buffer 1.0, 1x costs).

Protocol (everything fixed before looking at the test markets):
  * The monitor learns its baseline on Y01-Y03 (index 252-1007) and watches from index 1008 to the end (8 years).
  * Six indicators, each a daily statistic where HIGHER = MORE EVIDENCE OF DECAY:
      ic_cusum    one-sided CUSUM on the daily cross-sectional rank IC (score at close t-1 vs return of day t), restarted after an alarm;
                  reference shift = half the baseline IC, k = shift/2
      ic_roll252  minus the z-score of the 252-day mean IC against the baseline mean and sd
      sharpe_gap  (baseline Sharpe - rolling 504-day Sharpe) / standard error, se = sqrt((1 + 0.5 SR0^2) / 2 years)
      hit_rate    (baseline share of positive net days - rolling 252-day share) / binomial standard error
      ic_cusum_x, sharpe_gap_x   the same two statistics with distress-delisting-day returns removed (the I4.1 decomposition)
  * Thresholds are set on 10 CALIBRATION markets (seeds 401-410, no decay) as the second-largest maximum of each statistic over the 8 monitored
    years: a budget of about one false alarm in ten markets. They are then applied unchanged to 20 TEST markets (seeds 301-320) under the three
    scenarios. False alarms on the 20 test null markets are the out-of-sample check.
  * Delay = days from the publication date to the first NEW alarm (a crossing from below the threshold) on or after it.

Outputs (course_lab/outputs/L3/a5/):
  decay_detect_summary.json   headline numbers, thresholds, the power arithmetic
  decay_detect_table.csv      indicator x scenario: detected of 20, median delay (months), median share of the edge already gone at the alarm
  decay_detect_delays.csv     one row per seed x scenario x indicator: first new alarm day on or after publication (blank = none)
  decay_segments.csv          scenario x segment (pre / decay / post) means over the 20 test markets: IC, Sharpe, delisting share, turnover, cost
  decay_path_seed3.csv        every 21st day of the seed-3 market under the three scenarios: coefficient multiple, rolling IC and Sharpe
  decay_power.csv             [MATH] years of live data needed to see a Sharpe drop at 5% one-sided false alarm and 80% power
  decay_haircut_lines.csv     [MATH] the 0.74 and 0.42 haircut lines (R3 section 4.3) applied to the book's baseline Sharpe
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a5_common import *  # noqa: E402,F401,F403

TEST_SEEDS = list(range(301, 321))
CAL_SEEDS = list(range(401, 411))
SCEN = {"null": 1.0, "halve": 0.5, "dies": 0.0}
MON0 = CALIB[1]              # 1008
INDS = ["ic_cusum", "ic_roll252", "sharpe_gap", "hit_rate", "ic_cusum_x", "sharpe_gap_x"]
SEG = {"pre": (252, PUB_DAY), "decay": (PUB_DAY, PUB_DAY + DECAY_DAYS), "post": (PUB_DAY + DECAY_DAYS, 3276)}


def _roll(x, w, fn="mean"):
    s = pd.Series(x).rolling(w, min_periods=int(w * 0.8))
    return (s.mean() if fn == "mean" else s.std()).to_numpy()


def cusum(x, mu0, sd0, restart_at=None):
    """One-sided CUSUM for a DROP in the mean. Returns the statistic path. restart_at: threshold above which the path restarts at 0."""
    shift = 0.5 * mu0 / sd0
    k = 0.5 * shift
    s, out = 0.0, np.full(len(x), np.nan)
    for t in range(MON0, len(x)):
        if np.isfinite(x[t]):
            s = max(0.0, s + (mu0 - x[t]) / sd0 - k)
        out[t] = s
        if restart_at is not None and s > restart_at:
            s = 0.0
    return out


def sharpe_ann(x):
    return float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(PPY))


def stats_for(d: dict, thr: dict | None = None) -> dict:
    """The six statistics for one market. If thr is given, the CUSUMs restart after crossing it (so later alarms can be seen)."""
    ic, icx, net, netx = d["ic"], d["ic_x"], d["net"], d["net_x"]
    a, b = CALIB
    out = {}
    mu, sd = np.nanmean(ic[a:b]), np.nanstd(ic[a:b])
    mux, sdx = np.nanmean(icx[a:b]), np.nanstd(icx[a:b])
    sr0, sr0x = sharpe_ann(net[a:b]), sharpe_ann(netx[a:b])
    p0 = float((net[a:b] > 0).mean())
    out["ic_cusum"] = cusum(ic, mu, sd, thr["ic_cusum"] if thr else None)
    out["ic_cusum_x"] = cusum(icx, mux, sdx, thr["ic_cusum_x"] if thr else None)
    out["ic_roll252"] = -(_roll(ic, 252) - mu) / (sd / np.sqrt(252))
    rs = pd.Series(net).rolling(504, min_periods=400)
    rsx = pd.Series(netx).rolling(504, min_periods=400)
    sr_roll = (rs.mean() / rs.std() * np.sqrt(PPY)).to_numpy()
    sr_rollx = (rsx.mean() / rsx.std() * np.sqrt(PPY)).to_numpy()
    out["sharpe_gap"] = (sr0 - sr_roll) / np.sqrt((1 + 0.5 * sr0**2) / 2)
    out["sharpe_gap_x"] = (sr0x - sr_rollx) / np.sqrt((1 + 0.5 * sr0x**2) / 2)
    hit = pd.Series((net > 0).astype(float)).rolling(252, min_periods=200).mean().to_numpy()
    out["hit_rate"] = (p0 - hit) / np.sqrt(p0 * (1 - p0) / 252)
    for k in out:
        out[k][:MON0] = np.nan
    out["_sr_roll"], out["_baseline"] = sr_roll, {"ic_mu": mu, "ic_sd": sd, "sr0": sr0, "sr0_x": sr0x, "hit0": p0}
    return out


def run_market(args):
    seed, scen = args
    g = decayed_market(SCEN[scen], seed=seed)
    d = book_series(g)
    seg = {}
    for nm, (lo, hi) in SEG.items():
        gross_sum = d["gross"][lo:hi].sum()
        seg[nm] = {"ic_e3": float(np.nanmean(d["ic"][lo:hi]) * 1e3), "ic_x_e3": float(np.nanmean(d["ic_x"][lo:hi]) * 1e3),
                   "sharpe": sharpe(d["net"], lo, hi), "sharpe_x": sharpe(d["net_x"], lo, hi),
                   "delist_share": float(d["delist_pnl"][lo:hi].sum() / gross_sum) if gross_sum else float("nan"),
                   "turnover_x": float(d["turnover"][lo:hi].mean() * PPY), "cost_pct_yr": float(d["cost"][lo:hi].mean() * PPY * 100)}
    return seed, scen, {"net": d["net"], "net_x": d["net_x"], "ic": d["ic"], "ic_x": d["ic_x"]}, seg


def main():
    jobs = [(s, "null") for s in CAL_SEEDS] + [(s, sc) for s in TEST_SEEDS for sc in SCEN]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(run_market, jobs))
    raw = {(s, sc): (d, seg) for s, sc, d, seg in res}

    # ---- thresholds from the calibration markets (no decay): second-largest maximum of each statistic
    cal_max = {i: [] for i in INDS}
    for s in CAL_SEEDS:
        st = stats_for(raw[(s, "null")][0])          # plain statistics (no restart) for the maxima of the rolling ones
        for i in INDS:
            cal_max[i].append(np.nanmax(st[i]))
    # the CUSUM maxima depend on the restart rule, so use the un-restarted maximum as the threshold basis (conservative: restart never lowers it)
    thr = {i: float(sorted(v)[-2]) for i, v in cal_max.items()}

    # ---- apply to test markets
    rows, delays = [], []
    for sc in SCEN:
        for s in TEST_SEEDS:
            st = stats_for(raw[(s, sc)][0], thr)
            for i in INDS:
                x = st[i]
                above = np.where(np.isfinite(x) & (x > thr[i]), 1, 0)
                cross = np.where((above[1:] == 1) & (above[:-1] == 0))[0] + 1       # new alarms
                pre = cross[cross < PUB_DAY]
                post = cross[cross >= PUB_DAY]
                first = int(post[0]) if len(post) else None
                coef = float(decay_schedule(SCEN[sc])[first]) if first is not None else None
                delays.append({"scenario": sc, "seed": s, "indicator": i, "false_alarm_before_publication": int(len(pre) > 0),
                               "first_alarm_day": first, "delay_days": (first - PUB_DAY) if first is not None else None,
                               "coefficient_multiple_at_alarm": coef})
    dl = pd.DataFrame(delays)
    save_csv("decay_detect_delays", dl)
    tab = []
    for sc in SCEN:
        for i in INDS:
            q = dl[(dl.scenario == sc) & (dl.indicator == i)]
            det = q.dropna(subset=["delay_days"])
            tab.append({"scenario": sc, "indicator": i, "markets": len(q), "alarm_after_publication": int(len(det)),
                        "false_alarm_before_publication": int(q.false_alarm_before_publication.sum()),
                        "median_delay_months": float(det.delay_days.median() / 21) if len(det) else None,
                        "median_coefficient_multiple_at_alarm": float(det.coefficient_multiple_at_alarm.median()) if len(det) else None})
    tab = pd.DataFrame(tab)
    save_csv("decay_detect_table", tab)

    # ---- segments (means over the test markets)
    segrows = []
    for sc in SCEN:
        for nm in SEG:
            vals = [raw[(s, sc)][1][nm] for s in TEST_SEEDS]
            segrows.append({"scenario": sc, "segment": nm, **{k: float(np.nanmean([v[k] for v in vals])) for k in vals[0]},
                            "se_ic_e3": float(np.nanstd([v["ic_e3"] for v in vals], ddof=1) / np.sqrt(len(vals)))})
    seg = pd.DataFrame(segrows)
    save_csv("decay_segments", seg)

    # ---- seed-3 path (market seed 3, the course market) for the charts
    paths = {}
    for sc in SCEN:
        g = decayed_market(SCEN[sc], seed=3)
        paths[sc] = book_series(g)
    idx = np.arange(MON0, 3276, 21)
    pc = pd.DataFrame({"day": idx, "year": idx // 252})
    for sc in SCEN:
        d = paths[sc]
        st = stats_for(d)
        pc[f"coef_{sc}"] = decay_schedule(SCEN[sc])[idx]
        pc[f"roll_ic252_e3_{sc}"] = (_roll(d["ic"], 252) * 1e3)[idx]
        pc[f"roll_sharpe504_{sc}"] = st["_sr_roll"][idx]
        pc[f"cusum_ic_{sc}"] = st["ic_cusum"][idx]
    save_csv("decay_path_seed3", pc)
    base3 = stats_for(paths["null"])["_baseline"]

    # ---- [MATH]: power arithmetic and haircut lines
    za, zb = 1.645, 0.842
    prow = []
    vec_sr = sharpe(paths["null"]["net"])
    for label, sr0 in (("book, Y01-Y12", vec_sr), ("book, Y01-Y03 calibration window", base3["sr0"])):
        for frac in (0.75, 0.5, 0.25, 0.0):
            sr1 = sr0 * frac
            years = (za + zb) ** 2 * (1 + 0.5 * sr1**2) / (sr0 - sr1) ** 2
            prow.append({"baseline": label, "baseline_sharpe": round(sr0, 3), "sharpe_after_decay": round(sr1, 3), "fraction_kept": frac,
                         "years_to_see_it_80pct_power": round(years, 1)})
    save_csv("decay_power", pd.DataFrame(prow))
    hl = pd.DataFrame([{"line": "baseline (vectorised, Y01-Y12)", "factor": 1.0, "sharpe": round(vec_sr, 3)},
                       {"line": "after the 26% haircut", "factor": 0.74, "sharpe": round(vec_sr * 0.74, 3)},
                       {"line": "after the 58% haircut", "factor": 0.42, "sharpe": round(vec_sr * 0.42, 3)}])
    save_csv("decay_haircut_lines", hl)

    summary = {
        "label": "SIMULATED EXTENSION: planted momentum coefficient decays after an illustrative publication date; Ground-Truth Market, synthetic dollars",
        "publication_day": PUB_DAY, "decay_days": DECAY_DAYS, "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]], "calibration_seeds": [CAL_SEEDS[0], CAL_SEEDS[-1]],
        "thresholds": thr, "baseline_seed3": base3, "vectorised_net_sharpe_seed3_y01_y12": vec_sr,
        "false_alarms_on_test_null": {i: int(dl[(dl.scenario == "null") & (dl.indicator == i)].false_alarm_before_publication.sum()) for i in INDS},
        "alarm_after_publication_null": {i: int(dl[(dl.scenario == "null") & (dl.indicator == i)].delay_days.notna().sum()) for i in INDS},
        "fixed_clock": FIXED_CLOCK(),
    }
    save_json("decay_detect_summary", summary)
    print("thresholds", {k: round(v, 2) for k, v in thr.items()})
    print(tab.to_string(index=False))
    print(seg.round(3).to_string(index=False))
    print(pd.DataFrame(prow).to_string(index=False))
    print(hl.to_string(index=False))
    print("baseline seed 3", base3, "vectorised Y01-Y12 net Sharpe", round(vec_sr, 3))


if __name__ == "__main__":
    main()
