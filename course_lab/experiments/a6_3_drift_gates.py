"""A6.3 experiment: drift detection and retrain gates on the live ML sleeve, with the label delay put back in.

Run (Python 3.12; numpy + pandas + scipy; about 5-8 minutes; deterministic):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy python course_lab/experiments/a6_3_drift_gates.py
Writes to course_lab/outputs/L3/a6/ :
  drift_series_<scenario>.csv   per decision day: PSI of the four raw features (last 60 days vs the live model's training window), the number over threshold,
                                the evidence z of the momentum slope (finished labels only), and whether each alarm is on
  drift_alarms.csv              first alarm day, days after the crash starts (day 1335), alarm days outside the crash, per scenario
  drift_label_delay.json        the 22-day label delay: what a retrain at the first alarm can see, and what the delay costs the evidence gate (oracle bound)
  drift_policies.csv            4 retrain policies x 3 markets: model changes, net Sharpe at 1x and 2x, Sharpe from day 1764, trial number
  drift_trials.jsonl            the registry (the Trial Counter), fixed clock
  drift_summary.json            thresholds and headline numbers

THE SLEEVE (the live ML sleeve of Module A6): score = sum_k beta_k * z_k with z = (mom, rev, vol, size) z-scored across stocks on each date and beta the Fama-MacBeth
mean slope of the 21-day demeaned label (dm21) on those features over the model's TRAINING dates (those whose label has finished: date + 22 <= the fit day).
It trades through BandBook(10%, keep until 20%), a rebalance every 4th decision day, next open, half-spread costs at 1x, from day 756 (Y03).
Checks are monthly (every 4th decision day from day 756). Four policies, fixed before the run:
  frozen      beta fitted once at day 756, never changed
  monthly     refit (expanding window) at every check
  ungated     refit at every check at which the PSI alarm is on (>= 2 of 4 features over their thresholds)
  gated       a ticket opens only on EVIDENCE: |z| > 3 for the momentum or the reversal slope, recent 104 finished weeks vs the live beta, at 2 checks in a row;
              at most one change per 126 trading days; the refit is expanding-window. (A human approves each ticket: counted, not simulated.)
PSI: 10 bins from the deciles of the reference rows. SHOCK PSI = the last 60 days against the 252 days before them (a slow regime change is not a shock); armed from day 1008;
threshold per feature = 1.5 x the 90th percentile of the shock PSI seen on days 442-1007 (the market's own normal variation, as I5.4 did for the KS D). Alarm = at least
2 of 4 features over their thresholds. Raw features, NOT date-z-scored (a z-score deletes level shifts by construction).
HONEST NOTE ON THE RULE: the first rule tried, 1.5 x the MAXIMUM of the calibration values, never rang in the crash (the calibration window held its own volatility storm).
It was replaced once by the 90th-percentile rule above, after seeing that result. That is one researcher degree of freedom: read the alarm timing as illustrative.
Markets: S0 the stock seed-3 market (stationary relationship; the Y05 crash starts at day 1335); S1 'halve' and S2 'dies': the A5.1 SIMULATED EXTENSION
(planted momentum coefficient falls linearly over 504 days from day 1764, to 0.5 or to 0). Same shocks, only the coefficient changes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from a6_common import BandBook, CRASH0, OOS0, cfg_for, fresh_registry, run, save_csv, save_json, sharpe
from a5_common import decayed_market, PUB_DAY  # noqa: E402  (SIMULATED EXTENSION from A5.1, read-only)
from factory.data import panel_from_gtm  # noqa: E402
from i5_common import world_for  # noqa: E402

H, LAB_DELAY, ARM, NEFF = 21, 22, 1008, 5.0
FEATS = ("mom", "rev", "vol", "size")


def psi(ref_edges: np.ndarray, ref_share: np.ndarray, x: np.ndarray) -> float:
    cur = np.histogram(np.clip(x, ref_edges[0], ref_edges[-1]), bins=ref_edges)[0] / max(len(x), 1)
    a, b = np.clip(ref_share, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())


def ks_d(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).statistic)


def evidence(mk: Market, d_last: int, live_b: np.ndarray, live_dates: tuple):
    """z of (recent 104 finished weeks' Fama-MacBeth slope - the live beta) for each slope. Both standard errors count; weekly dates with a 21-day label overlap
    (about 4 neighbours), so each standard error is inflated by sqrt(NEFF = 5)."""
    lo = max(d_last - 103, 0)
    blk = mk.fm[lo:d_last + 1, 1:]
    n = max(int(np.isfinite(blk[:, 0]).sum()), 2)
    se_recent = np.nanstd(blk, axis=0, ddof=1) / math.sqrt(n) * math.sqrt(NEFF)
    tr = mk.fm[live_dates[0]:live_dates[1] + 1, 1:]
    n2 = max(int(np.isfinite(tr[:, 0]).sum()), 2)
    se_live = np.nanstd(tr, axis=0, ddof=1) / math.sqrt(n2) * math.sqrt(NEFF)
    z = (np.nanmean(blk, axis=0) - live_b) / np.sqrt(se_recent ** 2 + se_live ** 2)
    return z, bool(max(abs(z[0]), abs(z[1])) > 3.0)


class Market:
    def __init__(self, g, name):
        self.name = name
        self.panel = panel_from_gtm(g)
        W = self.W = world_for(self.panel)
        self.y = W.label(f"dm{H}")
        self.Z = np.column_stack([W.col[k] for k in FEATS])
        self.raw = {k: W.raw[k][W.rt, W.i_idx] for k in FEATS}
        D = W.D
        self.slices = []
        d_idx = W.d_idx
        starts = np.searchsorted(d_idx, np.arange(D), "left")
        ends = np.searchsorted(d_idx, np.arange(D), "right")
        self.slices = list(zip(starts, ends))
        self.fm = np.full((D, 5), np.nan)                                   # per-date cross-sectional OLS: intercept + 4 slopes
        for d, (a, b) in enumerate(self.slices):
            yy = self.y[a:b]
            ok = np.isfinite(yy)
            if ok.sum() >= 100:
                A = np.column_stack([np.ones(ok.sum()), self.Z[a:b][ok]])
                self.fm[d] = np.linalg.lstsq(A, yy[ok], rcond=None)[0]
        self.dec = W.dec

    def finished_upto(self, t: int, delay: int = LAB_DELAY) -> int:
        """Index of the last decision date whose label has finished by day t (delay 0 = the oracle, not realisable)."""
        return int(np.searchsorted(self.dec + delay, t, "right")) - 1

    def beta(self, d_last: int, d_first: int = 0) -> np.ndarray:
        blk = self.fm[d_first:d_last + 1, 1:]
        return np.nanmean(blk, axis=0)

    def scores_for(self, betas: dict, schedule: list) -> np.ndarray:
        """Row scores: the beta active at each row's decision day. schedule = [(effective_day, beta_key)] sorted."""
        W = self.W
        out = np.full(W.n_rows, np.nan)
        days = [s[0] for s in schedule]
        which = np.searchsorted(days, W.rt, "right") - 1
        for k in np.unique(which):
            if k < 0:
                continue
            m = which == k
            out[m] = self.Z[m] @ betas[schedule[k][1]]
        return out


def run_market(mk: Market, reg, cfg, book, calib: dict | None):
    W, dec = mk.W, mk.dec
    checks = [d for d in range(len(dec)) if dec[d] >= OOS0][::4]
    # --- PSI thresholds: the SHOCK PSI compares the last 60 days with the 252 days before them (a slow regime change is not a shock); calibrated on the
    #     stock market's days 442-1007 (before the alarms are armed at day 1008) and reused for every market, so a changed market cannot move its own threshold
    def shock_psi(k, t):
        ref = mk.raw[k][(W.rt > t - 312) & (W.rt <= t - 60)]
        cur = mk.raw[k][(W.rt > t - 60) & (W.rt <= t)]
        e = np.quantile(ref, np.linspace(0, 1, 11))
        e[0], e[-1] = min(ref.min(), cur.min()) - 1e-9, max(ref.max(), cur.max()) + 1e-9
        return psi(e, np.histogram(ref, bins=e)[0] / len(ref), cur)

    if calib is None:
        cal_days = [int(x) for x in dec if 442 <= x < ARM]
        thr = {k: 1.5 * float(np.quantile([shock_psi(k, t) for t in cal_days], 0.90)) for k in FEATS}
        calib = {"psi_threshold": thr, "calibration_days": [cal_days[0], cal_days[-1]], "armed_from_day": ARM}
    thr = calib["psi_threshold"]

    # --- live-model state machine for the four policies
    def init_beta():
        return mk.beta(mk.finished_upto(OOS0))

    betas = {"b0": init_beta()}
    results = {}
    series = None
    for pol in ("frozen", "monthly", "ungated", "gated"):
        sched = [(0, "b0")]
        live_b, live_dates = betas["b0"], (0, mk.finished_upto(OOS0))
        last_change, over_streak, ev_streak, changes, tickets = -10 ** 9, 0, 0, 0, 0
        rows = []

        for ci, d in enumerate(checks):
            t = int(dec[d])
            ps = {k: shock_psi(k, t) for k in FEATS} if t >= ARM else {k: 0.0 for k in FEATS}
            n_over = sum(ps[k] > thr[k] for k in FEATS)
            psi_alarm = n_over >= 2
            # evidence: recent 104 finished weeks vs the live beta (Fama-MacBeth)
            df_ = mk.finished_upto(t)
            z, ev_now = evidence(mk, df_, live_b, live_dates)
            df0 = mk.finished_upto(t, 0)                                         # the ORACLE: labels with no delay (not realisable; a bound)
            _, ev0 = evidence(mk, df0, live_b, live_dates)
            rows.append({"day": t, "psi_mom": ps["mom"], "psi_rev": ps["rev"], "psi_vol": ps["vol"], "psi_size": ps["size"], "n_over": n_over,
                         "psi_alarm": int(psi_alarm), "z_mom": z[0], "z_rev": z[1], "evidence_alarm": int(ev_now), "evidence_alarm_oracle": int(ev0)})
            ev_streak = ev_streak + 1 if ev_now else 0
            refit = False
            if pol == "monthly":
                refit = True
            elif pol == "ungated":
                refit = psi_alarm
            elif pol == "gated":
                if ev_streak >= 2 and t - last_change >= 126:
                    tickets += 1
                    refit = True
            if refit:
                key = f"b{len(betas)}"
                betas[key] = mk.beta(df_)
                live_b = betas[key]
                live_dates = (0, df_)
                sched.append((t + 1, key))                           # effective from the next decision day
                last_change, changes = t, changes + 1
        score = mk.scores_for(betas, sched)
        oos = W.rt >= OOS0
        ts = run(f"{mk.name}:{pol}", "retrain_policy", W.to_scores(score, rows=oos & np.isfinite(score)), book, mk.panel, reg, cfg)
        nr = np.asarray(ts.net_returns, dtype=float)
        n_days = mk.W.T
        tail = nr[max(PUB_DAY - OOS0, 0):] if len(nr) == n_days - OOS0 else nr[-(n_days - PUB_DAY):]
        results[pol] = {"market": mk.name, "policy": pol, "model_changes": changes, "tickets": tickets if pol == "gated" else None,
                        "net_sharpe_1x": ts.net["sharpe"], "net_sharpe_2x": ts.cost_net_sharpe.get("2x"), "sharpe_from_day_1764": sharpe(tail),
                        "trial": ts.n_trials}
        if pol == "frozen":
            series = pd.DataFrame(rows)
    return results, series, calib


def alarms(series: pd.DataFrame, name: str) -> dict:
    s = series
    psi_days = s[s.psi_alarm == 1].day
    crash = psi_days[(psi_days >= CRASH0) & (psi_days < 1700)]
    out = {"market": name, "checks": int(len(s)), "psi_alarm_checks": int(len(psi_days)),
           "psi_first_alarm_day_after_crash_start": (int(crash.min()) if len(crash) else None),
           "psi_days_after_crash_start": (int(crash.min() - CRASH0) if len(crash) else None),
           "psi_alarm_checks_outside_crash_window": int(((psi_days < CRASH0) | (psi_days >= 1700)).sum()),
           "psi_alarm_checks_in_crash_window_1335_1700": int(len(crash)),
           "evidence_first_alarm_day": (int(s[s.evidence_alarm == 1].day.min()) if (s.evidence_alarm == 1).any() else None),
           "evidence_first_alarm_day_oracle": (int(s[s.evidence_alarm_oracle == 1].day.min()) if (s.evidence_alarm_oracle == 1).any() else None),
           "evidence_alarm_checks": int(s.evidence_alarm.sum())}
    return out


def main():
    cfg = cfg_for(cost_mult=1.0, start=OOS0, cost_sweep=(2.0,))
    book = BandBook(frac_in=0.10, frac_out=0.20, every=4)
    reg = fresh_registry("drift_trials")
    markets = {"S0_stationary": None, "S1_halve": 0.5, "S2_dies": 0.0}
    import gtm
    allrows, al, calib = [], [], None
    delay_info = {}
    for name, final in markets.items():
        g = gtm.generate() if final is None else decayed_market(final)
        mk = Market(g, name)
        res, series, calib = run_market(mk, reg, cfg, book, calib)
        allrows += list(res.values())
        series.to_csv(f"{__import__('a6_common').OUT}/drift_series_{name}.csv", index=False, float_format="%.5g")
        al.append(alarms(series, name))
        print(name, "done", flush=True)
        if final is None:
            mk0 = mk
            first = al[-1]["psi_first_alarm_day_after_crash_start"]
            delay_info = {"crash_start_day": CRASH0, "first_psi_alarm_day": first, "label_delay_days": LAB_DELAY,
                          "last_decision_date_with_a_finished_label_at_first_alarm": int(mk.dec[mk.finished_upto(first)]) if first else None,
                          "crash_decision_days_with_a_finished_label_at_first_alarm": int(((mk.dec >= CRASH0) & (mk.dec <= (first or 0) - LAB_DELAY)).sum()) if first else None,
                          "crash_decision_days_total_in_45_day_crash": int(((mk.dec >= CRASH0) & (mk.dec < CRASH0 + 45)).sum())}
    pol = pd.DataFrame(allrows)
    # the threshold trade-off on the stationary market: scale every threshold by m and count what rings
    s0 = pd.read_csv(f"{__import__('a6_common').OUT}/drift_series_S0_stationary.csv")
    sweep = []
    for m in (1.0, 0.5, 0.25, 0.1):
        over = sum((s0[f"psi_{k}"] > calib["psi_threshold"][k] * m).astype(int) for k in FEATS)
        al_ = s0[(over >= 2) & (s0.day >= ARM)]
        crash_ = al_[(al_.day >= CRASH0) & (al_.day < 1700)]
        armed = s0[s0.day >= ARM]
        sweep.append({"threshold_multiple": m, "alarm_checks": int(len(al_)), "of_checks_armed": int(len(armed)),
                      "alarm_checks_in_crash_window": int(len(crash_)), "crash_window_checks": int(((armed.day >= CRASH0) & (armed.day < 1700)).sum()),
                      "first_alarm_day_in_crash_window": (int(crash_.day.min()) if len(crash_) else None),
                      "days_after_crash_start": (int(crash_.day.min() - CRASH0) if len(crash_) else None)})
    save_csv("drift_threshold_sweep", pd.DataFrame(sweep))
    zmax = {n: [round(float(max(pd.read_csv(f"{__import__('a6_common').OUT}/drift_series_{n}.csv")[c].abs().max() for c in ("z_mom",))), 2),
                round(float(pd.read_csv(f"{__import__('a6_common').OUT}/drift_series_{n}.csv").z_rev.abs().max()), 2)] for n in markets}
    save_csv("drift_policies", pol)
    save_csv("drift_alarms", pd.DataFrame(al))
    ev = {a["market"]: (a["evidence_first_alarm_day"], a["evidence_first_alarm_day_oracle"]) for a in al}
    delay_info["evidence_gate_first_alarm_day_delayed_vs_oracle"] = ev
    delay_info["max_abs_evidence_z_mom_rev"] = zmax
    sw = pd.DataFrame(sweep)
    first = sw[sw.first_alarm_day_in_crash_window.notna()].first_alarm_day_in_crash_window
    if len(first):
        t1 = int(first.max())            # the threshold multiple that rings latest in the crash window among those that ring at all
        f = mk0.finished_upto(t1)
        delay_info["tight_threshold_first_alarm_day"] = t1
        delay_info["tight_threshold_last_finished_decision_date"] = int(mk0.dec[f])
        delay_info["tight_threshold_crash_dates_with_finished_label"] = int(((mk0.dec >= CRASH0) & (mk0.dec <= t1 - LAB_DELAY)).sum())
    save_json("drift_label_delay", delay_info)
    save_json("drift_summary", {"label": "Ground-Truth Market seed 3 + A5.1 SIMULATED EXTENSION (decaying planted momentum), SIMULATED", "psi_threshold": calib["psi_threshold"],
                                "trials_registered": reg.n, "registry_anchor": list(reg.anchor()), "registry_verify": reg.verify(expected_n=reg.n)[1],
                                "decay_start_day": PUB_DAY, "fixed_clock": "2026-11-04T00:00:00Z"})
    print(pol.to_string(index=False))
    print(pd.DataFrame(al).T.to_string())
    print(sw.to_string(index=False))
    print(delay_info)
    print(calib)


if __name__ == "__main__":
    main()
