"""A7.3 Multi-manager platforms: a drawdown limit is a volatility limit in disguise (reproduces R3 section 5.5 / talking point 5-A, then goes further).

Run (about 30 seconds, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_3_drawdown_mc.py

THE LIMITS ARE REPORTED, NOT PUBLISHED. Press reports say one platform halves a team's capital at a 5% drawdown and ends the pod at 7.5% (R3 5.2 #1;
[FACT-TBC] in the scripts). This file only asks what those numbers mean for a PM whose returns are random. Nothing here is a statement about any firm.

Setup (same as R3 5.5, our own code and our own random numbers): P&L on ALLOCATED capital is i.i.d. normal with annual Sharpe S and annual vol sigma, daily steps
(252 per year), additive on a fixed capital base. Drawdown = running peak minus cumulative P&L, in points of allocated capital. 20,000 paths, seed 3.
Part A  P(running drawdown touches 5%) and P(touches 7.5%) within 1 and 3 years, by (sigma, S). The R3 cells are carried in a column to show agreement.
Part B  the same probability against the single ratio  limit / sigma  (one curve instead of a table: this is the "volatility limit in disguise" claim).
Part C  vol budget: the largest sigma for which P(touch 5% within 3 years) stays below p, by Sharpe (bisection on common random numbers).
Part D  the reported two-step rule as a state machine (ILLUSTRATIVE): at 5% the risk is halved from then on; at 7.5% the PM is out. Outcome by true Sharpe:
        halved, out, and still running after 3 years; plus a PM who halves ITSELF at 3% ("cut before the platform does").
Part E  fat tails: the same cell with Student-t (df 4) daily returns and with a clustered-volatility multiplier (AR(1) in log vol), same unconditional vol.
Part F  [MATH] a platform is the Fundamental Law with PMs as the unit of breadth: firm Sharpe = S sqrt(N / (1 + (N-1) rho)).
Part G  [MATH] the reported 41 cents kept per dollar earned (BNP Paribas data via Hedgeweek, 2023; R3 5.3 #3; [FACT-TBC]): gross needed for a given net.

Outputs (course_lab/outputs/L3/a7/): dd_touch.csv dd_ratio.csv dd_vol_budget.csv dd_state_machine.csv dd_fat_tails.csv dd_firm_breadth.csv dd_keep_rate.csv dd_summary.json
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403

NPATH = 20000
SEED = 3
SHARPES = [0.5, 1.0, 1.5, 2.0, 3.0]
R3_5 = {  # R3 section 5.5, touching 5%: (vol, years) -> Sharpe 0.5..3.0
    (0.03, 1): [7.7, 3.2, 1.2, 0.4, 0.0], (0.03, 3): [36.3, 15.9, 6.0, 1.9, 0.1],
    (0.05, 1): [40.1, 27.5, 16.4, 8.7, 2.2], (0.05, 3): [84.8, 67.8, 47.0, 28.9, 7.9],
    (0.08, 1): [81.9, 71.4, 59.1, 45.6, 24.2], (0.08, 3): [99.6, 97.9, 94.1, 86.4, 58.9]}
R3_75 = {(0.05, 1, 1.0): 5.8, (0.05, 3, 1.0): 24.0, (0.03, 1, 1.0): 0.2, (0.03, 3, 1.0): 2.3, (0.08, 1, 1.0): 31.6, (0.08, 3, 1.0): 74.6}


def draws(years, seed=SEED, kind="normal"):
    rng = np.random.default_rng(seed)
    n = int(PPY * years)
    if kind == "normal":
        return rng.standard_normal((NPATH, n))
    if kind == "t4":
        return rng.standard_t(4, (NPATH, n)) / np.sqrt(2.0)                  # unit variance
    if kind == "cluster":
        # log-vol AR(1) as in the GTM (phi 0.985, shock 0.06), normalised so E[variance] = 1
        phi, shock = 0.985, 0.06
        lv = np.zeros((NPATH, n))
        e = rng.standard_normal((NPATH, n)) * shock
        for t in range(1, n):
            lv[:, t] = phi * lv[:, t - 1] + e[:, t]
        var = np.exp(2 * lv)
        var /= var.mean()
        return rng.standard_normal((NPATH, n)) * np.sqrt(var)
    raise ValueError(kind)


def touch_prob(z, sharpe, vol, dd):
    n = z.shape[1]
    r = sharpe * vol / PPY + vol / np.sqrt(PPY) * z
    cum = np.cumsum(r, axis=1)
    peak = np.maximum.accumulate(np.maximum(cum, 0.0), axis=1)
    return float(((peak - cum).max(axis=1) >= dd).mean())


def state_machine(z, sharpe, vol, cut_at=0.05, out_at=0.075, self_cut_at=None):
    """Halve the risk after cut_at; out after out_at. Returns shares: ever halved, out, still running, and mean terminal P&L (points of capital)."""
    n = z.shape[1]
    cum = np.zeros(NPATH)
    peak = np.zeros(NPATH)
    scale = np.ones(NPATH)
    alive = np.ones(NPATH, bool)
    halved = np.zeros(NPATH, bool)
    for t in range(n):
        step = scale * (sharpe * vol / PPY + vol / np.sqrt(PPY) * z[:, t])
        cum = np.where(alive, cum + step, cum)
        peak = np.maximum(peak, cum)
        dd = peak - cum
        if self_cut_at is not None:
            sc = alive & (dd >= self_cut_at) & (scale == 1.0)
            scale = np.where(sc, 0.5, scale)
            halved |= sc
        pl = alive & (dd >= cut_at) & (scale == 1.0)
        scale = np.where(pl, 0.5, scale)
        halved |= pl
        alive = alive & ~(dd >= out_at)
    return {"ever_halved": float(halved.mean()), "out": float((~alive).mean()), "still_running": float(alive.mean()), "mean_pnl_points": float(cum.mean())}


def main():
    z1, z3 = draws(1), draws(3)
    # note: the 1-year draws are the first 252 columns of an independent stream; use the same stream for 1y and 3y (prefix)
    z3 = draws(3)
    z1 = z3[:, :PPY]
    out = {"fixed_clock": FIXED_CLOCK(), "n_paths": NPATH, "seed": SEED}

    # Part A
    rows = []
    for vol in (0.03, 0.05, 0.08):
        for yrs, z in ((1, z1), (3, z3)):
            for i, s in enumerate(SHARPES):
                p5 = touch_prob(z, s, vol, 0.05)
                p75 = touch_prob(z, s, vol, 0.075)
                rows.append({"vol": vol, "years": yrs, "sharpe": s, "p_touch_5pct": p5, "p_touch_7_5pct": p75, "r3_p_touch_5pct": R3_5[(vol, yrs)][i] / 100,
                             "r3_p_touch_7_5pct": R3_75.get((vol, yrs, s), np.nan) / 100 if (vol, yrs, s) in R3_75 else np.nan})
    tp = pd.DataFrame(rows)
    save_csv("dd_touch", tp)
    out["max_abs_diff_vs_r3_5pct"] = float((tp.p_touch_5pct - tp.r3_p_touch_5pct).abs().max())
    out["max_mc_se"] = float(np.sqrt(0.25 / NPATH))

    # Part B: ratio limit/vol
    rb = []
    for ratio in (0.5, 0.75, 1.0, 1.25, 1.5, 1.67, 2.0, 2.5, 3.0):
        for yrs, z in ((1, z1), (3, z3)):
            rb.append({"limit_over_vol": ratio, "years": yrs, "sharpe": 1.0, "p_touch": touch_prob(z, 1.0, 0.05, ratio * 0.05)})
    rbd = pd.DataFrame(rb)
    save_csv("dd_ratio", rbd)
    # same ratio, different vol -> same probability (the claim)
    out["ratio_invariance"] = {"vol3_limit5.0pct_ratio1.667": touch_prob(z3, 1.0, 0.03, 0.05), "vol5_limit8.33pct_ratio1.667": touch_prob(z3, 1.0, 0.05, 0.05 * 5 / 3),
                               "vol8_limit13.3pct_ratio1.667": touch_prob(z3, 1.0, 0.08, 0.08 * 5 / 3)}

    # Part C: vol budget by bisection (common random numbers -> monotone)
    vb = []
    for s in (0.5, 1.0, 1.5, 2.0):
        for p in (0.10, 0.25):
            lo, hi = 0.002, 0.30
            for _ in range(22):
                mid = (lo + hi) / 2
                if touch_prob(z3, s, mid, 0.05) > p:
                    hi = mid
                else:
                    lo = mid
            vb.append({"sharpe": s, "max_p_touch_5pct_3y": p, "max_vol": lo, "limit_over_vol": 0.05 / lo})
    vbd = pd.DataFrame(vb)
    save_csv("dd_vol_budget", vbd)

    # Part D: state machine
    sm = []
    for s in (0.0, 0.5, 1.0, 1.5, 2.0):
        for label, kw in (("platform rule only", {}), ("PM halves itself at 3%", {"self_cut_at": 0.03})):
            r = state_machine(z3, s, 0.05, **kw)
            sm.append({"true_sharpe": s, "policy": label, "vol": 0.05, "years": 3, **r})
    smd = pd.DataFrame(sm)
    save_csv("dd_state_machine", smd)

    # Part E: fat tails
    ft = []
    for kind in ("normal", "t4", "cluster"):
        zz = draws(3, kind=kind)
        for yrs, z in ((1, zz[:, :PPY]), (3, zz)):
            ft.append({"returns": kind, "years": yrs, "sharpe": 1.0, "vol": 0.05, "p_touch_5pct": touch_prob(z, 1.0, 0.05, 0.05), "p_touch_7_5pct": touch_prob(z, 1.0, 0.05, 0.075)})
    ftd = pd.DataFrame(ft)
    save_csv("dd_fat_tails", ftd)

    # Part F: firm breadth [MATH]
    fb = [{"pms": n, "rho": r, "firm_sharpe": 1.0 * np.sqrt(n / (1 + (n - 1) * r))} for n in (1, 10, 50, 100) for r in (0.0, 0.05, 0.1, 0.3)]
    save_csv("dd_firm_breadth", pd.DataFrame(fb))

    # Part G: keep rate [MATH]
    kr = [{"net_target_pct": net, "keep_rate": k, "gross_needed_pct": net / k} for net in (6, 8, 10) for k in (0.41, 0.54)]
    save_csv("dd_keep_rate", pd.DataFrame(kr))

    out.update({"touch": rows, "ratio": rb, "vol_budget": vb, "state_machine": sm, "fat_tails": ft, "firm_breadth": fb, "keep_rate": kr})
    save_json("dd_summary", out)
    pd.set_option("display.width", 200)
    print(tp.round(4).to_string())
    print("max |diff| vs R3 (5%):", out["max_abs_diff_vs_r3_5pct"], "MC se max", out["max_mc_se"])
    print(rbd.round(3).to_string())
    print(out["ratio_invariance"])
    print(vbd.round(4).to_string())
    print(smd.round(3).to_string())
    print(ftd.round(3).to_string())
    print(pd.DataFrame(fb).round(2).to_string())


if __name__ == "__main__":
    main()
