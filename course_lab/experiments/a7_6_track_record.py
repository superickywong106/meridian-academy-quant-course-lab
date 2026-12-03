"""A7.6 Allocator-grade: how much live record is evidence? Time-to-evidence, power, trial counts, and the live candidate's own record.

Run (about 20 seconds, deterministic, numpy + pandas only):
    python3 course_lab/experiments/a7_6_track_record.py

Part A  [MATH, R3 10.4] t = S sqrt(Y) for independent annual returns. Years needed for t = 2 at true Sharpe S: (2/S)^2. Realised Sharpe needed after Y years: 2/sqrt(Y).
Part B  Monte Carlo (normal daily returns, 20,000 paths, rng seed 3): P(t-stat >= 2 after Y years) for a manager whose TRUE Sharpe is S. This is power:
        a true Sharpe-1 manager shown to an allocator after one year clears t = 2 only some of the time.
Part C  false positives: P(observed Sharpe > 1 in a 2-year backtest) for zero-skill strategies, and for the best of N independent zero-skill variants
        (N = 1, 7, 20, 100), plus E[max observed Sharpe]. Our own simulation of the logic behind R5 F056 (Bailey, Borwein, Lopez de Prado, Zhu), not a reproduction of it.
Part D  the live candidate (A1 book, seed 3, net of spread costs, desk BufferedDecile 21 days / buffer 1.0): for every start day in Y01-Y08 the t-stat of the first Y years
        of that start; the share of start days with t >= 2 after 1, 2, 3, 4 years, and the distribution of years until t first reaches 2. One path of 12 years: the
        sampling error is the point.

Outputs (course_lab/outputs/L3/a7/): tr_years_needed.csv tr_power.csv tr_trials.csv tr_live_book.csv tr_summary.json
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a7_common import *  # noqa: E402,F401,F403
from i7_common import momentum_scores, setup  # noqa: E402
from factory import FactoryConfig, GTMExecution  # noqa: E402
from desk.book import BufferedDecile  # noqa: E402
from a5_common import _Ctx  # noqa: E402

warnings.filterwarnings("ignore")
NP = 20000


def main():
    rng = np.random.default_rng(3)
    out = {"fixed_clock": FIXED_CLOCK(), "seed": 3}
    # A
    ya = pd.DataFrame([{"years_of_live_data": y, "realised_sharpe_for_t2": 2 / np.sqrt(y)} for y in (1, 2, 3, 4, 5, 10)])
    yb = pd.DataFrame([{"true_sharpe": s, "years_for_t2": (2 / s) ** 2} for s in (0.5, 1.0, 1.5, 2.0)])
    save_csv("tr_years_needed", pd.concat([ya.assign(table="realised_needed"), yb.assign(table="years_needed")], ignore_index=True))
    # B
    z = rng.standard_normal((NP, 10 * PPY))
    rows = []
    for s in (0.0, 0.5, 1.0, 1.5, 2.0):
        for y in (1, 2, 3, 4, 5, 10):
            n = y * PPY
            x = s / PPY + z[:, :n] / np.sqrt(PPY)
            sh = x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(PPY)
            t = sh * np.sqrt(y)
            rows.append({"true_sharpe": s, "years": y, "p_t_ge_2": float((t >= 2).mean()), "mean_observed_sharpe": float(sh.mean()), "sd_observed_sharpe": float(sh.std())})
    pw = pd.DataFrame(rows)
    save_csv("tr_power", pw)
    # C
    two = 2 * PPY
    shs = np.empty((NP, 100))
    for j in range(100):
        x = rng.standard_normal((NP, two)) / np.sqrt(PPY)
        shs[:, j] = x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(PPY)
    tr = []
    for n in (1, 7, 20, 100):
        best = shs[:, :n].max(axis=1)
        tr.append({"variants_tried": n, "p_best_sharpe_gt_1": float((best > 1).mean()), "expected_best_sharpe": float(best.mean()), "backtest_years": 2})
    trd = pd.DataFrame(tr)
    save_csv("tr_trials", trd)
    # D
    g, panel = setup()
    scores = momentum_scores(panel)
    W = BufferedDecile(0.1, 21, 1.0, 2.0).weights(_Ctx(panel.pit), scores)
    net = GTMExecution().run(panel, W, FactoryConfig(cost_mult=1.0)).net
    live, first = [], []
    for s in range(START, START + 8 * 252, 5):
        res = {"start_day": s}
        found = None
        for d in range(21, 6 * 252, 21):
            x = net[s:s + d]
            t = x.mean() / x.std(ddof=1) * np.sqrt(d)
            if found is None and t >= 2:
                found = d / 252
        res["years_to_first_t2"] = found
        for y in (1, 2, 3, 4):
            x = net[s:s + y * 252]
            res[f"t_{y}y"] = float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))
        live.append(res)
    ld = pd.DataFrame(live)
    summ = [{"years": y, "share_starts_t_ge_2": float((ld[f"t_{y}y"] >= 2).mean()), "median_t": float(ld[f"t_{y}y"].median()), "p10_t": float(ld[f"t_{y}y"].quantile(0.1)),
             "p90_t": float(ld[f"t_{y}y"].quantile(0.9))} for y in (1, 2, 3, 4)]
    sd = pd.DataFrame(summ)
    sd["share_starts_never_t2_within_6y"] = float(ld["years_to_first_t2"].isna().mean())
    sd["median_years_to_first_t2"] = float(ld["years_to_first_t2"].median())
    save_csv("tr_live_book", sd)
    out.update({"years_needed": yb.to_dict("records"), "realised_needed": ya.to_dict("records"), "power": rows, "trials": tr, "live": summ,
                "live_net_sharpe_full": ann_sharpe(net), "share_never_t2": float(ld["years_to_first_t2"].isna().mean()),
                "median_years_to_t2": float(ld["years_to_first_t2"].median())})
    save_json("tr_summary", out)
    pd.set_option("display.width", 200)
    print(ya.round(2).to_string()); print(yb.round(2).to_string())
    print(pw.pivot(index="years", columns="true_sharpe", values="p_t_ge_2").round(3).to_string())
    print(trd.round(3).to_string())
    print(sd.round(3).to_string())
    print("full-sample net Sharpe", out["live_net_sharpe_full"])


if __name__ == "__main__":
    main()
