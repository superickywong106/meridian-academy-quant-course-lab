"""E4.2 demo: a trial counter and the hurdle it implies. N goes on page one.

Run (standard library + numpy; about 3 s):
    python3 course_lab/demos/e4_2_trial_counter.py

The demo plays Alex running 20 variants, then the analyst running 1,000, on the zero-skill coin-flip timing strategies of
outputs/L1/random_strategies.json (seed 11, rebuilt below). It writes its trial log to a temporary folder, not to the repo.
Hurdle = two-sided 5% Bonferroni: t >= Phi^-1(1 - 0.025 / N). That is the simplest honest correction, not the only one.
"""
import csv
import math
import os
import sys
import tempfile
import time
from statistics import NormalDist

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


# ---------------------------------------------------------------- the code on screen
class TrialLog:
    """Append-only trial counter: one row per variant tried, failures included."""

    def __init__(self, path="results/trials.csv"):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:                    # created once, never rewritten
                csv.writer(f).writerow(["utc_time", "idea", "config", "sharpe"])

    def add(self, idea, config, sharpe):
        with open(self.path, "a", newline="") as f:                   # "a" = append. Never "w".
            csv.writer(f).writerow([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), idea, config, round(float(sharpe), 4)])

    def n(self, idea):
        with open(self.path, newline="") as f:
            return sum(1 for row in csv.DictReader(f) if row["idea"] == idea)


def hurdle_t(n_tries):
    return NormalDist().inv_cdf(1 - 0.025 / n_tries)                  # t you need if you tried n_tries things


def report(best_sharpe, years, n_tries):
    t, need = best_sharpe * math.sqrt(years), hurdle_t(n_tries)
    return (f"Sharpe {best_sharpe:.2f} (best of {n_tries}) | t {t:.2f} | needs {need:.2f} "
            f"| Sharpe needed {need / math.sqrt(years):.2f} -> {'PASS' if t >= need else 'FAIL'}")
# ---------------------------------------------------------------- end of the code on screen


def coin_flip_sharpes():
    import gtm
    g = gtm.generate()
    rng = np.random.default_rng(11)
    T = len(g.mkt)
    m = g.mkt[T - 5 * 252:T]
    out = []
    for _ in range(1000):
        flips = rng.random(len(m)) < 1 / 20
        side = np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) * (1 if rng.random() < 0.5 else -1)
        x = side[:-1] * m[1:]
        out.append(x.mean() / x.std() * math.sqrt(252))
    return np.array(out), (len(m) - 1) / 252


def main():
    sh, years = coin_flip_sharpes()
    with tempfile.TemporaryDirectory() as d:
        log = TrialLog(os.path.join(d, "results", "trials.csv"))
        for i in range(20):                                           # Alex tries 20 variants
            log.add("coin_flip_timing", f"variant_{i + 1:03d}", sh[i])
        print("log header and first rows (time column dropped here so the output is stable):")
        for row in open(log.path).read().splitlines()[:3]:
            print(row.split(",", 1)[1])
        print(f"rows for this idea: N = {log.n('coin_flip_timing')}")
        print(report(sh[:20].max(), years, log.n("coin_flip_timing")))
        print(report(sh[:20].max(), years, 1), "   <- the same number with N hidden")
        for i in range(20, 1000):                                     # the analyst tries all 1,000
            log.add("coin_flip_timing", f"variant_{i + 1:03d}", sh[i])
        print(report(sh.max(), years, log.n("coin_flip_timing")))
    print("hurdles:", {n: round(hurdle_t(n), 2) for n in (1, 10, 20, 100, 1000)})


if __name__ == "__main__":
    main()
