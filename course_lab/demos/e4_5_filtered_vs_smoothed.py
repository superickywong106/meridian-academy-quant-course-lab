"""E4.5 demo: a standard two-state regime model, and what "smoothed" probabilities know that you could not.

Run (numpy + pandas + statsmodels; about 8 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with statsmodels \
        python course_lab/demos/e4_5_filtered_vs_smoothed.py

Tested with Python 3.12.3, numpy 2.5.4, pandas 3.0.5, statsmodels 0.15.0. Input: the Ground-Truth Market's daily return
(g.mkt), seed 3, evaluation years Y01-Y12 (3,024 days).
Part 1: stationarity (ADF test) and "which regimes can you forecast?". Part 2: MarkovRegression with two regimes and switching
variance, fitted ONCE on all 3,024 days (so its PARAMETERS see the future, which is the point of lesson E4.5's warning),
then the two kinds of regime probability it hands back:
  smoothed_marginal_probabilities  uses every day, before AND after t
  filtered_marginal_probabilities  uses days up to t only
The seven days are the ones that fell more than 4 sigma (lesson E4.1, outputs/L1/e4/tails_days_beyond_4sigma.csv).
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def main():
    import gtm
    r = gtm.generate().mkt[252:]

    # ---- part 1: what is stationary, and what can be forecast? -------------------------------------
    print("ADF test (p-value; small = stationary):")
    print(f"  log price (wealth)  p = {adfuller(np.log(np.cumprod(1 + r)))[1]:.2f}")
    print(f"  daily returns       p = {adfuller(r)[1]:.4f}")
    blk = r[: len(r) // 20 * 20].reshape(-1, 20)
    vol, ret = blk.std(axis=1, ddof=1), np.prod(1 + blk, axis=1) - 1
    print("Does this month tell you about next month? (151 non-overlapping 20-day blocks; each correlation has a standard error near 0.08)")
    print(f"  volatility -> next volatility: {np.corrcoef(vol[:-1], vol[1:])[0, 1]:.2f}")
    print(f"  return     -> next return    : {np.corrcoef(ret[:-1], ret[1:])[0, 1]:.2f}")

    # ---- part 2: the regime model --------------------------------------------------------------------
    res = MarkovRegression(100 * pd.Series(r), k_regimes=2, trend="c", switching_variance=True).fit()
    stress = int(np.argmax([res.params[f"sigma2[{k}]"] for k in range(2)]))      # the higher-variance state
    calm = 1 - stress
    smoothed = res.smoothed_marginal_probabilities[stress].to_numpy()             # uses ALL the data, past and future
    filtered = res.filtered_marginal_probabilities[stress].to_numpy()             # uses data up to today only
    print("\nTwo-state model fitted on all 3,024 days:")
    for name, k in [("calm", calm), ("stress", stress)]:
        mu, s2 = res.params[f"const[{k}]"], res.params[f"sigma2[{k}]"]
        print(f"  {name:<6} mean {mu:+.3f}%/day   volatility {np.sqrt(s2 * 252):.1f}%/yr")
    print(f"  share of days with P(stress) > 0.5: smoothed {np.mean(smoothed > 0.5):.1%}, filtered {np.mean(filtered > 0.5):.1%}")

    days = pd.read_csv(os.path.join(HERE, "..", "outputs", "L1", "e4", "tails_days_beyond_4sigma.csv"))
    sd = r.std()
    idx = np.flatnonzero(r < -4 * sd)
    print("\nP(stress) on the DAY BEFORE each of the seven worst days:")
    print("  year  return    smoothed  filtered")
    for i, y in zip(idx, days["eval_year"]):
        print(f"  {y}  {r[i]:>7.2%}   {smoothed[i - 1]:>6.2f}    {filtered[i - 1]:>6.2f}")
    print(f"  average       {smoothed[idx - 1].mean():>14.2f}    {filtered[idx - 1].mean():>6.2f}")
    print("\nHow well does today's P(stress) predict TOMORROW's absolute return? (correlation)")
    print(f"  smoothed {np.corrcoef(smoothed[:-1], np.abs(r[1:]))[0, 1]:.2f}   filtered {np.corrcoef(filtered[:-1], np.abs(r[1:]))[0, 1]:.2f}")
    print("  The smoothed line 'knows' about the storm because it has read the days after it.")


if __name__ == "__main__":
    main()
