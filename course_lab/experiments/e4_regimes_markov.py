"""E4.5 experiment (statsmodels part): smoothed vs filtered regime probabilities on the Ground-Truth Market.

Run (needs statsmodels, so use uv; about 10 s):
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with scipy --with statsmodels \
        python course_lab/experiments/e4_regimes_markov.py

Tested with Python 3.12.3, numpy 2.5.4, pandas 3.0.5, statsmodels 0.15.0. Same model and numbers as
course_lab/demos/e4_5_filtered_vs_smoothed.py; this file saves them as chart data for lesson E4.5.
Writes to course_lab/outputs/L1/e4/ :
  regimes_markov_summary.json    fitted two-state model, stationarity tests, forecastability of volatility vs direction,
                                 smoothed vs filtered P(stress) on the day before the seven worst days
  regimes_markov_worst_days.csv  the seven days with both probabilities
  regimes_markov_monthly.csv     month-end market wealth and the month's average P(stress), smoothed and filtered

MarkovRegression(2 regimes, switching variance) is fitted ONCE on all 3,024 evaluation days, so even the filtered line has
parameters that saw the future. Only the PROBABILITIES differ: smoothed uses every day, filtered uses days up to t.
"""
import json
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
OUT = os.path.join(HERE, "..", "outputs", "L1", "e4")


def main():
    import gtm
    r = gtm.generate().mkt[252:]
    sd = r.std()

    adf_price = float(adfuller(np.log(np.cumprod(1 + r)))[1])
    adf_ret = float(adfuller(r)[1])
    blk = r[: len(r) // 20 * 20].reshape(-1, 20)
    vol, ret = blk.std(axis=1, ddof=1), np.prod(1 + blk, axis=1) - 1
    corr_vol, corr_ret = float(np.corrcoef(vol[:-1], vol[1:])[0, 1]), float(np.corrcoef(ret[:-1], ret[1:])[0, 1])

    res = MarkovRegression(100 * pd.Series(r), k_regimes=2, trend="c", switching_variance=True).fit()
    stress = int(np.argmax([res.params[f"sigma2[{k}]"] for k in range(2)]))
    calm = 1 - stress
    sm = res.smoothed_marginal_probabilities[stress].to_numpy()
    fl = res.filtered_marginal_probabilities[stress].to_numpy()

    idx = np.flatnonzero(r < -4 * sd)
    days = pd.read_csv(os.path.join(OUT, "tails_days_beyond_4sigma.csv"))
    rows = [{"eval_year": y, "return_pct": round(float(r[i] * 100), 2), "p_stress_day_before_smoothed": round(float(sm[i - 1]), 2),
             "p_stress_day_before_filtered": round(float(fl[i - 1]), 2), "p_stress_same_day_filtered": round(float(fl[i]), 2)}
            for i, y in zip(idx, days["eval_year"])]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "regimes_markov_worst_days.csv"), index=False)

    ends = np.arange(20, len(r), 21)
    wealth = np.cumprod(1 + r)
    n_m = len(ends)
    mon = pd.DataFrame({"market_wealth": wealth[ends],
                        "avg_p_stress_smoothed": [sm[e - 20:e + 1].mean() for e in ends],
                        "avg_p_stress_filtered": [fl[e - 20:e + 1].mean() for e in ends]})
    mon.index = [f"Y{(i // 12) + 1:02d}-M{(i % 12) + 1:02d}" for i in range(n_m)]
    mon.index.name = "month"
    mon.round(4).to_csv(os.path.join(OUT, "regimes_markov_monthly.csv"))

    summary = {
        "model": "statsmodels MarkovRegression, 2 regimes, trend='c', switching_variance=True, fitted once on 3,024 days of the market (returns x 100)",
        "calm": {"mean_pct_per_day": round(float(res.params[f"const[{calm}]"]), 3), "vol_pct_per_year": round(float(np.sqrt(res.params[f"sigma2[{calm}]"] * 252)), 1)},
        "stress": {"mean_pct_per_day": round(float(res.params[f"const[{stress}]"]), 3), "vol_pct_per_year": round(float(np.sqrt(res.params[f"sigma2[{stress}]"] * 252)), 1)},
        "share_of_days_p_stress_above_half": {"smoothed": round(float(np.mean(sm > 0.5)), 3), "filtered": round(float(np.mean(fl > 0.5)), 3)},
        "adf_p_value": {"log_price": round(adf_price, 2), "daily_returns": round(adf_ret, 4)},
        "next_block_correlation_20d": {"volatility": round(corr_vol, 2), "return": round(corr_ret, 2), "blocks": int(len(vol)),
                                       "approx_standard_error": round(1 / np.sqrt(len(vol) - 1), 2)},
        "seven_worst_days": rows,
        "average_p_stress_day_before": {"smoothed": round(float(sm[idx - 1].mean()), 2), "filtered": round(float(fl[idx - 1].mean()), 2)},
        "corr_with_next_day_abs_return": {"smoothed": round(float(np.corrcoef(sm[:-1], np.abs(r[1:]))[0, 1]), 2),
                                          "filtered": round(float(np.corrcoef(fl[:-1], np.abs(r[1:]))[0, 1]), 2)},
        "note": "Even the filtered line uses parameters fitted on all the data; only the probabilities are causal.",
    }
    with open(os.path.join(OUT, "regimes_markov_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps({k: summary[k] for k in ["calm", "stress", "share_of_days_p_stress_above_half", "adf_p_value", "next_block_correlation_20d",
                                              "average_p_stress_day_before", "corr_with_next_day_abs_return"]}, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
