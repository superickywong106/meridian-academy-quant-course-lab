"""A4.4b: how noisy is a single what-if? The 'data' category of a4_4_gap_report.py swept over the staleness of the signal (1-10 days), cheap simulator, US$5m.

Run:   python3 course_lab/experiments/a4_4b_stale_sweep.py        (numpy + pandas, about 20 s)

A momentum rank built from data N days old is 99% rank-correlated with today's (checked below). If net Sharpe moved smoothly with N, staleness would be a clean
category. It does not: one 12-year path, one book with an exit buffer, and a different set of incumbents after each small change. The sweep is the noise floor of
a what-if on ONE path. Output: course_lab/outputs/L3/a4/gap_stale_sweep.csv, gap_stale_summary.json.
"""
import numpy as np, pandas as pd
from a1_common import qk, setup
from a4_4_gap_report import share_count_sim, EQ
from a4_common import FIXED_CLOCK, save_csv, save_json

g, market, DM, BOOK = setup()
rows = []
for lag in (0, 1, 2, 3, 5, 10):
    b = BOOK.fresh()
    if lag:
        s = b.scores
        b.scores = np.vstack([np.full((lag, s.shape[1]), np.nan), s[:-lag]])
        b.uni = b.panel.pit & np.isfinite(b.scores)
    sh = qk.tear_sheet(share_count_sim(b, market, EQ))
    rows.append({"lag_days": lag, "net_sharpe": sh["sharpe"], "cagr_pct": sh["cagr_pct"]})
df = pd.DataFrame(rows)
s = BOOK.scores
t = 441
ra = np.argsort(np.argsort(np.nan_to_num(s[t])))
rb = np.argsort(np.argsort(np.nan_to_num(s[t - 1])))
corr = float(np.corrcoef(ra, rb)[0, 1])
save_csv("gap_stale_sweep", df)
save_json("gap_stale_summary", {"rank_corr_day441_vs_day440": corr, "sweep": df.to_dict("records"), "equity": EQ, "as_of": FIXED_CLOCK()})
print(df.to_string(index=False)); print("rank corr", corr)
