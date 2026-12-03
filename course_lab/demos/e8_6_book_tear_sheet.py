"""E8.6 lab: build the one-page tear sheet of a three-sleeve book, from the daily returns file, with your own toolkit.

Run (numpy + pandas; QuantStats is optional and only used in Part 5):
    python3 course_lab/demos/e8_6_book_tear_sheet.py
    # with the QuantStats cross-check:
    uv run --no-project --python 3.12 --with numpy --with pandas==3.0.5 --with quantstats python course_lab/demos/e8_6_book_tear_sheet.py

Input   course_lab/outputs/L1/e8/book_daily_returns.csv   (written by course_lab/experiments/e8_allocation.py)
Golden  course_lab/outputs/L1/e8/book_tear_sheet.json      (every number below must reproduce it, or the lab fails)

Part 1  headline numbers per sleeve and for the book (quantkit.tear_sheet, Y01-Y12, start = 252)
Part 2  correlation, raw and after removing the market; the share of risk each sleeve really carries
Part 3  costs: gross vs net, costs as a share of gross, and the 2x-cost stress
Part 3b drawdowns: the book's own yellow / orange / red lines from the E8.4 policy, and the 45-day crash window
Part 4  the predicted-vs-realised volatility log (the start of the A7.4 log)
Part 5  the page itself, capacity caveat FIRST; then a QuantStats cross-check (they agree today; QuantStats is pre-1.0, so pin its version and keep this check in CI)
Simulated data. Spread-only costs, no market impact. Not investment advice.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / "toolkit")]
import quantkit as qk  # noqa: E402

START = 252
OUT = LAB / "outputs" / "L1" / "e8"
SLEEVES = ["momentum", "trend", "market"]
d = pd.read_csv(OUT / "book_daily_returns.csv", index_col="day")
gold = json.loads((OUT / "book_tear_sheet.json").read_text())
ev = d.iloc[START:]
print(f"loaded {len(d)} days; scoring the last {len(ev)} (Y01-Y12)\n")

# ----------------------------------------------------------------------------------------------
print("PART 1: headline numbers (net of costs), checked against the golden file")
net = {"momentum": d["momentum_net"], "trend": d["trend_net"], "market": d["market"], "BOOK": d["book_net"]}
print(f"  {'':<10}{'Sharpe':>7}{'CAGR':>8}{'vol':>7}{'maxDD':>8}{'underwater':>12}{'$1 ->':>8}   matches golden file")
for name, s in net.items():
    ts = qk.tear_sheet(s.fillna(0.0).to_numpy(), start=START)
    want = gold["headline_net"] if name == "BOOK" else gold["sleeves_net"][name]
    print(f"  {name:<10}{ts['sharpe']:>7.2f}{ts['cagr_pct']:>7.1f}%{ts['vol_pct']:>6.1f}%{ts['max_dd_pct']:>7.1f}%{ts['longest_underwater_days']:>10} d{ts['final_wealth']:>8.3f}   {ts == want}")

# ----------------------------------------------------------------------------------------------
print("\nPART 2: correlation and where the risk really is")
R = ev[["momentum_net", "trend_net", "market"]].rename(columns=lambda c: c.replace("_net", ""))
corr = R.corr().round(2)
print(corr.to_string())
m = R["market"].to_numpy()
resid = {s: R[s].to_numpy() - np.cov(R[s], m)[0, 1] / m.var(ddof=1) * m for s in ("momentum", "trend")}
print("  after removing the market (momentum vs trend):", round(float(np.corrcoef(resid["momentum"], resid["trend"])[0, 1]), 2),
      "  (raw trend vs market:", corr.loc["trend", "market"], ")")
contrib = np.column_stack([ev[f"w_{s}"] * ev[c].fillna(0.0) for s, c in zip(SLEEVES, ["momentum_net", "trend_net", "market"])])
book = contrib.sum(axis=1)
shares = np.array([np.cov(contrib[:, i], book)[0, 1] for i in range(3)]) / book.var(ddof=1)
avg_w = ev[["w_momentum", "w_trend", "w_market"]].mean().to_numpy()
print("  average weights (capital):", dict(zip(SLEEVES, np.round(avg_w * 100, 1).tolist())), "%")
print("  share of realised variance:", dict(zip(SLEEVES, np.round(shares * 100, 1).tolist())), "%   (sums to", round(float(shares.sum() * 100), 1), ")")
print("  trend + market together = ONE equity-beta bet carrying", round(float((shares[1] + shares[2]) * 100), 1), "% of the risk")
print("  matches golden file:", {s: round(float(shares[i] * 100), 1) for i, s in enumerate(SLEEVES)} == gold["realised_risk_share_pct"])

# ----------------------------------------------------------------------------------------------
print("\nPART 3: costs (half-spread only: no market impact, no financing, no fees)")
gross_book, net_book = ev["book_gross"].to_numpy(), ev["book_net"].to_numpy()
gross_mean, drag = gross_book.mean() * 252 * 100, (gross_book - net_book).mean() * 252 * 100
print(f"  book gross return {gross_mean:.2f}%/yr, costs {drag:.2f}%/yr = {100 * drag / gross_mean:.1f}% of gross;  gross Sharpe {qk.sharpe(gross_book):.2f} -> net {qk.sharpe(net_book):.2f}")
stress = 2 * net_book - gross_book                                   # costs are linear in the multiple: net(2x) = gross - 2 x cost
print(f"  2x costs, SAME weights: Sharpe {qk.sharpe(stress):.2f};  the experiment re-estimates the weights at 2x costs: {gold['costs']['book_net_sharpe_at_2x_sleeve_costs']}")
print("  matches golden file:", round(gross_mean, 2) == gold["costs"]["book_gross_mean_return_pct_per_year"] and round(drag, 2) == gold["costs"]["book_cost_drag_pct_per_year"])

# ----------------------------------------------------------------------------------------------
print("\nPART 3b: drawdowns against the book lines of the E8.4 policy, and the crash window")
dd = qk.drawdown_series(net_book)
lines = {"yellow": -10, "orange": -15, "red": -19}                   # book levels from the E8.4 policy file
for name, pct in lines.items():
    below = dd * 100 <= pct
    print(f"  {name:<7}{pct:>4}% : days below {int(below.sum()):>3}" + (f", first on evaluation day {int(np.argmax(below)) + 1}" if below.any() else ", never touched"))
print(f"  worst drawdown {dd.min() * 100:.1f}%")
crash = d.iloc[1335:1380]                                            # the 45-day synthetic crash window (full-sample index)
print(f"  crash window: book {((1 + crash['book_net']).prod() - 1) * 100:+.1f}%   momentum {((1 + crash['momentum_net']).prod() - 1) * 100:+.1f}%   trend {((1 + crash['trend_net']).prod() - 1) * 100:+.1f}%   market {((1 + crash['market']).prod() - 1) * 100:+.1f}%")
print("  matches golden file:", round(((1 + crash['book_net']).prod() - 1) * 100, 1) == gold["crash_window"]["book_return_pct"])

# ----------------------------------------------------------------------------------------------
print("\nPART 4: predicted vs realised volatility, one row per quarter (first 5 and last 3 of the log)")
X = d[["momentum_net", "trend_net", "market"]]
rows = []
for t in range(START, len(d) - 63, 63):
    cov = X.iloc[t - 252:t].cov().to_numpy()                          # information up to yesterday only
    w = d[["w_momentum", "w_trend", "w_market"]].iloc[t].to_numpy()
    pred = math.sqrt(float(w @ cov @ w) * 252)
    real = float(d["book_net"].iloc[t:t + 63].std(ddof=1) * math.sqrt(252))
    rows.append((f"Y{((t - START) // 252) + 1:02d}-Q{(((t - START) % 252) // 63) + 1}", pred * 100, real * 100, real / pred))
log = pd.DataFrame(rows, columns=["quarter", "predicted_%", "realised_%", "ratio"]).set_index("quarter").round(2)
print(pd.concat([log.head(5), log.tail(3)]).to_string())
ratios = log["ratio"]
print(f"  {len(log)} quarters: mean ratio {ratios.mean():.2f}, median {ratios.median():.2f}, range {ratios.min():.2f} to {ratios.max():.2f}; realised above predicted in {int((ratios > 1).sum())} quarters")
print("  matches golden file:", round(float(ratios.mean()), 2) == gold["risk_log_summary"]["mean_ratio_realised_over_predicted"])

# ----------------------------------------------------------------------------------------------
print("\nPART 5: page one")
cap = gold["capacity"]["momentum_sleeve"]
ts = qk.tear_sheet(net_book, start=0)
print("  " + "=" * 96)
print("  CAPACITY CAVEAT (read this first). Costs here are half-spread only: NO market impact.")
print(f"  The momentum sleeve is the limit: at about ${cap['aum_musd_where_1_in_20_trades_exceeds_10pct_of_adv']}m of sleeve capital, 1 trade in 20 is over 10% of that stock's daily volume.")
print(f"  At the risk-parity weights ({gold['avg_weights_pct']['momentum']}% of capital) the book ceiling is about ${gold['book_aum_ceiling_musd_1_in_20_trades_over_10pct_adv']}m. Past that, this tear sheet does not apply.")
print("  " + "-" * 96)
print(f"  RISK-PARITY BOOK  net Sharpe {ts['sharpe']}  CAGR {ts['cagr_pct']}%  vol {ts['vol_pct']}%  max drawdown {ts['max_dd_pct']}%  longest underwater {ts['longest_underwater_days']} days  $1 -> ${ts['final_wealth']}")
print(f"  Costs {drag:.2f}%/yr = {100 * drag / gross_mean:.0f}% of gross.  2x-cost net Sharpe {gold['costs']['book_net_sharpe_at_2x_sleeve_costs']}.  Risk: momentum {shares[0]*100:.0f}% / trend {shares[1]*100:.0f}% / market {shares[2]*100:.0f}% (trend+market = one bet)")
print(f"  Spec: daily, 252/yr, ddof=1, compounded, drawdown peak includes the starting $1, rf=0, Y01-Y12 (3,024 days), quantkit.py")
print("  " + "=" * 96)

try:
    import quantstats as qs
except ImportError:
    print("\n  (QuantStats not installed: skipping the cross-check. Add --with quantstats to run it.)")
    sys.exit(0)
print("\n  QuantStats cross-check on the same 3,024 book returns (synthetic business-day calendar from 2012-01-02)")
dates = pd.bdate_range("2012-01-02", periods=len(d))
s = pd.Series(net_book, index=dates[START:])
print(f"  {'':<22}{'quantkit':>10}{'QuantStats':>12}")
print(f"  {'Sharpe':<22}{qk.sharpe(net_book):>10.2f}{float(qs.stats.sharpe(s)):>12.2f}")
print(f"  {'max drawdown':<22}{qk.max_drawdown(net_book):>10.1%}{float(qs.stats.max_drawdown(s)):>12.1%}")
print(f"  {'CAGR':<22}{qk.cagr(net_book):>10.1%}{float(qs.stats.cagr(s)):>12.1%}")
print(f"  {'volatility (annual)':<22}{qk.annualized_vol(net_book):>10.1%}{float(qs.stats.volatility(s)):>12.1%}")
agree = (abs(qk.sharpe(net_book) - float(qs.stats.sharpe(s))) < 0.005 and abs(qk.max_drawdown(net_book) - float(qs.stats.max_drawdown(s))) < 0.0005
         and abs(qk.cagr(net_book) - float(qs.stats.cagr(s))) < 0.0005 and abs(qk.annualized_vol(net_book) - float(qs.stats.volatility(s))) < 0.0005)
print(f"  QuantStats {qs.__version__}: all four agree to the printed precision: {agree}. Pin the version and keep this check in CI: if a release moves a definition it goes red.")

# QuantStats' HTML report: the benchmark is a Series you pass in. A ticker string would make it download data.
import tempfile
out_html = Path(tempfile.gettempdir()) / "mini_book_quantstats.html"
bench = pd.Series(ev["market"].to_numpy(), index=dates[START:], name="market")
qs.reports.html(s, benchmark=bench, title="Mini book (simulated)", output=str(out_html))
print(f"  QuantStats HTML report written ({out_html.stat().st_size / 1e6:.1f} MB), benchmark passed in as a Series: no download, no ticker.")
