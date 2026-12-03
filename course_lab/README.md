# course_lab — the Ground-Truth Market

Student install, license, and smoke-check instructions live in the **lab root** README: see [`../README.md`](../README.md). The lab root is the parent of this `course_lab/` folder — the directory where `README.md` and `course_lab/` are both visible. Run install and `python3 course_lab/...` commands from that parent, not from inside `course_lab/`.

Every chart number tagged **[SIM]** in the quant course scripts comes from this folder. Students get the same code, so they can reproduce any figure on screen. The marketing line is: *"every number in this course is reproducible."*

## Why a synthetic market?
In real data nobody knows the true edge, so nobody can *prove* which backtest is lying. The Ground-Truth Market (GTM) is a simulated equity market with **exactly two planted effects**:

| Planted effect | Parameter | Behaviour |
|---|---|---|
| Slow momentum (returns from t−125 to t−5 predict the next days) | `k_mom = 0.002` | Small, persistent, fairly cheap to trade, so it survives realistic costs (net Sharpe ≈ 0.5) |
| 5-day reversal | `k_rev = 0.010` | Bigger gross effect, but fast and costly, so it dies after costs |

Anything else a backtest "finds" is an artifact by construction. That is what lets the course show students exactly which mistakes manufacture fake edges.

## Realism features
- Fat tails (Student-t, df = 4)
- Volatility clustering
- One synthetic crash in year 5
- 10 sectors
- Betas around 1
- Overnight vs intraday returns, so T+1 execution can be modelled at the next open
- IPOs, distress delistings (−50% final day) and takeovers (+30% final day)
- 2-for-1 splits, with vendor-style back-adjusted prices
- A half-spread cost model driven by market cap

## Integrity notes (also good teaching material)
- **Seed choice is rule-based, not cherry-picked.** The canonical seed (3) is the one whose realized market Sharpe (0.50) equals the mean across 40 seeds. See `outputs/L1/parallel_universes.json`.
- **The simulator's own bug was caught.** The first draft gave equal-weight portfolios a fake ~4%/yr premium from the log-return convexity term (½σ²). It was fixed by giving every noise term zero expected *simple* return. This is a real example of a hidden simulator bias.
- **Momentum strength is calibrated to evidence.** `k_mom` was lowered from 0.003 to 0.002 so the momentum long-short has a realistic net Sharpe of about 0.5, in line with published momentum estimates, instead of about 1.0.
- **Synthetic labels only.** Dates use a synthetic calendar (Y01–Y13) and stocks have numeric IDs. There are no real tickers and no real prices.

## Run
```bash
python3 course_lab/l1_experiments.py   # ~40 s, numpy + pandas only
```
Outputs go to `course_lab/outputs/L1/` (this folder's `outputs/L1/`) as JSON (headline numbers) and CSV (chart series). The key numbers are summarised in `outputs/L1/INDEX.md`.

## Disclaimer
This lab is educational. Every chart number it produces is **[SIM]** — simulated. It is not investment advice and not a promise of returns. Dates use a synthetic calendar (Y01–Y13). Stocks have numeric IDs. There are no real tickers and no real prices.

## Files
- `gtm.py`: market generator, the execution-timing model (`same_bar` bug, `t+1_close`, `t+1_open`, `t+2_open`), and stats helpers
- `strategies.py`: breakout ("Strategy Zero"), equal-weight, decile long-short, MA cross, time-series momentum
- `l1_experiments.py`: Course 1 (Foundations) experiments; writes `outputs/L1/`
- There is no `l2_experiments.py` or `l3_experiments.py`. Course 2 (Research Factory) lives in `experiments/i*.py`, `factory/`, `evalkit/`, and `outputs/L2/`. Course 3 (Live Desk) lives in `experiments/a*.py`, `desk/`, `riskdesk/`, and `outputs/L3/`. Lesson-sized walk-throughs are in `demos/`. See [`../README.md`](../README.md) and [`../LESSON_MAP.md`](../LESSON_MAP.md).
