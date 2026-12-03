# Level 1 simulation outputs — key numbers

Ground-Truth Market, canonical seed 3, 13 synthetic years of 252 trading days: Y00 is warm-up for look-backs; all stats and charts cover evaluation years Y01–Y12 (3,024 trading days). The synthetic crash sits in Y05. Every figure below is reproducible with `python3 course_lab/l1_experiments.py`.

- **strategy_zero** — Sharpe 2.47 (CAGR 56.8%, maxDD -19.5%, $1→$221.427) → T+1 0.6 → PIT 0.46 → net 0.01 (CAGR -1.4%, maxDD -58.1%). Market 0.5 (CAGR 7.5%). Turnover 43.1×/yr, cost drag 8.04%/yr.
- **lookahead_anatomy** — Strategy Zero (survivors, gross) Sharpe same-bar 2.47 / T+1 close 0.58 / T+1 open 0.6 / T+2 open 0.59; breakout-day return 218.2 bps vs day+1 3.7 bps (avg stock-day 4.7 bps; 152610 events).
- **survivorship** — 783 stocks ever listed, 500 on last day (36.1% missing from a survivor list; 151 distress, 132 takeovers). EW CAGR PIT 5.8% vs survivors 9.6% → +3.8%/yr fake; Sharpe 0.4 vs 0.6; maxDD -50.3% vs -42.0%.
- **real_edge_momentum** — 120/5 momentum L/S weekly: gross Sharpe 1.32 (CAGR 12.7%), net 0.54 (CAGR 4.8%, maxDD -16.0%), turnover 38.7×/yr; decile returns %/yr [-2.13, 4.9, 9.86, 9.95, 7.57, 6.84, 9.33, 7.78, 10.57, 11.69].
- **tplus_table** (gross Sharpe: same-bar / T+1 close / T+1 open / T+2 open): strategy_zero_breakout: 2.52 / 0.44 / 0.46 / 0.46; momentum_120_5_longshort: 1.41 / 1.34 / 1.32 / 1.39; reversal_5d_longshort: -53.16 / 1.05 / 0.66 / 0.51
- **cost_sensitivity** (Sharpe at 0×/1×/2×/3× costs; turnover ×/yr): strategy_zero_breakout: 0.46/0.01/-0.43/-0.87 (turnover 43.1×, 1× drag 8.04%/yr); momentum_120_5_weekly: 1.32/0.54/-0.23/-0.97 (turnover 38.7×, 1× drag 7.27%/yr); reversal_5d_daily: 0.66/-8.37/-17.21/-25.7 (turnover 410.8×, 1× drag 78.49%/yr)
- **edge_per_trade** (gross edge vs cost, bps per unit traded; break-even cost multiple): strategy_zero_breakout: 19.2 vs 18.7 bps, break-even 1.03×; momentum_120_5_weekly: 32.0 vs 18.8 bps, break-even 1.7×; reversal_5d_daily: 1.4 vs 19.1 bps, break-even 0.07×
- **adjusted_price_trap** — 'buy stocks < $15' monthly: as-of prices CAGR -0.1% Sharpe 0.09 vs vendor-adjusted CAGR 3.5% Sharpe 0.28; 15.8% of vendor-adjusted picks later split (vs 5.1% as-of).
- **random_strategies** — 1,000 zero-skill coin-flip timing strategies (5y): best Sharpe 1.69, 16 above 1.0, 155 above 0.5. 200 random 20-stock monkeys (12y): CAGR best 7.3% / median 1.2% / worst -6.0%.
- **parameter_mining** — 60 breakout combos (net, T+1, PIT): best in-sample L=120 H=20 Sharpe 0.17 → out-of-sample 0.36; rank corr IS vs OOS 0.98; median IS -0.54 / OOS -0.36.
- **ma_timing_grid** — 50 MA-crossover timing combos on the market: best IS fast=40 slow=200 Sharpe 0.83 → OOS 0.73 (buy&hold IS 0.33 / OOS 0.73); 52.0% beat buy&hold IS vs 20.0% OOS; rank corr 0.55.
- **sharpe_math** — P(losing year): SR0.5 30.9%, SR1 15.9%, SR2 2.3%. Years for t=2: SR0.5 16.0, SR1 4.0, SR2 1.0. 10y MC (vol 15%): median maxDD SR0.5 -30.4%, SR1 -23.0%, SR2 -15.6%; P(≥20% DD) SR1 69.8%; median longest underwater SR1 471 days.
- **sizing** — vol-targeting market: Sharpe 0.5→0.63, maxDD -46.9%→-26.7%, rolling vol range [7.4, 38.4]→[4.9, 17.1]; momentum Sharpe 0.54→0.53. Kelly (SR0.6, vol10%): full-Kelly leverage 6.0×; growth %/yr {'0.25x_kelly': 7.87, '0.5x_kelly': 13.5, '1.0x_kelly': 18.0, '1.5x_kelly': 13.5, '2.0x_kelly': 0.0, '2.5x_kelly': -22.5}; MC P(DD>50%): 0.5x_kelly 50.7%, 1.0x_kelly 99.6%, 2.0x_kelly 100.0%.
- **correlation_illusion** — raw corr breakout/MA 0.98, breakout/TSmom 0.99, each vs market 0.97/0.97/0.97; after removing market: 0.69/0.79.
- **var_tails** — market daily: normal 99% VaR -2.52%, breaches 40 vs 30.2 expected; worst day -10.83% (-9.9σ); days beyond 4σ: 7 (normal expects 0.096).
- **ml_shuffle_leak** — zero-predictability market, kNN: shuffled 5-fold corr 0.369 (R² 12.5%) vs chronological -0.015 (R² -16.5%).
- **llm_lookahead_sim** — stylized memorizing model: Sharpe before training cutoff 1.43 (CAGR 10.6%), after cutoff 0.38 (CAGR 2.2%).
- **parallel_universes** — same true market, 40 seeds × 12y: realized Sharpe mean 0.5 sd 0.3, range -0.24 to 1.06; 5 universes below 0.2, 8 above 0.8.

## Script-cited figures (E1.1–E1.4)

These numbers already live in the JSON/CSV files above. They are listed here so `INDEX.md` remains the [SIM] catalog for the finished scripts. Year-end wealth and calendar-year returns are year-end-to-year-end from the monthly curve CSVs, starting wealth = 1.0 at the start of Y01. Rounded the same way the scripts show them.

- **strategy_zero vols & wealth** — as-built vol 19.0%, market vol 17.4%; as-built maxDD -19.5%, T+1 open maxDD -42.0%, T+1 close maxDD -43.0% (`lookahead_anatomy.json`); market maxDD -46.9%. Final wealth of $1: as-built $221.427 (~$221), T+1 close $2.874 (~$2.87), T+1 open $2.998 (~$3.00), market $2.372 (~$2.37).
- **calendar_year_returns %** (as-built / market, Y01–Y12) — 53.0/-5.0, 90.0/33.6, 45.0/11.2, 27.0/-27.8, 40.2/-11.0, 115.3/45.0, 47.9/17.0, 27.8/-23.2, 55.8/21.1, 52.9/12.0, 90.7/37.6, 59.6/7.7. As-built losing years: 0/12 (the "twelve winning years" exception in E1.1). Market losing years: 4/12 (Y01 -5.0%, Y04 -27.8%, Y05 -11.0%, Y08 -23.2%).
- **calendar_year_end_wealth** (as-built / T+1 open / market) — Y01 1.53/1.08/0.95, Y02 2.91/1.39/1.27, Y03 4.22/1.54/1.41, Y04 5.36/1.24/1.02, Y05 7.51/1.11/0.91, Y06 16.16/1.64/1.31, Y07 23.91/1.87/1.54, Y08 30.55/1.42/1.18, Y09 47.59/1.68/1.43, Y10 72.78/1.95/1.60, Y11 138.75/2.71/2.20, Y12 221.43/3.00/2.37. T+1 losing years: 3/12 (Y04 -19.7%, Y05 -9.7%, Y08 -23.8%).
- **lookahead event_study days +2…+10** (bps) — 4.4, 3.3, 2.9, 5.4, 5.9, 4.8, 6.9, 6.0, 6.6 (day 0 = 218.2, day +1 = 3.7, avg stock-day 4.7; 152,610 events).
- **reversal_5d_daily CAGRs** (`cost_sensitivity.json`) — 0× (gross) +5.5%/yr, Sharpe 0.66; 1× (net) -51.9%/yr, Sharpe -8.37, cost drag 78.49%/yr.
