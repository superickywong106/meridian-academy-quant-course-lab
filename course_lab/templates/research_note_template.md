<!--
Research note template v1 (2026-10-24), lesson E10.3. This file is a TEMPLATE FILLED WITH A REAL CASE: Strategy Zero, honest version.
HOW TO USE
  1. Copy to reports/note.md. Keep the headings and their ORDER. Replace the example with your own question and numbers.
  2. Every number in the body must also appear in Appendix A with the file and path it came from.
     Numbers come from files, never from memory and never from a chat window.
  3. Run the linter. A note that fails does not go to the PM:
       python3 course_lab/demos/e10_3_note_check.py reports/note.md
  4. Get a human reviewer (not the author) and, if you use one, an AI reviewer (lesson E10.4). Then tag the commit.
Rules baked in: question, conclusion and action first. Worst drawdown before any return. N tried / held / killed on page one.
Costs at 1x and 2x. Capacity. What would change my mind. Frozen run IDs. Labelled hypothetical.
Everything below comes from course_lab/outputs/L1/. Placeholders in ⟨angle brackets⟩ are the only things you fill by hand.
-->

# Strategy Zero (20-day breakout): kill recommendation

**Hypothetical backtest on simulated data. Not investment advice.**
Status: DRAFT v2 · Author: ⟨name⟩ · Human reviewer: ⟨name⟩ · AI assistance: ⟨tool, for what⟩ (disclosed) · Date: ⟨date⟩ · Charter: `sz-charter-v1`

## 1. Question, conclusion, action

**Question.** Over Y01-Y12 on the point-in-time universe, does the 20-day-high breakout (hold 10 days, equal weight, long-only, next-open fills, course cost model) earn a net Sharpe of at least 0.50 at 1x costs, stay above zero at 2x costs, and reach t of at least 3.0? *(Copied from the signed charter.)*

**Conclusion.** No. **KILL.** The honest version fell as far as -58.1% from peak to trough and finished the 12 years below where it started ($0.85 for $1). Its net Sharpe is 0.01 against 0.50 for buy-and-hold, and -0.43 at double the costs. No cost level rescues it: with costs set to zero it still scores only 0.46.

**Action.** Do not allocate. Do not spend more search budget on this family: none of the 60 settings tried beats the market. File the kill memo against run `sz-honest-v1`. Open a *separate* charter for the one lead found on the way (120/5 momentum long-short). It is not part of this verdict.

| Page-one box | Strategy Zero, honest | Comparator |
|---|---|---|
| Worst drawdown | -58.1% | market -46.9% |
| Time under water (longest) | 2,651 of 3,024 days | market 922 days |
| Net Sharpe, 1x costs | 0.01 | market 0.50, cash 0 |
| Net Sharpe, 2x costs | -0.43 | must be above 0 |
| Break-even cost multiple | 1.03x | must be above 2 |
| t-statistic of net returns, 12 years | 0.03 | must be at least 3.0 (charter) |
| N tried / held / killed (this question) | 60 / 0 / 60 | whole capstone registry: 89 / 9 / 80 |
| Reproduce | `make -f course_lab/demos/e10_2_Makefile fresh` | exit code 0 = rebuilt and matches |

## 2. The worst first

Before any return, the pain. Deepest drawdown episodes, measured on daily returns:

| Book | Depth | Peak to trough | Recovered |
|---|---|---|---|
| Strategy Zero, honest, #1 | -58.1% | Y02-M06 to Y06-M04 | not by the end of Y12 |
| Strategy Zero, honest, #2 | -21.1% | Y01-M04 to Y02-M01 | Y02-M06 |
| Buy-and-hold market, #1 | -46.9% | Y04-M03 to Y06-M04 | Y07-M11 |

Worst calendar year: -30.3%. Losing years: 4 of 12. Figure 1 (drawdown by month, honest Strategy Zero against the market) is plotted from `course_lab/outputs/L1/e10/autopsy_drawdown_monthly.csv`; it comes **before** the equity curve on purpose.

## 3. Returns, with every lie removed (the Lie Ledger)

| Step | Sharpe | CAGR | Max drawdown | $1 becomes |
|---|---|---|---|---|
| As built by the AI (same-bar fill, survivors only, no costs) | 2.47 | 56.8% | -19.5% | $221 |
| Lie 1 removed: trade at the next open | 0.60 | 9.6% | -42.0% | $3.00 |
| Lie 2 removed: point-in-time universe | 0.46 | 6.9% | -47.7% | $2.22 |
| Lie 3 removed: pay the spread | 0.01 | -1.4% | -58.1% | $0.85 |
| Buy-and-hold market, same years | 0.50 | 7.5% | -46.9% | $2.37 |

Where the 2.46 points of Sharpe went [MATH: 2.47 minus 0.01]: next-open fill 76%, universe 6%, costs 18%. The slices depend on the order you remove the lies; the end point does not (costs first gives steps of -0.44 and -0.15, same 0.01).

## 4. Costs, baselines and timing

- **Costs.** 43.1x turnover a year times 18.7 bps per unit traded = 8.04% a year. The edge per unit traded is 19.2 bps. Net Sharpe at 0x / 1x / 2x / 3x costs: 0.46 / 0.01 / -0.43 / -0.87.
- **Baselines.** Market 0.50. Cash 0 (the lab's risk-free rate is zero). Equal-weight everything, after costs: 0.40. 200 random 20-stock portfolios over 12 years: CAGR best 7.3%, median 1.2%, worst -6.0%.
- **Timing (lag test, gross Sharpe, full point-in-time universe).** Same-bar 2.52, next close 0.44, next open 0.46, one more day 0.46. The collapse between the first two columns is the look-ahead bug; the flat tail afterwards means nothing was left to lose.

## 5. How many things were tried (N)

- **This question: 60 settings** (12 look-backs x 5 holds). Strategy Zero's own setting ranks 23rd of 60 on net Sharpe (0.01). The best setting scores 0.31 (10-day high, hold 20). Settings that beat the market's 0.50: 0 of 60.
- **For scale.** 1,000 coin-flip timing strategies with zero skill produce a best Sharpe of 1.69 over 5 years. A Sharpe means little until its N is printed beside it.
- **40 re-seeded markets** (same true market, different luck): honest Strategy Zero beat that market's own buy-and-hold in 0 of 40. Its net Sharpe averaged 0.04 and ranged from -0.94 to 0.61.
- **Whole capstone registry:** 89 variants (60 breakout, 28 momentum, 1 reversal), one row each, failures included: `course_lab/outputs/L1/e10/capstone_trials.csv`.

## 6. Capacity and exposures

- **Exposure.** Long-only. Daily net returns correlate 0.97 with the market: this is market exposure with extra costs, not a diversifier.
- **Capacity (illustrative, impact not modelled).** A typical trade reaches 10% of its day's volume only at about $6,080m of capital; 1 trade in 10 does at about $298m. Capacity is not what binds here. The edge is.

## 7. What would change my mind, and the counter-evidence I found

What would reopen the case:
- A new, pre-registered test on **different data** (not this simulator) where the same rule scores a net Sharpe of at least the market's at 1x costs, with N printed.
- Not a lower cost estimate: even at zero cost the rule scores 0.46, below the market's 0.50.

Counter-evidence I found, and did not hide:
- Split the years in two and the same rule scores -0.14 in Y01-Y06 and 0.21 in Y07-Y12. Quote only the second half and it "improves". Neither half is distinguishable from zero.
- 24 of the 60 settings have a positive net Sharpe, and 2 of 40 re-seeded markets give 0.50 or more. That is what luck looks like with N attached.

## 8. Limits, and what was not verified

- Simulated market. The true edges are known here; in real markets they are not. Nothing in this note says anything about real breakouts.
- Costs are the course half-spread model, not my own fills. Market impact, taxes and dividends are not modelled. Long-only, so borrow does not apply.
- Twelve years resolve a Sharpe of about 0.58 at t = 2 [MATH: 2 / sqrt(12)]. Smaller edges cannot be told from luck.
- Not verified: live fills; any data other than the simulator; any AI-reviewer output (none was recorded for this example).

## 9. Reproduce this (frozen run IDs)

| Item | Value |
|---|---|
| Run ID and tag | `sz-honest-v1` · `eval/2026-10-24-sz-honest-v1` |
| Code | ⟨output of `git describe --always --dirty`, must not end in -dirty⟩ |
| Data | Ground-Truth Market, seed 3 · `market_config.json` sha256 `51210e4bc9bf` |
| Environment | Python 3.13, numpy 2.5.4, pandas 3.0.5 · `uv.lock` sha256 `7cd13928fb42` |
| Golden result | `strategy_zero.json` sha256 `6b85934bb5bf` |
| Command | `make -f course_lab/demos/e10_2_Makefile fresh` |

## Appendix A. Where every number comes from

The linter opens each file below, follows the path, and checks the number in the note. Files are under `course_lab/outputs/L1/`.

| Claim | Shown | Source |
|---|---|---|
| Honest net Sharpe | 0.01 | `strategy_zero.json :: stages.D_add_costs.sharpe` |
| Market Sharpe | 0.50 | `strategy_zero.json :: stages.baseline_market_buy_hold.sharpe` |
| Honest worst drawdown | -58.1 | `strategy_zero.json :: stages.D_add_costs.max_dd_pct` |
| Market worst drawdown | -46.9 | `strategy_zero.json :: stages.baseline_market_buy_hold.max_dd_pct` |
| Honest longest time under water, days | 2,651 | `strategy_zero.json :: stages.D_add_costs.longest_underwater_days` |
| Market longest time under water, days | 922 | `strategy_zero.json :: stages.baseline_market_buy_hold.longest_underwater_days` |
| Net Sharpe at 2x costs | -0.43 | `cost_sensitivity.json :: rows.strategy_zero_breakout.2x.sharpe` |
| Net Sharpe at 3x costs | -0.87 | `cost_sensitivity.json :: rows.strategy_zero_breakout.3x.sharpe` |
| Gross Sharpe at zero cost | 0.46 | `cost_sensitivity.json :: rows.strategy_zero_breakout.0x.sharpe` |
| Break-even cost multiple | 1.03 | `edge_per_trade.json :: rows.strategy_zero_breakout.break_even_cost_multiple` |
| Edge per unit traded, bps | 19.2 | `edge_per_trade.json :: rows.strategy_zero_breakout.gross_edge_bps_per_unit_traded` |
| Cost per unit traded, bps | 18.7 | `edge_per_trade.json :: rows.strategy_zero_breakout.cost_bps_per_unit_traded` |
| Turnover per year | 43.1 | `strategy_zero.json :: annual_turnover_x` |
| Cost drag per year, % | 8.04 | `strategy_zero.json :: annual_cost_drag_pct` |
| t-statistic, honest net returns | 0.03 | `e10/autopsy.json :: strategy_zero.t_stat_net_12y` |
| As-built Sharpe | 2.47 | `strategy_zero.json :: stages.A_as_built_by_AI.sharpe` |
| As-built CAGR, % | 56.8 | `strategy_zero.json :: stages.A_as_built_by_AI.cagr_pct` |
| As-built max drawdown, % | -19.5 | `strategy_zero.json :: stages.A_as_built_by_AI.max_dd_pct` |
| As-built growth of $1 | 221 | `strategy_zero.json :: stages.A_as_built_by_AI.final_wealth` |
| Next-open Sharpe | 0.60 | `strategy_zero.json :: stages.B_fix_lookahead_T+1.sharpe` |
| Next-open CAGR, % | 9.6 | `strategy_zero.json :: stages.B_fix_lookahead_T+1.cagr_pct` |
| Next-open max drawdown, % | -42.0 | `strategy_zero.json :: stages.B_fix_lookahead_T+1.max_dd_pct` |
| Next-open growth of $1 | 3.00 | `strategy_zero.json :: stages.B_fix_lookahead_T+1.final_wealth` |
| Point-in-time Sharpe | 0.46 | `strategy_zero.json :: stages.C_fix_survivorship_PIT.sharpe` |
| Point-in-time CAGR, % | 6.9 | `strategy_zero.json :: stages.C_fix_survivorship_PIT.cagr_pct` |
| Point-in-time max drawdown, % | -47.7 | `strategy_zero.json :: stages.C_fix_survivorship_PIT.max_dd_pct` |
| Point-in-time growth of $1 | 2.22 | `strategy_zero.json :: stages.C_fix_survivorship_PIT.final_wealth` |
| Honest CAGR, % | -1.4 | `strategy_zero.json :: stages.D_add_costs.cagr_pct` |
| Honest growth of $1 | 0.85 | `strategy_zero.json :: stages.D_add_costs.final_wealth` |
| Market CAGR, % | 7.5 | `strategy_zero.json :: stages.baseline_market_buy_hold.cagr_pct` |
| Market growth of $1 | 2.37 | `strategy_zero.json :: stages.baseline_market_buy_hold.final_wealth` |
| Share of the fall: next-open fill, % | 76 | `e10/autopsy.json :: ledger_order.course_order_share_of_total_fall_pct.lie1_T+1` |
| Share of the fall: universe, % | 6 | `e10/autopsy.json :: ledger_order.course_order_share_of_total_fall_pct.lie2_survivorship` |
| Share of the fall: costs, % | 18 | `e10/autopsy.json :: ledger_order.course_order_share_of_total_fall_pct.lie3_costs` |
| Costs-first step, cost | -0.44 | `e10/autopsy.json :: ledger_order.costs_before_universe.costs_step` |
| Costs-first step, universe | -0.15 | `e10/autopsy.json :: ledger_order.costs_before_universe.universe_step` |
| Equal-weight everything, net Sharpe | 0.40 | `strategy_zero.json :: stages.baseline_equal_weight_PIT_net.sharpe` |
| Random portfolios, best CAGR, % | 7.3 | `random_strategies.json :: monkey_portfolios_12y.best_cagr_pct` |
| Random portfolios, median CAGR, % | 1.2 | `random_strategies.json :: monkey_portfolios_12y.median_cagr_pct` |
| Random portfolios, worst CAGR, % | -6.0 | `random_strategies.json :: monkey_portfolios_12y.worst_cagr_pct` |
| Lag test, same-bar | 2.52 | `tplus_table.json :: rows.strategy_zero_breakout.same_bar` |
| Lag test, next close | 0.44 | `tplus_table.json :: rows.strategy_zero_breakout.t+1_close` |
| Lag test, next open | 0.46 | `tplus_table.json :: rows.strategy_zero_breakout.t+1_open` |
| Rank of Strategy Zero's own setting, of 60 | 23 | `e10/trial_counter.json :: breakout_family.strategy_zero_cell.rank_of_60_by_full_period_net_sharpe` |
| Best of the 60 settings | 0.31 | `e10/trial_counter.json :: breakout_family.best_full_period_cell.net_sharpe_full` |
| Settings beating the market, of 60 | 0 | `e10/trial_counter.json :: breakout_family.settings_beating_market_sharpe_0_50_full_period` |
| Settings with a positive net Sharpe, of 60 | 24 | `e10/trial_counter.json :: breakout_family.settings_with_positive_net_sharpe_full_period` |
| Coin-flip strategies, best Sharpe | 1.69 | `random_strategies.json :: coin_flip_timing_5y.best_sharpe` |
| Re-seeded markets where it beat its own market | 0 | `e10/autopsy.json :: universes.strategy_zero_net_sharpe_1x.count_beating_that_universes_market` |
| Re-seeded markets with net Sharpe at least 0.5 | 2 | `e10/autopsy.json :: universes.strategy_zero_net_sharpe_1x.count_at_least_0_5` |
| Mean net Sharpe over 40 markets | 0.04 | `e10/autopsy.json :: universes.strategy_zero_net_sharpe_1x.mean` |
| Lowest net Sharpe over 40 markets | -0.94 | `e10/autopsy.json :: universes.strategy_zero_net_sharpe_1x.min` |
| Highest net Sharpe over 40 markets | 0.61 | `e10/autopsy.json :: universes.strategy_zero_net_sharpe_1x.max` |
| Registry: variants tried | 89 | `e10/trial_counter.json :: tally.n_tried` |
| Registry: held | 9 | `e10/trial_counter.json :: tally.n_hold` |
| Registry: killed | 80 | `e10/trial_counter.json :: tally.n_kill` |
| Correlation of daily net returns with the market | 0.97 | `e10/autopsy.json :: strategy_zero.correlation_of_daily_net_returns_with_market` |
| Capacity: typical trade is 10% of volume at $m | 6,080 | `e10/autopsy.json :: capacity.strategy_zero.median_trade_is_10pct_of_volume_at_aum_musd` |
| Capacity: 1 trade in 10 is 10% of volume at $m | 298 | `e10/autopsy.json :: capacity.strategy_zero.ninetieth_percentile_trade_is_10pct_of_volume_at_aum_musd` |
| Worst calendar year, % | -30.3 | `e10/autopsy.json :: strategy_zero.worst_year_net_pct` |
| Losing years of 12 | 4 | `e10/autopsy.json :: strategy_zero.losing_years_of_12` |
| Net Sharpe, first half | -0.14 | `e10/autopsy.json :: strategy_zero.net_sharpe_first_half_Y01_Y06` |
| Net Sharpe, second half | 0.21 | `e10/autopsy.json :: strategy_zero.net_sharpe_second_half_Y07_Y12` |
| Deepest drawdown episode, honest, % | -58.1 | `e10/autopsy.json :: drawdowns.honest_strategy_zero.0.depth_pct` |
| Second drawdown episode, honest, % | -21.1 | `e10/autopsy.json :: drawdowns.honest_strategy_zero.1.depth_pct` |
| Market deepest episode, % | -46.9 | `e10/autopsy.json :: drawdowns.market.0.depth_pct` |
