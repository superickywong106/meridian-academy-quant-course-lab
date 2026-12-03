====================================================================================================
BOOK SUMMARY  |  winners-only paper book  |  verdict: HOLD (paper, no capital)  |  synthetic dollars  |  review 2027-01-26 (house choice)
====================================================================================================
1. RISK BUDGET (variance shares, chosen by minimum regret over four worlds)
   momentum 120/5 10%  (scale 0.21 of its unit book)   event drift 90%  (scale 0.87)   | effective bets 1.59 of 2
   why momentum is small: 64.2% of its gross profit is 151 delisting days; net Sharpe -0.23 with the delisting return at 0%; fresh-market medians 0.13 (seeds 201-210) and 0.40 (policy seeds 101-110)
   regret table (Sharpe by world):
                                        policy  momentum_variance_share_pct  sharpe__W0 as simulated  sharpe__W1 momentum without its delisting windfall  sharpe__W2 event premium halved  sharpe__W3 both haircuts  max_regret
                          equal risk (x = 50%)                         50.0                     1.47                                                0.92                             0.68                      0.13        0.61
   Sharpe-proportional at the headline numbers                         10.0                     1.63                                                1.38                             0.57                      0.32        0.15
                       minimum-regret (chosen)                         10.0                     1.63                                                1.38                             0.57                      0.32        0.15
                      event drift only (x = 0)                          0.0                     1.53                                                1.53                             0.42                      0.42        0.27
2. CONSTRAINT TABLE (the six limits of lesson I8.3; share of days the limit is used up in the final book | share of days broken by the naive sum of the two sleeves)
   gross     bound  2.000   used up   0.0% | naive sum broken   0.0%
   net       bound  0.020   used up  45.6% | naive sum broken  91.6%
   beta      bound  0.050   used up  21.4% | naive sum broken  72.9%
   sector    bound  0.030   used up  93.0% | naive sum broken 100.0%
   name      bound  0.015   used up 100.0% | naive sum broken 100.0%
   turnover  bound  0.230   used up   1.0% | naive sum broken  11.3%
3. RESULT   net Sharpe 1.63 (95% interval 1.06 to 2.20), at 2x costs 0.57; volatility 3.2%, worst drawdown -4.3%, turnover 20.4x a year, cost drag 3.4% a year. Naive sum of the sleeves: 1.58 (breaks five of six limits). Market: 0.50
4. CAPACITY (I7.6 method) break-even US$42.2m | dollar-maximising US$18.7m | tell the allocator US$1.30m (binding: costs_x2_y0.5_break_even) | band US$0.65m to US$1.30m
5. EVIDENCE  t-statistic 5.64; N = 314 (236 strategy trials + 78 portfolio-construction rows); deflated Sharpe 0.99 with the event family's dispersion, 0.66 with the momentum family's. No fresh-market confirmation of the BOOK has been run, so the verdict is HOLD.
6. WHAT WOULD CHANGE MY MIND  ten fresh markets for the book itself with a median net Sharpe above 0 and 7 of 10 positive; momentum's net Sharpe above 0 with delisting returns at 0%; real announcement timestamps for the event sleeve.


RED-TEAM FIXES (lesson I10.4), added 2026-10-27
Hypothetical backtest on simulated data. Not investment advice.
7. BORROW AND FINANCING: not modelled. Short-sale eligibility and halts: not modelled. [MATH, illustrative] if about half the gross is short, each 1% a year of borrow costs about 0.5% a year of return; at CAGR 5.3% the book is gone near 10.6% a year.
8. COSTS: break-even cost multiple 2.54x (gross 8.66% a year over cost drag 3.41% a year at 1x).
9. MARKET EXPOSURE: realised beta -0.00, correlation to the market -0.02 (daily, Y01-Y12).
10. TAIL: worst day -1.17% = 56.2 days of average earnings (v1.1 limit 150).
11. RUN IDS: universe a57802c1257c | data d-b9b72efed345 | lock 7cd13928fb42 | freeze 5bb83f013f8d | pins numpy 2.5.4, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, cvxpy 1.9.3.
12. LIMITS OF THE SIZING: the 10% momentum share was chosen on the same tape that scores the book (in-sample); the no-trade zone (0.1%) is a single point. Both are noted, not fixed.
