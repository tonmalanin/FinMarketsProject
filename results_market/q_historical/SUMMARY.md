# Real SPX paths — Q → CRR hedge ONLY

Part I recovered Q: 401 states; reference date 2022-09-15
W1-fitted sigma = 22.42523403%; W1 = 55.3024 SPX points; no price matching
Q gap value on 2022-09-15 = 117.7782; CRR shadow premium = 108.7554
Historical windows = 7, selection = fixed-seven; fee includes opening, rebalancing, liquidation
Positive gap payoffs = 2/7

All metrics are percentages of each starting SPX; lower is better.
| Fee | Rebalance | Mean absolute error | Mean shortfall | Shortfall frequency | Mean fees |
|---|---|---:|---:|---:|---:|
| 0.0% | 1 | 1.2235% | 0.2510% | 28.6% | 0.0000% |
| 0.0% | 5 | 1.3431% | 0.3585% | 28.6% | 0.0000% |
| 0.0% | 20 | 1.1552% | 0.1336% | 28.6% | 0.0000% |
| 0.0% | 999 | 1.1313% | 0.1791% | 42.9% | 0.0000% |
| 0.1% | 1 | 1.0978% | 0.3037% | 28.6% | 0.2308% |
| 0.1% | 5 | 1.2385% | 0.3934% | 28.6% | 0.1743% |
| 0.1% | 20 | 1.1153% | 0.1806% | 42.9% | 0.1337% |
| 0.1% | 999 | 1.1158% | 0.2238% | 42.9% | 0.1047% |

Methodological caveats:
- Real FRED daily closing SPX prices, but HYPOTHETICAL PM close-to-close cash-settled gap contracts.
- Index is not directly tradable; executions are a frictional shadow hedge at official closes.
- Fixed Q from 2022-09-15 throughout; frozen sigma and interest rate, no daily recalibration.
- Starts before 2022-09-15 (when explicitly allowed) use future information. EX-POST retrospective stress only.
- No hedging intra-day, no dividends, futures basis, bid/ask spreads or funding constraints.
- For 7 windows the intervals are exploratory; CI will be wide.
