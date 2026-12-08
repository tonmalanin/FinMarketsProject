# Real SPX paths — Q → CRR hedge ONLY

Part I recovered Q: 401 states; reference date 2022-09-15
W1-fitted sigma = 22.42523403%; W1 = 55.3024 SPX points; no price matching
Q gap value on 2022-09-15 = 117.7782; CRR shadow premium = 108.7554
Historical windows = 50, selection = random; fee includes opening, rebalancing, liquidation
Positive gap payoffs = 21/50

All metrics are percentages of each starting SPX; lower is better.
| Fee | Rebalance | Mean absolute error | Mean shortfall | Shortfall frequency | Mean fees |
|---|---|---:|---:|---:|---:|
| 0.0% | 1 | 1.4992% | 0.3371% | 18.0% | 0.0000% |
| 0.0% | 5 | 1.4752% | 0.2847% | 22.0% | 0.0000% |
| 0.0% | 20 | 1.5900% | 0.3352% | 24.0% | 0.0000% |
| 0.0% | 999 | 1.7833% | 0.5203% | 32.0% | 0.0000% |
| 0.1% | 1 | 1.3466% | 0.3929% | 28.0% | 0.2640% |
| 0.1% | 5 | 1.3821% | 0.3283% | 30.0% | 0.1801% |
| 0.1% | 20 | 1.5149% | 0.3753% | 26.0% | 0.1552% |
| 0.1% | 999 | 1.7473% | 0.5553% | 34.0% | 0.1058% |

Methodological caveats:
- Real FRED daily closing SPX prices, but HYPOTHETICAL PM close-to-close cash-settled gap contracts.
- Index is not directly tradable; executions are a frictional shadow hedge at official closes.
- Fixed Q from 2022-09-15 throughout; frozen sigma and interest rate, no daily recalibration.
- Starts before 2022-09-15 (when explicitly allowed) use future information. EX-POST retrospective stress only.
- No hedging intra-day, no dividends, futures basis, bid/ask spreads or funding constraints.
- For 7 windows the intervals are exploratory; CI will be wide.
- Delta is recomputed by a CRR tree with fixed step count and changing remaining maturity, not exact rebalancing along one original tree.
