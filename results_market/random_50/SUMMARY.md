# Random 50-window historical SPX backtest

- Periods: 60 random non-overlapping windows; seed=42; horizon approximately 36 calendar days.
- Date range: 2017-01-04 through 2025-12-29.
- Calibrated CRR hedge volatility held fixed: 24.1700%; constant interest rate: 2.7563%.
- Each contract: Kpay / S0 = 3900 / 3901.35, trigger / S0 = 4000 / 3901.35.
- Periods with positive gap payoff: 26 / 60.
- Instrument: hypothetical cash-settled PM-style gap option; benchmark uses SPX close as if tradable.
- Averages normalize each period by its initial SPX, then equally weight periods.
- **Model risk**: this is a retrospective historical stress test, not an executable-trading P&L.
- **Look-ahead**: the volatility calibrated in September 2022 is kept fixed, including for earlier dates; earlier periods are not out-of-sample.

## Strategy results

| Commission | Frequency | Mean absolute error (% S0) | Mean shortfall (% S0) | Shortfall frequency | Mean fees (% S0) |
|---:|:---|---:|---:|---:|---:|
| 0.0% | Daily | 1.6990 | 0.2551 | 10.0% | 0.0000 |
| 0.0% | Every 5 closes | 1.7046 | 0.2076 | 16.7% | 0.0000 |
| 0.0% | Every 20 closes | 1.8208 | 0.2824 | 20.0% | 0.0000 |
| 0.0% | Hold | 1.9495 | 0.3888 | 25.0% | 0.0000 |
| 0.1% | Daily | 1.5211 | 0.2958 | 20.0% | 0.2589 |
| 0.1% | Every 5 closes | 1.5902 | 0.2398 | 21.7% | 0.1785 |
| 0.1% | Every 20 closes | 1.7319 | 0.3162 | 20.0% | 0.1562 |
| 0.1% | Hold | 1.8963 | 0.4153 | 25.0% | 0.1059 |
| 0.0% | No hedge (premium in cash) | 2.9208 | 1.2090 | 41.7% | 0.0000 |

## Paired bootstrap (0.1% commission)

Positive difference means strategy A has a **higher** absolute hedging error than B.

| A | B | Mean difference, percentage points | 95% bootstrap interval |
|:---|:---|---:|:---|
| Daily | Every 5 closes | -0.0690 | [-0.3496, +0.3063] |
| Every 5 closes | Every 20 closes | -0.1417 | [-0.3301, +0.0363] |
| Every 5 closes | Hold | -0.3062 | [-0.5375, -0.0947] |
