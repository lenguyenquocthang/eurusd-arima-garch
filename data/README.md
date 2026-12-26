# Data

The price data are **not included** in this repository, because they belong to their providers. To run the code, obtain them yourself from a source whose terms allow it and save them here as `eurusd_weekly_2018_2024.csv`.

| Item | Content |
|---|---|
| Series | Weekly EUR/USD closing rates (USD per EUR), 321 weeks, 2018-01-07 to 2024-02-25 |
| Source used in the study | Investing.com |
| Columns | `date,eurusd` |
| Format | `date` is the Sunday that starts the trading week, as YYYY-MM-DD |

A later download can differ slightly from the data used in the study because providers revise and adjust their series. The published results are in `../reestimation/results/`.
