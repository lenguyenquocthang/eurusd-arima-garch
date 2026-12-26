# One-page summary

**Question.** Do ARIMA and GARCH models forecast weekly EUR/USD and its variance better than a random walk and a constant variance?

**Data and method.** 321 weekly closing rates, January 2018 – February 2024. Models are chosen with ADF, KPSS, ACF/PACF, AIC and SIC, estimated by maximum likelihood, and re-estimated weekly for 104 one-week forecasts.

**Finding 1.** The rate has a unit root. AIC selects ARIMA(19,1,1), SIC selects the random walk; ARIMA explains about 3% of in-sample variation.

**Finding 2.** No model beats the random walk out of sample. The RMSE ratio of ARIMA(19,1,1) is 1.026 (Diebold–Mariano p = 0.30).

**Finding 3.** GARCH(1,1) captures volatility clustering in sample (persistence 0.93, half-life 9.5 weeks) but does not beat a constant variance out of sample (QLIKE 1.234 against 1.187, p = 0.22).

**Finding 4.** One-week VaR from all five variance models passes the coverage tests at 95% and 99%; at 99% the tests have low power.

**Implication.** Use the current rate as the one-week forecast, and use the variance models for interval width and risk limits. EWMA is simpler than GARCH and performs as well out of sample.
