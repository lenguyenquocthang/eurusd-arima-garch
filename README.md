# Forecasting EUR/USD with ARIMA and GARCH: An Out-of-Sample Evaluation

ARIMA and GARCH models for **321 weekly EUR/USD closing rates (January 2018 – February 2024)**, evaluated on 104 out-of-sample weeks against a random walk and a constant variance. Group study; part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/eurusd-arima-garch/) · [Scroll presentation](https://lenguyenquocthang.github.io/eurusd-arima-garch/presentation/) · [Research report](https://lenguyenquocthang.github.io/eurusd-arima-garch/report/)

## Model

$$\Delta Y_t=c+\phi_{19}\Delta Y_{t-19}+u_t+\theta_1u_{t-1},\qquad u_t=\sqrt{h_t}\,z_t,\qquad h_t=\omega+\alpha u_{t-1}^2+\beta h_{t-1}$$

$\Delta Y_t$ is the weekly change in US cents per EUR. The mean and variance equations are estimated jointly by maximum likelihood. Out of sample, every model is re-estimated each week on an expanding window and forecasts one week ahead.

## Main findings

| Item | Result |
|---|---|
| Stationarity | The rate has a unit root (ADF p = 0.36, KPSS p = 0.002); weekly changes are stationary |
| Mean model | AIC selects ARIMA(19,1,1) (965.7); SIC selects the random walk (976.0 against 980.8). Adjusted R² 3.1% |
| Variance model | ARCH effects are present (ARCH-LM p from 0.0005 to 0.006); GARCH(1,1) has α = 0.095, β = 0.835, half-life 9.5 weeks |
| Rate forecasts | RMSE 1.094 cents for the random walk, 1.122 for ARIMA(19,1,1); Diebold–Mariano p = 0.30, Clark–West p = 0.29 |
| Variance forecasts | QLIKE 1.187 for constant variance, 1.234 for GARCH(1,1) (DM p = 0.22) and 1.182 for EWMA; the 90% model confidence set excludes GARCH(1,1) with normal errors |
| Value at Risk | 5 violations of the 95% VaR for a long EUR position in every model (5.2 expected); no model is rejected by the Kupiec or Christoffersen tests |

ARIMA does not beat the random walk, and GARCH, although it fits well in sample, does not forecast variance better than a constant over these 104 weeks.

## Limitations

One weekly series; a single volatile episode in the test period; lag 19 was chosen from the full sample and has no clear economic basis; the squared weekly change is a noisy variance proxy; no macroeconomic variables.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | How to obtain the data (files not included) |
| `reestimation/` | Python code, results (JSON) and figure |
| `SUMMARY.md` | One-page summary |

Save the data file in `data/` first (see `data/README.md`), then:

```bash
cd reestimation && pip install -r requirements.txt
python run.py
python make_figures.py
```

The MIT licence covers the code and text only. Price data belong to their providers and are not included; see `data/README.md`.

Academic analysis, not investment advice.
