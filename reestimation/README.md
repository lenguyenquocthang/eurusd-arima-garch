# Reproducing the results

```bash
pip install -r requirements.txt
python run.py            # reads ../data/eurusd_weekly_2018_2024.csv, writes results/arima_garch_results.json (about 90 seconds)
python make_figures.py   # writes results/figures/
```

`run.py` covers descriptive statistics, ADF and KPSS tests, the subset ARIMA candidates, residual diagnostics, joint ARMA–GARCH estimation (normal, Student-t and GJR), 104 expanding-window forecasts, Diebold–Mariano and Clark–West tests, QLIKE with the model confidence set (10,000 draws, seed 2024), VaR coverage tests and a check with log returns.
