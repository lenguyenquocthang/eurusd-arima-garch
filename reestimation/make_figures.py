"""Figure for the EUR/USD study (reads the data file and results/arima_garch_results.json)."""
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = json.loads(Path("results/arima_garch_results.json").read_text(encoding="utf-8"))
if not os.path.exists("../data/eurusd_weekly_2018_2024.csv"):
    raise SystemExit("Price data not found: see data/README.md")
s = pd.read_csv("../data/eurusd_weekly_2018_2024.csv", parse_dates=["date"]).set_index("date")["eurusd"]
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
q = R["oos"]["series"]; d = pd.to_datetime(q["date"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
ax[0].plot(s.index, s, color="#5A48A5", lw=1.4)
ax[0].axvspan(d[0], d[-1], color="#5A48A5", alpha=.1, lw=0, label="Out-of-sample period")
ax[0].set_title("Weekly EUR/USD"); ax[0].set_ylabel("USD per EUR"); ax[0].legend(frameon=False)
ax[1].bar(d, np.abs(q["dy"]), width=5, color="0.75", label="Absolute weekly change")
ax[1].plot(d, q["sigma_garch"], color="#5A48A5", lw=1.8, label="GARCH(1,1) forecast σ")
ax[1].plot(d, [(100 * s[s.index < t].diff()).std() for t in d], color="#A8620F", ls="--", lw=1.4, label="Constant σ")
ax[1].set_title("One-week-ahead volatility forecasts"); ax[1].set_ylabel("Cents"); ax[1].legend(frameon=False)
ax[1].xaxis.set_major_locator(mdates.MonthLocator((1, 7))); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
fig.tight_layout(); fig.savefig(out / "fig1_eurusd_volatility.png", dpi=170)
