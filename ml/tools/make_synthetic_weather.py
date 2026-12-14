"""FOR TESTING ONLY. Creates fake data/weather_daily.csv in the same format as
01_download_weather.py, so the pipeline can be checked without internet.
Metrics on this data mean nothing — always retrain on real Open-Meteo data.

Run:  python ml/tools/make_synthetic_weather.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import POINTS, START_DATE, WARNINGS_CSV, WEATHER_CSV  # noqa: E402

rng = np.random.default_rng(7)
dates = pd.date_range(START_DATE, "2026-12-08", freq="D")
warnings = pd.read_csv(WARNINGS_CSV, parse_dates=["date_from", "date_to"])
in_warning = np.zeros(len(dates), bool)
for _, w in warnings.iterrows():
    in_warning |= (dates >= w["date_from"] - pd.Timedelta(days=1)) & (dates <= w["date_to"])

frames = []
for point_id, p in POINTS.items():
    doy = dates.dayofyear.values
    tmean = 2 - 12 * np.cos(2 * np.pi * (doy - 15) / 365) - (p["elevation"] - 2500) / 150
    tmean = tmean + rng.normal(0, 3, len(dates))
    storm = rng.random(len(dates)) < np.where(in_warning, 0.6, 0.08)
    precip = np.where(storm, rng.gamma(3, 4, len(dates)), rng.gamma(0.3, 1, len(dates)))
    snowfall = np.where(tmean < 1, precip * 0.9, 0)          # cm ~ mm*0.9 at mountain temps
    depth = np.zeros(len(dates))
    for i in range(1, len(dates)):
        melt = max(tmean[i], 0) * 0.01
        depth[i] = max(depth[i - 1] + snowfall[i] / 100 - melt, 0)
    wind = rng.gamma(4, 5, len(dates)) + storm * 15
    frames.append(pd.DataFrame({
        "point": point_id, "date": dates.strftime("%Y-%m-%d"),
        "tmax": tmean + 5, "tmin": tmean - 5, "tmean": tmean,
        "precip": precip, "snowfall": snowfall,
        "wind_max": wind, "gust_max": wind * 1.6, "snow_depth": depth,
    }))

pd.concat(frames).round(2).to_csv(WEATHER_CSV, index=False)
print(f"Synthetic weather saved to {WEATHER_CSV} (testing only!)")
