"""Step 1. Download historical daily weather for every point.

Run:  python ml/01_download_weather.py
Output: data/weather_daily.csv   (takes ~1 minute)
"""
from datetime import date, timedelta

import pandas as pd

from config import POINTS, START_DATE, WEATHER_CSV
from weather_api import fetch

# The archive is ~5 days behind real time
end = (date.today() - timedelta(days=6)).isoformat()

frames = []
for point_id, p in POINTS.items():
    print(f"Downloading {p['name']} {START_DATE} → {end} ...")
    df = fetch(p["lat"], p["lon"], p["elevation"], start=START_DATE, end=end)
    df.insert(0, "point", point_id)
    frames.append(df)

weather = pd.concat(frames, ignore_index=True)
weather.to_csv(WEATHER_CSV, index=False)
print(f"Saved {len(weather)} rows to {WEATHER_CSV}")
