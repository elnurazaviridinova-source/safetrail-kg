"""Open-Meteo client (free, no API key).

- archive: historical weather for training  (archive-api.open-meteo.com)
- forecast: last 7 days + next 7 days for today's prediction (api.open-meteo.com)
"""
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "precipitation_sum", "snowfall_sum", "wind_speed_10m_max", "wind_gusts_10m_max",
]
RENAME = {
    "time": "date",
    "temperature_2m_max": "tmax", "temperature_2m_min": "tmin",
    "temperature_2m_mean": "tmean", "precipitation_sum": "precip",
    "snowfall_sum": "snowfall", "wind_speed_10m_max": "wind_max",
    "wind_gusts_10m_max": "gust_max",
}


def _to_daily(js: dict) -> pd.DataFrame:
    daily = pd.DataFrame(js["daily"]).rename(columns=RENAME)
    # snow_depth is hourly only -> daily mean
    hourly = pd.DataFrame(js["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.strftime("%Y-%m-%d")
    depth = hourly.groupby("date")["snow_depth"].mean().reset_index()
    out = daily.merge(depth, on="date", how="left")
    return out


def fetch(lat, lon, elevation, start=None, end=None, forecast=False) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon, "elevation": elevation,
        "daily": ",".join(DAILY_VARS), "hourly": "snow_depth",
        "timezone": "Asia/Bishkek",
    }
    if forecast:
        url = FORECAST_URL
        params.update({"past_days": 7, "forecast_days": 7})
    else:
        url = ARCHIVE_URL
        params.update({"start_date": start, "end_date": end})
    r = requests.get(url, params=params, timeout=300)   # slow internet: wait up to 5 min
    r.raise_for_status()
    return _to_daily(r.json())
