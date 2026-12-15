"""Feature engineering. Used by BOTH training and prediction, so the model
always sees features computed the same way.

Input: daily weather for ONE point, one row per day, columns:
    date, tmax, tmin, tmean, precip, snowfall, wind_max, gust_max, snow_depth

Key idea: MChS issues a warning "due to recent AND expected precipitation",
i.e. before/around the snowfall. So features look 3 days back AND 2 days
ahead. In the app the "ahead" part comes from the Open-Meteo forecast.
"""
import numpy as np
import pandas as pd

# Candidate features; 03_train.py picks the best subset by cross-validation.
ALL_FEATURES = [
    "snow_past72",     # solid precipitation, last 3 days (mm water ≈ cm of snow ×0.1)
    "snow_next48",     # solid precipitation expected in the next 2 days
    "snow_win5",       # both together: 3 days back + 2 ahead
    "snowfall_win5",   # Open-Meteo "snowfall" (cm) in the same 5-day window
    "precip_win5",     # all precipitation in the 5-day window
    "depth_chg3",      # snowpack growth over 3 days, m
    "gust_win5",       # strongest gust in the window (wind loads slopes)
    "warm_next2",      # warming over the next 2 days (sudden thaw)
]

REASON_TEXT = {
    "snow_past72":  {"en": "{v:.0f} mm of snow (water) in the last 3 days", "ru": "снегопад за 3 дня: {v:.0f} мм осадков", "ky": "3 күндө кар: {v:.0f} мм жаан-чачын"},
    "snow_next48":  {"en": "{v:.0f} mm of snow (water) expected in 2 days",  "ru": "ожидается снег: {v:.0f} мм осадков за 2 дня", "ky": "кар күтүлүүдө: 2 күндө {v:.0f} мм жаан-чачын"},
    "snow_win5":    {"en": "heavy snow around this day: {v:.0f} mm",        "ru": "сильный снег в эти дни: {v:.0f} мм осадков", "ky": "ушул күндөрү катуу кар: {v:.0f} мм жаан-чачын"},
    "snowfall_win5": {"en": "{v:.0f} cm of new snow around this day",       "ru": "{v:.0f} см свежего снега в эти дни", "ky": "ушул күндөрү {v:.0f} см жаңы кар"},
    "precip_win5":  {"en": "{v:.0f} mm of precipitation around this day",   "ru": "{v:.0f} мм осадков в эти дни", "ky": "ушул күндөрү {v:.0f} мм жаан-чачын"},
    "depth_chg3":   {"en": "snowpack grew by {v:.2f} m in 3 days",          "ru": "покров вырос на {v:.2f} м за 3 дня", "ky": "кар катмары 3 күндө {v:.2f} м өстү"},
    "gust_win5":    {"en": "wind gusts up to {v:.0f} km/h",                 "ru": "порывы ветра до {v:.0f} км/ч", "ky": "шамал {v:.0f} км/саатка чейин"},
    "warm_next2":   {"en": "warming of {v:+.0f}°C expected",                "ru": "ожидается потепление на {v:+.0f}°C", "ky": "{v:+.0f}°C жылуулук күтүлүүдө"},
}


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns to daily weather of one point."""
    d = df.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").asfreq("D").interpolate(limit=2).fillna(0)

    # Open-Meteo "snowfall" uses the grid-cell temperature, which is warmer than
    # the real mountain. We estimate solid precipitation ourselves with the
    # elevation-corrected temperature.
    cold = (d["tmean"] <= 1) | (d["tmax"] <= 3)
    snow = d["precip"].where(cold, 0.0)

    d["snow_past72"] = snow.rolling(3, min_periods=1).sum()
    d["snow_next48"] = snow.shift(-1).fillna(0) + snow.shift(-2).fillna(0)
    d["snow_win5"] = d["snow_past72"] + d["snow_next48"]
    d["snowfall_win5"] = d["snowfall"].rolling(5, center=True, min_periods=1).sum()
    d["precip_win5"] = d["precip"].rolling(5, center=True, min_periods=1).sum()
    d["depth_chg3"] = d["snow_depth"] - d["snow_depth"].shift(3)
    d["gust_win5"] = d["gust_max"].rolling(5, center=True, min_periods=1).max()
    d["warm_next2"] = d["tmax"].shift(-2).fillna(d["tmax"]) - d["tmax"]

    d[ALL_FEATURES] = d[ALL_FEATURES].fillna(0)
    return d.reset_index()
