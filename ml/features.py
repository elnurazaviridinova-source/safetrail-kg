"""Feature engineering. Used by BOTH training and prediction, so the model
always sees features computed the same way.

Input: daily weather for ONE point, one row per day, columns:
    date, tmax, tmin, tmean, precip, snowfall, wind_max, gust_max, snow_depth
Units: °C, mm, cm (snowfall), km/h, m (snow_depth).
"""
import numpy as np
import pandas as pd

FEATURES = [
    "snow_24h",            # new snow today, cm
    "snow_48h",            # new snow over 2 days, cm
    "snow_72h",            # new snow over 3 days, cm  — main avalanche driver
    "precip_72h",          # all precipitation over 3 days, mm
    "snow_depth",          # snowpack depth, m
    "snow_depth_change_72h",
    "tmax",
    "tmean",
    "tmean_change_72h",    # warming over 3 days — sudden warming is dangerous
    "tmax_above_zero_3d",  # days with thaw in the last 3 days
    "wind_max",
    "gust_max_72h",        # strong wind moves snow into slabs
    "doy_sin", "doy_cos",  # time of season
]

# Human-readable reasons for the app (used by predict.py)
REASON_TEXT = {
    "snow_24h":   {"en": "{v:.0f} cm of new snow in 24 h",  "ru": "{v:.0f} см свежего снега за сутки"},
    "snow_48h":   {"en": "{v:.0f} cm of new snow in 48 h",  "ru": "{v:.0f} см снега за 2 дня"},
    "snow_72h":   {"en": "{v:.0f} cm of new snow in 72 h",  "ru": "{v:.0f} см снега за 3 дня"},
    "precip_72h": {"en": "{v:.0f} mm of precipitation in 72 h", "ru": "{v:.0f} мм осадков за 3 дня"},
    "snow_depth": {"en": "snowpack {v:.1f} m deep",          "ru": "снежный покров {v:.1f} м"},
    "snow_depth_change_72h": {"en": "snowpack grew by {v:.2f} m in 3 days", "ru": "покров вырос на {v:.2f} м за 3 дня"},
    "tmax":       {"en": "daytime max {v:.0f}°C",            "ru": "днём до {v:.0f}°C"},
    "tmean":      {"en": "mean temperature {v:.0f}°C",       "ru": "средняя температура {v:.0f}°C"},
    "tmean_change_72h": {"en": "warming of {v:+.0f}°C in 3 days", "ru": "потепление на {v:+.0f}°C за 3 дня"},
    "tmax_above_zero_3d": {"en": "thaw on {v:.0f} of the last 3 days", "ru": "оттепель {v:.0f} из 3 последних дней"},
    "wind_max":   {"en": "wind up to {v:.0f} km/h",          "ru": "ветер до {v:.0f} км/ч"},
    "gust_max_72h": {"en": "gusts up to {v:.0f} km/h in 3 days", "ru": "порывы до {v:.0f} км/ч за 3 дня"},
}


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns to daily weather of one point."""
    d = df.sort_values("date").copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").asfreq("D")           # make gaps explicit
    d = d.interpolate(limit=2).fillna(0)          # small gaps only

    d["snow_24h"] = d["snowfall"]
    d["snow_48h"] = d["snowfall"].rolling(2, min_periods=1).sum()
    d["snow_72h"] = d["snowfall"].rolling(3, min_periods=1).sum()
    d["precip_72h"] = d["precip"].rolling(3, min_periods=1).sum()
    d["snow_depth_change_72h"] = d["snow_depth"] - d["snow_depth"].shift(3)
    d["tmean_change_72h"] = d["tmean"] - d["tmean"].shift(3)
    d["tmax_above_zero_3d"] = (d["tmax"] > 0).astype(int).rolling(3, min_periods=1).sum()
    d["gust_max_72h"] = d["gust_max"].rolling(3, min_periods=1).max()

    doy = d.index.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    d[FEATURES] = d[FEATURES].fillna(0)
    return d.reset_index()
