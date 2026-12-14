"""Step 2. Features + labels -> one training table.

Label = 1 if the day is inside an MChS avalanche warning period, else 0.
One row per (training point, day). Training points are the mountain passes
named in the warnings; if their weather is missing, the gorges are used.

Run:  python 02_build_dataset.py
Output: data/dataset.csv
"""
import numpy as np
import pandas as pd

from config import (DATASET_CSV, LAST_LABELLED, MIN_SEASON, POINTS,
                    SEASON_MONTHS, TRAIN_POINTS, WARNINGS_CSV, WEATHER_CSV)
from features import ALL_FEATURES, compute_features

weather = pd.read_csv(WEATHER_CSV)
warnings = pd.read_csv(WARNINGS_CSV, parse_dates=["date_from", "date_to"])

train_ids = [p for p in TRAIN_POINTS if p in set(weather["point"])]
if not train_ids:
    print("No pass weather found — run 01_download_weather.py again. Using gorges for now.")
    train_ids = [p for p in POINTS if p in set(weather["point"])]
print("Training points:", ", ".join(train_ids))

parts = []
for point_id in train_ids:
    w = weather[weather["point"] == point_id].drop(columns="point")
    f = compute_features(w)
    f["point"] = point_id
    f["label"] = 0
    for _, row in warnings.iterrows():
        mask = (f["date"] >= row["date_from"]) & (f["date"] <= row["date_to"])
        f.loc[mask, "label"] = 1
    parts.append(f)

data = pd.concat(parts, ignore_index=True)
data["season"] = np.where(data["date"].dt.month >= 7, data["date"].dt.year, data["date"].dt.year - 1)
data = data[data["date"].dt.month.isin(SEASON_MONTHS)
            & (data["season"] >= MIN_SEASON)
            & (data["date"] <= LAST_LABELLED)]
data = data[["date", "season", "point", *ALL_FEATURES, "label"]]
data.to_csv(DATASET_CSV, index=False)

print(f"Saved {len(data)} rows to {DATASET_CSV}")
print(f"Dangerous days (label=1): {data['label'].sum()} ({data['label'].mean():.1%})")
print(data.groupby("season")["label"].agg(dangerous="sum", days="count"))
