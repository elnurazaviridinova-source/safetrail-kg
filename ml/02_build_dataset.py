"""Step 2. Features + labels -> one training table.

Label = 1 if the day is inside an MChS avalanche warning period, else 0.
Warnings are mostly national ("mountainous areas of Kyrgyzstan"), so a
national warning labels every point. Regional warnings label only the
matching point.

Run:  python ml/02_build_dataset.py
Output: data/dataset.csv
"""
import pandas as pd

from config import DATASET_CSV, SEASON_MONTHS, WARNINGS_CSV, WEATHER_CSV
from features import FEATURES, compute_features

REGION_TO_POINTS = {"issyk-kul": ["karakol"]}   # "national" = all points

weather = pd.read_csv(WEATHER_CSV)
warnings = pd.read_csv(WARNINGS_CSV, parse_dates=["date_from", "date_to"])

parts = []
for point_id, w in weather.groupby("point"):
    f = compute_features(w.drop(columns="point"))
    f["point"] = point_id
    f["label"] = 0
    for _, row in warnings.iterrows():
        if row["region"] != "national" and point_id not in REGION_TO_POINTS.get(row["region"], []):
            continue
        mask = (f["date"] >= row["date_from"]) & (f["date"] <= row["date_to"])
        f.loc[mask, "label"] = 1
    parts.append(f)

data = pd.concat(parts, ignore_index=True)
data = data[data["date"].dt.month.isin(SEASON_MONTHS)]   # winter season only
data = data[["date", "point", *FEATURES, "label"]]
data.to_csv(DATASET_CSV, index=False)

print(f"Saved {len(data)} rows to {DATASET_CSV}")
print(f"Dangerous days (label=1): {data['label'].sum()} ({data['label'].mean():.1%})")
