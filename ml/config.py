"""Shared settings for the ML part of SafeTrail KG."""
from pathlib import Path

ML_DIR = Path(__file__).parent
DATA_DIR = ML_DIR.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

WARNINGS_CSV = ML_DIR / "mchs_warnings.csv"      # labels: MChS avalanche warning periods
WEATHER_CSV = DATA_DIR / "weather_daily.csv"     # output of 01_download_weather.py
DATASET_CSV = DATA_DIR / "dataset.csv"           # output of 02_build_dataset.py
MODEL_PATH = ML_DIR / "model.pkl"                # output of 03_train.py
METRICS_PATH = ML_DIR / "metrics.json"
REPORT_DIR = ML_DIR / "report"                   # charts for the pitch

# Hiking gorges: where the app makes predictions for users.
POINTS = {
    "ala_archa": {"lat": 42.53, "lon": 74.49, "elevation": 2800, "name": "Ala-Archa"},
    "alamedin":  {"lat": 42.60, "lon": 74.70, "elevation": 2500, "name": "Alamedin"},
    "issyk_ata": {"lat": 42.58, "lon": 74.98, "elevation": 2500, "name": "Issyk-Ata"},
    "karakol":   {"lat": 42.45, "lon": 78.55, "elevation": 2700, "name": "Karakol"},
}

# Mountain passes named in MChS avalanche warnings. The warnings are written
# for these places, so the model learns on weather here (labels match better)
# and then is applied to the gorges above.
TRAIN_POINTS = {
    "too_ashuu":  {"lat": 42.344, "lon": 73.807, "elevation": 3200, "name": "Too-Ashuu pass"},
    "ala_bel":    {"lat": 42.244, "lon": 73.069, "elevation": 3175, "name": "Ala-Bel pass / Chychkan"},
    "dolon":      {"lat": 41.840, "lon": 75.742, "elevation": 3030, "name": "Dolon pass"},
    "chon_ashuu": {"lat": 42.390, "lon": 79.062, "elevation": 3800, "name": "Chon-Ashuu pass"},
}
ALL_POINTS = {**POINTS, **TRAIN_POINTS}

START_DATE = "2022-10-01"   # start of the 2022/23 winter season
SEASON_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5]   # avalanche season; summer is dropped

# Season 2022/23 has only 2 warnings found in the news -> labels too incomplete.
MIN_SEASON = 2023           # season "2023" = Oct 2023 – May 2024
LAST_LABELLED = "2026-06-30"

# Risk levels shown in the app (probability from the model)
LEVELS = [(0.30, "low"), (0.60, "medium"), (1.01, "high")]
