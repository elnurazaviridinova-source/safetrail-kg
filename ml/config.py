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

# Points in the gorges where people hike. Elevation is passed to Open-Meteo so
# temperatures are adjusted to mountain height, not to the valley floor.
POINTS = {
    "ala_archa": {"lat": 42.53, "lon": 74.49, "elevation": 2800, "name": "Ala-Archa"},
    "alamedin":  {"lat": 42.60, "lon": 74.70, "elevation": 2500, "name": "Alamedin"},
    "issyk_ata": {"lat": 42.58, "lon": 74.98, "elevation": 2500, "name": "Issyk-Ata"},
    "karakol":   {"lat": 42.45, "lon": 78.55, "elevation": 2700, "name": "Karakol"},
}

START_DATE = "2022-10-01"   # start of the 2022/23 winter season
SEASON_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5]   # avalanche season; summer is dropped

# Time split: train on older seasons, test on the newest full season.
TEST_FROM = "2025-07-01"    # season 2025/26 is the test set
TEST_TO = "2026-06-30"

# Risk levels shown in the app
LEVELS = [(0.30, "low"), (0.60, "medium"), (1.01, "high")]
