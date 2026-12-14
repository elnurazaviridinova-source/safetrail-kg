"""Step 1. Download historical daily weather for the gorges and the passes.

Run:  python 01_download_weather.py
Output: data/weather_daily.csv

- Downloads each point in yearly pieces (small requests work on slow internet).
- Saves after every point: if something fails, run the script again — it
  downloads only the points that are still missing.
- Waits between requests and retries on "429 Too Many Requests" and timeouts.
"""
import time
from datetime import date, timedelta

import pandas as pd
import requests

from config import ALL_POINTS, START_DATE, WEATHER_CSV
from weather_api import fetch

END = date.today() - timedelta(days=6)   # archive is ~5 days behind


def year_chunks(start: str, end: date):
    s = date.fromisoformat(start)
    while s <= end:
        e = min(date(s.year, 12, 31), end)
        yield s.isoformat(), e.isoformat()
        s = e + timedelta(days=1)


def fetch_with_retry(p, start, end):
    for attempt in range(1, 6):
        try:
            return fetch(p["lat"], p["lon"], p["elevation"], start=start, end=end)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code != 429 or attempt == 5:
                raise
            wait = 60 * attempt
            print(f"    Open-Meteo asks to slow down (429). Waiting {wait} s ({attempt}/5) ...")
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 5:
                raise
            wait = 15 * attempt
            print(f"    Slow connection, retrying in {wait} s ({attempt}/5) ...")
        time.sleep(wait)


have = pd.read_csv(WEATHER_CSV) if WEATHER_CSV.exists() else pd.DataFrame()
done = set(have["point"]) if len(have) else set()
todo = [p for p in ALL_POINTS if p not in done]
print(f"Already downloaded: {sorted(done) or '-'}")
print(f"To download: {todo or 'nothing, all points are here'}")

try:
    for point_id in todo:
        p = ALL_POINTS[point_id]
        print(f"Downloading {p['name']} ...")
        pieces = []
        for s, e in year_chunks(START_DATE, END):
            print(f"  {s} → {e}")
            pieces.append(fetch_with_retry(p, s, e))
            time.sleep(5)                                  # be polite to the free API
        df = pd.concat(pieces, ignore_index=True)
        df.insert(0, "point", point_id)
        have = pd.concat([have, df], ignore_index=True)
        have.to_csv(WEATHER_CSV, index=False)              # save after every point
        print(f"  saved ({len(have)} rows total)")
except Exception as e:
    print(f"\nStopped: {type(e).__name__}. Everything downloaded so far is saved.")
    print("Run the same command again later — it continues from where it stopped.")
    raise SystemExit(1)

print(f"Done: {have['point'].nunique()} points, {len(have)} rows in {WEATHER_CSV}")
