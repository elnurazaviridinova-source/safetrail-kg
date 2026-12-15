"""Prediction for the backend.

    from predict import predict_for_point, personal_risk

    r = predict_for_point("ala_archa", "2026-12-15", lang="ru")
    # {'score': 0.81, 'level': 'high', 'reasons': ['ожидается снег: 18 мм осадков за 2 дня', ...]}

    final = personal_risk(r["score"], experience="beginner",
                          has_crampons=False, back_after_sunset=True)

score is a 0–1 danger index: 0.3 = 'medium' alarm threshold, 0.6 = 'high'.
Levels: < 0.3 low, 0.3–0.6 medium, >= 0.6 high.

CLI test:  python predict.py ala_archa 2026-12-15
"""
import sys
import time
from datetime import date as _date
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import ALL_POINTS, LEVELS, MODEL_PATH  # noqa: E402
from features import REASON_TEXT, compute_features  # noqa: E402
from weather_api import _to_daily, fetch  # noqa: E402

_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def level_of(score: float) -> str:
    for limit, name in LEVELS:
        if score < limit:
            return name
    return "high"


def _index(prob: float) -> float:
    """Model probability -> 0–1 danger index.
    'medium' threshold (recall-focused) -> 0.3, 'high' threshold -> 0.6."""
    b = _load()
    t1, t2 = b["threshold"], max(b.get("threshold_high", b["threshold"]), b["threshold"] + 1e-6)
    if prob < t1:
        return 0.3 * prob / t1
    if prob < t2:
        return 0.3 + 0.3 * (prob - t1) / (t2 - t1)
    return min(1.0, 0.6 + 0.4 * (prob - t2) / (1 - t2))


def explain(row: pd.Series, lang="en", top_k=3) -> list[str]:
    """Main reasons: set each feature to a typical (median) value and see how
    much the danger drops. Biggest drops = main reasons."""
    b = _load()
    feats, model, medians = b["features"], b["model"], b["medians"]
    x = row[feats].to_frame().T.astype(float)
    base = model.predict_proba(x)[0, 1]
    effects = {}
    for f in feats:
        x2 = x.copy()
        x2[f] = medians[f]
        effects[f] = base - model.predict_proba(x2)[0, 1]
    top = sorted(effects.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [REASON_TEXT[f][lang].format(v=row[f]) for f, eff in top
            if eff > 0.02 and f in REASON_TEXT]


def predict_from_weather(daily: pd.DataFrame, target_date, lang="en") -> dict:
    """daily: weather of one point, at least 3 days before and 2 days after target_date."""
    b = _load()
    feats = compute_features(daily)
    row = feats[feats["date"] == pd.Timestamp(target_date)]
    if row.empty:
        raise ValueError(f"No weather for {target_date}")
    row = row.iloc[0]
    prob = float(b["model"].predict_proba(row[b["features"]].to_frame().T.astype(float))[0, 1])
    score = _index(prob)
    reasons = explain(row, lang) if score >= 0.3 else []
    if not reasons:
        reasons = [{"en": "no heavy snowfall or sudden warming expected",
                    "ru": "сильного снегопада и резкого потепления не ожидается",
                    "ky": "катуу кар жана кескин жылуулук күтүлбөйт"}[lang]]
    return {
        "date": str(pd.Timestamp(target_date).date()),
        "score": round(score, 2),
        "level": level_of(score),
        "reasons": reasons,
        "weather": {k: round(float(row[k]), 1) for k in
                    ["snow_past72", "snow_next48", "snowfall_win5", "gust_win5", "gust_max", "tmin", "tmax"]},
    }


_FORECAST: dict = {}            # point_id -> (fetched_at, daily DataFrame)
FRESH_S = 3 * 3600              # reuse a forecast for 3 hours
STALE_S = 24 * 3600             # if Open-Meteo refuses, an older forecast is still better than nothing


def get_forecast(lat: float, lon: float, elevation: float) -> pd.DataFrame:
    """Open-Meteo forecast with cache, retry on 429 and stale fallback."""
    key = (round(lat, 2), round(lon, 2), round(elevation, -1))
    cached = _FORECAST.get(key)
    if cached and time.time() - cached[0] < FRESH_S:
        return cached[1]
    last_err = None
    for wait in (0, 2, 5):
        time.sleep(wait)
        try:
            daily = fetch(lat, lon, elevation, forecast=True)
            _FORECAST[key] = (time.time(), daily)
            return daily
        except Exception as e:                                      # noqa: BLE001
            last_err = e
    if cached and time.time() - cached[0] < STALE_S:
        return cached[1]
    raise RuntimeError(f"weather unavailable: {last_err}")


def predict_for_location(lat: float, lon: float, elevation: float, target_date=None, lang="en",
                         forecast_json: dict | None = None) -> dict:
    """Risk for any point in the mountains. forecast_json: raw Open-Meteo answer sent by
    the user's browser (so the server does not hit the Open-Meteo rate limit)."""
    target_date = target_date or _date.today().isoformat()
    daily = _to_daily(forecast_json) if forecast_json else get_forecast(lat, lon, elevation)
    return predict_from_weather(daily, target_date, lang)


def predict_for_point(point_id: str, target_date=None, lang="en", forecast_json: dict | None = None) -> dict:
    """Risk for one of the known gorges (see config.POINTS)."""
    p = ALL_POINTS[point_id]
    out = predict_for_location(p["lat"], p["lon"], p["elevation"], target_date, lang, forecast_json)
    return {"point": point_id, "place": p["name"], **out}


def personal_risk(score: float, experience="beginner", has_crampons=True,
                  back_after_sunset=False, alone=False) -> dict:
    """Combine weather danger with the person's situation (simple rules, not ML)."""
    s = score
    s += {"beginner": 0.10, "intermediate": 0.03, "experienced": 0.0}.get(experience, 0.1)
    if not has_crampons and score >= 0.3:
        s += 0.10
    if back_after_sunset:
        s += 0.10
    if alone:
        s += 0.05
    s = min(s, 1.0)
    return {"score": round(s, 2), "level": level_of(s)}


if __name__ == "__main__":
    point = sys.argv[1] if len(sys.argv) > 1 else "ala_archa"
    day = sys.argv[2] if len(sys.argv) > 2 else None
    print(predict_for_point(point, day, lang="ru"))
