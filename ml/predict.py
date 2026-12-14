"""Prediction for the backend.

    from ml.predict import predict_for_point, personal_risk

    r = predict_for_point("ala_archa", "2026-12-15", lang="ru")
    # {'score': 0.81, 'level': 'high', 'reasons': ['42 см снега за 3 дня', ...], ...}

    final = personal_risk(r["score"], experience="beginner",
                          has_crampons=False, back_after_sunset=True)

CLI test:  python ml/predict.py ala_archa 2026-12-15
"""
import sys
from datetime import date as _date
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import LEVELS, MODEL_PATH, POINTS  # noqa: E402
from features import FEATURES, REASON_TEXT, compute_features  # noqa: E402
from weather_api import fetch  # noqa: E402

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


def explain(row: pd.Series, lang="en", top_k=3) -> list[str]:
    """Why is the risk high? For each feature, replace its value with a typical
    (median) value and see how much the danger probability drops.
    The biggest drops are the main reasons."""
    b = _load()
    model, medians = b["model"], b["medians"]
    x = row[FEATURES].to_frame().T.astype(float)
    base = model.predict_proba(x)[0, 1]
    effects = {}
    for f in FEATURES:
        if f not in REASON_TEXT:
            continue
        x2 = x.copy()
        x2[f] = medians[f]
        effects[f] = base - model.predict_proba(x2)[0, 1]
    top = sorted(effects.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [REASON_TEXT[f][lang].format(v=row[f]) for f, eff in top if eff > 0.02]


def predict_from_weather(daily: pd.DataFrame, target_date, lang="en") -> dict:
    """daily: weather of one point incl. at least 3 days before target_date."""
    b = _load()
    feats = compute_features(daily)
    row = feats[feats["date"] == pd.Timestamp(target_date)]
    if row.empty:
        raise ValueError(f"No weather for {target_date}")
    row = row.iloc[0]
    score = float(b["model"].predict_proba(row[FEATURES].to_frame().T.astype(float))[0, 1])
    reasons = explain(row, lang)
    if not reasons:
        reasons = [{"en": "no significant new snow or warming",
                    "ru": "нет сильного снегопада и резкого потепления"}[lang]]
    return {
        "date": str(pd.Timestamp(target_date).date()),
        "score": round(score, 2),
        "level": level_of(score),
        "reasons": reasons,
        "weather": {k: round(float(row[k]), 1) for k in ["snow_72h", "tmax", "tmean_change_72h", "wind_max"]},
    }


def predict_for_point(point_id: str, target_date=None, lang="en") -> dict:
    """Uses Open-Meteo forecast (last 7 days + next 7 days)."""
    p = POINTS[point_id]
    target_date = target_date or _date.today().isoformat()
    daily = fetch(p["lat"], p["lon"], p["elevation"], forecast=True)
    out = predict_from_weather(daily, target_date, lang)
    return {"point": point_id, "place": p["name"], **out}


def personal_risk(score: float, experience="beginner", has_crampons=True,
                  back_after_sunset=False, alone=False) -> dict:
    """Combine weather danger with the person's situation (simple rules)."""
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
