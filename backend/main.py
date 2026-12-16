"""SafeTrail KG backend — FastAPI.

Endpoints:
  GET  /routes            list of routes
  POST /risk              risk for a route + date: level, reasons, warnings, turn-back time
  POST /checklist         gear list for this route and weather
  POST /plan              save a trip plan (bot notifies the contact)
  POST /checkin/{id}      "I'm back safe"

The avalanche risk comes from the ML model (ml/model.pkl). Wind, cold,
darkness and experience are simple safety rules on top of it.
If the model file is missing, /risk returns a stub so the frontend still works.

Run:  python -m uvicorn main:app --reload     (from the backend folder)
Docs: http://127.0.0.1:8000/docs
"""
import json
import math
import random
import sys
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "ml"))
try:
    from predict import level_of, personal_risk, predict_for_point   # real model
    MODEL_READY = (ROOT / "ml" / "model.pkl").exists()
except Exception as e:                                                  # noqa: BLE001
    print("Model not loaded, using stub:", e)
    MODEL_READY = False

app = FastAPI(title="SafeTrail KG API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ROUTES = json.loads((ROOT / "data" / "routes.json").read_text(encoding="utf-8"))
PLANS: dict[int, dict] = {}     # in memory for the demo; SQLite later

STRONG_GUST_KMH = 60            # stronger gusts: hard to walk, risk of falls
SEVERE_COLD_C = -15             # colder: frostbite risk
DARK_BUFFER_MIN = 45            # in a gorge it gets dark earlier than official sunset


class RiskRequest(BaseModel):
    route_id: str
    date: date
    start_time: str = "09:00"                 # "HH:MM"
    experience: str = "beginner"              # beginner | intermediate | experienced
    has_crampons: Optional[bool] = None       # None = not answered yet
    alone: bool = False


class PlanRequest(BaseModel):
    route_id: str
    hiker_name: str
    return_by: datetime
    contact_telegram: str                     # @username or chat id


# --- helpers ------------------------------------------------------------------
def find_route(route_id: str) -> dict:
    route = next((r for r in ROUTES if r["id"] == route_id), None)
    if route is None:
        raise HTTPException(404, "Route not found")
    return route


def sunset(lat: float, lon: float, d: date, tz_hours: int = 6) -> datetime:
    """Approximate sunset time (NOAA formula), local time Asia/Bishkek."""
    n = d.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    ha = math.degrees(math.acos(math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(decl))
                                - math.tan(la) * math.tan(decl)))
    minutes = 720 - 4 * (lon - ha) - eqtime + tz_hours * 60
    return datetime.combine(d, datetime.min.time()) + timedelta(minutes=minutes)


def timing(route: dict, req: RiskRequest) -> dict:
    """When it gets dark, when to turn back, will the hiker be back in daylight?"""
    start = datetime.combine(req.date, datetime.strptime(req.start_time, "%H:%M").time())
    dark = sunset(route["start"][0], route["start"][1], req.date) - timedelta(minutes=DARK_BUFFER_MIN)
    slow = 1.25 if req.experience == "beginner" else 1.0          # beginners walk slower
    up, down = route["up_h"] * slow, route["down_h"] * slow
    turn_back = dark - timedelta(hours=down)                       # latest moment to head down
    finish = start + timedelta(hours=up + down)
    return {
        "dark_at": dark.strftime("%H:%M"),
        "turn_back_time": min(turn_back, start + timedelta(hours=up)).strftime("%H:%M"),
        "expected_return": finish.strftime("%H:%M"),
        "back_after_dark": finish > dark,
        "latest_start": (dark - timedelta(hours=up + down)).strftime("%H:%M"),
    }


@lru_cache(maxsize=64)
def weather_risk(point: str, day: str) -> dict:
    """Cached: the forecast is fetched once per point and day."""
    return predict_for_point(point, day, lang="ru")


def safety_warnings(weather: dict, t: dict) -> list[str]:
    w = []
    gust = weather.get("gust_max", weather.get("gust_win5", 0))
    if gust >= STRONG_GUST_KMH:
        w.append(f"Сильный ветер: порывы до {gust:.0f} км/ч")
    if weather.get("tmin", 0) <= SEVERE_COLD_C:
        w.append(f"Сильный мороз: до {weather['tmin']:.0f}°C на высоте")
    if t["back_after_dark"]:
        w.append(f"Вы вернётесь после темноты ({t['expected_return']}, темнеет около {t['dark_at']}). "
                 f"Выходите не позже {t['latest_start']}")
    return w


# --- endpoints ----------------------------------------------------------------
@app.get("/routes")
def get_routes():
    return ROUTES


@app.post("/risk")
def get_risk(req: RiskRequest):
    route = find_route(req.route_id)
    t = timing(route, req)

    if not MODEL_READY:                                            # stub for the frontend
        score = round(random.uniform(0, 1), 2)
        return {"route": route["name"], "score": score,
                "level": "low" if score < 0.3 else "medium" if score < 0.6 else "high",
                "reasons": ["Заглушка: модель не загружена"], "warnings": [], **t}

    r = weather_risk(route["point"], req.date.isoformat())
    p = personal_risk(r["score"], experience=req.experience,
                      has_crampons=True if req.has_crampons is None else req.has_crampons,
                      back_after_sunset=t["back_after_dark"], alone=req.alone)
    warnings = safety_warnings(r["weather"], t)
    score = p["score"]
    if warnings and score < 0.3:          # a real hazard is never shown as "low"
        score = 0.3
    reasons = list(r["reasons"])
    if req.experience == "beginner":
        reasons.append("у вас мало опыта в горах")
    if req.has_crampons is False and r["score"] >= 0.3:
        reasons.append("нет кошек при снеге и льде")
    if req.alone:
        reasons.append("вы идёте один")

    return {
        "route": route["name"],
        "score": round(score, 2),
        "level": level_of(score),
        "avalanche_score": r["score"],          # from the ML model
        "avalanche_level": r["level"],
        "reasons": reasons,
        "warnings": warnings,                   # wind, cold, darkness
        "weather": r["weather"],
        **t,
        "data_source": "Weather data by Open-Meteo.com (CC BY 4.0)",
    }


@app.post("/checklist")
def get_checklist(req: RiskRequest):
    """Gear list for this route and day. 'required' items raise the risk if missing."""
    route = find_route(req.route_id)
    t = timing(route, req)
    weather = weather_risk(route["point"], req.date.isoformat())["weather"] if MODEL_READY else {}
    snow = weather.get("snow_past72", 0) + weather.get("snow_next48", 0)
    tmin = weather.get("tmin", 0)
    gust = weather.get("gust_max", weather.get("gust_win5", 0))
    winter = req.date.month in (11, 12, 1, 2, 3, 4)

    items = [
        {"item": "Вода (минимум 1,5 л)", "why": "обезвоживание в горах наступает быстро", "required": True},
        {"item": "Аптечка", "why": "мелкие травмы на тропе — частое дело", "required": True},
        {"item": "Заряженный телефон + павербанк", "why": "в горах батарея садится быстрее", "required": True},
        {"item": "Скачанная офлайн-карта маршрута", "why": "в ущелье часто нет связи", "required": True},
        {"item": "Номер МЧС 112 в телефоне", "why": "звонок бесплатный", "required": True},
        {"item": "Еда / перекус", "why": f"маршрут займёт около {route['up_h'] + route['down_h']:.0f} ч", "required": False},
    ]
    if winter or snow > 0 or tmin < 0:
        items.append({"item": "Кошки или ледоступы", "why": "снег и лёд на тропе", "required": True})
        items.append({"item": "Гамаши", "why": "чтобы снег не попадал в ботинки", "required": False})
    if tmin < 0:
        items += [
            {"item": "Тёплые слои, шапка, перчатки", "why": f"до {tmin:.0f}°C на высоте", "required": True},
            {"item": "Термос с горячим чаем", "why": "согреться на привале", "required": False},
        ]
    if gust >= STRONG_GUST_KMH:
        items.append({"item": "Ветрозащитная куртка, баф", "why": f"порывы до {gust:.0f} км/ч", "required": True})
    if t["back_after_dark"] or route["up_h"] + route["down_h"] >= 5:
        items.append({"item": "Налобный фонарик", "why": f"темнеет около {t['dark_at']}", "required": True})
    if req.experience == "beginner":
        items.append({"item": "Треккинговые палки", "why": "легче спускаться, меньше нагрузка на колени", "required": False})
        items.append({"item": "Не идти одному", "why": "новичку лучше идти с опытным спутником", "required": True})
    return {"route": route["name"], "items": items}


@app.post("/plan")
def create_plan(req: PlanRequest):
    find_route(req.route_id)
    plan_id = len(PLANS) + 1
    PLANS[plan_id] = {**req.model_dump(), "checked_in": False, "created": datetime.now().isoformat()}
    # TODO (bot): send the contact a link t.me/<bot>?start=plan_<id>
    return {"plan_id": plan_id}


@app.post("/checkin/{plan_id}")
def checkin(plan_id: int):
    if plan_id not in PLANS:
        raise HTTPException(404, "Plan not found")
    PLANS[plan_id]["checked_in"] = True
    return {"ok": True}


@app.get("/plans/overdue")
def overdue_plans():
    """Plans whose return time has passed without a check-in (the bot polls this)."""
    now = datetime.now()
    return [{"plan_id": i, **p} for i, p in PLANS.items()
            if not p["checked_in"] and p["return_by"].replace(tzinfo=None) < now]
