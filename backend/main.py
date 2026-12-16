"""SafeTrail KG backend — FastAPI.

Endpoints:
  GET  /routes            list of routes
  POST /risk              risk for a route + date: level, reasons, warnings, turn-back time
  POST /checklist         gear list for this route and weather
  POST /plan              save a trip plan (bot notifies the contact)
  POST /checkin/{id}      "I'm back safe"
  GET  /reviews/{route}   trail reports (conditions, rating) for a route
  POST /reviews           add a trail report

The avalanche risk comes from the ML model (ml/model.pkl). Wind, cold,
darkness and experience are simple safety rules on top of it.
If the model file is missing, /risk returns a stub so the frontend still works.

Run:  python -m uvicorn main:app --reload     (from the backend folder)
App:  http://127.0.0.1:8000/
Docs: http://127.0.0.1:8000/docs
"""
import json
import math
import os
import random
import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(Path(__file__).parent))

# Secrets live in backend/.env (never commit it):  TELEGRAM_TOKEN=...   WEB_URL=https://...
ENV_FILE = Path(__file__).parent / ".env"
if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from bot import Bot, now_kg  # noqa: E402
try:
    from config import ALL_POINTS
    from predict import level_of, personal_risk, predict_for_location, predict_for_point   # real model
    MODEL_READY = (ROOT / "ml" / "model.pkl").exists()
except Exception as e:                                                  # noqa: BLE001
    print("Model not loaded, using stub:", e)
    MODEL_READY = False

@asynccontextmanager
async def lifespan(_app):
    start_bot()                     # defined below; runs once when the server starts
    yield


app = FastAPI(title="SafeTrail KG API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ROUTES = json.loads((ROOT / "data" / "routes.json").read_text(encoding="utf-8"))

STRONG_GUST_KMH = 60            # stronger gusts: hard to walk, risk of falls
SEVERE_COLD_C = -15             # colder: frostbite risk
HIGH_ALT_M = 4000               # above this it is mountaineering, not hiking
DARK_BUFFER_MIN = 45            # in a gorge it gets dark earlier than official sunset
DIFFICULTY_ADD = {              # extra risk for a harder route, by the hiker's experience
    "hard":     {"beginner": 0.15, "intermediate": 0.08, "experienced": 0.03},
    "moderate": {"beginner": 0.05, "intermediate": 0.02, "experienced": 0.0},
}
LANGS = ("ru", "ky", "en")

TEXT = {
    "beginner":   {"ru": "у вас мало опыта в горах", "ky": "тоодо тажрыйбаңыз аз", "en": "you have little mountain experience"},
    "no_crampons": {"ru": "нет шипов на обувь, а на тропе снег и лёд", "ky": "жолдо кар жана муз, бирок бут кийимге шиптериңиз жок", "en": "no ice spikes for your boots on snow and ice"},
    "alone":      {"ru": "вы идёте один", "ky": "жалгыз барасыз", "en": "you are going alone"},
    "hard_route": {"ru": "сложный маршрут: длинный путь и большой набор высоты",
                   "ky": "татаал маршрут: жол узун жана бийиктикке көп чыгасыз",
                   "en": "a hard route: long distance and a big climb"},
    "hard_beginner": {"ru": "сложный маршрут для новичка", "ky": "жаңы баштаган адам үчүн татаал маршрут",
                      "en": "a hard route for a beginner"},
    "moderate_beginner": {"ru": "маршрут средней сложности для новичка", "ky": "жаңы баштаган адам үчүн орто татаалдыктагы маршрут",
                          "en": "a moderate route for a beginner"},
    "wind":       {"ru": "Сильный ветер: порывы до {g:.0f} км/ч", "ky": "Катуу шамал: {g:.0f} км/саатка чейин",
                   "en": "Strong wind: gusts up to {g:.0f} km/h"},
    "cold":       {"ru": "Сильный мороз: до {t:.0f}°C на высоте", "ky": "Катуу суук: бийиктикте {t:.0f}°C чейин",
                   "en": "Severe cold: down to {t:.0f}°C at altitude"},
    "dark":       {"ru": "Вы вернётесь после темноты ({ret}, темнеет около {dark}). Выходите не позже {ls}",
                   "ky": "Караңгы киргенден кийин кайтасыз ({ret}, караңгы {dark} чамасында). {ls} кечиктирбей чыгыңыз",
                   "en": "You will be back after dark ({ret}, dark at about {dark}). Start no later than {ls}"},
    "too_long":   {"ru": "Маршрут слишком длинный для одного дня (~{h:.0f} ч при светлом времени до {dark}). Выберите цель ближе или планируйте ночёвку",
                   "ky": "Маршрут бир күнгө өтө узун (~{h:.0f} саат, жарык {dark} чейин). Жакыныраак максат тандаңыз же түнөп калууну пландаңыз",
                   "en": "Too long for a day hike (~{h:.0f} h, daylight until {dark}). Pick a closer goal or plan an overnight trip"},
    "high_alt":   {"ru": "Высота цели {e} м — это высотный альпинизм, а не поход: нужны акклиматизация, опытный гид, специальное снаряжение и регистрация в МЧС",
                   "ky": "Максаттын бийиктиги {e} м — бул жөө жүрүш эмес, бийик тоо альпинизми: аклиматизация, тажрыйбалуу гид, атайын жабдуу жана ӨКМде каттоо керек",
                   "en": "The goal is at {e} m: this is high-altitude mountaineering, not a hike. You need acclimatisation, an experienced guide, technical gear and registration with the Emergency Ministry"},
    "stub":       {"ru": "Заглушка: модель не загружена", "ky": "Убактылуу: модель жүктөлгөн жок", "en": "Stub: model not loaded"},
    "no_weather": {"ru": "прогноз погоды временно недоступен — риск оценён по времени, темноте и опыту",
                   "ky": "аба ырайы убактылуу жеткиликсиз — тобокел убакыт, караңгылык жана тажрыйба боюнча бааланды",
                   "en": "weather forecast temporarily unavailable — risk based on timing, darkness and experience"},
}

# item key -> {lang: (item, why)}
GEAR = {
    "water":     {"ru": ("Вода или термос с чаем, 1–1,5 л", "обезвоживание в горах наступает быстро"),
                  "ky": ("Суу же чай куюлган термос, 1–1,5 л", "тоодо суусуздук тез болот"),
                  "en": ("Water or a thermos of tea, 1–1.5 L", "dehydration comes fast in the mountains")},
    "boots":     {"ru": ("Треккинговая обувь с хорошим протектором", "камни и осыпи на тропе"),
                  "ky": ("Таманы жакшы треккинг бут кийими", "жолдо таштар жана шагыл"),
                  "en": ("Hiking boots with a good tread", "rocks and scree on the trail")},
    "boots_snow": {"ru": ("Треккинговая обувь с хорошим протектором", "на тропе снег, нужна непромокаемая обувь"),
                  "ky": ("Таманы жакшы треккинг бут кийими", "жолдо кар бар, суу өткөрбөгөн бут кийим керек"),
                  "en": ("Hiking boots with a good tread", "snow on the trail: waterproof boots needed")},
    "sun":       {"ru": ("Солнцезащитный крем SPF и очки", "на высоте и на снегу солнце сильнее"),
                  "ky": ("Күндөн коргоочу SPF крем жана көз айнек", "бийиктикте жана карда күн күчтүүрөөк"),
                  "en": ("Sunscreen (SPF) and sunglasses", "the sun is stronger at altitude and on snow")},
    "firstaid":  {"ru": ("Аптечка", "мелкие травмы на тропе — частое дело"),
                  "ky": ("Дары-дармек кутучасы", "жолдо майда жаракаттар көп болот"),
                  "en": ("First aid kit", "small injuries on the trail are common")},
    "phone":     {"ru": ("Заряженный телефон + павербанк", "в горах батарея садится быстрее"),
                  "ky": ("Кубатталган телефон + павербанк", "тоодо батарея тез отурат"),
                  "en": ("Charged phone + power bank", "batteries drain faster in the cold")},
    "map":       {"ru": ("Скачанная офлайн-карта маршрута", "в ущелье часто нет связи"),
                  "ky": ("Маршруттун офлайн картасы", "капчыгайда көп учурда байланыш жок"),
                  "en": ("Offline map of the route", "there is often no signal in the gorge")},
    "sos":       {"ru": ("Номер МЧС 112 в телефоне", "звонок бесплатный"),
                  "ky": ("ӨКМ номери 112 телефондо", "чалуу акысыз"),
                  "en": ("Emergency number 112 saved", "the call is free")},
    "food":      {"ru": ("Сытный перекус", "маршрут займёт около {h:.0f} ч"),
                  "ky": ("Тойгузуучу жеңил тамак", "маршрут болжол менен {h:.0f} саат алат"),
                  "en": ("Filling snacks", "the route takes about {h:.0f} h")},
    "crampons":  {"ru": ("Шипы на обувь (ледоступы)", "снег и лёд на тропе"),
                  "ky": ("Бут кийимге муз шиптери", "жолдо кар жана муз"),
                  "en": ("Ice spikes for boots (microspikes)", "snow and ice on the trail")},
    "gaiters":   {"ru": ("Гамаши", "чтобы снег не попадал в ботинки"),
                  "ky": ("Гамаштар", "бут кийимге кар кирбеши үчүн"),
                  "en": ("Gaiters", "keep snow out of your boots")},
    "warm":      {"ru": ("Тёплая одежда слоями + ветро- и влагозащита", "до {t:.0f}°C на высоте"),
                  "ky": ("Катмарлуу жылуу кийим + шамалдан жана нымдан коргоо", "бийиктикте {t:.0f}°C чейин"),
                  "en": ("Warm layers + wind and rain protection", "down to {t:.0f}°C at altitude")},
    "warm_any":  {"ru": ("Тёплая одежда слоями + ветро- и влагозащита", "на высоте холодно и дует"),
                  "ky": ("Катмарлуу жылуу кийим + шамалдан жана нымдан коргоо", "бийиктикте суук жана шамал болот"),
                  "en": ("Warm layers + wind and rain protection", "it is cold and windy at altitude")},
    "warm_wind": {"ru": ("Тёплая одежда слоями + ветро- и влагозащита", "порывы ветра до {g:.0f} км/ч"),
                  "ky": ("Катмарлуу жылуу кийим + шамалдан жана нымдан коргоо", "шамал {g:.0f} км/саатка чейин"),
                  "en": ("Warm layers + wind and rain protection", "gusts up to {g:.0f} km/h")},
    "thermos":   {"ru": ("Термос с горячим чаем", "согреться на привале"),
                  "ky": ("Ысык чай куюлган термос", "эс алганда жылынуу үчүн"),
                  "en": ("Thermos with hot tea", "to warm up at stops")},
    "windproof": {"ru": ("Ветрозащитная куртка, баф", "порывы до {g:.0f} км/ч"),
                  "ky": ("Шамалдан коргоочу куртка, баф", "шамал {g:.0f} км/саатка чейин"),
                  "en": ("Windproof jacket, buff", "gusts up to {g:.0f} km/h")},
    "headlamp":  {"ru": ("Налобный фонарик", "темнеет около {dark}"),
                  "ky": ("Башка тагуучу фонарь", "караңгы {dark} чамасында"),
                  "en": ("Headlamp", "dark at about {dark}")},
    "poles_snow": {"ru": ("Треккинговые палки", "держат равновесие на снегу и льду"),
                  "ky": ("Треккинг таяктары", "карда жана музда тең салмакты кармайт"),
                  "en": ("Trekking poles", "keep your balance on snow and ice")},
    "poles":     {"ru": ("Треккинговые палки", "легче спускаться, меньше нагрузка на колени"),
                  "ky": ("Треккинг таяктары", "түшүү жеңил, тизеге басым аз"),
                  "en": ("Trekking poles", "easier descent, less strain on knees")},
    "notalone":  {"ru": ("Не идти одному", "новичку лучше идти с опытным спутником"),
                  "ky": ("Жалгыз барбаңыз", "жаңы баштагандарга тажрыйбалуу шерик менен баруу жакшы"),
                  "en": ("Don't go alone", "beginners should go with an experienced partner")},
}

BOT = None                      # Telegram bot, started if TELEGRAM_TOKEN is set


class CustomRoute(BaseModel):
    """A route the user drew on the map: start A, goal B. Numbers are computed in the app
    (straight line x1.3, elevations from Open-Meteo, Naismith's rule) and are approximate."""
    start: list[float]                        # [lat, lon]
    end: list[float]
    elev_start: float = 0
    elev_end: float = 0
    distance_km: float
    gain_m: float
    up_h: float
    down_h: float
    difficulty: str = "moderate"


# Simplified Kyrgyzstan border (lat, lon). A plain box let in Almaty, Andijan, Kashgar.
KG_BORDER = [(42.25,70.95),(42.55,71.15),(42.65,71.9),(42.78,73.4),(42.98,73.9),(43.02,74.5),(42.97,74.9),(42.9,75.3),(42.93,75.8),(42.98,76.5),(42.98,77.2),(42.95,78.0),(42.85,78.9),(42.65,79.6),(42.32,80.28),(42.0,80.22),(41.75,79.5),(41.35,78.5),(41.05,77.6),(40.9,76.8),(40.6,75.9),(40.6,75.6),(40.45,75.0),(40.25,74.6),(39.9,74.0),(39.55,73.8),(39.35,73.6),(39.25,73.0),(39.22,72.85),(39.35,72.4),(39.4,72.0),(39.45,71.2),(39.55,70.6),(39.6,70.0),(39.75,69.5),(39.9,69.25),(40.05,69.4),(40.0,70.0),(39.98,70.5),(40.15,70.9),(40.2,71.4),(40.25,71.8),(40.35,72.3),(40.6,72.45),(40.8,72.65),(41.0,72.5),(41.2,72.05),(41.35,71.6),(41.25,71.1),(41.35,70.7),(41.55,70.3),(41.9,70.35),(42.1,70.7)]


def in_kg(lat: float, lon: float) -> bool:
    inside = False
    for i in range(len(KG_BORDER)):
        y1, x1 = KG_BORDER[i]
        y2, x2 = KG_BORDER[i - 1]
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


CUSTOM_NAME = {"ru": "Свой маршрут", "ky": "Өз маршрутум", "en": "Custom route"}


class RiskRequest(BaseModel):
    route_id: str
    custom: Optional[CustomRoute] = None      # when route_id == "custom"
    date: date
    start_time: str = "09:00"                 # "HH:MM"
    experience: str = "beginner"              # beginner | intermediate | experienced
    has_crampons: Optional[bool] = None       # None = not answered yet
    alone: bool = False
    lang: str = "ru"                          # ru | ky | en
    forecast: Optional[dict] = None           # raw Open-Meteo forecast fetched by the browser


class ReviewRequest(BaseModel):
    route_id: str
    rating: int = 5                           # 1–5
    conditions: list[str] = []                # ice, deep_snow, clear, wildlife, closed, crowded
    text: str = ""
    author: str = ""


CONDITIONS = {"ice", "deep_snow", "clear", "wildlife", "closed", "crowded"}
DB_PATH = ROOT / "data" / "safetrail.db"


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS reviews (
        id INTEGER PRIMARY KEY AUTOINCREMENT, route_id TEXT, rating INTEGER,
        conditions TEXT, text TEXT, author TEXT, created TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS plans (
        id INTEGER PRIMARY KEY AUTOINCREMENT, route_id TEXT, hiker_name TEXT, return_by TEXT,
        contact_telegram TEXT, lang TEXT DEFAULT 'ru', checked_in INTEGER DEFAULT 0,
        contact_chat_id INTEGER, hiker_chat_id INTEGER, last_lat REAL, last_lon REAL, last_time TEXT,
        reminded INTEGER DEFAULT 0, alerted INTEGER DEFAULT 0, created TEXT)""")
    try:                                    # databases created before custom routes existed
        con.execute("ALTER TABLE plans ADD COLUMN route_json TEXT")
    except sqlite3.OperationalError:
        pass
    return con


class PlanRequest(BaseModel):
    route_id: str
    custom: Optional[CustomRoute] = None
    hiker_name: str
    return_by: datetime                       # local Bishkek time, e.g. 2026-12-16T17:30:00
    contact_telegram: str = ""                # @username (for display; the contact joins via the link)
    lang: str = "ru"
    hiker_chat_id: Optional[int] = None       # set when the app is opened inside Telegram


# --- helpers ------------------------------------------------------------------
def lang_of(req) -> str:
    return req.lang if req.lang in LANGS else "ru"


def route_name(route: dict, lang: str) -> str:
    if route.get("id") == "custom":
        return CUSTOM_NAME.get(lang, CUSTOM_NAME["ru"])
    return route.get(f"name_{lang}", route["name"]) if lang != "ru" else route["name"]


GEAR_GROUP = {"warm": "clothing", "warm_any": "clothing", "warm_wind": "clothing", "windproof": "clothing",
              "gaiters": "clothing", "boots": "clothing", "boots_snow": "clothing",
              "water": "food", "food": "food", "thermos": "food"}       # the rest: "safety"


def gear(key: str, lang: str, required: bool, **fmt) -> dict:
    item, why = GEAR[key][lang]
    return {"key": key, "item": item, "why": why.format(**fmt), "required": required,
            "group": GEAR_GROUP.get(key, "safety")}


def custom_route(c: CustomRoute) -> dict:
    for lat, lon in (c.start, c.end):
        if not in_kg(lat, lon):
            raise HTTPException(422, "Point is outside Kyrgyzstan")
    if not (0 < c.distance_km <= 150 and 0 < c.up_h <= 72 and 0 < c.down_h <= 72):
        raise HTTPException(422, "Route numbers out of range")
    return {"id": "custom", "name": CUSTOM_NAME["ru"], "start": c.start, "end": c.end,
            "distance_km": round(c.distance_km, 1), "gain_m": round(c.gain_m), "up_h": c.up_h, "down_h": c.down_h,
            "difficulty": c.difficulty if c.difficulty in ("easy", "moderate", "hard") else "moderate",
            "point": None, "model_point": {"lat": c.end[0], "lon": c.end[1],
                                           "elevation": max(c.elev_end, c.elev_start, 1500)}}


def route_of(req) -> dict:
    """Known route by id, or the custom route sent by the app."""
    if req.route_id == "custom":
        if not req.custom:
            raise HTTPException(422, "Custom route needs start and end points")
        return custom_route(req.custom)
    return find_route(req.route_id)


def plan_route(plan: dict) -> dict:
    """Route of a saved plan (used by the bot)."""
    if plan.get("route_json"):
        return json.loads(plan["route_json"])
    return find_route(plan["route_id"])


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
        # "dark": darkness limits the hike; "goal": plenty of daylight, this is just when you reach the goal
        "turn_back_reason": "dark" if turn_back < start + timedelta(hours=up) else "goal",
        "start_time": start.strftime("%H:%M"),
        "expected_return": finish.strftime("%H:%M"),
        "back_after_dark": finish > dark,
        "latest_start": (dark - timedelta(hours=up + down)).strftime("%H:%M"),
        "too_long": dark - timedelta(hours=up + down) < datetime.combine(req.date, datetime.min.time()) + timedelta(hours=6),
        "total_h": round(up + down, 1),
    }


def weather_risk(route: dict, day: str, lang: str = "ru", forecast: Optional[dict] = None) -> Optional[dict]:
    """ML avalanche risk + weather for a route. Returns None if no forecast can be obtained."""
    try:
        if route.get("point"):
            return predict_for_point(route["point"], day, lang=lang, forecast_json=forecast)
        mp = route["model_point"]
        return predict_for_location(mp["lat"], mp["lon"], mp["elevation"], day, lang=lang, forecast_json=forecast)
    except Exception as e:                                          # noqa: BLE001
        print("Weather/model unavailable:", e)
        return None


def safety_warnings(weather: dict, t: dict, lang: str) -> list[str]:
    w = []
    gust = weather.get("gust_max", weather.get("gust_win5", 0))
    if gust >= STRONG_GUST_KMH:
        w.append(TEXT["wind"][lang].format(g=gust))
    if weather.get("tmin", 0) <= SEVERE_COLD_C:
        w.append(TEXT["cold"][lang].format(t=weather["tmin"]))
    if t.get("too_long"):
        w.append(TEXT["too_long"][lang].format(h=t["total_h"], dark=t["dark_at"]))
    elif t["back_after_dark"]:
        w.append(TEXT["dark"][lang].format(ret=t["expected_return"], dark=t["dark_at"], ls=t["latest_start"]))
    return w


# --- endpoints ----------------------------------------------------------------
@app.get("/routes")
def get_routes():
    """Routes + the model weather point, so the browser can fetch the forecast itself."""
    out = []
    for r in ROUTES:
        mp = ALL_POINTS.get(r["point"]) if MODEL_READY else None
        out.append({**r, "model_point": {k: mp[k] for k in ("lat", "lon", "elevation")} if mp else None})
    return out


@app.post("/risk")
def get_risk(req: RiskRequest):
    route = route_of(req)
    lang = lang_of(req)
    t = timing(route, req)

    if not MODEL_READY:                                            # stub for the frontend
        score = round(random.uniform(0, 1), 2)
        return {"route": route_name(route, lang), "score": score,
                "level": "low" if score < 0.3 else "medium" if score < 0.6 else "high",
                "reasons": [TEXT["stub"][lang]], "warnings": [], **t}

    r = weather_risk(route, req.date.isoformat(), lang, req.forecast)
    if r is None:                     # no forecast: stay cautious, use timing/experience rules only
        r = {"score": 0.3, "level": "medium", "reasons": [TEXT["no_weather"][lang]], "weather": {},
             "unavailable": True}
    p = personal_risk(r["score"], experience=req.experience,
                      has_crampons=True if req.has_crampons is None else req.has_crampons,
                      back_after_sunset=t["back_after_dark"], alone=req.alone)
    warnings = safety_warnings(r["weather"], t, lang)
    score = p["score"]
    # Route difficulty and today's hazards also raise the risk, not only the avalanche model.
    diff = route.get("difficulty", "moderate")
    score += DIFFICULTY_ADD.get(diff, {}).get(req.experience, 0.0)
    w = r["weather"] or {}
    cold = w.get("tmin", 0) <= SEVERE_COLD_C
    windy = w.get("gust_max", w.get("gust_win5", 0)) >= STRONG_GUST_KMH
    score += 0.05 * cold + 0.05 * windy
    if req.experience == "beginner" and diff == "hard" and (cold or windy or t["back_after_dark"] or t["too_long"]):
        score = max(score, 0.6)           # dangerous combination: always "high"
    score = min(score, 1.0)
    if req.custom and max(req.custom.elev_end, req.custom.elev_start) >= HIGH_ALT_M:
        warnings.insert(0, TEXT["high_alt"][lang].format(e=round(max(req.custom.elev_end, req.custom.elev_start))))
        score = 1.0                       # high-altitude mountaineering is always "high" for a hiking app
    if warnings and score < 0.3:          # a real hazard is never shown as "low"
        score = 0.3
    reasons = list(r["reasons"])
    if req.experience == "beginner":
        reasons.append(TEXT["beginner"][lang])
    if diff == "hard":
        reasons.append(TEXT["hard_beginner" if req.experience == "beginner" else "hard_route"][lang])
    elif diff == "moderate" and req.experience == "beginner":
        reasons.append(TEXT["moderate_beginner"][lang])
    if req.has_crampons is False and r["score"] >= 0.3:
        reasons.append(TEXT["no_crampons"][lang])
    if req.alone:
        reasons.append(TEXT["alone"][lang])

    return {
        "route": route_name(route, lang),
        "score": round(score, 2),
        "level": level_of(score),
        "avalanche_score": None if r.get("unavailable") else r["score"],     # from the ML model
        "avalanche_level": None if r.get("unavailable") else r["level"],
        "reasons": reasons,
        "warnings": warnings,                   # wind, cold, darkness
        "weather": r["weather"],
        **t,
        "data_source": "Weather data by Open-Meteo.com (CC BY 4.0)",
    }


@app.post("/checklist")
def get_checklist(req: RiskRequest):
    """Gear list for this route and day. 'required' items raise the risk if missing."""
    route = route_of(req)
    lang = lang_of(req)
    t = timing(route, req)
    r = weather_risk(route, req.date.isoformat(), lang, req.forecast) if MODEL_READY else None
    weather = r["weather"] if r else {}
    snow = weather.get("snow_past72", 0) + weather.get("snow_next48", 0)
    tmin = weather.get("tmin", 0)
    gust = weather.get("gust_max", weather.get("gust_win5", 0))
    winter = req.date.month in (11, 12, 1, 2, 3, 4)
    hours = route["up_h"] + route["down_h"]

    snowy = winter or snow > 0 or tmin < 0
    if gust >= STRONG_GUST_KMH:
        warm = gear("warm_wind", lang, True, g=gust)
    elif weather and tmin < 0:
        warm = gear("warm", lang, True, t=tmin)
    else:
        warm = gear("warm_any", lang, snowy)
    items = [gear("water", lang, True), gear("boots_snow" if snowy else "boots", lang, True), warm,
             gear("firstaid", lang, True), gear("phone", lang, True), gear("map", lang, True),
             gear("sos", lang, True), gear("food", lang, False, h=hours), gear("sun", lang, snowy)]
    if snowy:
        items += [gear("crampons", lang, True), gear("gaiters", lang, False), gear("poles_snow", lang, True)]
    else:
        items.append(gear("poles", lang, False))
    if t["back_after_dark"] or hours >= 5:
        items.append(gear("headlamp", lang, True, dark=t["dark_at"]))
    if req.experience == "beginner":
        items.append(gear("notalone", lang, True))
    return {"route": route_name(route, lang), "items": items}


@app.get("/reviews/{route_id}")
def get_reviews(route_id: str, limit: int = 20):
    """Latest trail reports for a route + summary (average rating, conditions in the last 7 days)."""
    find_route(route_id)
    with db() as con:
        rows = con.execute("SELECT * FROM reviews WHERE route_id=? ORDER BY created DESC LIMIT ?",
                           (route_id, limit)).fetchall()
    reviews = [{**dict(r), "conditions": json.loads(r["conditions"] or "[]")} for r in rows]
    week_ago = (now_kg() - timedelta(days=7)).isoformat()
    recent = {}
    for r in reviews:
        if r["created"] >= week_ago:
            for c in r["conditions"]:
                recent[c] = recent.get(c, 0) + 1
    avg = round(sum(r["rating"] for r in reviews) / len(reviews), 1) if reviews else None
    return {"route_id": route_id, "count": len(reviews), "avg_rating": avg,
            "recent_conditions": recent, "reviews": reviews}


@app.post("/reviews")
def add_review(req: ReviewRequest):
    find_route(req.route_id)
    if not 1 <= req.rating <= 5:
        raise HTTPException(422, "rating must be 1–5")
    conds = [c for c in req.conditions if c in CONDITIONS]
    with db() as con:
        cur = con.execute("INSERT INTO reviews (route_id, rating, conditions, text, author, created) VALUES (?,?,?,?,?,?)",
                          (req.route_id, req.rating, json.dumps(conds), req.text.strip()[:500],
                           req.author.strip()[:40], now_kg().isoformat(timespec="minutes")))
    return {"id": cur.lastrowid}


@app.post("/plan")
def create_plan(req: PlanRequest):
    route = route_of(req)
    with db() as con:
        cur = con.execute("INSERT INTO plans (route_id, hiker_name, return_by, contact_telegram, lang, hiker_chat_id, created, route_json) "
                          "VALUES (?,?,?,?,?,?,?,?)",
                          (req.route_id, req.hiker_name.strip()[:40], req.return_by.replace(tzinfo=None).isoformat(timespec="seconds"),
                           req.contact_telegram.strip()[:64], lang_of(req), req.hiker_chat_id,
                           now_kg().isoformat(timespec="seconds"),
                           json.dumps(route, ensure_ascii=False) if route["id"] == "custom" else None))
        plan_id = cur.lastrowid
    links = {}
    if BOT:
        links = {"contact_link": f"https://t.me/{BOT.username}?start=plan_{plan_id}",
                 "hiker_link": f"https://t.me/{BOT.username}?start=hike_{plan_id}"}
    return {"plan_id": plan_id, **links}


def do_checkin(plan_id: int) -> bool:
    with db() as con:
        row = con.execute("SELECT * FROM plans WHERE id=?", (plan_id,)).fetchone()
        if not row:
            return False
        already = row["checked_in"]
        con.execute("UPDATE plans SET checked_in=1 WHERE id=?", (plan_id,))
    if BOT and not already:
        BOT.notify_back(dict(row))
    return True


@app.post("/checkin/{plan_id}")
def checkin(plan_id: int):
    if not do_checkin(plan_id):
        raise HTTPException(404, "Plan not found")
    return {"ok": True}


@app.get("/plans/overdue")
def overdue_plans():
    """Plans whose return time has passed without a check-in."""
    with db() as con:
        rows = con.execute("SELECT id, route_id, hiker_name, return_by, last_lat, last_lon, last_time FROM plans "
                           "WHERE checked_in=0 AND return_by < ?", (now_kg().isoformat(timespec="seconds"),)).fetchall()
    return [dict(r) for r in rows]


def start_bot():
    global BOT
    token = os.environ.get("TELEGRAM_TOKEN", "")
    if not token:
        print("TELEGRAM_TOKEN not set: bot is off (create backend/.env)")
        return
    try:
        BOT = Bot(token, db, plan_route, route_name, do_checkin, os.environ.get("WEB_URL", ""),
                  grace_min=int(os.environ.get("ALERT_GRACE_MIN", "30")))
        BOT.start()
    except Exception as e:                                          # noqa: BLE001
        print("Bot not started:", e)
    keep_awake()


def keep_awake():
    """Free hosting (Render) sleeps after 15 min without visitors, which would stop the bot.
    The server visits itself every 10 minutes to stay awake."""
    url = os.environ.get("WEB_URL", "")
    if not url.startswith("https://"):
        return

    def loop():
        while True:
            time.sleep(600)
            try:
                requests.get(url.rstrip("/") + "/health", timeout=20)
            except Exception:                                       # noqa: BLE001
                pass
    import requests
    threading.Thread(target=loop, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_READY, "bot": BOT.username if BOT else None}


# The web app (frontend/index.html) is served by the same server, so the app
# and the API live at one address: http://127.0.0.1:8000/  (must stay last).
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
