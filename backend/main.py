"""SafeTrail KG backend — FastAPI.

Stub version: returns fake risk so the frontend can start working now.
Replace `predict_risk` with the real model when ml/ is ready.
"""
import json
import random
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="SafeTrail KG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROUTES_FILE = Path(__file__).parent.parent / "data" / "routes.json"
ROUTES = json.loads(ROUTES_FILE.read_text(encoding="utf-8"))
PLANS: dict[int, dict] = {}  # in-memory for now; move to SQLite later


class RiskRequest(BaseModel):
    route_id: str
    date: date
    start_time: str          # "10:00"
    experience: str          # "beginner" | "intermediate" | "experienced"


class PlanRequest(BaseModel):
    route_id: str
    hiker_name: str
    return_by: datetime
    contact_telegram: str    # @username or chat id


import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))
try:
    from predict import personal_risk, predict_for_point   # real model
    MODEL_READY = (Path(__file__).parent.parent / "ml" / "model.pkl").exists()
except Exception:
    MODEL_READY = False


def predict_risk(route: dict, req: RiskRequest) -> dict:
    """Real model if ml/model.pkl exists, otherwise a stub for the frontend."""
    if MODEL_READY:
        r = predict_for_point(route["point"], req.date.isoformat(), lang="ru")
        p = personal_risk(r["score"], experience=req.experience)
        return {"score": p["score"], "level": p["level"],
                "weather_score": r["score"], "reasons": r["reasons"],
                "weather": r["weather"], "turn_back_time": "13:30"}  # TODO: from route time
    score = round(random.uniform(0, 1), 2)
    level = "low" if score < 0.33 else "medium" if score < 0.66 else "high"
    return {
        "score": score,
        "level": level,
        "reasons": ["Stub: fresh snow 42 cm in 72 h", "Stub: 35° slope at km 3.2"],
        "turn_back_time": "13:30",
    }


@app.get("/routes")
def get_routes():
    return ROUTES


@app.post("/risk")
def get_risk(req: RiskRequest):
    route = next((r for r in ROUTES if r["id"] == req.route_id), None)
    if route is None:
        raise HTTPException(404, "Route not found")
    return {"route": route["name"], **predict_risk(route, req)}


@app.post("/plan")
def create_plan(req: PlanRequest):
    plan_id = len(PLANS) + 1
    PLANS[plan_id] = {**req.model_dump(), "checked_in": False}
    # TODO: bot sends message to contact
    return {"plan_id": plan_id}


@app.post("/checkin/{plan_id}")
def checkin(plan_id: int):
    if plan_id not in PLANS:
        raise HTTPException(404, "Plan not found")
    PLANS[plan_id]["checked_in"] = True
    return {"ok": True}
