# SafeTrail KG 🏔

**Mountain route risk forecast for tourists in Kyrgyzstan + trip plan for family and friends.**

HACK BISHKEK 2026 · Track 2: Digital City & Community (tourism)

## Problem

Tourists and beginners go hiking near Bishkek (Ala-Archa, Alamedin, Issyk-Ata) and across Kyrgyzstan without knowing how dangerous a route is *today*: avalanches, fresh snow, weather, whether they will be back before dark. Often nobody knows exactly where they went. People get lost, get frostbite, and search operations take days.

- **Who:** tourists and inexperienced hikers
- **When:** before a day hike or 2–3 day trip, especially in winter and shoulder seasons
- **Can't do what:** assess today's risk for a specific trail; leave a plan so they can be found
- **What it costs:** lost people, injuries, multi-day rescue operations

## Solution

1. Choose a route, date, start time and your experience level
2. Get a risk level 🟢🟡🔴 with reasons and a **turn-back time**
3. Leave a **trip plan** for a contact in Telegram — if you don't check in on time, they get an alert with your last known point and the likely search zone
4. Download an offline map (no mobile signal in the mountains)

## AI / ML

- **Avalanche danger model** — LightGBM on historical weather (Open-Meteo); labels from Ministry of Emergency Situations (MChS) avalanche warning dates. Metrics: precision, recall, ROC-AUC on a held-out season, compared to a rule-based baseline.
- **Route difficulty & time** — OpenStreetMap tracks + SRTM elevation: distance, elevation gain, steep slopes, estimated time.
- **Explanations** — SHAP shows which factors drove the risk.

## Project structure

```
safetrail-kg/
├── backend/     FastAPI API + Telegram bot
├── frontend/    Web app (map, risk screen, trip plan)
├── ml/          Data collection, model training, metrics
└── data/        Routes and datasets
```

## Run locally

### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs to see the API.

### Frontend
See `frontend/README.md`.

### ML
See `ml/README.md`.

## Team

| Role | Name |
|---|---|
| Team lead + ML | |
| Backend | |
| Frontend | |
| Designer | |
| Pitcher | |

## Disclaimer

SafeTrail KG is a decision-support tool, not a guarantee of safety. Always check official MChS warnings and go to the mountains prepared.
