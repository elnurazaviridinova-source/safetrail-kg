# Safe Trail KG 🏔

**Today's risk for a mountain route in Kyrgyzstan, a smart gear checklist, and a Telegram alert to your family if you don't come back on time.**

HACK BISHKEK 2026 · Track 2: Digital City & Community (tourism)

- 🌐 **Live demo:** https://safetrail-kg.onrender.com
- 🤖 **Telegram bot:** [@SafeTrailKG_bot](https://t.me/SafeTrailKG_bot) (button «Safe Trail» opens the app inside Telegram)
- 🌍 Languages: Русский · Кыргызча · English

> **RU, кратко.** Safe Trail KG показывает риск маршрута в горах Кыргызстана на сегодня (ML-модель лавинной опасности + погода + время до темноты), собирает чек-лист снаряжения и отправляет близким тревогу в Telegram, если человек не вернулся вовремя.

![Safe Trail KG: today's risk, gear checklist and the Telegram alert to family](docs/screenshot.png)

---

## Problem

**Who:** local hikers and tourists, especially beginners, going to the mountains near Bishkek (Ala-Archa, Alamedin, Issyk-Ata) and across Kyrgyzstan.
**When:** the evening before or the morning of a hike, especially in winter and shoulder seasons.
**Can't do what:** they cannot check how dangerous a specific route is *today* (fresh snow, avalanche danger, wind, frost, getting back before dark), and usually nobody knows exactly where they went.
**What it costs:** people get lost or injured; rescue operations take days and involve dozens of rescuers.

**Evidence from 8 interviews** with people who recently hiked near Bishkek (Ala-Archa, Ratsek hut, Peak Elektro):
- **8 of 8** had a dangerous or difficult moment on the trail;
- **5 of 8**: family didn't know the exact place or the return time;
- **5 of 8** lacked gear, water or food (summer shoes on snow, weak headlamp, no rain jacket);
- **6 of 8** prefer Telegram to a separate app.

> «Around nine in the evening we were still in the mountains. Only the two of us… it was a bit scary.» — Ademi, 21. Phones died, they missed the bus and paid about 1800 som for a taxi.

Documents:
- [`docs/interviews.md`](docs/interviews.md): all 8 interviews, numbers and quotes (RU).
- [`docs/evidence_news.md`](docs/evidence_news.md): real incidents from Kyrgyz news with links.
- [`docs/competitors_and_impact.md`](docs/competitors_and_impact.md): existing solutions, scale of the problem, launch plan (RU).

## Solution: the user flow

1. **Choose a route.** One of the ready routes, or your own: type a place (`Бишкек — Ала-Арча`), tap the map, or let the app find where the walking part starts (nearest trailhead / end of road).
2. **Check today's risk.** 🟢 low · 🟡 medium · 🔴 high, with the reasons in plain words, the **latest start time** and the **turn-back time** so you are back before dark.
3. **Gear checklist.** Built for today's conditions (snow → crampons and gaiters, frost → thermos, late return → headlamp), with a progress bar.
4. **Leave a plan for family.** The hiker enters only a name and a return time, then shares a link with a family member in Telegram (no phone numbers or usernames are stored). If the hiker doesn't press «I'm back» by the return time, the family gets an **alert with the route and the last known location**. In the mountains there is often no signal, so the alert is sent by our server, not by the hiker's phone.
5. **Trail reviews.** Hikers report conditions (ice, deep snow, closed trail) for others.
6. **SOS 112** button on every screen.

## What already exists and why this is different

| | Safe Trail KG | Cairn (US app) | «112 — Kyrgyzstan» (MChS app) | Maps.me / AllTrails |
|---|---|---|---|---|
| Risk of the route **today** (ML + weather) | ✅ | ❌ | ❌ | ❌ |
| Auto alert to family if not back | ✅ | ✅ | ❌ | ❌ |
| Works in Telegram, no install | ✅ | ❌ | ❌ | ❌ |
| Kyrgyz language, made for Kyrgyzstan | ✅ | ❌ | partly | ❌ |

Cairn only alerts and doesn't assess risk; the 112 app is for reporting an incident after it happened; map apps don't say whether today is dangerous. Safe Trail KG **warns before the hike and raises the alarm after it**. Details: [`docs/competitors_and_impact.md`](docs/competitors_and_impact.md).

## AI / ML core

**Avalanche danger model** (`ml/`, full model card: [`ml/MODEL.md`](ml/MODEL.md)):

- **Data:** 4 years of daily weather (Oct 2022 – Jun 2026) from Open-Meteo (ERA5 archive) for 4 mountain passes (Too-Ashuu, Ala-Bel, Dolon, Chon-Ashuu).
- **Labels:** 37 avalanche-warning periods published by the Ministry of Emergency Situations (MChS) of Kyrgyzstan (`ml/mchs_warnings.csv`).
- **Features:** snowfall over the past 72 h and the next 48 h, a 5-day snow window, snow depth change, wind gusts, warming (thaw) days.
- **Validation:** leave-one-season-out cross-validation (each winter is tested on a model trained on the other winters), so the model is checked on seasons it has never seen.
- **Model selection:** 6 candidates (logistic regression, gradient boosting with monotonic constraints) against a rule baseline «snow in a 5-day window». Best model: logistic regression on snow + timing features, ROC-AUC **0.648** vs **0.637** for the rule.
- **Thresholds:** «medium» is tuned for recall (F2: better a false alarm than a missed avalanche), «high» for balance (F1).
- **Explanations:** each prediction comes with its top reasons, computed by replacing one feature at a time with its typical value and measuring the change in risk.

The ML score is combined with rules for things the model doesn't cover: strong wind gusts (≥ 60 km/h), severe cold (≤ −15 °C), altitude above 4000 m, sunset time (NOAA formula) and walking time (Naismith's rule), plus the person's experience and gear.

> Honest note: the labels are regional MChS warnings, not observed avalanches on each trail, and the dataset is small. The model is a decision-support signal, not a guarantee.

## Tech stack

| Part | Technology |
|---|---|
| ML | Python, pandas, scikit-learn, Open-Meteo API |
| Backend | FastAPI, SQLite, Telegram Bot API (long polling) |
| Frontend | HTML/CSS/JS, Leaflet + OpenStreetMap, Telegram Mini App, PWA |
| Geo | Open-Meteo geocoding & elevation, Nominatim, Overpass API, OSRM |
| Deploy | Render.com |

## Project structure

```
safetrail-kg/
├── backend/     FastAPI API (risk, checklist, plans, reviews) + Telegram bot
├── frontend/    Web app / Telegram Mini App (map, risk, checklist, plan)
├── ml/          Weather download, dataset, training, prediction
├── data/        Ready routes
└── docs/        Problem evidence (interviews, news), competitors, design
```

## Run locally

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000 (app) or http://127.0.0.1:8000/docs (API).

For the Telegram bot, create `backend/.env` from `backend/env.example` and set `TELEGRAM_TOKEN` (never commit it). Don't run the bot locally while the deployed one is running: one token can only be used by one bot instance.

Retrain the model: see [`ml/README.md`](ml/README.md).

## Roadmap

- Offline navigation on real trail tracks (GPS works without signal)
- SMS alert when there is no internet but there is mobile signal
- More regions and routes with verified start points; partnership with MChS and guides
- Satellite tracker support for areas with no signal at all

## Team

| Role | GitHub |
|---|---|
| Project manager (captain) | [@elnurazaviridinova-source](https://github.com/elnurazaviridinova-source) |
| Backend | [@toromamatov-prog](https://github.com/toromamatov-prog) |
| Frontend | [@nurickodev](https://github.com/nurickodev) |
| Designer | [@jn1661](https://github.com/jn1661) |
| Pitcher + ML | [@tolkunbekuulun2007-lang](https://github.com/tolkunbekuulun2007-lang) |

Design: Figma prototypes and screens in [`docs/design/`](docs/design/).

## How we worked

We worked together on one laptop, taking turns, so most commits come from the captain's account. We used an AI coding assistant to write code; the team owned the problem research, interviews, data collection, model training, testing on real phones and deployment. Each team member can explain their part of the project.

## Data & attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.

## Disclaimer

Safe Trail KG is a decision-support tool, not a guarantee of safety. Always check official MChS warnings and go to the mountains prepared. In an emergency call **112**.
