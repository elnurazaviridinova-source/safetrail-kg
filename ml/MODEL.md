# Model card: avalanche danger model

The model estimates how likely an avalanche danger period is on a given day in the mountains near a route. It is the AI/ML core of Safe Trail KG: its score is the main part of the route's risk level.

## What it predicts

- **Input:** weather for a day at a mountain point (past 3 days + forecast for the next 2 days).
- **Output:** a probability 0–1 that this day falls into an avalanche danger period, turned into a level: 🟢 low · 🟡 medium · 🔴 high, plus the top reasons in plain words (RU / KG / EN).

## Data

| | |
|---|---|
| Weather | Open-Meteo: ERA5 historical archive for training, forecast API for today |
| Period | October 2022 – June 2026, cold season (4 winters) |
| Training points | 4 mountain passes: Too-Ashuu, Ala-Bel, Dolon, Chon-Ashuu (3000–3800 m) |
| Prediction points | Gorges with hiking routes: Ala-Archa, Alamedin, Issyk-Ata, Karakol |
| Labels | **37 avalanche-warning periods** published by the Ministry of Emergency Situations (MChS) of Kyrgyzstan: `mchs_warnings.csv` |

A day is labelled **1** if it falls inside an MChS warning period, otherwise **0**.

## Features

Snow is not measured directly in the archive, so we estimate it: precipitation on a cold day (mean temperature ≤ 1 °C or max ≤ 3 °C) counts as snow.

| Feature | Meaning |
|---|---|
| `snow_past72` | snow over the last 3 days |
| `snow_next48` | snow forecast for the next 2 days |
| `snow_win5` | both together: a 5-day snow window |
| `snowfall_win5` | snowfall (cm) in the 5-day window |
| `precip_win5` | all precipitation in the 5-day window |
| `depth_chg3` | growth of the snowpack over 3 days |
| `gust_win5` | strongest wind gusts in the window |
| `warm_next2` | warming over the next 2 days (sudden thaw) |

These follow how avalanche forecasters think: fresh heavy snow, wind loading and sudden warming are the main triggers.

## Training and validation

- **Leave-one-season-out cross-validation:** each winter is predicted by a model trained only on the other winters. This checks the model on seasons it has never seen, not on random days from the same storm.
- **6 candidates:** logistic regression and gradient boosting (with monotonic constraints: more snow can only raise the risk), each on 3 feature sets.
- **Baseline:** a simple rule, «there was snow in the 5-day window».
- **Thresholds:** «medium» is tuned for recall with F2 (a false alarm is better than a missed avalanche day), «high» for balance with F1.

## Results

| Model | Mean ROC-AUC (unseen seasons) |
|---|---|
| **Logistic regression, snow + timing features** (chosen) | **0.648** |
| Rule «snow in a 5-day window» | 0.637 |

The chosen model beats the rule and is simple enough to explain. Full metrics and charts are produced by `03_train.py` (`metrics.json`, `report/`).

## Explanations

For each prediction we replace one feature at a time with its typical (median) value and see how much the risk drops. The features with the biggest effect become the reasons shown to the user, for example «heavy snow around this day: 24 mm».

## How it is used in the app

The model score is combined with rules for what it does not cover: wind gusts ≥ 60 km/h, frost ≤ −15 °C, altitude above 4000 m, time until sunset (NOAA formula), walking time (Naismith's rule), and the hiker's experience and gear.

If the weather service is unavailable, the app falls back to the rules and says that the forecast is missing.

## Limitations

- **Small dataset:** 37 warning periods over 4 winters. AUC 0.65 is a modest signal: it supports a decision, it does not make it.
- **Regional labels:** MChS warnings cover regions, not single slopes, and are not observed avalanches.
- **Estimated snow:** snow is derived from precipitation and temperature, not measured on the trail.
- **Next steps:** more seasons, snow station data, avalanche observations from MChS and guides, slope angle from elevation data.

## Reproduce

```bash
cd ml
python 01_download_weather.py   # weather from Open-Meteo
python 02_build_dataset.py      # features + MChS labels
python 03_train.py              # model selection, metrics, charts → model.pkl
```

Author: [@tolkunbekuulun2007-lang](https://github.com/tolkunbekuulun2007-lang) (ML), with the team.
