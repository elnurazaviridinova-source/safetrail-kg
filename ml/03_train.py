"""Step 3. Train the avalanche-danger model and measure quality honestly.

How we check quality: leave-one-season-out cross-validation.
For each winter season: train on the other seasons, predict this one.
So every number below is measured on a season the model did NOT see.

We compare several candidates and keep the best one:
  - the simple rule "a lot of snow in the 5-day window" (baseline),
  - logistic regression and gradient boosting on different feature sets.

Alarm threshold: chosen on the out-of-season predictions to favour recall
(missing a dangerous day is worse than an extra warning) — F2 score.

Run:  python 03_train.py
Output: model.pkl, metrics.json, report/*.png
"""
import json
import warnings as _w

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATASET_CSV, METRICS_PATH, MODEL_PATH, REPORT_DIR, WARNINGS_CSV
from features import ALL_FEATURES

_w.filterwarnings("ignore")

FEATURE_SETS = {
    "snow": ["snow_win5", "snowfall_win5"],
    "snow+timing": ["snow_past72", "snow_next48", "snowfall_win5", "precip_win5"],
    "all": ALL_FEATURES,
}
INCREASING = {"snow_past72", "snow_next48", "snow_win5", "snowfall_win5",
              "precip_win5", "depth_chg3", "gust_win5"}   # more of it = more danger


def logreg(feats):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def boosting(feats):
    return HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.05, max_depth=2, min_samples_leaf=30,
        l2_regularization=2.0, class_weight="balanced", random_state=42,
        monotonic_cst=[1 if f in INCREASING else 0 for f in feats])


CANDIDATES = {f"{m} [{s}]": (fn, feats)
              for s, feats in FEATURE_SETS.items()
              for m, fn in [("LogisticRegression", logreg), ("GradientBoosting", boosting)]}


def event_recall(df, alarm_col, warnings):
    """Share of MChS warning periods with at least one alarm day (any point)."""
    daily = df.groupby("date")[alarm_col].max()
    caught = total = 0
    for _, w in warnings.iterrows():
        days = daily[(daily.index >= w["date_from"]) & (daily.index <= w["date_to"])]
        if len(days):
            total += 1
            caught += int(days.max() == 1)
    return round(caught / total, 3) if total else None, total


def pick_threshold(y, score, beta=2):
    """beta=2: favours recall (used for the 'medium' warning),
    beta=1: balanced (used for 'high')."""
    grid = np.unique(np.quantile(score, np.linspace(0.5, 0.99, 50)))
    f = [fbeta_score(y, score >= t, beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])


data = pd.read_csv(DATASET_CSV, parse_dates=["date"])
warnings = pd.read_csv(WARNINGS_CSV, parse_dates=["date_from", "date_to"])
seasons = sorted(s for s in data["season"].unique() if data.loc[data["season"] == s, "label"].sum() > 0)
print(f"Rows: {len(data)}, dangerous: {data['label'].sum()}, seasons: {seasons}")

# --- Out-of-season predictions for every candidate --------------------------
oof = pd.DataFrame(index=data.index)
fold_auc = {}
for name, (make, feats) in CANDIDATES.items():
    oof[name] = np.nan
    for s in seasons:
        tr, te = data[data["season"] != s], data[data["season"] == s]
        m = make(feats).fit(tr[feats], tr["label"])
        oof.loc[te.index, name] = m.predict_proba(te[feats])[:, 1]
    fold_auc[name] = [roc_auc_score(data.loc[data["season"] == s, "label"],
                                    oof.loc[data["season"] == s, name]) for s in seasons]
oof["Rule: snow in 5-day window"] = data["snow_win5"]
fold_auc["Rule: snow in 5-day window"] = [
    roc_auc_score(data.loc[data["season"] == s, "label"], data.loc[data["season"] == s, "snow_win5"])
    for s in seasons]

# --- Metrics for every candidate ---------------------------------------------
table = {}
mask = data["season"].isin(seasons)
for name in oof.columns:
    y, sc = data.loc[mask, "label"], oof.loc[mask, name]
    thr = pick_threshold(y, sc)
    tmp = data.loc[mask, ["date"]].copy()
    tmp["alarm"] = (sc >= thr).astype(int)
    ev, n_ev = event_recall(tmp, "alarm", warnings)
    table[name] = {
        "roc_auc_mean": round(float(np.mean(fold_auc[name])), 3),
        "roc_auc_per_season": [round(a, 2) for a in fold_auc[name]],
        "pr_auc": round(average_precision_score(y, sc), 3),
        "precision": round(precision_score(y, sc >= thr, zero_division=0), 3),
        "recall": round(recall_score(y, sc >= thr, zero_division=0), 3),
        "event_recall": ev, "alarm_share_of_days": round(float((sc >= thr).mean()), 3),
        "threshold": round(thr, 3),
    }

rule_name = "Rule: snow in 5-day window"
models_only = {k: v for k, v in table.items() if k != rule_name}
best = max(models_only, key=lambda k: (models_only[k]["roc_auc_mean"], -len(CANDIDATES[k][1])))
best_make, best_feats = CANDIDATES[best]

metrics = {
    "rows": int(len(data)), "dangerous_rows": int(data["label"].sum()),
    "seasons_checked": [int(s) for s in seasons],
    "validation": "leave-one-season-out (each season predicted by a model that never saw it)",
    "base_rate": round(float(data["label"].mean()), 3),
    "chosen_model": best, "features": best_feats,
    "model": table[best], "baseline_rule": table[rule_name],
    "all_candidates": table,
}
_, metrics["warning_periods"] = event_recall(data.assign(alarm=0), "alarm", warnings)
print(json.dumps({k: metrics[k] for k in ["chosen_model", "model", "baseline_rule"]},
                 indent=2, ensure_ascii=False))
print("\nAll candidates (mean ROC-AUC over seasons):")
for k, v in sorted(table.items(), key=lambda kv: -kv[1]["roc_auc_mean"]):
    print(f"  {v['roc_auc_mean']:.3f}  {k}")

# --- Final model on all data -------------------------------------------------
final = best_make(best_feats).fit(data[best_feats], data["label"])
thr = table[best]["threshold"]                                   # medium: recall-focused
thr_high = max(thr, pick_threshold(data.loc[mask, "label"], oof.loc[mask, best], beta=1))
metrics["threshold_medium"], metrics["threshold_high"] = round(thr, 3), round(thr_high, 3)

# What drives the prediction: change in probability when a feature is set to median
med = data[best_feats].median()
base_p = final.predict_proba(data[best_feats])[:, 1]
influence = {}
for f in best_feats:
    x = data[best_feats].copy()
    x[f] = med[f]
    influence[f] = float(np.mean(np.abs(base_p - final.predict_proba(x)[:, 1])))
influence = dict(sorted(influence.items(), key=lambda kv: -kv[1]))
metrics["feature_influence"] = {k: round(v, 4) for k, v in influence.items()}
METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

joblib.dump({
    "model": final, "model_type": best, "features": best_feats,
    "medians": med.to_dict(), "threshold": thr, "threshold_high": thr_high,
    "trained_until": str(data["date"].max().date()),
}, MODEL_PATH)

# --- Charts for the pitch ----------------------------------------------------
REPORT_DIR.mkdir(exist_ok=True)
GREY, GREEN, BLUE, RED = "#B3B3B3", "#1D9E75", "#185FA5", "#F09595"

names = ["roc_auc_mean", "pr_auc", "recall", "event_recall"]
labels = ["ROC-AUC", "PR-AUC", "Recall", "Event recall"]
m = [table[best][k] or 0 for k in names]
b = [table[rule_name][k] or 0 for k in names]
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - 0.2, b, 0.4, label="Simple rule (snow)", color=GREY)
ax.bar(x + 0.2, m, 0.4, label=f"ML: {best}", color=GREEN)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1)
ax.set_title("Quality on unseen seasons (leave-one-season-out)")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "model_vs_rule.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 3.5))
items = list(influence.items())[::-1]
ax.barh([k for k, _ in items], [v for _, v in items], color=GREEN)
ax.set_title("What drives the danger forecast")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150)

last = max(seasons)
pt = data.loc[data["season"] == last, "point"].iloc[0]
sl = data[(data["season"] == last) & (data["point"] == pt)].sort_values("date")
fig, ax = plt.subplots(figsize=(10, 3.5))
for _, w in warnings.iterrows():
    if w["date_to"] >= sl["date"].min() and w["date_from"] <= sl["date"].max():
        ax.axvspan(w["date_from"], w["date_to"] + pd.Timedelta(days=1), color=RED, alpha=0.4, lw=0)
ax.plot(sl["date"], oof.loc[sl.index, best], color=BLUE, lw=1.5, label="Model danger (season unseen in training)")
ax.axhline(thr, color="#5E5E5E", ls="--", lw=1, label="Alarm threshold")
ax.set_ylim(0, 1)
ax.set_title(f"{pt}, season {last}/{str(last + 1)[-2:]} — red = MChS avalanche warnings")
ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "season_timeline.png", dpi=150)

print(f"\nSaved model ({best}) to {MODEL_PATH}, charts to {REPORT_DIR}/")
