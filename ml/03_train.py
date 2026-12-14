"""Step 3. Train the avalanche-danger model and measure quality.

- Time split: train on seasons 2022/23–2024/25, test on season 2025/26
  (the model never sees the test season while training — honest check).
- Baseline: a simple rule "new snow in 72 h >= X cm" (X tuned on train).
  The model must beat it, otherwise ML adds nothing.
- Metrics: ROC-AUC, PR-AUC, precision, recall, F1, and event recall
  (share of MChS warning periods where the model raised the alarm at least once).
- The final model is retrained on all labelled data and saved to ml/model.pkl.

Run:  python ml/03_train.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from config import (DATASET_CSV, METRICS_PATH, MODEL_PATH, REPORT_DIR,
                    TEST_FROM, TEST_TO, WARNINGS_CSV)
from features import FEATURES

THRESHOLD = 0.5   # probability above which we call the day "dangerous"


def make_model():
    """LightGBM if installed, otherwise the equivalent from scikit-learn."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              min_child_samples=20, class_weight="balanced",
                              reg_lambda=1.0, verbose=-1), "LightGBM"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              max_leaf_nodes=15, min_samples_leaf=20,
                                              l2_regularization=1.0,
                                              class_weight="balanced",
                                              random_state=42), "HistGradientBoosting (sklearn)"


def scores(y, pred, prob=None):
    out = {
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred, zero_division=0), 3),
        "f1": round(f1_score(y, pred, zero_division=0), 3),
    }
    if prob is not None and len(set(y)) > 1:
        out["roc_auc"] = round(roc_auc_score(y, prob), 3)
        out["pr_auc"] = round(average_precision_score(y, prob), 3)
    return out


def event_recall(df, pred_col, warnings):
    """Share of warning periods (in df's date range) with at least one alarm."""
    caught = total = 0
    lo, hi = df["date"].min(), df["date"].max()
    for _, w in warnings.iterrows():
        if w["date_to"] < lo or w["date_from"] > hi:
            continue
        total += 1
        window = df[(df["date"] >= w["date_from"]) & (df["date"] <= w["date_to"])]
        caught += int(window[pred_col].max() == 1) if len(window) else 0
    return round(caught / total, 3) if total else None, total


data = pd.read_csv(DATASET_CSV, parse_dates=["date"])
warnings = pd.read_csv(WARNINGS_CSV, parse_dates=["date_from", "date_to"])

train = data[data["date"] < TEST_FROM]
test = data[(data["date"] >= TEST_FROM) & (data["date"] <= TEST_TO)].copy()
print(f"Train: {len(train)} rows, {train['label'].sum()} dangerous")
print(f"Test:  {len(test)} rows, {test['label'].sum()} dangerous (season 2025/26)")

# --- Baseline rule, threshold tuned on train only --------------------------
best_t, best_f1 = 0, -1
for t in range(1, 61):
    f1 = f1_score(train["label"], (train["snow_72h"] >= t).astype(int), zero_division=0)
    if f1 > best_f1:
        best_t, best_f1 = t, f1
test["rule_pred"] = (test["snow_72h"] >= best_t).astype(int)

# --- Alarm threshold: tuned on the last training season (out-of-time) -----
VAL_FROM = "2024-07-01"
fit_part, val_part = train[train["date"] < VAL_FROM], train[train["date"] >= VAL_FROM]
if fit_part["label"].nunique() > 1 and val_part["label"].sum() > 0:
    tmp, _ = make_model()
    tmp.fit(fit_part[FEATURES], fit_part["label"])
    val_prob = tmp.predict_proba(val_part[FEATURES])[:, 1]
    grid = np.arange(0.2, 0.81, 0.05)
    f1s = [f1_score(val_part["label"], (val_prob >= t).astype(int), zero_division=0) for t in grid]
    THRESHOLD = round(float(grid[int(np.argmax(f1s))]), 2)
print(f"Alarm threshold: {THRESHOLD}")

# --- Model ----------------------------------------------------------------
model, model_name = make_model()
model.fit(train[FEATURES], train["label"])
test["prob"] = model.predict_proba(test[FEATURES])[:, 1]
test["model_pred"] = (test["prob"] >= THRESHOLD).astype(int)

# Daily alarm for the whole country = any point raised it (matches national warnings)
daily = test.groupby("date").agg(label=("label", "max"),
                                 model_pred=("model_pred", "max"),
                                 rule_pred=("rule_pred", "max")).reset_index()
ev_model, n_events = event_recall(daily, "model_pred", warnings)
ev_rule, _ = event_recall(daily, "rule_pred", warnings)

metrics = {
    "model_type": model_name,
    "train_rows": int(len(train)), "test_rows": int(len(test)),
    "train_dangerous_days": int(train["label"].sum()),
    "test_dangerous_days": int(test["label"].sum()),
    "test_warning_periods": n_events,
    "baseline_rule": f"snow_72h >= {best_t} cm",
    "alarm_threshold": THRESHOLD,
    "model": {**scores(test["label"], test["model_pred"], test["prob"]), "event_recall": ev_model},
    "baseline": {**scores(test["label"], test["rule_pred"], test["snow_72h"]), "event_recall": ev_rule},
}

# --- Which features matter (permutation importance on the test season) -----
imp = permutation_importance(model, test[FEATURES], test["label"], scoring="roc_auc",
                             n_repeats=10, random_state=42) if test["label"].nunique() > 1 else None
if imp is not None:
    importance = (pd.Series(imp.importances_mean, index=FEATURES)
                  .sort_values(ascending=False).round(4))
    metrics["feature_importance"] = importance.to_dict()

print(json.dumps(metrics, indent=2, ensure_ascii=False))
METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

# --- Charts for the pitch ---------------------------------------------------
REPORT_DIR.mkdir(exist_ok=True)

# 1) Model vs rule
names = ["precision", "recall", "f1", "event_recall"]
m = [metrics["model"].get(k) or 0 for k in names]
b = [metrics["baseline"].get(k) or 0 for k in names]
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(x - 0.2, b, 0.4, label=f"Rule ({metrics['baseline_rule']})", color="#B3B3B3")
ax.bar(x + 0.2, m, 0.4, label="ML model", color="#1D9E75")
ax.set_xticks(x, ["Precision", "Recall", "F1", "Event recall"])
ax.set_ylim(0, 1)
ax.set_title("Season 2025/26 (unseen during training)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(REPORT_DIR / "model_vs_rule.png", dpi=150)

# 2) Feature importance
if imp is not None:
    top = importance.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color="#1D9E75")
    ax.set_title("What drives avalanche danger (permutation importance)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150)

# 3) Season timeline for Ala-Archa: model probability vs MChS warnings
aa = test[test["point"] == "ala_archa"].sort_values("date")
if len(aa):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for _, w in warnings.iterrows():
        if w["date_to"] >= aa["date"].min() and w["date_from"] <= aa["date"].max():
            ax.axvspan(w["date_from"], w["date_to"] + pd.Timedelta(days=1),
                       color="#F09595", alpha=0.4, lw=0)
    ax.plot(aa["date"], aa["prob"], color="#185FA5", lw=1.5, label="Model danger probability")
    ax.axhline(THRESHOLD, color="#5E5E5E", ls="--", lw=1)
    ax.set_ylim(0, 1)
    ax.set_title("Ala-Archa, season 2025/26 — red = MChS avalanche warnings")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "season_timeline_ala_archa.png", dpi=150)

# --- Final model on all labelled data, saved for the backend ---------------
labelled = data[data["date"] <= TEST_TO]
final, _ = make_model()
final.fit(labelled[FEATURES], labelled["label"])
joblib.dump({
    "model": final,
    "model_type": model_name,
    "features": FEATURES,
    "medians": labelled[FEATURES].median().to_dict(),   # used for explanations
    "threshold": THRESHOLD,
    "trained_until": str(labelled["date"].max().date()),
}, MODEL_PATH)
print(f"\nSaved model to {MODEL_PATH}, charts to {REPORT_DIR}/")
